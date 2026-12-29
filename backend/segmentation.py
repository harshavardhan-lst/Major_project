"""Private CPU SegFormer diagnostics for one validated JPEG or PNG upload.

The caller supplies the detector's positive labels. Raw masks stay separate
from the retained qwen_gate union. No grading or image storage occurs here.
"""

from base64 import b64encode
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import psutil

from experiments.segformer.segment import pixels, restore
from src.bridge_inspection.bvdi_features import combined_features, image_statistics, mask_features
from src.bridge_inspection.vision.pixel_cues import summarize

# Frozen refined selection, epoch 14. Never take the trusted digest from the archive.
MODEL_SHA256 = "03aef6576053dc6073ca704ca40cf423c98380719e24c0e629a7534c7aec8b3f"
ARCHIVE = Path.home() / "Downloads" / "BridgeInspect-refined.zip"
EDGE = 640
THRESHOLDS = {"crack": 0.85, "corrosion": 0.25, "spalling": 0.85, "exposed_reinforcement": 0.95}
COLORS = {
    "crack": "#dc2626", "corrosion": "#f97316",
    "spalling": "#2563eb", "exposed_reinforcement": "#9333ea",
}
_LOCK = Lock()


def _verified_model(path: Path) -> bytes:
    with ZipFile(path) as archive:
        if (archive.getinfo("damage.onnx").file_size > 16 * 1024 * 1024
                or archive.getinfo("selection.json").file_size > 64 * 1024):
            raise ValueError("Unexpected SegFormer archive contents")
        metadata = json.loads(archive.read("selection.json"))
        model = archive.read("damage.onnx")
    selected = metadata["selected"]
    if (sha256(model).hexdigest() != MODEL_SHA256 or metadata["sha256"] != MODEL_SHA256
            or metadata["edge"] != EDGE or selected["epoch"] != 14
            or metadata["classes"] != list(THRESHOLDS)
            or selected["thresholds"] != list(THRESHOLDS.values())):
        raise ValueError("SegFormer checkpoint verification failed")
    return model


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    model = _verified_model(ARCHIVE)
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def _png(mask: np.ndarray, color: str) -> str:
    # Two palette entries keep the inline payload small even on a large frame.
    overlay = Image.fromarray(mask.astype(np.uint8))
    overlay.putpalette(bytes.fromhex("000000" + color[1:]))
    with BytesIO() as output:
        overlay.save(output, format="PNG", bits=1, transparency=0)
        return "data:image/png;base64," + b64encode(output.getvalue()).decode("ascii")


def _diagnostics(masks: dict[str, np.ndarray], supported: list[str]) -> dict:
    """Apply the same density check as experiments.segformer.hybrid.fusion."""
    height, width = masks["crack"].shape
    classes, retained = {}, {}
    for label, mask in masks.items():
        peak = summarize(mask)
        positive = label in supported
        keep = positive and peak is not None
        if keep:
            retained[label] = mask
        classes[label] = {
            "mask": _png(mask, COLORS[label]), "color": COLORS[label],
            "supported": keep, "detector_positive": positive, "peak": peak,
            **mask_features(mask, crack=label == "crack"),
        }
    return {
        "width": width, "height": height, "classes": classes,
        "provenance": "DIAGNOSTIC", "method": "qwen_gate",
        "notice": "AI-generated candidate regions — visual verification required.",
        **combined_features(retained, (height, width)),
    }


def diagnose(data: bytes, supported: list[str]) -> dict:
    """Return JSON-ready diagnostics, raising on failure so the service can abstain."""
    start = perf_counter()
    if not isinstance(supported, list) or any(label not in THRESHOLDS for label in supported):
        raise ValueError("Expected a list of known positive detector labels")
    # Serialize CPU and scratch memory use. Only the verified session is shared.
    with _LOCK:
        if psutil.virtual_memory().available < 2**30:
            raise MemoryError("Below 1 GiB available RAM for segmentation")
        init = perf_counter()
        runtime = _session()
        ready = perf_counter()
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as photo:
            if (getattr(photo, "n_frames", 1) != 1 or max(photo.size) > 20_000
                    or photo.width * photo.height > 40_000_000):
                raise ValueError("Invalid segmentation image dimensions or frame count")
            stats = image_statistics(photo)
            x, fit, size = pixels(photo, EDGE)
        prepared = perf_counter()
        logits = runtime.run(["logits"], {"pixels": x[None]})[0]
        inferred = perf_counter()
        if logits.shape != (1, 4, 160, 160) or not np.isfinite(logits).all():
            raise ValueError("Invalid SegFormer logits")
        masks = {
            label: prob >= threshold
            for (label, threshold), prob in zip(
                THRESHOLDS.items(), restore(logits[0], fit, size, EDGE), strict=True
            )
        }
        from .progress import stage
        stage("Extracting visual features")
        result = _diagnostics(masks, supported)
        end = perf_counter()
        return {
            **result, "image_statistics": stats,
            "model_sha256": MODEL_SHA256, "thresholds": THRESHOLDS.copy(),
            "seconds": end - start,
            "timing_seconds": {
                "wait": init - start, "session": ready - init,
                "prepare": prepared - ready, "inference": inferred - prepared,
                "postprocess": end - inferred,
            },
        }
