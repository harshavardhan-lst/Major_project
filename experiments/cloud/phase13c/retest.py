"""Retest the two original photos on interactive Colab with the verified adapter."""

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import perf_counter

from PIL import Image

from experiments.cloud.phase12a.model_io import check_gpu
from experiments.cloud.phase12a.prepare import digest
from experiments.cloud.phase12b.hosted import DamageBackend, inspect
from gpu_service.lora import load_adapter, verify_adapter
from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC


def match_photos(original_export, photos, adapter_sha256):
    """Check photo contents against the baseline and return paths in the original order."""
    if original_export.stat().st_size > 2 * 2**20:
        raise ValueError("Use the original, small JSON export from your own Colab run.")
    original = original_export.read_bytes()
    reports = json.loads(original)["reports"]
    if len(reports) != 2 or any(
        report.get("run_kind") != "model"
        or report.get("adapter_sha256") != adapter_sha256
        or report.get("model") != {"name": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision}
        or not re.fullmatch(r"[0-9a-f]{64}", report.get("image_sha256") or "")
        for report in reports
    ):
        raise ValueError("The original export must contain two genuine reports from the verified base and adapter.")
    actual = {}
    for path in photos:
        if path.stat().st_size > 8 * 2**20:
            raise ValueError("Use photos of at most 8 MiB.")
        with Image.open(path) as photo:
            if (photo.format not in {"JPEG", "PNG"} or getattr(photo, "n_frames", 1) != 1
                    or max(photo.size) > 8192 or photo.width * photo.height > 24_000_000):
                raise ValueError("Use single-frame JPEG or PNG photos within the dashboard limits.")
            photo.verify()
        actual[digest(path.read_bytes())] = path
    expected = [report["image_sha256"] for report in reports]
    if len(photos) != 2 or len(actual) != 2 or set(actual) != set(expected):
        raise ValueError("Upload both original photo files without editing or re-encoding them.")
    return [actual[checksum] for checksum in expected], digest(original)


def run(training_dir, cache, output, original_export, photos, *, original_export_sha256=None):
    import torch

    config, _, adapter_sha256 = verify_adapter(training_dir)
    ordered, baseline_sha256 = match_photos(original_export, photos, adapter_sha256)
    runtime = check_gpu(config)
    runtime.update({name: version(name) for name in ("torch", "torchvision", "transformers", "peft")})
    document = {"observation_contract": LORA_OBSERVATION, "assessment_revision": "phase13e_direct_attributes_v1",
                "baseline_export_sha256": baseline_sha256,
                "precision": "float16", "runtime": runtime, "status": "interrupted", "reports": []}
    if original_export_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", original_export_sha256):
            raise ValueError("Expected a SHA-256 for the original export.")
        document["baseline_manifest_sha256"] = baseline_sha256
        document["baseline_export_sha256"] = original_export_sha256
    processor = model = backend = None
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        try:
            torch.cuda.synchronize()
            started = perf_counter()
            processor, model, config, loaded_sha256 = load_adapter(training_dir, cache, local_files_only=False)
            if loaded_sha256 != adapter_sha256:
                raise ValueError("The training adapter changed during startup.")
            torch.cuda.synchronize()
            document["model_loading_seconds"] = perf_counter() - started
            backend = DamageBackend(processor, model, config, adapter_sha256)
            for path in ordered:
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                report = inspect(backend, path)
                torch.cuda.synchronize()
                document["reports"].append(report | {
                    "latency_seconds": perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                })
            document["status"] = "completed"
        except Exception as exc:
            document["error_type"] = type(exc).__name__
            raise
        finally:
            json.dump(document, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            del backend, model, processor
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("training-dir", "cache", "output", "original-export"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--original-export-sha256")
    parser.add_argument("photos", nargs=2, type=Path)
    args = parser.parse_args()
    run(args.training_dir, args.cache, args.output, args.original_export, args.photos,
        original_export_sha256=args.original_export_sha256)
