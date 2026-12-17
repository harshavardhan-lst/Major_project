"""Run and export the one-image CUDA pilot. This module does not load a model on import."""

from dataclasses import asdict
from datetime import datetime, timezone
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import mkdtemp
from time import perf_counter

import psutil
import torch

from src.bridge_inspection.dataset.validate import LABELS
from src.bridge_inspection.vision import inference
from src.bridge_inspection.vision.decomposed import ANSWER_INSTRUCTION, QUESTIONS
from src.bridge_inspection.vision.images import MAX_IMAGE_EDGE, load_image
from src.bridge_inspection.vision.models import MODEL_SPECS
from src.bridge_inspection.vision.structured import parse_observation

DEVICE = "cuda:0"
IMAGE_ID = "dacl10k_v2_train_2594"
VARIANTS = ("narrative", "structured", "decomposed")


def environment() -> dict:
    libraries = {
        name: version(name) for name in
        ("torch", "transformers", "accelerate", "huggingface-hub", "safetensors", "Pillow", "psutil")
    }
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime and rerun environment verification.")
    props = torch.cuda.get_device_properties(DEVICE)
    # Exercise the FP16 path on the assigned GPU without loading a model.
    with torch.inference_mode():
        check = torch.ones((4, 4), device=DEVICE, dtype=torch.float16)
        valid = bool((check @ check == 4).all().item())
        torch.cuda.synchronize(DEVICE)
    del check
    torch.cuda.empty_cache()
    if not valid:
        raise RuntimeError("CUDA FP16 matrix multiplication check failed.")
    return {
        "python": platform.python_version(), "libraries": libraries, "cuda_build": torch.version.cuda,
        "device": DEVICE, "device_name": props.name, "compute_capability": [props.major, props.minor],
        "gpu_total_bytes": props.total_memory, "system_available_bytes": psutil.virtual_memory().available,
        "fp16_smoke_check": "passed",
    }


class SmolVLM256Adapter:
    spec = MODEL_SPECS["256m"]
    prompts = {
        "narrative": inference.INSPECTION_PROMPT,
        "structured": inference.STRUCTURED_PROMPT,
        "decomposed": {label: f"{question} {ANSWER_INSTRUCTION}" for label, question in QUESTIONS},
    }
    settings = {
        "precision": "float16", "attention": "eager", "do_sample": False, "num_beams": 1,
        "max_image_edge": MAX_IMAGE_EDGE,
        "max_new_tokens": {
            "narrative": inference.MAX_NEW_TOKENS, "structured": inference.MAX_NEW_TOKENS,
            "decomposed_per_question": inference.DECOMPOSED_MAX_NEW_TOKENS,
        },
    }

    @classmethod
    def load(cls, cache_dir: Path):
        # The only network fetch occurs in Colab, for this pinned public checkpoint.
        path = inference.snapshot_download(
            cls.spec.repo_id, revision=cls.spec.revision, cache_dir=cache_dir,
            allow_patterns=inference.MODEL_FILES, token=False, max_workers=2,
        )
        processor = inference.AutoProcessor.from_pretrained(
            path, backend="pil", trust_remote_code=False, local_files_only=True,
        )
        model = inference.AutoModelForMultimodalLM.from_pretrained(
            path, dtype=torch.float16, device_map={"": DEVICE}, attn_implementation="eager",
            use_safetensors=True, trust_remote_code=False, local_files_only=True,
        )
        model.eval()
        if model.device != torch.device(DEVICE) or model.dtype != torch.float16 or model.training:
            raise RuntimeError("The checkpoint did not load as FP16 in CUDA evaluation mode.")
        return processor, model

    @classmethod
    def observe(cls, variant, processor, model, image) -> dict:
        if variant == "decomposed":
            parsed = asdict(inference.identify_damage_decomposed(processor, model, image, device=DEVICE))
            raw = {item["damage_type"]: item["raw_model_response"] for item in parsed["questions"]}
        else:
            raw = inference._generate_response(processor, model, image, cls.prompts[variant], device=DEVICE)
            parsed = asdict(parse_observation(raw)) if variant == "structured" else None
        return {"raw_model_response": raw, "parsed_result": parsed}


class SmolVLM500Adapter(SmolVLM256Adapter):
    spec = MODEL_SPECS["500m"]


ADAPTERS = {
    "smolvlm-256m": SmolVLM256Adapter,
    "smolvlm-500m": SmolVLM500Adapter,
}


def timed_cuda(operation):
    torch.cuda.synchronize(DEVICE)
    before = torch.cuda.memory_allocated(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    start = perf_counter()
    value = operation()
    torch.cuda.synchronize(DEVICE)
    seconds = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(DEVICE)
    return value, {
        "seconds": seconds, "allocated_before_bytes": before, "peak_allocated_bytes": peak,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(DEVICE),
        "additional_peak_allocated_bytes": max(0, peak - before),
    }


def write_json(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(pending, path)


def run_pilot(
    package: Path, output_root: Path, cache_dir: Path, runtime: dict, *,
    adapter_key: str = "smolvlm-256m", run_prefix: str = "phase5_5_", adapter=None,
) -> Path:
    config = json.loads((package / "pilot_config.json").read_text(encoding="utf-8"))
    if config["image_id"] != IMAGE_ID or config["image_path"] != "pilot/input.jpg":
        raise ValueError("This pilot accepts only the designated development image.")
    if adapter is None:
        adapter = ADAPTERS.get(adapter_key)
    if adapter is None or config["adapter"] != adapter_key or (config["model_repo"], config["model_revision"]) != (
        adapter.spec.repo_id, adapter.spec.revision,
    ):
        raise ValueError("Unregistered adapter or unexpected model revision.")
    image_path = package / "pilot" / "input.jpg"
    if sha256(image_path.read_bytes()).hexdigest() != config["image_sha256"]:
        raise ValueError("Pilot image checksum mismatch.")
    image, original_size = load_image(image_path)
    image.info.clear()
    output_root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix=run_prefix, dir=output_root))
    raw_file = directory / "raw_results.json"
    report = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_id": IMAGE_ID, "image_sha256": config["image_sha256"],
        "attribution": config["attribution"], "model": adapter.spec.repo_id,
        "revision": adapter.spec.revision, "adapter": config["adapter"], "runtime": runtime,
        "original_dimensions": original_size, "preprocessed_dimensions": image.size,
        "settings": adapter.settings, "prompts": adapter.prompts, "results": {},
        "status": "running",
    }
    write_json(raw_file, report)
    processor = model = None
    stage = "model_load"
    try:
        (processor, model), metrics = timed_cuda(lambda: adapter.load(cache_dir))
        report["model_load"] = metrics
        write_json(raw_file, report)
        for stage in VARIANTS:
            result, metrics = timed_cuda(lambda: adapter.observe(stage, processor, model, image))
            report["results"][stage] = result | {"inference": metrics}
            write_json(raw_file, report)
        report["status"] = "completed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        if isinstance(exc, torch.OutOfMemoryError):
            report["error"].update(
                peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE),
                recovery="Use a fresh GPU runtime and repeat the memory check.",
            )
    finally:
        del model, processor
        gc.collect()
        try:
            torch.cuda.empty_cache()
            report["allocated_after_cleanup_bytes"] = torch.cuda.memory_allocated(DEVICE)
        except RuntimeError as exc:
            report["cleanup_error"] = str(exc)
        write_json(raw_file, report)
    return raw_file


def evaluate_capture(raw: dict, reference: dict) -> dict:
    if raw["status"] != "completed":
        raise ValueError("Only a completed raw run can be scored.")
    if (
        (reference["image_id"], reference["image_sha256"]) != (raw["image_id"], raw["image_sha256"])
        or (reference["verification_status"], reference["evaluation_split"]) != ("verified", "development")
    ):
        raise ValueError("Reference does not match the verified development image.")
    target = set(reference["damage_types"])
    if not target or not target <= LABELS:
        raise ValueError("Reference damage types are missing or invalid.")
    comparison = {}
    for mode, observation in raw["results"].items():
        parsed = observation["parsed_result"]
        if parsed is None:
            comparison[mode] = {"status": "manual_narrative_mapping_required"}
            continue
        predicted = set(parsed["damage_types"])
        definite = "uncertain" not in predicted and not parsed.get("uncertain_damage_types")
        comparison[mode] = {
            "status": parsed["response_status"], "predicted_damage_types": sorted(predicted),
            "exact_label_set_agreement": predicted == target if definite else None,
            "extra_labels": sorted(predicted - target) if definite else None,
            "missed_labels": sorted(target - predicted) if definite else None,
        }
    return {
        "image_id": raw["image_id"], "reference": reference, "comparison": comparison,
        "human_visual_review_required": True,
    }


def evaluate(raw_file: Path, reference_file: Path) -> Path:
    raw = json.loads(raw_file.read_text(encoding="utf-8"))
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    evaluation = evaluate_capture(raw, reference)
    output = raw_file.with_name("post_inference_evaluation.json")
    with output.open("x", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=2)
        file.write("\n")
    return output
