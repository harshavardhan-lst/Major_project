"""Run a completed adapter through the existing inspection report pipeline on CUDA."""

import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from experiments.cloud.phase12a.conversion import question
from experiments.cloud.phase12a.model_io import CONFIG, load_base, predict, prepared_image_with_dimensions
from experiments.cloud.phase12a.prepare import digest, read_json, write_json
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json
from src.bridge_inspection.vision.models import ModelSpec
from src.bridge_inspection.vision.target_assessment import assess_target_severity, observe_targets


def completed_adapter(run):
    report = read_json(run / "training_results.json")
    config = report["config"]
    if report["status"] != "passed" or report["mode"] != "full" or config != read_json(CONFIG):
        raise ValueError("A completed full run using the pinned Phase 12B configuration is required.")
    epochs = report["epochs"]
    if [row["epoch"] for row in epochs] != list(range(1, config["epochs"] + 1)):
        raise ValueError("The saved run is missing an epoch.")
    best = min(epochs, key=lambda row: row["validation_loss"])
    expected = f"adapter_epoch_{best['epoch']}"
    if report["best_adapter"] != expected or best["adapter"] != expected:
        raise ValueError("The selected adapter does not match the best validation epoch.")
    adapter = run / expected
    sha = digest((adapter / "adapter_model.safetensors").read_bytes())
    if sha != best["adapter_sha256"]:
        raise ValueError("Adapter weights do not match the training record.")
    return config, adapter, sha


class DamageBackend:
    run_kind = "model"
    inference_mode = "hosted_cuda"

    def __init__(self, processor, model, config, adapter_sha=None):
        self.processor, self.model, self.config = processor, model, config
        self.model_spec = ModelSpec(config["repo_id"], config["revision"])
        self.adapter_sha = adapter_sha
        self.inference_provenance = f"qwen_lora_damage_sha256:{adapter_sha}" if adapter_sha else "qwen_base_damage"

    def observe(self, image):
        def generate(photo, prompt, limit):
            return predict(self.processor, self.model, photo, prompt, self.config, max_new_tokens=limit)

        def describe(photo, prompt, limit):
            # Only the detector was fine-tuned. Evidence and location use the same base weights.
            with self.model.disable_adapter() if self.adapter_sha else nullcontext():
                return generate(photo, prompt, limit)

        return observe_targets(image, generate, describe, question, direct_attributes=True)


def inspect(backend, photo, retriever=None):
    pipeline = InspectionPipeline(backend, severity_assessor=assess_target_severity, retriever=retriever,
                                  observer=lambda model, image: model.observe(image),
                                  image_loader=lambda path: prepared_image_with_dimensions(path, backend.config))
    report = pipeline.inspect(photo)
    report = replace(report, limitations=report.limitations + (
        f"Qwen assessed the image at a maximum edge of {backend.config['image_edge']} pixels.",
        "Damage recognition uses four target classes. Component, location and observable evidence come from pretrained Qwen. "
        "Severity is assigned by the provisional rubric.",
    ))
    return json.loads(render_json(report)) | {"adapter_sha256": backend.adapter_sha, "image_sha256": digest(photo.read_bytes())}


def run(run_dir, cache, output, photos):
    import torch
    from peft import PeftModel

    if output.exists():
        raise FileExistsError("Choose a new report filename.")
    if len({digest(photo.read_bytes()) for photo in photos}) != len(photos):
        raise ValueError("Provide distinct image contents.")
    config, adapter, sha = completed_adapter(run_dir)
    processor, base = load_base(config, cache)
    backend = DamageBackend(processor, PeftModel.from_pretrained(base, adapter, is_trainable=False).eval(), config, sha)
    reports = []
    for path in photos:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        report = inspect(backend, path)
        torch.cuda.synchronize()
        reports.append(report | {"latency_seconds": perf_counter() - started,
                                 "peak_allocated_bytes": torch.cuda.max_memory_allocated()})
    write_json(output, {"reports": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training-dir", "cache", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("photos", type=Path, nargs="+")
    args = parser.parse_args()
    if not 1 <= len(args.photos) <= 2 or len({p.resolve() for p in args.photos}) != len(args.photos):
        parser.error("Provide one or two distinct bridge images.")
    run(args.training_dir, args.cache, args.output, args.photos)
