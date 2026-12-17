"""Run the four licensed development images sequentially in hosted CUDA."""

from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.cloud.phase11g.pilot import MeasuredBackend, hosted_worker
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json
from src.bridge_inspection.timing import stages
from src.bridge_inspection.vision.images import MAX_IMAGE_EDGE
from src.bridge_inspection.vision.inspection import MAX_OBSERVATION_TOKENS
from src.bridge_inspection.vision.refined import CONTRACT, PROMPTS, evidence_by_damage, uncertainty_scopes
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC

IMAGE_IDS = tuple(f"dacl10k_v2_train_{number}" for number in (2594, 3468, 4728, 1156))
RESULT_FILE = "phase11g_1_hosted_results.json"


class RefinedBackend(MeasuredBackend):
    observation_contract = CONTRACT


def image_members():
    return tuple(f"pilot/{index}/input.jpg" for index in range(1, len(IMAGE_IDS) + 1))


def verified_inputs(root: Path) -> list[dict]:
    config = json.loads((root / "pilot_config.json").read_text(encoding="utf-8"))
    if (config["contract"], config["model"], config["precision"]) != (CONTRACT, QWEN_SPEC._asdict(), "float16"):
        raise ValueError("Unexpected prompt contract, model checkpoint or precision.")
    rows = config["images"]
    if [(row["image_id"], row["image_path"]) for row in rows] != list(zip(IMAGE_IDS, image_members())):
        raise ValueError("Unexpected image IDs or paths in the pilot package.")
    if any(sha256((root / row["image_path"]).read_bytes()).hexdigest() != row["image_sha256"] for row in rows):
        raise ValueError("A pilot image did not match its checksum.")
    return rows


def capture(pipeline, backend, image: Path, source: dict) -> dict:
    backend.attempts.clear()
    timings = {}
    token = stages.set(timings)
    started = perf_counter()
    try:
        report = pipeline.inspect(image)
    finally:
        stages.reset(token)
    pipeline_seconds = perf_counter() - started
    observation = report.vision.observation
    failed = observation.response_status == "backend_error"
    attempts = [
        measurement | {"variant": attempt.prompt_variant, "validation_status": attempt.status,
                       "validation_reason": attempt.validation_reason}
        for measurement, attempt in zip(backend.attempts, report.vision.attempts, strict=True)
    ]
    durations = [attempt["runtime_seconds"] for attempt in attempts if "runtime_seconds" in attempt]
    peaks = [attempt["peak_allocated_bytes"] for attempt in attempts if "peak_allocated_bytes" in attempt]
    return {
        "status": "inference_failed" if failed else "completed", "image_id": source["image_id"],
        "image_sha256": source["image_sha256"], "attribution": source["attribution"], "model": QWEN_SPEC._asdict(),
        "generation_attempts": attempts, "corrective_attempt_required": len(attempts) == 2,
        "damage_specific_evidence": evidence_by_damage(observation),
        "uncertainty_by_scope": uncertainty_scopes(observation.uncertainty_reason) if not failed else {},
        "inference_seconds": sum(durations) if durations else None,
        "peak_allocated_bytes": max(peaks, default=None), "stage_ms": timings, "pipeline_seconds": pipeline_seconds,
        "report": json.loads(render_json(report)),
    }


def run(root: Path, output: Path, cache: Path) -> Path:
    rows = verified_inputs(root)
    results = {
        "status": "incomplete", "contract": CONTRACT, "model": QWEN_SPEC._asdict(), "precision": "float16",
        "generation": {"max_new_tokens": MAX_OBSERVATION_TOKENS, "do_sample": False, "num_beams": 1},
        "preprocessing": {"max_image_edge": MAX_IMAGE_EDGE}, "prompts": PROMPTS, "images": [],
    }
    with output.open("x", encoding="utf-8") as stream:
        try:
            with hosted_worker(cache, RefinedBackend) as (backend, runtime):
                results.update(runtime=runtime.environment, model_load=runtime.model_load)
                pipeline = InspectionPipeline(backend)
                for row in rows:
                    result = capture(pipeline, backend, root / row["image_path"], row)
                    results["images"].append(result)
                    if result["status"] == "inference_failed":
                        break
            if len(results["images"]) == len(rows) and all(row["status"] == "completed" for row in results["images"]):
                results["status"] = "completed"
        except Exception as exc:
            results["failure"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            json.dump(results, stream, ensure_ascii=False, indent=2)
    return output
