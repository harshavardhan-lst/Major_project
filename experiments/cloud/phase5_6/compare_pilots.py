"""Validate two saved FP16 captures and compare them after inference."""

from dataclasses import asdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

if __package__:
    from experiments.cloud.phase5_5.colab_pilot import ADAPTERS, IMAGE_ID, VARIANTS, evaluate_capture
else:
    from colab_pilot import ADAPTERS, IMAGE_ID, VARIANTS, evaluate_capture

from src.bridge_inspection.vision.decomposed import QUESTIONS, parse_answer, summarize_answers
from src.bridge_inspection.vision.structured import parse_observation

MEMORY_FIELDS = (
    "allocated_before_bytes", "peak_allocated_bytes", "peak_reserved_bytes",
    "additional_peak_allocated_bytes",
)


def _validate_metrics(metrics: dict) -> None:
    seconds = metrics["seconds"]
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
        raise ValueError("Invalid recorded duration.")
    before, peak, reserved, extra = (metrics[field] for field in MEMORY_FIELDS)
    if any(type(value) is not int or value < 0 for value in (before, peak, reserved, extra)):
        raise ValueError("Invalid recorded CUDA memory.")
    if not before <= peak <= reserved or extra != peak - before:
        raise ValueError("Inconsistent recorded CUDA peaks.")


def validate_capture(raw: dict, adapter_key: str, *, adapter=None) -> None:
    if adapter is None:
        adapter = ADAPTERS[adapter_key]
    if (
        raw["status"] != "completed" or raw["image_id"] != IMAGE_ID
        or (raw["adapter"], raw["model"], raw["revision"]) != (
            adapter_key, adapter.spec.repo_id, adapter.spec.revision,
        )
        or set(raw["results"]) != set(VARIANTS)
    ):
        raise ValueError(f"Expected a complete pinned {adapter_key} pilot capture.")
    if raw["settings"] != adapter.settings or raw["prompts"] != adapter.prompts:
        raise ValueError("Recorded prompt or generation settings differ from the pilot protocol.")
    runtime = raw["runtime"]
    if runtime["device"] != "cuda:0" or runtime["fp16_smoke_check"] != "passed":
        raise ValueError("A verified CUDA FP16 runtime is required.")

    _validate_metrics(raw["model_load"])
    for mode in VARIANTS:
        result = raw["results"][mode]
        _validate_metrics(result["inference"])
        response = result["raw_model_response"]
        if mode == "decomposed":
            if not isinstance(response, dict) or set(response) != dict(QUESTIONS).keys():
                raise ValueError("Decomposed capture must contain all four raw responses.")
            answers = tuple(parse_answer(label, question, response[label]) for label, question in QUESTIONS)
            parsed = asdict(summarize_answers(answers))
        elif isinstance(response, str):
            parsed = asdict(parse_observation(response)) if mode == "structured" else None
        else:
            raise ValueError(f"Missing raw text for {mode}.")
        if json.loads(json.dumps(parsed)) != result["parsed_result"]:
            raise ValueError(f"Saved {mode} parsing differs from the raw response.")


def validate_baseline(raw: dict, evaluation: dict, reference: dict) -> None:
    validate_capture(raw, "smolvlm-256m")
    if evaluation != evaluate_capture(raw, reference):
        raise ValueError("The Phase 5.5 evaluation does not match its capture and verified reference.")


def _describe(mode: str, observation: dict, agreement: dict, reference: set[str]) -> dict:
    parsed = observation["parsed_result"]
    details = dict(agreement)
    if mode == "narrative":
        details.update(
            response_nonempty=bool(observation["raw_model_response"].strip()),
            format_compliance=None,
            completeness_and_uncertainty_review="manual",
        )
    else:
        labels = set(parsed["damage_types"]) - {"uncertain"}
        details.update(
            predicted_reference_labels=sorted(labels & reference),
            other_predicted_labels=sorted(labels - reference),
            reference_labels_not_positively_predicted=sorted(reference - labels),
        )
        if mode == "structured":
            accepted = parsed["response_status"] != "fallback"
            details.update(
                format_compliance=accepted,
                populated_observation_fields=[
                    field for field in ("bridge_component", "damage_location", "visible_evidence")
                    if parsed[field]
                ],
                uncertainty_reason=parsed["uncertainty_reason"] if accepted else None,
                parser_fallback_reason=parsed["uncertainty_reason"] if not accepted else None,
            )
        else:
            questions = parsed["questions"]
            details.update(
                format_compliance=all(question["response_status"] == "parsed" for question in questions),
                answers={question["damage_type"]: question["answer"] for question in questions},
                malformed_answers=[
                    question["damage_type"] for question in questions
                    if question["response_status"] == "fallback"
                ],
                definite_answer_count=sum(question["answer"] != "uncertain" for question in questions),
                uncertain_damage_types=parsed["uncertain_damage_types"],
            )
    return details | observation


def _delta(baseline: dict, candidate: dict) -> dict:
    return {field: candidate[field] - baseline[field] for field in ("seconds", *MEMORY_FIELDS)}


def comparison_report(contents: dict[str, bytes]) -> dict:
    candidate, baseline, evaluation, reference = (
        json.loads(contents[key]) for key in ("phase5_6_raw", "phase5_5_raw", "phase5_5_evaluation", "reference")
    )
    validate_baseline(baseline, evaluation, reference)
    validate_capture(candidate, "smolvlm-500m")
    for key in ("image_sha256", "original_dimensions", "preprocessed_dimensions", "settings", "prompts"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Capture differs from the baseline in {key}.")
    candidate_eval = evaluate_capture(candidate, reference)

    runtime_keys = ("python", "libraries", "cuda_build", "device_name", "compute_capability")
    runtime_differences = {
        key: {"phase5_5": baseline["runtime"][key], "phase5_6": candidate["runtime"][key]}
        for key in runtime_keys if baseline["runtime"][key] != candidate["runtime"][key]
    }
    target = set(reference["damage_types"])
    report = {
        "image_id": IMAGE_ID, "reference": reference,
        "input_sha256": {key: sha256(value).hexdigest() for key, value in contents.items()},
        "runtime_differences": runtime_differences,
        "models": {
            phase: {key: capture[key] for key in ("model", "revision", "runtime", "model_load")}
            for phase, capture in (("phase5_5", baseline), ("phase5_6", candidate))
        },
        "model_load_delta_500m_minus_256m": _delta(baseline["model_load"], candidate["model_load"]),
        "comparison": {},
        "human_visual_review_required": True,
        "interpretation": [
            "One development image. Label overlap and parser compliance are descriptive, not accuracy estimates.",
            "Extra positive labels require visual review. A missing positive on an uncertain response is not a definite miss.",
            "Narrative responses require manual label mapping and review of component, location, evidence and uncertainty.",
            "Decomposed answers characterize label coverage. The questions do not request visual explanations.",
            "Timings are single-run observations. Model loading includes checkpoint retrieval or cache lookup.",
        ],
    }
    for mode in VARIANTS:
        old, new = baseline["results"][mode], candidate["results"][mode]
        report["comparison"][mode] = {
            "phase5_5": _describe(mode, old, evaluation["comparison"][mode], target),
            "phase5_6": _describe(mode, new, candidate_eval["comparison"][mode], target),
            "inference_delta_500m_minus_256m": _delta(old["inference"], new["inference"]),
        }
    return report


def compare(raw_file: Path, baseline_raw_file: Path, baseline_evaluation_file: Path, reference_file: Path) -> Path:
    files = {
        "phase5_6_raw": raw_file, "phase5_5_raw": baseline_raw_file,
        "phase5_5_evaluation": baseline_evaluation_file, "reference": reference_file,
    }
    report = comparison_report({key: path.read_bytes() for key, path in files.items()})
    output = raw_file.with_name("phase5_6_comparison.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return output
