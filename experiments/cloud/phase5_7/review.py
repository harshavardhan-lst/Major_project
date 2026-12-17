"""Validate the preserved SmolVLM results and compare a completed Qwen capture."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from experiments.cloud.phase5_5.colab_pilot import IMAGE_ID, VARIANTS, evaluate_capture
    from experiments.cloud.phase5_6.compare_pilots import _delta, _describe, comparison_report, validate_capture
    from experiments.cloud.phase5_7.qwen_adapter import ADAPTER_KEY, Qwen3VLAdapter
else:
    from colab_pilot import IMAGE_ID, VARIANTS, evaluate_capture
    from compare_pilots import _delta, _describe, comparison_report, validate_capture
    from qwen_adapter import ADAPTER_KEY, Qwen3VLAdapter

# Byte digests of the original exports and the separate verified reference.
REVIEW_FILES = {
    "phase5_5_raw": ("phase5_5/raw_results.json", "bd20fbfc6b6bf59fd516a69a98b2d16c129625a3c3f9397a60274eab675b2db3"),
    "phase5_5_evaluation": ("phase5_5/post_inference_evaluation.json", "067c85577256b44ee7026b26b11020c3610b902092ec3df4e2169c31ec3f7f6d"),
    "phase5_6_raw": ("phase5_6/phase5_6_raw_results.json", "17a1cd9d6b884dbad0d036d03054e692870be2ee4aeb340ced2a69d1deebcbd0"),
    "phase5_6_comparison": ("phase5_6/phase5_6_comparison.json", "891732a5e744fb778db9c651b3a4b7cdae5a1e51fb3a9b1371b341596a01e7e9"),
    "reference": ("reference.json", "ff97408733071a20cf722c955532f66e3864085a13df8a393d6a8ffadc5d526b"),
}
REVIEW_LIMIT = 100_000
SHARED_SETTINGS = ("precision", "attention", "do_sample", "num_beams", "max_image_edge", "max_new_tokens")


def validate_review_inputs(contents: dict[str, bytes]) -> dict:
    if set(contents) != set(REVIEW_FILES):
        raise ValueError("Missing or unexpected review documents.")
    for key, (_, expected) in REVIEW_FILES.items():
        if sha256(contents[key]).hexdigest() != expected:
            raise ValueError(f"Review checksum mismatch for {key}.")
    previous = comparison_report({key: value for key, value in contents.items() if key != "phase5_6_comparison"})
    if previous != json.loads(contents["phase5_6_comparison"]):
        raise ValueError("The preserved Phase 5.6 comparison does not reproduce from its original inputs.")
    return {key: json.loads(value) for key, value in contents.items()}


def read_review_bundle(payload: bytes) -> dict[str, bytes]:
    if len(payload) > REVIEW_LIMIT:
        raise ValueError("The review ZIP exceeds its expected size.")
    names = {name for name, _ in REVIEW_FILES.values()}
    with ZipFile(BytesIO(payload)) as archive:
        if set(archive.namelist()) != names or len(archive.infolist()) != len(names):
            raise ValueError("Missing, unexpected, or duplicate review archive members.")
        if sum(entry.file_size for entry in archive.infolist()) > REVIEW_LIMIT:
            raise ValueError("The uncompressed review ZIP exceeds its expected size.")
        return {key: archive.read(name) for key, (name, _) in REVIEW_FILES.items()}


def compare_three(raw_file: Path, bundle: bytes) -> Path:
    raw_bytes = raw_file.read_bytes()
    candidate = json.loads(raw_bytes)
    validate_capture(candidate, ADAPTER_KEY, adapter=Qwen3VLAdapter)
    contents = read_review_bundle(bundle)
    review = validate_review_inputs(contents)
    reference = review["reference"]
    captures = {"phase5_5": review["phase5_5_raw"], "phase5_6": review["phase5_6_raw"], "phase5_7": candidate}
    for phase in ("phase5_5", "phase5_6"):
        baseline = captures[phase]
        for key in ("image_sha256", "original_dimensions", "preprocessed_dimensions", "prompts"):
            if baseline[key] != candidate[key]:
                raise ValueError(f"Qwen capture differs from {phase} in {key}.")
        if any(baseline["settings"][key] != candidate["settings"][key] for key in SHARED_SETTINGS):
            raise ValueError(f"Qwen capture differs from {phase} in shared settings.")

    evaluation = {phase: evaluate_capture(raw, reference)["comparison"] for phase, raw in captures.items()}
    target = set(reference["damage_types"])
    runtime_keys = ("python", "libraries", "cuda_build", "device_name", "compute_capability")
    report = {
        "image_id": IMAGE_ID, "reference": reference, "shared_settings": {
            key: candidate["settings"][key] for key in SHARED_SETTINGS
        },
        "review_bundle_sha256": sha256(bundle).hexdigest(),
        "input_sha256": {key: sha256(value).hexdigest() for key, value in (contents | {"phase5_7_raw": raw_bytes}).items()},
        "models": {
            phase: {key: capture[key] for key in ("model", "revision", "runtime", "settings", "model_load")}
            for phase, capture in captures.items()
        },
        "qwen_runtime_differences": {
            phase: {
                key: {"baseline": captures[phase]["runtime"][key], "qwen": candidate["runtime"][key]}
                for key in runtime_keys if captures[phase]["runtime"][key] != candidate["runtime"][key]
            }
            for phase in ("phase5_5", "phase5_6")
        },
        "model_load_delta_qwen_minus_baseline": {
            phase: _delta(captures[phase]["model_load"], candidate["model_load"]) for phase in ("phase5_5", "phase5_6")
        },
        "comparison": {},
        "human_visual_review_required": True,
        "review_instructions": {
            "narrative": "Review damage terms, component, location, visible evidence, uncertainty, and instruction compliance against the image.",
            "structured": "Review each populated field and uncertainty claim against the image. Parser acceptance only checks the response text.",
            "decomposed": "Review each damage decision against the image. Component, location and visual explanations were not requested.",
            "method": "Record each applicable finding as supported, unsupported or unclear. Record missing requested details separately. Leave an ambiguous label mapping unresolved.",
        },
        "limitations": [
            "This is a single development image. Positive label agreement is descriptive.",
            "The reference verifies damage labels. Review other visual claims manually.",
            "Qwen uses its own chat template, image processor, tokenizer and stop tokens.",
            "Model loading includes checkpoint retrieval or cache lookup. CUDA peaks describe the PyTorch allocator.",
        ],
    }
    for mode in VARIANTS:
        observations = {
            phase: _describe(mode, raw["results"][mode], evaluation[phase][mode], target)
            for phase, raw in captures.items()
        }
        report["comparison"][mode] = observations | {"inference_delta_qwen_minus_baseline": {
            phase: _delta(observations[phase]["inference"], observations["phase5_7"]["inference"])
            for phase in ("phase5_5", "phase5_6")
        }}
    output = raw_file.with_name("phase5_7_comparison.json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return output
