"""Compare completed pilot responses with separate provisional development references."""

import argparse
import json
from pathlib import Path

from src.bridge_inspection.vision.refined import CONTRACT
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC


def compare(results: dict, reference: dict) -> dict:
    if (results["contract"], reference["contract"], results["model"]) != (CONTRACT, CONTRACT, QWEN_SPEC._asdict()):
        raise ValueError("The pilot contract or model does not match Phase 11G.1.")
    refs = {row["image_id"]: row for row in reference["images"]}
    if len(refs) != 4 or len(reference["images"]) != 4 or any(
        (row["verification_status"], row["evaluation_split"]) != ("verified", "development") for row in refs.values()
    ):
        raise ValueError("Expected four distinct verified development references.")
    rows = []
    seen = set()
    for capture in results["images"]:
        image_id = capture["image_id"]
        if image_id in seen or image_id not in refs or refs[image_id]["image_sha256"] != capture["image_sha256"]:
            raise ValueError("An image ID or checksum did not match the reference file.")
        seen.add(image_id)
        observation = capture["report"]["vision"]["observation"]
        status = observation["response_status"]
        predicted = set(observation["damage_types"]) if status == "parsed" else set()
        expected = set(refs[image_id]["damage_types"])
        rows.append({
            "image_id": image_id, "expected": sorted(expected), "predicted": sorted(predicted),
            "matching_labels": sorted(expected & predicted), "additional_unconfirmed": sorted(predicted - expected),
            "missed": sorted(expected - predicted) if status == "parsed" else None,
            "abstained": status in {"model_uncertain", "fallback"}, "validation_status": status,
            "uncertainty_by_scope": capture["uncertainty_by_scope"], "uncertainty_reason": observation["uncertainty_reason"],
            "corrective_attempt_required": capture["corrective_attempt_required"], "inference_seconds": capture["inference_seconds"],
            "visual_and_severity_review": "required",
        })
    return {
        "status": results["status"], "images": rows, "unprocessed": sorted(refs.keys() - seen),
        "interpretation": "Label agreement with provisional development references. Review every visible claim and additional or unresolved label on the image.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    comparison = compare(*(json.loads(path.read_text(encoding="utf-8-sig")) for path in (args.results, args.reference)))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(comparison, stream, indent=2)
    print(args.output)
