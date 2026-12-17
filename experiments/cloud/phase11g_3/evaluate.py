"""Compare one or both hosted captures against the local provisional references."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .assessment import QUESTIONS
from .protocol import CONTRACT, IMAGE_IDS, MODEL_SPECS


def compare(capture, reference):
    if capture["contract"] != CONTRACT or reference["contract"] != CONTRACT or capture["model"] not in MODEL_SPECS.values():
        raise ValueError("Unexpected assessment contract or checkpoint.")
    refs = {row["image_id"]: row for row in reference["images"]}
    if set(refs) != set(IMAGE_IDS) or len(reference["images"]) != 4 or any(
        (row["verification_status"], row["evaluation_split"]) != ("verified", "development") for row in refs.values()
    ):
        raise ValueError("Expected four distinct verified development references.")
    seen, rows, counts = set(), [], Counter()
    for row in capture["images"]:
        image_id = row["image_id"]
        if image_id in seen or image_id not in refs or refs[image_id]["image_sha256"] != row["image_sha256"]:
            raise ValueError("Captured image IDs and hashes must match the separate references.")
        seen.add(image_id)
        expected = set(refs[image_id]["damage_types"])
        item = {"image_id": image_id, "reference_labels": sorted(expected), "status": row["status"],
                "pipeline_seconds": row["total_seconds"], "peak_allocated_bytes": row["peak_allocated_bytes"]}
        if row["status"] != "completed":
            counts["failed_images"] += 1
            rows.append(item | {"failure": row.get("failure")})
            continue

        result = row["assessment"]
        predicted = set(result["damage_types"]) - {"uncertain"}
        decisions = result["damage_decisions"]
        missed = [label for label in expected if decisions.get(label) == "no"]
        if "no_visible_damage" in expected and predicted.intersection(QUESTIONS):
            missed.append("no_visible_damage")
        matches, extra = expected & predicted, predicted - expected
        unresolved = expected - predicted - set(missed)
        parsed = sum(result["answers"][label]["response_status"] == "parsed" for label in QUESTIONS)
        determinate = sum(value in {"yes", "no"} for value in decisions.values())
        accepted = sum(finding["text_status"] == "accepted" for finding in result["damage_specific_evidence"].values())
        counts.update({"completed_images": 1, "parsed_damage_answers": parsed, "damage_questions": len(QUESTIONS),
                       "determinate_damage_answers": determinate, "accepted_evidence_texts": accepted,
                       "complete_observations": int(result["observation_status"] == "complete"),
                       "exact_complete_label_matches": int(predicted == expected and result["observation_status"] == "complete"),
                       "matched_labels": len(matches), "additional_unconfirmed_labels": len(extra),
                       "missed_labels": len(missed), "unresolved_reference_labels": len(unresolved)})
        rows.append(item | {"predicted_labels": sorted(predicted), "matches": sorted(matches), "additional_unconfirmed": sorted(extra),
                            "missed": sorted(missed), "unresolved": sorted(unresolved), "observation_status": result["observation_status"],
                            "view_adequate": result["view_adequate"], "parsed_damage_answers": parsed, "determinate_damage_answers": determinate,
                            "narrative_format_status": result["narrative"]["format_status"], "generation_seconds": row["generation_seconds"],
                            "manual_review": {"narrative_visual_grounding": None, "narrative_unsupported_claims": None,
                                              "narrative_usefulness_for_evidence": None, "per_damage_visible_cue": None,
                                              "per_damage_location_and_component": None, "reviewer_notes": None}})
    return {"model": capture["model"], "run_status": capture["status"], "counts": counts, "images": rows,
            "unprocessed_images": sorted(refs.keys() - seen), "sanity": capture["sanity"],
            "scope": "Four development examples. Accepted text is a format and semantic check. Visual accuracy requires manual review."}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    outcomes = [compare(read(path), read(args.reference)) for path in args.captures]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"runs": outcomes}, stream, ensure_ascii=False, indent=2)
    print(args.output)
