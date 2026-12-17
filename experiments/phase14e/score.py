"""Score frozen predictions separately from reference labels and retain abstentions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from experiments.phase14c.artifacts import hash_file
from experiments.phase14d.evidence import LABELS


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def tally(pairs):
    counts = Counter(dict.fromkeys(("tp", "fp", "tn", "fn_explicit", "abstain_positive", "abstain_negative", "unknown_reference"), 0))
    for observed, expected in pairs:
        if expected is None:
            counts["unknown_reference"] += 1
        elif observed == "uncertain":
            counts["abstain_positive" if expected == "Yes" else "abstain_negative"] += 1
        elif observed == "yes":
            counts["tp" if expected == "Yes" else "fp"] += 1
        elif observed == "no":
            counts["fn_explicit" if expected == "Yes" else "tn"] += 1
        else:
            raise ValueError(f"Unexpected prediction label {observed!r}.")
    tp, fp = counts["tp"], counts["fp"]
    fn = counts["fn_explicit"] + counts["abstain_positive"]
    known = sum(counts.values()) - counts["unknown_reference"]
    return dict(counts) | {"fn_including_abstentions": fn, "known": known, "positive_refs": tp + fn,
                           "negative_refs": known - tp - fn, "precision": divide(tp, tp + fp),
                           "recall": divide(tp, tp + fn), "f1": divide(2 * tp, 2 * tp + fp + fn),
                           "abstention_rate": divide(counts["abstain_positive"] + counts["abstain_negative"], known)}


def score(records, references):
    expected = {entry["sha256"]: entry for entry in references["images"]}
    complete = {}
    for record in records:
        for image in record["images"]:
            sha = image["sha256"]
            if image.get("report") and sha in expected:
                if sha in complete:
                    raise ValueError("Duplicate completed evaluation image.")
                complete[sha] = image
    cases = []
    for sha, image in complete.items():
        cases.append({"image": image["image"], "reference": expected[sha]["targets"], "detector": image["predictions"],
                      "report": {label: item["decision"] for label, item in image["evidence_fusion"].items()},
                      "states": {label: item["state"] for label, item in image["evidence_fusion"].items()},
                      "seconds": image["inspection_seconds"], "severity": image["report"]["visual_severity"]["level"]})
    metrics = {mode: {label: tally((case[mode][label], case["reference"][label]) for case in cases) for label in LABELS}
               | {"micro": tally((case[mode][label], case["reference"][label]) for case in cases for label in LABELS)}
               for mode in ("detector", "report")}
    surveys_valid = sum("survey_error" not in row for row in complete.values())
    crops = [item for row in complete.values() for item in row["checks"].values()]
    crop_valid = sum(item["schema_valid"] for item in crops)
    return {"expected_images": len(expected), "completed_images": len(complete), "cases": cases, "metrics": metrics,
            "schema": {"surveys_valid": surveys_valid, "surveys_total": len(complete), "crops_valid": crop_valid,
                       "crops_total": len(crops), "fraction": divide(surveys_valid + crop_valid, len(complete) + len(crops))},
            "median_seconds": median(case["seconds"] for case in cases) if cases else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_bytes())
    records = [json.loads(file.read_bytes()) for file in args.results]
    if (protocol["references_sha256"] != hash_file(args.references)
            or any(record["protocol_sha256"] != hash_file(args.protocol) for record in records)):
        parser.error("Reference or result provenance does not match the frozen protocol.")
    summary = score(records, json.loads(args.references.read_bytes()))
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
