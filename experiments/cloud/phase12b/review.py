"""Audit image-space annotation support and collect independent human severity references."""

import argparse
from collections import Counter
import csv
from math import isfinite
from pathlib import Path

from experiments.cloud.phase12a.conversion import MAPPING
from experiments.cloud.phase12a.prepare import INDEX_SHA, digest, read_json, write_json

LEVELS = ("Low", "Moderate", "High", "Uncertain")
FIELDS = ("image_id", "image_path", "sha256", "severity", "visible_extent", "material_effects", "evidence", "limitations", "reviewer", "verified")


def audit(dataset):
    index = dataset / "dacl10k_samples.json"
    if digest(index.read_bytes()) != INDEX_SHA:
        raise ValueError("Unexpected dacl10k annotation snapshot.")
    wanted = {row["image_id"] for row in read_json(dataset / "split_manifest.json")["rows"]}
    counts, fields, groups = Counter(), set(), 0
    for record in read_json(index)["samples"]:
        if record.get("name") not in wanted:
            continue
        fields.update(record)
        groups += bool(record.get("bridge_id"))
        counts["selected_images"] += 1
        polygons = [p for p in record["semseg_ground_truth_filled"]["polylines"] if p["label"] in MAPPING]
        if polygons:
            counts["images_with_target_polygons"] += 1
        for polygon in polygons:
            valid = all(len(point) == 2 and all(isinstance(v, (int, float)) and isfinite(v) and 0 <= v <= 1 for v in point)
                        for path in polygon["points"] for point in path)
            counts["bounded_target_polygons" if valid else "out_of_frame_target_polygons"] += 1
    if counts["selected_images"] != len(wanted):
        raise ValueError("The selected images do not match the dacl10k snapshot.")
    return {"counts": counts, "available_record_fields": sorted(fields), "records_with_bridge_id": groups,
            "assessment": "Polygon position and spread are image-space cues. They do not label bridge-level extent, severity or visible evidence prose."}


def worksheet(rows, output, limit=16):
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for row in [row for row in rows if row["split"] == "test"][:limit]:
            writer.writerow({key: row[key] for key in ("image_id", "image_path", "sha256")})


def load_verified(path, rows):
    reference = {}
    by_id = {row["image_id"]: row for row in rows if row["split"] == "test"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["verified"].strip().lower() != "yes":
                continue
            image = by_id.get(row["image_id"])
            if (not image or image["sha256"] != row["sha256"] or row["image_id"] in reference
                    or row["severity"] not in LEVELS or not all(row[field].strip() for field in
                    ("reviewer", "evidence", "limitations", "visible_extent", "material_effects"))):
                raise ValueError("Verified severity requires a unique held-out image hash, allowed grade and reviewer evidence.")
            reference[row["image_id"]] = row["severity"]
    return reference


def severity_metrics(captures):
    known = [row for row in captures if row["reference"] != "Uncertain"]
    determinate = [row for row in known if row["predicted"] != "Uncertain"]
    return {"verified_references": len(captures), "uncertain_references": len(captures) - len(known),
            "determinate_references": len(known), "prediction_coverage": len(determinate) / len(known) if known else None,
            "exact_grade_agreement": sum(row["predicted"] == row["reference"] for row in known) / len(known) if known else None,
            "confusion": {grade: dict(Counter(row["predicted"] for row in captures if row["reference"] == grade)) for grade in LEVELS}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "annotation_audit.json", audit(args.dataset))
    worksheet(read_json(args.dataset / "split_manifest.json")["rows"], args.output / "severity_review.csv")
