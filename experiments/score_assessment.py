"""Score private, independently reviewed references only after local inference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.comparison import compare_saved
from backend.config import Settings
from backend.service import InspectionService
from experiments.assessment import protocol
from experiments.phase14c.artifacts import hash_file
from experiments.phase14e.score import divide, score
from src.bridge_inspection.reporting.comparison import ORDER


def verified_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["verified"].strip().lower() in {"yes", "true", "1"}:
                if not all(row[key].strip() for key in ["reviewer", *required]):
                    raise ValueError(f"Incomplete verified review in {path.name}")
                yield row


def outcome(result):
    if result["status"] == "suggested":
        return result["higher_review_priority"]
    return "equal" if result["status"] == "tie" else "insufficient"


def evaluate(root, files, retriever):
    folder = root / "independent"
    freeze = folder / "protocol.json"
    if json.loads(freeze.read_bytes()) != protocol(folder):
        raise ValueError("Policy or manifest changed.")
    runs = [json.loads(path.read_bytes()) for path in files]
    if any(run["protocol_sha256"] != hash_file(freeze) for run in runs):
        raise ValueError("Run belongs to a different protocol.")
    refs = json.loads((folder / "references.json").read_bytes())
    summary = score(runs, refs)
    for classes in summary["metrics"].values():
        for values in classes.values():
            values["accuracy"] = divide(values["tp"] + values["tn"], values["known"])
    paths = {row["sha256"]: "independent/" + row["image_path"] for row in refs["images"]}
    reports = {paths[row["sha256"]]: row["report"] | {"image_sha256": row["sha256"]}
               for run in runs for row in run["images"] if row.get("report")}
    expected = {}
    for row in verified_rows(root / "severity-review.csv", ["severity", "evidence"]):
        key = row["image"]
        if key != paths[row["sha256"]] or key in expected or row["severity"] not in (*ORDER, "Uncertain"):
            raise ValueError("Invalid or repeated severity review.")
        expected[key] = row["severity"]
    grades = {name: report["visual_severity"]["level"] for name, report in reports.items()}
    matrix = {level: Counter() for level in (*ORDER, "Uncertain")}
    for name in expected.keys() & grades.keys():
        matrix[expected[name]][grades[name]] += 1
    known = sum(sum(matrix[g].values()) for g in ORDER)
    summary["severity"] = {
        "reference_by_prediction": matrix, "graded_references_scored": known,
        "agreement": divide(sum(matrix[g][g] for g in ORDER), known),
        "underestimates": sum(matrix[g][p] for g in ORDER for p in ORDER if ORDER[p] < ORDER[g]) if known else None,
        "high_underestimates": (matrix["High"]["Low"] + matrix["High"]["Moderate"]
                                 if sum(matrix["High"].values()) else None),
        "distribution": {grade: sum(value == grade for value in grades.values()) for grade in (*ORDER, "Uncertain")},
        "uncertainty_rate": divide(sum(g == "Uncertain" for g in grades.values()), len(grades)),
    }
    pairs = []
    seen = set()
    for row in verified_rows(root / "priority-review.csv", ["priority", "reason"]):
        a, b = row["first"], row["second"]
        key = frozenset((a, b))
        if len(key) != 2 or key in seen or not key.issubset(paths.values()):
            raise ValueError("Invalid or duplicate pair.")
        seen.add(key)
        if a not in reports or b not in reports:
            continue
        left, right = reports[a], reports[b]
        reference = {"A": left["inspection_id"], "B": right["inspection_id"],
                     "equal": "equal", "insufficient": "insufficient"}[row["priority"]]
        forward = outcome(compare_saved(left, right, retriever))
        reverse = outcome(compare_saved(right, left, retriever))
        pairs.append({"first": a, "second": b, "reference": reference, "forward": forward, "reverse": reverse})
    summary["priority"] = {
        "pairs": pairs, "verified_pairs_scored": len(pairs),
        "incorrect_recommendations": sum(p["forward"] != "insufficient" and p["forward"] != p["reference"]
                                         for p in pairs) if pairs else None,
        "abstentions": sum(p["forward"] == "insufficient" for p in pairs) if pairs else None,
        "agreement": divide(sum(p["forward"] == p["reference"] for p in pairs), len(pairs)),
        "consistency": divide(sum(p["forward"] == p["reverse"] for p in pairs), len(pairs)),
    }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        service = InspectionService(Settings(database=Path(directory) / "audit.db", inference_mode="local_cpu_validation"))
        try:
            service.warmup()
            if service.knowledge.status != "ready":
                raise RuntimeError("Local retrieval is unavailable.")
            summary = evaluate(args.root, args.results, service.retriever)
            with args.output.open("x") as stream:
                json.dump(summary, stream, indent=2)
        finally:
            service.close()
