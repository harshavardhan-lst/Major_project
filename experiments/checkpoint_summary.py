"""Summarize verified prediction checkpoints independently of the human review sheets."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from experiments.phase14e.score import score
from experiments.resume_assessment import pending


def summarize(folder, checkpoints):
    remaining, digest = pending(folder, checkpoints)
    refs = json.loads((folder / "references.json").read_bytes())
    remaining_names = {path.name for path in remaining}
    records = [json.loads((checkpoints / (ref["sha256"] + ".json")).read_bytes())
               for ref in refs["images"] if Path(ref["image_path"]).name not in remaining_names]
    rows = [entry["images"][0] for entry in records]
    result = score(records, refs)
    severity = Counter({level: 0 for level in ("Low", "Moderate", "High", "Uncertain")})
    missing = Counter()
    reasons = Counter()
    findings = 0
    for row in rows:
        report = row["report"]
        grade = report["visual_severity"]
        severity[grade["level"]] += 1
        if grade["level"] == "Uncertain":
            reasons.update(grade["rules_fired"])
        for finding in report["target_review"]["findings"]:
            findings += 1
            attrs = finding.get("visual_attributes") or {}
            for key in ("extent", "appearance", "location", "evidence"):
                if attrs.get(key) in (None, "", "uncertain"):
                    missing[key] += 1
    measurements = [json.loads(p.read_bytes()) for p in checkpoints.glob("attempt-*/results.json")]
    result.update(protocol_sha256=digest, severity=severity, missing_attributes=missing,
                  finding_count=findings, uncertainty_reasons=reasons,
                  severity_coverage=(1 - severity["Uncertain"]/len(rows)) if rows else None,
                  measured_attempt_seconds=sum(d["elapsed_seconds"] for d in measurements),
                  total_image_seconds=sum(r["wall_seconds"] for r in rows),
                  peak_worker_gib=max((s.get("process_peak_working_set_bytes", 0)/2**30 for d in measurements
                      for w in d["workers"].values() for s in w["memory_samples"]), default=None),
                  minimum_available_gib=min((r["minimum_available"]/2**30 for r in rows), default=None),
                  median_wall_seconds=median(r["wall_seconds"] for r in rows) if rows else None)
    for classes in result["metrics"].values():
        for metric in classes.values():
            metric["accuracy"] = (metric["tp"]+metric["tn"])/metric["known"] if metric["known"] else None
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "checkpoints", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = summarize(args.folder, args.checkpoints)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(summary, stream, indent=2)
