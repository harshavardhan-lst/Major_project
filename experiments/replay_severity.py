"""Offline development replay. Never modify the original protocol, photos or reports."""
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import psutil

from backend.local_cpu import ATTRIBUTE_SCHEMA, focused_attributes
from experiments.phase14e.fusion import assemble
from experiments.phase14e.score import score
from experiments.resume_assessment import hash_file, record_digest
from src.bridge_inspection.reporting.comparison import compare_inspections
from src.bridge_inspection.vision.inspection import ObservationAttempt
from src.bridge_inspection.vision.target_assessment import (
    assess_target_severity, confirm_overall_grade, enrich_target_vision, target_review,
)


def replay(row, replacements=None):
    original = row["report"]
    attempts = []
    audit = {}
    for item in original["vision"]["attempts"]:
        variant = item["prompt_variant"]
        if variant.startswith("attributes_"):
            continue
        if not variant.startswith("raw_attributes_"):
            attempts.append(ObservationAttempt(**item))
            continue
        label = variant.removeprefix("raw_attributes_")
        request, = [r for r in row["requests"] if r["stage"] == "attributes_" + label]
        if request["raw"] != item["raw_response"] or request["adapter_on"]:
            raise ValueError("Attribute request mismatch")
        request = (replacements or {}).get(label, request)
        result = focused_attributes(label, request["raw"], request["prompt"])
        attempts.append(result)
        text = json.loads(request["raw"])["evidence"]
        old = item["validation_reason"]
        kind, condition = {
            "Expected one short material description for this finding.":
                ("formatting", 're.search(r"[.!?;]", evidence.rstrip(".!?"))'),
            "The response adds a defect the detector did not support.":
                ("semantic", "claims - {requested_label} was nonempty in the focused screen"),
            "The response does not describe a clearly visible feature.":
                ("contradictory", "hedging, negation or limited visibility in the description"),
            "Relative location lacked matching visible support.":
                ("insufficient visual evidence", "location failed the short location or matching spatial context check"),
        }[old]
        audit[label] = dict(raw=request["raw"], expected=ATTRIBUTE_SCHEMA, original_reason=old,
                            original_category=kind, original_condition=condition,
                            length=len(text), internal_stop=text.find(". "),
                            revised_reason=result.validation_reason, status=result.status)
    vision = assemble(row["survey"], row["evidence_fusion"], attempts)
    vision, review = enrich_target_vision(vision, target_review(vision))
    severity = confirm_overall_grade(assess_target_severity(vision.observation), review)
    if list(vision.observation.damage_types) != original["vision"]["observation"]["damage_types"]:
        raise ValueError("Damage changed")
    if "identity:" in (vision.observation.uncertainty_reason or "") and severity.level != "Uncertain":
        raise ValueError("Unresolved identity")
    traces = []
    for finding in review.findings:
        label = finding.damage_type
        before, = [f for f in original["target_review"]["findings"] if f["damage_type"] == label]
        record = audit.get(label)
        if record:
            old = before["visual_attributes"]
            current = asdict(finding.visual_attributes)
            record["recovered"] = [k for k in ("location", "extent", "appearance", "evidence")
                                   if old[k] in (None, "uncertain") and current[k] not in (None, "uncertain")]
        traces.append(dict(before=before, after=asdict(finding), focused=record,
                           gate="asked" if record else "limited or ambiguous survey"))
    result = dict(image=row["image"], sha256=row["sha256"], view=review.view_quality,
                  unresolved=review.unresolved_damage_types, findings=traces,
                  previous=original["visual_severity"], revised=asdict(severity))
    report = original | {"target_review": asdict(review), "visual_severity": asdict(severity),
                         "vision": asdict(vision)}
    return result, report


def main():
    root = Path("outputs/assessment-v1")
    folder = root / "independent"
    protocol = folder / "protocol.json"
    refs = folder / "references.json"
    if hash_file(refs) != json.loads(protocol.read_bytes())["references_sha256"]:
        raise ValueError("Reference mismatch")
    records = []
    for path in sorted((root / "checkpoints").glob("*.json")):
        data = json.loads(path.read_bytes())
        if (record_digest(data) != data["record_sha256"] or data["protocol_sha256"] != hash_file(protocol)
                or data["images"][0]["sha256"] != path.stem):
            raise ValueError("Checkpoint mismatch")
        records.append(data)
    start = perf_counter()
    cases, reports = zip(*(replay(record["images"][0]) for record in records))
    seconds = perf_counter() - start
    peak = psutil.Process().memory_info().peak_wset
    scores = score(records, json.loads(refs.read_bytes()))
    if len(cases) != scores["completed_images"] or len(cases) != scores["expected_images"]:
        raise ValueError("Incomplete cohort")
    comparisons = Counter()
    for a, b in permutations(reports, 2):
        pair = compare_inspections(a, b)
        if len(pair["explanation"]) != 3:
            raise ValueError("Expected three lines")
        comparisons[pair["status"]] += 1
    findings = [f for c in cases for f in c["findings"]]
    attrs = [f["focused"] for f in findings if f["focused"]]
    summary = dict(development_images=len(cases), findings=len(findings), focused=len(attrs),
                   old=Counter(a["original_category"] for a in attrs),
                   recovered=Counter(k for a in attrs for k in a["recovered"]),
                   status=Counter(a["status"] for a in attrs),
                   distribution=Counter(c["revised"]["level"] for c in cases),
                   blockers=Counter(c["revised"]["rules_fired"][0] for c in cases),
                   finding_rules=Counter(f["after"]["visual_severity"]["rules_fired"][0] for f in findings),
                   comparisons=comparisons, replay_seconds=seconds, process_peak_bytes=peak)
    print(summary)
    print({k:v["micro"] for k,v in scores["metrics"].items()})
    for f in findings:
        if a := f["focused"]:
            print(f["after"]["damage_type"], a["recovered"], a["revised_reason"])
    destination = root / datetime.now().strftime("severity-audit-%Y%m%d-%H%M%S.json")
    print(destination)
    with destination.open("x", encoding="utf8") as out:
        json.dump(dict(summary=summary, metrics=scores["metrics"], cases=cases), out, indent=2)


if __name__ == "__main__":
    main()
