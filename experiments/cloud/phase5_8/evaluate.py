"""Score completed development captures while keeping abstentions out of confusion counts."""

from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

if __package__:
    from experiments.cloud.phase5_8.batch import digest, json_bytes, make_plan, read_archive, save_new
else:
    from batch import digest, json_bytes, make_plan, read_archive, save_new

from src.bridge_inspection.vision.decomposed import QUESTIONS

DEFECTS = tuple(label for label, _ in QUESTIONS)
CLASSES = (*DEFECTS, "no_visible_damage")


def read_references(payload: bytes, plan: dict) -> dict:
    files = read_archive(payload, {"references.json", "checksums.json"}, 250_000)
    checksums = json.loads(files["checksums.json"])
    if checksums != {"references.json": digest(files["references.json"])}:
        raise ValueError("Reference checksum mismatch.")
    bundle = json.loads(files["references.json"])
    if bundle["inference_package_sha256"] != plan["package_sha256"]:
        raise ValueError("References belong to another inference package.")
    references = bundle["references"]
    if set(references) != set(plan["cases"]):
        raise ValueError("Reference case IDs do not match the capture.")
    for case, row in references.items():
        labels = row["damage_types"]
        if (row["image_sha256"], row["verification_status"], row["evaluation_split"]) != (
            plan["cases"][case], "verified", "development",
        ) or not labels or not set(labels) <= set(CLASSES) | {"uncertain"} or (
            len(labels) > 1 and {"no_visible_damage", "uncertain"}.intersection(labels)
        ):
            raise ValueError(f"Invalid verified development reference for {case}.")
    return bundle


def decisions(trial: dict, narrative: dict | None = None) -> dict:
    mode = trial["mode"]
    parsed = trial["parsed_result"]
    if mode == "narrative":
        values = {} if narrative is None else narrative
        if not set(values) <= set(CLASSES) or any(value not in ("yes", "no", "uncertain") for value in values.values()):
            raise ValueError("Narrative judgments must use named classes and yes, no, or uncertain.")
        if values.get("no_visible_damage") == "yes" and any(values.get(label) == "yes" for label in DEFECTS):
            raise ValueError("Narrative mapping contradicts its no-visible-damage decision.")
        return {label: {"yes": True, "no": False}.get(values.get(label)) for label in CLASSES}
    if mode == "decomposed":
        verdicts = {question["damage_type"]: {"yes": True, "no": False}.get(question["answer"])
                    for question in parsed["questions"]}
        no_damage = False if True in verdicts.values() else True if all(value is False for value in verdicts.values()) else None
        return verdicts | {"no_visible_damage": no_damage}
    labels = set(parsed["damage_types"])
    if parsed["response_status"] == "fallback" or "uncertain" in labels:
        return dict.fromkeys(CLASSES)
    return {label: label in labels for label in CLASSES}


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def scores(tp: int, fp: int, fn: int, support: int) -> dict:
    return {
        "tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn) if support else None,
    }


def summarize(trials: dict, references: dict, narrative: dict) -> dict:
    eligible = {case for case, row in references.items() if row["damage_types"] != ["uncertain"]}
    counts = {label: Counter() for label in CLASSES}
    details, times, peaks = {}, [], []
    modes = Counter()
    for key, trial in trials.items():
        case, mode = trial["case_id"], trial["mode"]
        labels = set(references[case]["damage_types"])
        mapped = narrative.get(key)
        verdict = decisions(trial, mapped)
        definite = all(value is not None for value in verdict.values())
        parsed = trial["parsed_result"]
        if mode == "structured":
            modes["structured"] += 1
            modes["accepted"] += parsed["response_status"] != "fallback"
            modes["fallback"] += parsed["response_status"] == "fallback"
            modes["explicit_uncertainty"] += parsed["response_status"] == "model_uncertain"
        elif mode == "decomposed":
            modes["decomposed"] += 1
            questions = parsed["questions"]
            modes["compliant"] += all(item["response_status"] == "parsed" for item in questions)
            modes["fallback"] += any(item["response_status"] == "fallback" for item in questions)
            modes["questions"] += len(questions)
            modes["compliant_questions"] += sum(item["response_status"] == "parsed" for item in questions)
            modes["explicit_uncertainty"] += any(item["answer"] == "uncertain" and item["response_status"] == "parsed"
                                                 for item in questions)
        else:
            modes["unmapped"] += mapped is None
        modes["incomplete_decision"] += not definite
        extra, missed, exact = None, None, None
        if case in eligible:
            extra = [label for label, value in verdict.items() if value is True and label not in labels]
            missed = [label for label, value in verdict.items() if value is False and label in labels]
            for label, value in verdict.items():
                if value is None:
                    continue
                bucket = counts[label]
                bucket["assessed"] += 1
                if label in labels:
                    bucket["tp" if value else "fn"] += 1
                elif value:
                    bucket["fp"] += 1
            if definite:
                exact = not extra and not missed
                modes["scored_exact"] += 1
                modes["exact"] += exact
        else:
            modes["uncertain_reference_completed"] += 1
            modes["uncertain_reference_abstained"] += not definite and (mode != "narrative" or mapped is not None)
        times.append(trial["inference"]["seconds"])
        peaks.append(trial["inference"]["peak_allocated_bytes"])
        details[key] = {
            "reference_labels": sorted(labels), "decisions": verdict, "additional_positives": extra,
            "missed_labels": missed, "exact_label_set_agreement": exact,
        }
    per_class = {}
    for label, count in counts.items():
        support = sum(label in references[case]["damage_types"] for case in eligible)
        per_class[label] = scores(count["tp"], count["fp"], count["fn"], count["tp"] + count["fn"]) | {
            "reference_positives": support, "assessed_positive_references": count["tp"] + count["fn"],
            "assessed_pairs": count["assessed"], "coverage": ratio(count["assessed"], len(eligible)),
        }
    pooled = sum((counts[label] for label in DEFECTS), Counter())
    macro = [per_class[label]["f1"] for label in DEFECTS if per_class[label]["f1"] is not None]
    return {
        "planned_trials": len(references), "completed_trials": len(trials), "eligible_references": len(eligible),
        "uncertain_reference_count": len(references) - len(eligible),
        "uncertain_reference_completed": modes["uncertain_reference_completed"],
        "uncertain_reference_abstained": modes["uncertain_reference_abstained"],
        "exact_count": modes["exact"], "exact_scored_trials": modes["scored_exact"],
        "exact_label_set_agreement": ratio(modes["exact"], modes["scored_exact"]),
        "full_prediction_coverage": ratio(modes["scored_exact"], len(eligible)),
        "per_class": per_class,
        "micro_defect_scores": scores(pooled["tp"], pooled["fp"], pooled["fn"], pooled["tp"] + pooled["fn"]),
        "macro_defect_f1": mean(macro) if macro else None,
        "macro_classes_scored": [label for label in DEFECTS if per_class[label]["f1"] is not None],
        "additional_positive_labels": sum(len(row["additional_positives"] or []) for row in details.values()),
        "missed_reference_labels": sum(len(row["missed_labels"] or []) for row in details.values()),
        "structured_acceptance": ratio(modes["accepted"], modes["structured"]),
        "decomposed_format_compliance": ratio(modes["compliant"], modes["decomposed"]),
        "decomposed_question_format_compliance": ratio(modes["compliant_questions"], modes["questions"]),
        "fallback_rate": ratio(modes["fallback"], modes["structured"] + modes["decomposed"]),
        "explicit_uncertainty_rate": ratio(modes["explicit_uncertainty"], modes["structured"] + modes["decomposed"]),
        "incomplete_decision_rate": ratio(modes["incomplete_decision"], len(trials)),
        "narrative_trials_awaiting_mapping": modes["unmapped"],
        "mean_inference_seconds": mean(times) if times else None,
        "median_inference_seconds": median(times) if times else None,
        "peak_inference_allocated_bytes": max(peaks, default=None), "per_trial": details,
    }


def evaluate(raw_file: Path, references_zip: bytes, output: Path, narrative: dict | None = None) -> Path:
    raw_bytes = raw_file.read_bytes()
    raw = json.loads(raw_bytes)
    plan = raw["plan"]
    if plan != make_plan(plan, plan["profile"], plan["package_sha256"]):
        raise ValueError("Unknown capture plan or configuration drift.")
    bundle = read_references(references_zip, plan)
    narrative = {} if narrative is None else narrative
    trials = raw["trials"]
    if not set(narrative) <= {key for key, trial in trials.items() if trial["mode"] == "narrative"}:
        raise ValueError("Narrative mapping keys must refer to completed narrative trials.")
    fingerprint = digest(json_bytes(plan))
    for key, trial in trials.items():
        assignment = plan["trials"].get(key)
        load = raw["loads"][trial["load_id"]]
        if assignment is None or any(trial[field] != value for field, value in assignment.items()) or (
            trial["plan_sha256"], load["plan_sha256"], trial["image_sha256"], load["model_key"], load["status"]
        ) != (fingerprint, fingerprint, plan["cases"][trial["case_id"]], trial["model_key"], "completed"):
            raise ValueError(f"Capture record differs from the run plan: {key}.")
    summary = {}
    for model, metadata in plan["models"].items():
        loads = [record for record in raw["loads"].values() if record["model_key"] == model]
        mode_results = {
            mode: summarize({key: trial for key, trial in trials.items()
                             if (trial["model_key"], trial["mode"]) == (model, mode)}, bundle["references"], narrative)
            for mode in metadata["prompts"]
        }
        summary[model] = {
            "modes": mode_results, "model_loads": loads,
            "peak_allocated_bytes": max(
                [load["model_load"]["peak_allocated_bytes"] for load in loads] +
                [result["peak_inference_allocated_bytes"] for result in mode_results.values()
                 if result["peak_inference_allocated_bytes"] is not None], default=None,
            ),
        }
    path = output / f"phase5_8_{plan['profile']}_{uuid4().hex[:8]}_evaluation.json"
    save_new(path, {
        "profile": plan["profile"], "completed_trials": len(trials), "planned_trials": len(plan["trials"]),
        "raw_sha256": digest(raw_bytes), "reference_sha256": digest(references_zip), "summary": summary,
        "references": bundle["references"], "human_visual_review_required": True,
        "narrative_mapping": narrative,
    })
    return path
