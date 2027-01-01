"""Experimental photograph-only comparison. Never a BVDI input or review."""
from experiments.phase14d.evidence import enum, object_schema, strict_object
from src.bridge_inspection.priority import PLAIN, display_cue
from src.bridge_inspection.retrieval.scope import component_scope
from src.bridge_inspection.vision.inspection import ObservationAttempt

STAGE = "photo_impression_v1"
GRADES = ("Low", "Moderate", "High")
FIELDS = {
    "finding": enum((*PLAIN, "none")),
    "detail": enum(("visible", "unclear")),
    "grade": enum((*GRADES, "Uncertain")),
}
PROMPT = (
    "Look at this photograph. Estimate visible deterioration in the pictured area only. "
    "Pick the clearest governing finding you can verify visually from the candidates, or none. "
    "Is its surface detail visible or unclear? Grade the visible change: Low for slight surface "
    "marks, Moderate for clear deterioration, High for pronounced visible disruption of material. "
    "Use Uncertain for unclear, conflicting or absent evidence. A close-up may show local detail. "
    "Ignore unseen areas. Do not infer safety or dimensions. Return JSON with finding, detail, grade. "
    "Candidates: "
)


def decode(raw):
    try:
        data = strict_object(raw, FIELDS)
    except (ValueError, TypeError):
        return None
    if any(data[key] not in spec["enum"] for key, spec in FIELDS.items()):
        return None
    return data


def ask(job, server, row):
    candidates = [k for k, item in row["evidence_fusion"].items() if k in PLAIN and item["decision"] == "yes"]
    reply = job.request(server, row, row["_full_frame"], STAGE,
                        PROMPT + (", ".join(candidates) or "none"), 64, schema=object_schema(FIELDS))
    raw = reply["raw"]
    answer = decode(raw)
    reason = None
    if not answer or reply.get("finish_reason") == "length":
        reason = "The model returned an incomplete estimate"
    elif row.get("survey_error") or row["survey"]["ambiguous"]:
        reason = "The scene is ambiguous"
    elif answer["finding"] == "none":
        reason = "No specific defect was clear enough to grade"
    elif answer["finding"] not in candidates:
        reason = "Screening did not support the suggested defect"
    elif answer["detail"] != "visible" or answer["grade"] == "Uncertain":
        reason = "The visible change could not be graded"
    return ObservationAttempt(STAGE, raw, "fallback" if reason else "parsed", reason)


def estimate(report, card):
    attempts = [a for a in report.vision.attempts if a.prompt_variant == STAGE]
    if len(attempts) != 1 or report.run_kind != "model" or report.inference_mode != "local_cpu_validation":
        return None
    attempt, = attempts
    answer = decode(attempt.raw_response)
    unknown = dict(grade="Uncertain", reason="The visible detail did not support the estimate")
    if attempt.status != "parsed":
        return unknown | {"reason": attempt.validation_reason or unknown["reason"]}
    if not answer or answer["detail"] != "visible" or answer["grade"] not in GRADES:
        return unknown
    label = answer["finding"]
    row = next((r for r in card["rows"] if r["damage"] == label), None)
    if (not row or not row["screened"] or row["conflict"] or label in card["unresolved"]
            or card["view"] not in ("clear", "limited") or not display_cue(row["display_cue"])
            or row["display_cue"].endswith((",", "-", ":"))):
        return unknown
    ref = next((r for r in card["guidance"] if r["damage"] == label), None)
    return dict(grade=answer["grade"], finding=label, cue=row["display_cue"], reference=ref)


def comparison(reports, cards):
    photos = [estimate(r, c) for r, c in zip(reports, cards, strict=True)]
    if not any(photos):
        return None
    lines = []
    for side, photo in zip("AB", photos):
        if not photo:
            lines.append(f"Photo {side} has no saved AI estimate.")
        elif photo["grade"] == "Uncertain":
            lines.append(f"Photo {side} cannot be graded because {photo['reason'].lower().rstrip('.')}.")
        else:
            action = ""
            if photo["reference"]:
                # The protocol supports the field action, never the grade.
                check = photo["reference"]["check"].split(" (")[0]
                action = ", so " + check[0].lower() + check[1:]
            lines.append(f"Photo {side} suggests {PLAIN[photo['finding']]} ({photo['grade']}){action}.")
    outcome = "INSUFFICIENT"
    scopes = [component_scope(c["component"]) for c in cards]
    if not all(p and p["grade"] in GRADES for p in photos):
        reason = "Both photos need a clear, supported finding for comparison."
    elif not scopes[0] or scopes[0] != scopes[1]:
        reason = "Check that the photos show comparable bridge parts before ranking them."
    elif any(r.reasoning and r.reasoning.status == "conflicting_context" for r in reports):
        reason = "Resolve conflicting inspection guidance before comparing these views."
    elif not all(p["reference"] for p in photos):
        reason = "Matching field guidance is missing for one or both findings."
    else:
        a, b = (GRADES.index(p["grade"]) for p in photos)
        if a == b:
            outcome = "EQUAL"
            reason = "The photo estimates match, so they give no reason to put one ahead of the other."
        else:
            side = "A" if a > b else "B"
            outcome = side + "_FIRST"
            reason = f"Review photo {side} first because the visible change appears more pronounced there."
    return dict(photos=photos, outcome=outcome, explanation=lines + [reason])
