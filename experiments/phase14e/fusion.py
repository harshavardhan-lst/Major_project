"""Fuse visible evidence without using the detector's answer as a visual cue."""

import re

from experiments.phase14d.evidence import (
    APPEARANCE, LABELS, OPTIONAL_TEXT, enum, object_schema, strict_object,
)
from src.bridge_inspection.vision.inspection import VisionResult
from src.bridge_inspection.vision.structured import StructuredObservation
from src.bridge_inspection.vision.target_assessment import _screen

CROP_SCHEMA = object_schema({"assessment": enum(("present", "contradiction", "outside_view", "uncertain")),
                             "cue": OPTIONAL_TEXT, "location": OPTIONAL_TEXT, "appearance": enum(APPEARANCE)})
CONTEXT = r"\b(?:concrete|asphalt|stone|masonry|steel|metal|column|pillar|pier|girder|deck|beam|wall|slab|surface|face)\b"
SPATIAL = r"\b(?:upper|middle|lower|left|right|top|bottom|center|centre|base|edge|side|underside|around|along|near)\b"
METAL = r"\b(?:metal|steel|iron|bolts?|plates?|rails?|rebar|reinforcement|reinforcing bars?)\b"
CRACK = r"\b(?:cracks?|fractures?|fissures?)\b"
RUST = r"\b(?:rust(?:ed|y|ing)?|corroded|corrosion|oxidation|pitt?ing|pits?|oxide)\b"
LOSS = (r"\b(?:concrete (?:\w+ ){0,3}(?:missing|lost|chipp\w*|detach\w*|breaking away|broke[n]? away)|"
        r"(?:chipped|detached|missing|broken[ -]away) concrete|concrete loss|loss of concrete|"
        r"section of (?:the )?concrete has broken away|piece of concrete (?:that )?has broken off)\b")
BROKEN_FACE = (r"\b(?:expos\w* (?:\w+ ){0,3}(?:aggregate|inner material|rebar|reinforcement bars?|reinforcing bars?)|"
               r"(?:broken|jagged|ragged|chipped|irregular) (?:concrete )?(?:edge|boundary)|"
               r"recess\w*|cavit(?:y|ies)|rough (?:interior|broken face))\b")
BAR = r"\b(?:rebar|reinforcing bars?|reinforcement bars?|steel reinforcement)\b"
METAL_RUST = rf"(?:{RUST}[^.;]{{0,55}}\b(?:on|in|covering|coating) (?:\w+ ){{0,2}}{METAL}|" \
             rf"{METAL}[^.;]{{0,32}}\b(?:with|has|have|shows?|showing|is|are) (?:\w+ ){{0,3}}{RUST}|" \
             rf"\b(?:rusted|rusty|corroded|pitted) (?:\w+ ){{0,2}}{METAL})"
EMERGENCE = (r"\b(?:emerg\w*|protrud\w*|stick\w*(?: out)?|exten\w*|expos\w*) (?:\w+ ){0,5}(?:concrete|broken (?:face|patch))\b|"
             r"\bconcrete (?:\w+ ){0,6}(?:expos\w*|reveal\w*)\b")
ALTERNATIVE = {
    "crack": r"\b(?:construction|expansion|formwork|control) (?:joint|seam|line)\b|\b(?:stain|shadow) (?:instead of|rather than|only)\b",
    "corrosion": r"\b(?:stain\w*|discolor\w*) (?:only |solely )?on (?:the )?(?:concrete|masonry)\b|\b(?:paint|dirt) on (?:the )?(?:metal|steel)\b",
    "spalling": r"\b(?:intact|continuous|unbroken) (?:concrete|surface|concrete surface)\b|\b(?:formwork|construction) (?:seam|joint)\b",
    "exposed_reinforcement": r"\b(?:bolt|cable|drain|fence|railing|fastener)s?\b",
}
SUBJECT = {"crack": CRACK, "corrosion": RUST, "spalling": r"\b(?:spall\w*|concrete loss)\b",
           "exposed_reinforcement": BAR}
NEGATED_FEATURE = {
    "crack": r"\b(?:isn't|is not|not) (?:an? )?(?:visible )?(?:crack|fracture|fissure)\b",
    "corrosion": r"\b(?:metal|steel|bars?) (?:is|are) (?:clean|unrusted|uncorroded)\b",
    "spalling": r"\bconcrete (?:is |has )?(?:not |never )(?:missing|lost|broken|chipped|detached)\b",
    "exposed_reinforcement": r"\b(?:rebar|reinforcing bars?) (?:is|are) (?:not exposed|not visible|covered)\b",
}
LIMIT = r"\b(?:blur\w*|obscured|out of (?:frame|view)|too dark|cannot see|poor visibility|occluded)\b"
HEDGE = r"\b(?:appears? to be|possibly|possible|possibly a|may be|suggesting|might be|unclear whether)\b"
OUTSIDE = r"\b(?:should be closed|will fail|collapse|load capacity|structural safety|\d+\s*(?:mm|cm|meters?|feet|inches))\b"
ANCHOR_ALIASES = (r"column|pillar|pier", r"beam|girder", r"deck|slab|soffit", r"wall|abutment",
                  r"rail|railing", r"base|bottom|lower", r"top|upper", r"middle|center|centre")


def has(pattern, cue):
    return re.search(pattern, cue, re.I) is not None


def explicit_negative(label, cue):
    return has(r"\b(?:no (?:clearly )?(?:visible )?|without (?:any )?)(?:\w+ ){0,2}" + SUBJECT[label], cue) or has(
        NEGATED_FEATURE[label], cue
    )


def physical_support(label, text):
    """Inspect affirmative physical descriptions. A class name is insufficient."""
    if label == "crack":
        return has(CRACK, text) and has(CONTEXT, text) and has(
            r"\b(?:branch\w*|fissure\w*|jagged|vertical|horizontal|diagonal|hairline|irregular|fracture line)\b", text
        ) and (has(SPATIAL, text) or has(r"\b(?:branch\w*|jagged|through|across)\b", text))
    if label == "corrosion":
        return has(METAL_RUST, text) and not has(ALTERNATIVE[label], text) and has(
            r"\b(?:rough|red(?:dish)?|brown|orange|flak\w*|pits?|pitt?ing|oxidation|patch\w*|coating|corroded|streak\w*)\b", text
        )
    if label == "spalling":
        return has(LOSS, text) and has(BROKEN_FACE, text)
    return has(BAR, text) and has(r"\bconcrete\b", text) and has(EMERGENCE, text)


def preliminary_mark(label, cue):
    requirements = {"crack": (CRACK, CONTEXT), "corrosion": (METAL_RUST,), "spalling": (LOSS,),
                    "exposed_reinforcement": (BAR, r"\bconcrete\b")}
    return all(has(pattern, cue) for pattern in requirements[label])


def assess_cue(label, cue):
    if not cue:
        return "no_indication"
    if len(cue) > 150 or has(OUTSIDE, cue):
        return "unsupported_assertion"
    if has(LIMIT, cue):
        return "insufficient_visibility"
    if explicit_negative(label, cue) and not has(HEDGE, cue):
        return "negative_observation"
    if has(HEDGE, cue):
        return "unsupported_assertion"
    # Check the proposed class directly. Adjacent clauses about other classes supply neither a veto nor a positive.
    if physical_support(label, cue):
        return "positive_visual_support"
    if has(ALTERNATIVE[label], cue) and (has(CONTEXT, cue) or has(METAL, cue)):
        return "contradictory_visual_evidence"
    return "unsupported_assertion"


def parse_crop(raw):
    value = strict_object(raw, CROP_SCHEMA["properties"])
    if (value["assessment"] not in ("present", "contradiction", "outside_view", "uncertain")
            or value["appearance"] not in APPEARANCE
            or any(value[key] is not None and (not isinstance(value[key], str) or len(value[key]) > 150)
                   for key in ("cue", "location"))):
        raise ValueError("Invalid focused evidence fields.")
    return value


def new_crop_prompt(label):
    from experiments.phase14d.evidence import FOCUS

    return (f"Examine this crop for {FOCUS[label]}. Use present only for something visibly distinguishable. "
            "Use contradiction only for a visible alternative in the site, outside_view if the site is missing, "
            "or uncertain if unresolved. Give one short physical cue and its site, or null. No measurements.")


def assess_crop(label, value, survey_cue):
    if value is None:
        return "not_checked"
    assessment = value["assessment"]
    if assessment == "outside_view":
        return "insufficient_visibility"
    if assessment == "uncertain":
        return "crop_uncertainty"
    cue = value.get("cue") or ""
    kind = assess_cue(label, cue)
    if assessment == "present":
        return kind if kind == "positive_visual_support" else "unsupported_assertion"
    if kind == "contradictory_visual_evidence":
        site = f"{value.get('location') or ''} {cue}"
        shared = any(has(rf"\b(?:{alias})\b", survey_cue) and has(rf"\b(?:{alias})\b", site)
                     for alias in ANCHOR_ALIASES[:5])
        if shared:
            return "contradictory_visual_evidence"
    return "crop_uncertainty"


def fuse(label, detector, survey, crop):
    mark = survey[label]
    cue = mark["cue"] if mark else ""
    full = assess_cue(label, cue)
    local = assess_crop(label, crop, cue)
    positive = full == "positive_visual_support"
    site_conflict = local == "contradictory_visual_evidence"
    clear = survey["view"] == "clear" and not survey["ambiguous"]
    evidence = None

    if positive and site_conflict:
        state, reason = "Uncertain", "The crop describes a physical alternative at an overlapping site."
    elif detector == "no" and positive:
        state, reason = "Uncertain", "The full image describes a physical cue, but the detector disagrees."
    elif positive and detector == "yes":
        state, reason, evidence = "Supported", "The independent full-image description supplies class-specific physical support.", cue
        if local == "positive_visual_support":
            reason += " The separately inspected crop also supplies class-specific support."
    elif positive and detector == "uncertain" and local == "positive_visual_support":
        state, reason, evidence = "Supported", "Both pixel views supply class-specific physical cues despite detector uncertainty.", cue
    elif (detector == "yes" and local == "positive_visual_support" and full == "unsupported_assertion"
          and preliminary_mark(label, cue) and not has(HEDGE, cue) and not has(OUTSIDE, cue)):
        state, reason, evidence = "Supported", "The targeted crop supplies the physical detail missing from an independently marked site.", crop["cue"]
    elif full in ("negative_observation", "contradictory_visual_evidence") or site_conflict:
        state, reason = "Rejected", "The reported visual cue indicates absence or a competing physical explanation."
    elif detector == "no" and full == "no_indication" and local != "positive_visual_support" and clear:
        state, reason = "Rejected", "The clear-view survey and detector supplied no target indication."
    else:
        state, reason = "Uncertain", "The available descriptions lack enough class-specific physical support."

    # Rejecting a proposed claim does not necessarily establish a negative on a limited view.
    decision = "yes" if state == "Supported" else (
        "no" if state == "Rejected" and clear and detector == "no" else "uncertain"
    )
    return {"state": state, "decision": decision, "reason": reason, "detector": detector, "evidence": evidence,
            "full_image": {"status": full, "cue": cue or None, "region": mark["region"] if mark else None},
            "crop": {"status": local, "observation": crop}}


def assemble(survey, findings, attempts):
    accepted = {label: item["evidence"] for label, item in findings.items() if item["state"] == "Supported"}
    scopes = []
    if survey["view"] != "clear":
        scopes.append("image_quality: The photographed surface is limited or unresolved.")
    if survey["ambiguous"] or any(item["decision"] == "uncertain" for item in findings.values()):
        scopes.append("identity: At least one target finding needs review.")
    if accepted:
        labels, status = tuple(accepted), "parsed"
        evidence = " | ".join(f"{label}={cue}" for label, cue in accepted.items())
        scopes.append("extent: The crop and survey do not establish full-component extent.")
    elif not scopes and all(item["decision"] == "no" for item in findings.values()):
        labels, status, evidence = ("no_visible_damage",), "parsed", "No target damage was identified in the visible area."
    else:
        labels, status, evidence = ("uncertain",), "model_uncertain", None
    component, _ = _screen(survey["component"] or "", field="component")
    raw = "\n".join(f"{item.prompt_variant}: {item.raw_response}" for item in attempts)
    return VisionResult(StructuredObservation(component, labels, None, evidence, " | ".join(scopes) or None,
                                               raw, status), tuple(attempts))
