"""Blinded full-frame observations corroborated in a separate image region."""

from io import BytesIO
from base64 import b64encode
import json
import re

from src.bridge_inspection.vision.decomposed import QUESTIONS
from src.bridge_inspection.vision.inspection import ObservationAttempt, VisionResult
from src.bridge_inspection.vision.structured import StructuredObservation
from src.bridge_inspection.vision.target_assessment import _read_attributes, _screen

LABELS = tuple(label for label, _ in QUESTIONS)
REGIONS = ("upper", "middle", "lower")
VIEW = ("clear", "limited", "uncertain")
EXTENT = ("localized", "distributed", "widespread", "uncertain")
APPEARANCE = ("superficial", "pronounced", "uncertain")
FOCUS = {
    "crack": "A fracture through the surface, distinguished from a construction seam or stain",
    "corrosion": "Rust or pitting on visible metal, distinguished from staining on concrete",
    "spalling": "Concrete loss with a broken edge, exposed aggregate, or recess, distinguished from a line, joint, or stain",
    "exposed_reinforcement": "Reinforcing bars visibly emerging from concrete, distinguished from unrelated steel hardware",
}
# Require a second material cue for spalling beyond the generic phrase 'missing concrete'.
LOSS_FEATURE = re.compile(r"\b(?:exposed aggregate|rough (?:interior|cavity)|recess\w*|cavit(?:y|ies)|"
                          r"(?:broken|ragged|chipped|jagged) (?:concrete )?(?:edge|boundary)s?|"
                          r"(?:exposed|visible) (?:reinforcing bars?|rebar))\b", re.I)


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def enum(choices):
    return {"type": "string", "enum": list(choices)}


TEXT = {"type": "string", "maxLength": 150}
OPTIONAL_TEXT = {"anyOf": [TEXT, {"type": "null"}]}
MARK = object_schema({"region": enum(REGIONS), "cue": TEXT})
SURVEY_SCHEMA = object_schema({"view": enum(VIEW), "ambiguous": {"type": "boolean"}, "component": OPTIONAL_TEXT,
                               **dict.fromkeys(LABELS, {"anyOf": [MARK, {"type": "null"}]})})
CROP_SCHEMA = object_schema({"visible": enum(("yes", "no", "uncertain")), "extent": enum(EXTENT),
                             "appearance": enum(APPEARANCE), "location": OPTIONAL_TEXT, "cue": OPTIONAL_TEXT})
SURVEY_PROMPT = (
    "Survey this bridge photo. Report view, ambiguous marks, and the main component. For each keyed feature, "
    "supply its upper/middle/lower photo band and a short physical cue, or null if unclear or absent. "
    "Crack means fracture, corrosion means rust on metal, spalling means missing concrete with a broken edge, "
    "rough exposed aggregate or recess, and exposed reinforcement means bars emerging from concrete. "
    "A seam, shadow, stain, or line alone is not concrete loss. Never guess."
)


def crop_prompt(label):
    return (f"Check only this photograph crop for {FOCUS[label]}. Say no or uncertain if the physical cue is missing. "
            "For a clear cue give one short physical phrase and component-relative site if visible. "
            "Extent refers only to this view. Use uncertain for appearance or extent unless directly supported. No dimensions.")


def encoded_image(image):
    with BytesIO() as buffer:
        image.save(buffer, "PNG")
        return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def crop_region(image, region):
    """Overlapping horizontal bands retain nearby context and supply an auditable pixel box."""
    low, high = {"upper": (0.0, 0.48), "middle": (0.20, 0.80), "lower": (0.52, 1.0)}[region]
    box = 0, int(image.height * low), image.width, max(1, round(image.height * high))
    return image.crop(box), box


def strict_object(raw, fields):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Repeated JSON keys.")
        return result

    value = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(value, dict) or value.keys() != fields.keys():
        raise ValueError("JSON fields were incomplete or unexpected.")
    return value


def validate_survey(raw):
    result = strict_object(raw, SURVEY_SCHEMA["properties"])
    if result["view"] not in VIEW or type(result["ambiguous"]) is not bool:
        raise ValueError("Invalid view or ambiguity field.")
    if result["component"] is not None and not isinstance(result["component"], str):
        raise ValueError("Invalid component.")
    for label in LABELS:
        mark = result[label]
        if mark is not None and (not isinstance(mark, dict) or set(mark) != {"region", "cue"}
                                 or mark["region"] not in REGIONS or not isinstance(mark["cue"], str)):
            raise ValueError(f"Invalid survey mark for {label}.")
    return result


def material_cue(label, text):
    if not isinstance(text, str) or len(text) > 150:
        return None, "Missing or oversized physical cue."
    value, reason = _screen(text, field="evidence", label=label, positives=(label,))
    if value and label == "spalling" and not LOSS_FEATURE.search(value):
        return None, "Concrete loss needs a visible material feature beyond the damage claim."
    return value, reason


def adds_detail(full_cue, crop_cue):
    """A repeated sentence, including reordered repeats, gets no corroboration credit."""
    words = lambda cue: set(re.findall(r"[a-z]{4,}", cue.lower()))
    return bool(words(crop_cue) - words(full_cue))


def validate_crop(label, raw):
    value = strict_object(raw, CROP_SCHEMA["properties"])
    if (value["visible"] not in ("yes", "no", "uncertain") or value["extent"] not in EXTENT
            or value["appearance"] not in APPEARANCE or any(value[key] is not None and
                (not isinstance(value[key], str) or len(value[key]) > 150) for key in ("location", "cue"))):
        raise ValueError("Invalid focused attribute fields.")
    if value["visible"] != "yes":
        return None, None, "The cropped view did not corroborate the physical cue."
    cue, reason = material_cue(label, value["cue"])
    if not cue:
        return None, None, reason
    # The crop can help locate a detail but cannot establish spread across the full component.
    lines = (f"Extent: uncertain\nLocation: {value['location'] or 'uncertain'}\n"
             f"Appearance: {value['appearance']}\nEvidence: {cue}")
    return cue, lines, _read_attributes(label, lines)[1]


def assemble(decisions, survey, accepted, attempts):
    view = survey["view"]
    component, _ = _screen(survey["component"] or "", field="component")
    unresolved = any(answer == "uncertain" or (answer == "yes" and label not in accepted)
                     or (answer != "yes" and survey[label] is not None) for label, answer in decisions.items())
    scopes = []
    if view != "clear":
        scopes.append("image_quality: The photographed surface is limited or unresolved.")
    if unresolved or survey["ambiguous"]:
        scopes.append("identity: At least one possible indication needs independent review.")
        scopes.append("extent: One or more visible findings or checks remain unresolved.")
    if accepted:
        labels, status = tuple(accepted), "parsed"
        evidence = " | ".join(f"{label}={detail}" for label, detail in accepted.items())
        scopes.append("location: Verify the location against the photo.")
    elif view == "clear" and not scopes and all(value == "no" for value in decisions.values()):
        labels, status, evidence = ("no_visible_damage",), "parsed", "No target damage was identified in the visible area."
    else:
        labels, status, evidence = ("uncertain",), "model_uncertain", None
        if not scopes:
            scopes.append("identity: No target finding was corroborated.")
    raw = "\n".join(f"{attempt.prompt_variant}: {attempt.raw_response}" for attempt in attempts)
    return VisionResult(StructuredObservation(component, labels, None, evidence, " | ".join(scopes) or None,
                                               raw, status), tuple(attempts))


def attr_attempt(label, lines, reason):
    return ObservationAttempt(f"attributes_{label}", lines, "partial" if reason else "parsed", reason)
