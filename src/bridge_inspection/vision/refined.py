"""Versioned Qwen observation format and conservative text validation."""

import re

from .structured import (
    CONDITION_LABELS, LABELS, StructuredObservation, _CLEAR_SURFACE, _LIMITED_VIEW,
    _OUT_OF_SCOPE, _fallback, _optional, _positive_cues, _read_fields,
)

CONTRACT = "qwen_observation_v2"
PROMPT = """Inspect the image. Report only what you see. No measurements, hidden defects, safety or repair claims.
Write exactly the five lines below. Pick only labels with their own visible cue. Do not list the choices.
crack = surface fracture, not a straight joint alone; corrosion = oxidation or pitting on metal, not staining alone; spalling = missing or detached concrete; exposed_reinforcement = visible reinforcing steel, not shadows.
Use no_visible_damage alone for a clear view with none of those defects, or uncertain alone when damage identity or presence cannot be resolved. Omit doubtful extra labels when other defects are clear.
Component: visible part or none
Damage: chosen label(s), comma-separated
Location: where on the part, or none
Evidence: label=short visible cue | another_label=its own cue (only if needed); use none for uncertain
Uncertainty: none or scope: reason (join multiple with |). Scopes: identity, extent, component, location, image_quality."""

CORRECTIONS = {
    "fields": "Return all five named lines once, with no preamble or list of choices.",
    "labels": "Use only your chosen labels. Put uncertain or no_visible_damage alone if either applies.",
    "evidence": "Give each selected label its own label=visible cue entry. Omit any defect you cannot see clearly. Do not give measurements, hidden defects, safety or repair claims.",
    "uncertainty": "Use scope: reason or none. If damage presence or identity is unclear, return uncertain with the reason; use extent for an unclear depth or spread of visible damage.",
}
INITIAL_VARIANT = f"{CONTRACT}_initial"
PROMPTS = {INITIAL_VARIANT: PROMPT} | {
    f"{CONTRACT}_fix_{kind}": f"{PROMPT}\n\nInspect the same image again. {instruction}"
    for kind, instruction in CORRECTIONS.items()
}

SCOPES = {"identity", "extent", "component", "location", "image_quality"}
_HEDGED = re.compile(
    r"\b(?:possible|possibly|potential|suspected|maybe|may|might|could|looks? like|appears? to be|"
    r"unclear|not (?:clearly )?(?:visible|seen|confirmed|present|identifiable)|cannot (?:see|confirm|identify)|"
    r"(?:seems?|suspect) (?:to be|like))\b", re.I,
)
_DEFECT = r"(?:a |an |the )?(?:crack\w*|corrosion|rust\w*|spall\w*|concrete loss|exposed reinforcement|rebars?)"
_IDENTITY_DOUBT = re.compile(
    rf"\b(?:possible |possibly |potential |suspected |maybe |whether (?:there (?:is|are) )?){_DEFECT}\b"
    rf"|\b(?:cannot|can't|unable to) (?:confirm|identify|see) (?:any )?(?:{_DEFECT}|damage|the presence)\b"
    r"|\b(?:no (?:defects?|damage) (?:can be (?:seen|identified)|visible)|too (?:dark|blurry) to see (?:any )?damage)\b", re.I,
)
_FEATURES = {
    "crack": re.compile(
        r"\b(?:fractur\w*|fissur\w*|hairline|splits?|surface separation|"
        r"(?:irregular|jagged|branching|diagonal|thin|narrow|open) (?:\w+ )?(?:lines?|cracks?|gaps?))\b", re.I,
    ),
    "spalling": re.compile(
        r"\b(?:missing|detached|chipp\w*|flak\w*|broken[ -]away|broken edges?|cavit\w*|"
        r"(?:concrete|surface|material) loss|loss of (?:concrete|surface|material)|exposed aggregate)\b", re.I,
    ),
    "corrosion": re.compile(r"\b(?:metal\w*|steel|iron|bolts?|fasteners?|rebars?|bars?|plates?)\b", re.I),
    "exposed_reinforcement": re.compile(
        r"\b(?:rebars?|reinforcing (?:steel|bars?)|steel (?:bars?|rods?)|ribbed (?:bars?|rods?|steel))\b", re.I,
    ),
}
_CONCRETE = re.compile(r"\b(?:concrete|aggregate)\b", re.I)
_EXPOSURE = re.compile(r"\b(?:expos\w*|protrud\w*|emerg\w*|through|uncovered)\b", re.I)
_OXIDATION = re.compile(r"\b(?:rust\w*|oxid\w*|pitt\w*|corrod\w*)\b", re.I)
_JOINT = re.compile(r"\b(?:joint|seam)\b", re.I)
_FRACTURE_AT_JOINT = re.compile(r"\b(?:branch\w*|cross\w*|jagged|irregular|extends? (?:away|into|from))\b", re.I)
_UNSUPPORTED_BAR = re.compile(r"\b(?:shadow|dark (?:patch|area|region|line))\b", re.I)
_NEGATED = re.compile(r"\b(?:no|not|without|neither)\b", re.I)
_NEGATED_CLEAR_SURFACE = re.compile(
    r"\b(?:not|cannot|can't) (?:\w+ ){0,5}(?:intact|continuous|unbroken|smooth|uniform|undamaged)\b", re.I,
)


def _keyed(text: str, separator: str) -> dict[str, str]:
    items = {}
    if text.strip().casefold().rstrip(".") == "none":
        return items
    for part in text.split("|"):
        name, sep, value = part.partition(separator)
        name, value = name.strip().casefold(), value.strip()
        if not sep or name in items or not _optional(value):
            raise ValueError("Missing, empty, or repeated entry.")
        items[name] = value
    return items


def evidence_by_damage(observation: StructuredObservation) -> dict[str, str]:
    """Read the normalized evidence from an accepted v2 observation."""
    return _keyed(observation.visible_evidence or "none", "=")


def uncertainty_scopes(reason: str | None) -> dict[str, str]:
    try:
        items = _keyed(reason or "none", ":")
    except ValueError:
        return {}
    return items if items.keys() <= SCOPES else {}


def _claimed_defects(text: str) -> set[str]:
    cues = _positive_cues(text)
    if not _EXPOSURE.search(text):
        cues.discard("exposed_reinforcement")
    return cues


def _supports(label: str, cue: str, component: str | None, location: str | None) -> bool:
    if len(cue.split()) < 3 or _HEDGED.search(cue):
        return False
    cues = _claimed_defects(cue)
    if label == "no_visible_damage":
        return bool(not cues and not _LIMITED_VIEW.search(cue) and not _NEGATED_CLEAR_SURFACE.search(cue)
                    and _CLEAR_SURFACE.search(cue))
    if cues - {label} or _NEGATED.search(cue):
        return False
    if label == "crack":
        mentions_joint = _JOINT.search(f"{cue} {location or ''}")
        return bool(_FEATURES[label].search(cue) and (not mentions_joint or _FRACTURE_AT_JOINT.search(cue)))
    if label == "spalling":
        return bool(_FEATURES[label].search(cue) and _CONCRETE.search(f"{cue} {component or ''}"))
    if label == "corrosion":
        return label in cues and bool(_OXIDATION.search(cue) and _FEATURES[label].search(cue))
    return label in cues and bool(
        _FEATURES[label].search(cue) and _EXPOSURE.search(cue) and not _UNSUPPORTED_BAR.search(cue)
    )


def validate(raw: str) -> tuple[StructuredObservation, str | None]:
    """Return the observation and a bounded correction category when validation fails."""
    def reject(kind: str, reason: str):
        return _fallback(raw, reason), kind

    try:
        fields = _read_fields(raw.strip())
    except ValueError as exc:
        return reject("fields", str(exc))
    labels = tuple(part.strip().casefold() for part in fields["damage"].split(","))
    if set(labels) - LABELS or len(labels) != len(set(labels)) or (len(labels) > 1 and CONDITION_LABELS.intersection(labels)):
        return reject("labels", "The response has missing, unknown, repeated or incompatible damage labels.")
    component, location = (_optional(fields[name]) for name in ("component", "location"))
    try:
        scopes = _keyed(fields["uncertainty"], ":")
    except ValueError:
        return reject("uncertainty", "Uncertainty must use a scope and a reason, or none.")
    if not scopes.keys() <= SCOPES or any(len(detail.split()) < 3 for detail in scopes.values()):
        return reject("uncertainty", "The uncertainty scope or explanation is unclear.")
    if any(_OUT_OF_SCOPE.search(value) for value in (component, location, fields["evidence"], *scopes.values()) if value):
        return reject("evidence", "The response includes a claim outside the visible inspection scope.")
    if _claimed_defects(f"{component or ''}. {location or ''}") - set(labels):
        return reject("evidence", "The component or location introduces an unlisted damage claim.")
    reason = " | ".join(f"{scope}: {detail}" for scope, detail in scopes.items()) or None
    if labels == ("uncertain",):
        if not scopes.keys() & {"identity", "image_quality"} or fields["evidence"].casefold().rstrip(".") != "none":
            return reject("uncertainty", "An uncertain finding requires a reason about visibility or identity and no definite evidence.")
        return StructuredObservation(component, labels, location, None, reason, raw, "model_uncertain"), None
    if "identity" in scopes or any(_IDENTITY_DOUBT.search(detail) for detail in scopes.values()):
        return reject("uncertainty", "The response claims a definite finding while expressing doubt about damage identity or presence.")
    if labels == ("no_visible_damage",) and ("image_quality" in scopes or location):
        return reject("uncertainty", "A no-damage finding requires a clear view and no defect location.")
    if labels != ("no_visible_damage",) and not location and "location" not in scopes:
        return reject("evidence", "Describe the visible damage location or explain the location limitation.")
    try:
        evidence = _keyed(fields["evidence"], "=")
    except ValueError:
        evidence = {}
    if evidence.keys() != set(labels) or len(set(evidence.values())) != len(evidence) or any(
        not _supports(label, cue, component, location) for label, cue in evidence.items()
    ):
        return reject("evidence", "Each chosen label requires its own visually specific evidence without unsupported claims.")
    normalized = " | ".join(f"{label}={evidence[label]}" for label in labels)
    return StructuredObservation(component, labels, location, normalized, reason, raw, "parsed"), None
