"""Prompt and text-only validation for structured inspection observations."""

from dataclasses import dataclass
import re

from ..dataset.validate import CONDITION_LABELS, LABELS

STRUCTURED_PROMPT = (
    "Describe only visible evidence. No measurements, hidden defects, safety or repair claims.\n"
    "Damage labels: crack, corrosion, spalling, exposed_reinforcement, no_visible_damage, uncertain.\n"
    "Separate defects with commas. Use no_visible_damage for a clear, intact view or uncertain if unclear. "
    "Each stands alone.\n"
    "Fill five short lines. Use none if inapplicable.\n"
    "Component: ...\n"
    "Damage: ...\n"
    "Location: ...\n"
    "Evidence: ...\n"
    "Uncertainty: ..."
)

_FIELDS = {"component", "damage", "location", "evidence", "uncertainty"}
_MISSING = {"", "none", "unknown", "n/a", "not applicable", "yes", "no"}
_CUES = {
    "crack": re.compile(r"\b(?:cracks?|cracked|cracking|fissures?|hairline|fractures?|splits?)\b", re.I),
    "corrosion": re.compile(r"\b(?:corrosion|corroded|rust\w*|oxidation|pitting|(?:orange|red)[ -]brown)\b", re.I),
    "spalling": re.compile(
        r"\b(?:spall\w*|flak\w*|chipp\w*|(?:missing|detached) concrete|concrete loss|broken[ -]away)\b", re.I
    ),
    "exposed_reinforcement": re.compile(
        r"\b(?:rebars?|reinforcing bars?|reinforcement|(?:steel|metal) (?:bars?|rods?))\b", re.I
    ),
}
_OUT_OF_SCOPE = re.compile(
    r"\d(?:[\d.,]*\d)?\s*(?:%|\b(?:mm|cm|m|in|ft|psi|mpa|kpa|kn|lbs?)\b)"
    r"|\b(?:millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|inches|feet|millimetric|percent)\b"
    r"|\b(?:safe(?:ty)?|unsafe|load[- ](?:bearing )?capacity|structural integrity|risk of collapse|will collapse"
    r"|hidden (?:damage|defects?|cracks?|corrosion)|subsurface|internal (?:damage|defects?|cracks?|corrosion)"
    r"|repair|maintenance|replacement|must be replaced|severity)\b",
    re.I,
)
_NEGATED_BEFORE = re.compile(r"\b(?:no|without|neither|free of)\b[^,;:.!?]*$", re.I)
_NEGATED_AFTER = re.compile(r"^\s+(?:(?:is|are|was|were)\s+)?not (?:visible|seen|present|apparent)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[;.!?]|\b(?:but|however|although|whereas)\b", re.I)
_LIMITED_VIEW = re.compile(
    r"\b(?:blurr?y|blurred|out of focus|too dark|too far|obscured|occluded|unclear|low resolution"
    r"|insufficient detail|not enough detail|(?:cannot|can't) (?:tell|determine|identify|assess)"
    r"|not (?:intact|continuous|unbroken|smooth|uniform|undamaged))\b", re.I
)
_CLEAR_SURFACE = re.compile(
    r"\b(?:intact|continuous|unbroken|smooth|uniform|undamaged)\b"
    r"|\b(?:no|without|free of)\b.*\b(?:surface|face|edge|concrete|deck|pier|girder|panel)\b",
    re.I,
)


@dataclass(frozen=True)
class StructuredObservation:
    bridge_component: str | None
    damage_types: tuple[str, ...]
    damage_location: str | None
    visible_evidence: str | None
    uncertainty_reason: str | None
    raw_model_response: str
    response_status: str


def _fallback(raw: str, reason: str) -> StructuredObservation:
    return StructuredObservation(None, ("uncertain",), None, None, reason, raw, "fallback")


def _read_fields(text: str) -> dict[str, str]:
    fenced = re.fullmatch(r"\x60\x60\x60(?:text|plaintext)?[ \t]*\r?\n(.*?)\r?\n\x60\x60\x60", text, re.S | re.I)
    if fenced:
        text = fenced[1]
    result = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        key = key.strip().casefold()
        if not sep or key not in _FIELDS or key in result:
            raise ValueError("Expected five distinct inspection fields and no extra text.")
        result[key] = value.strip()
    if result.keys() != _FIELDS:
        raise ValueError("The model omitted one or more inspection fields.")
    return result


def _positive_cues(text: str) -> set[str]:
    cues = set()
    for clause in _CLAUSE_BREAK.split(text):
        for label, pattern in _CUES.items():
            for match in pattern.finditer(clause):
                before, after = clause[:match.start()], clause[match.end():]
                if not (_NEGATED_BEFORE.search(before) or _NEGATED_AFTER.match(after)):
                    cues.add(label)
    return cues


def _optional(value: str) -> str | None:
    return None if value.casefold().rstrip(".").strip() in _MISSING else value


def parse_observation(raw: str) -> StructuredObservation:
    """Reject unsupported text conservatively. This does not verify image content."""
    text = raw.strip()
    if not text:
        return _fallback(raw, "The model returned an empty response.")
    if re.fullmatch(r"[\s\W]*(?:yes|no)(?:[\s\W]+(?:yes|no))*[\s\W]*", text, re.I):
        return _fallback(raw, "The model returned only yes or no.")
    if any(fragment.casefold() in text.casefold() for fragment in (
        "describe only visible evidence", "fill five short lines", "damage labels:",
        "you are assisting a bridge inspector", "visible structural component if possible",
    )):
        return _fallback(raw, "The model echoed instruction text.")
    try:
        fields = _read_fields(text)
    except ValueError as exc:
        return _fallback(raw, str(exc))
    labels = tuple(label.strip().casefold() for label in re.split(r"[,|]", fields["damage"]))
    if set(labels) - LABELS or len(set(labels)) != len(labels):
        return _fallback(raw, "The model returned missing, unsupported, or repeated damage labels.")
    if CONDITION_LABELS.intersection(labels) and len(labels) != 1:
        return _fallback(raw, "The model combined mutually exclusive damage labels.")

    component = _optional(fields["component"])
    location = _optional(fields["location"])
    evidence = _optional(fields["evidence"])
    reason = _optional(fields["uncertainty"])
    if any(_OUT_OF_SCOPE.search(value) for value in (component, location, evidence, reason) if value):
        return _fallback(raw, "The model made a measurement, safety, hidden-damage, or maintenance claim.")
    if labels == ("uncertain",):
        if not reason or reason.casefold().rstrip(".") in {"uncertain", "unclear", "not sure"}:
            return _fallback(raw, "The model did not explain the uncertainty.")
        return StructuredObservation(component, labels, location, evidence, reason, raw, "model_uncertain")

    if reason:
        return _fallback(raw, "The model gave a definite label alongside an uncertainty reason.")
    if not evidence or len(evidence.split()) < 2:
        return _fallback(raw, "The model did not describe visible evidence.")
    cues = _positive_cues(evidence)
    if labels == ("no_visible_damage",):
        if cues or location or _LIMITED_VIEW.search(evidence) or not _CLEAR_SURFACE.search(evidence):
            return _fallback(raw, "The evidence does not support a clear, damage-free view of the reported surface.")
    elif not location or set(labels) - cues:
        return _fallback(raw, "The response lacks a location or visible evidence for every damage label.")
    elif cues - set(labels):
        return _fallback(raw, "The model described a damage type it did not list.")
    return StructuredObservation(component, labels, location, evidence, None, raw, "parsed")
