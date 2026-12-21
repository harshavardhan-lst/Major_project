"""Constrained class-specific attribute questions and evidence checks."""

import re
from typing import get_args

from .severity import Appearance, Extent, VisualAttributes, _observed_cues

_QUESTIONS = {
    "crack": "Where is the fracture? Look for a hairline trace or visible displacement of concrete at its edges.",
    "corrosion": "Where is rust on the metal? Look for surface rust or visibly deep pits in the metal.",
    "spalling": "Where is concrete missing? Look for shallow chipping, a deep cavity, or large detached concrete pieces.",
    "exposed_reinforcement": "Where are reinforcing bars exposed? Describe the bars and any visible material change at the exposure.",
}
_FIELDS = re.compile(
    r"Extent: ([^\n]+)\nLocation: ([^\n]+)\nAppearance: ([^\n]+)\nEvidence: ([^\n]+)", re.I,
)
_DISTRIBUTION = {
    "localized": re.compile(r"\b(?:single small (?:patch|area)|one small (?:patch|area)|confined to (?:a|one) small (?:patch|area)|isolated hairline fracture)\b", re.I),
    "distributed": re.compile(r"\b(?:several|multiple|scattered|repeated) (?:separate |visible )?(?:cracks?|patches|areas|spots|locations|pits|sections)\b", re.I),
    "widespread": re.compile(r"\b(?:across (?:most|much) of|throughout (?:the )?(?:visible|photographed)|over a broad area|over (?:most|much) of)\b", re.I),
}
METAL_PIT_EFFECT = (
    r"\bdeep (?:visible )?pits? (?:are visible (?:on|in)|on|in|mark) (?:the )?"
    r"(?:metal|steel|iron|bolts?|plates?|reinforcing bars?|rebars?)\b|"
    r"\b(?:metal|steel|iron|bolts?|plates?|reinforcing bars?|rebars?) (?:with|has|have) deep (?:visible )?pits?\b"
)
_APPEARANCE = {
    "crack": (r"\bhairline (?:fracture|crack|fissure)\b", r"\b(?:displaced concrete|concrete (?:is |visibly )?displaced)\b"),
    "corrosion": (r"\b(?:thin layer of (?:rust|oxidation)|surface[- ]only rust)\b", METAL_PIT_EFFECT),
    "spalling": (r"\bshallow (?:chips?|chipping|recess(?:es)?|cavit(?:y|ies))\b",
                 r"\b(?:deep (?:visible )?(?:cavit(?:y|ies)|voids?|recess(?:es)?)|"
                 r"large (?:missing|detached) (?:pieces|sections|fragments)|hanging concrete)\b"),
    "exposed_reinforcement": (r"(?!)", r"\bdeep (?:visible )?pits? (?:on|in) (?:the )?(?:exposed |reinforcing )?(?:bars?|steel|rebar)\b"),
}


def attribute_prompt(label, *, structured=False):
    question = (
        f"{_QUESTIONS[label]} Consider only this finding on the visible surface. "
        "Use one small area, several separate areas, or most of the visible surface to describe extent. "
    )
    if structured:
        return question + (
            "Return JSON. Use uncertain for unclear fields. Give a short position in the image. "
            "In evidence repeat that position and describe the material change and its spread "
            "in your own words. No measurements or safety claims."
        )
    return question + (
        "Use these four lines. Use uncertain for any unclear field. No dimensions or safety claims.\n"
        "Extent: localized / distributed / widespread / uncertain\n"
        "Location: short relative location or uncertain\n"
        "Appearance: superficial / pronounced / uncertain\n"
        "Evidence: one short phrase describing the visible material change, spread and site"
    )


def spatial_words(text):
    return " ".join(word for word in re.findall(r"[a-z]+", text.casefold()) if word not in {"a", "an", "the"})


def validate_attributes(label, raw, *, screen_cue, location_supported):
    fields = _FIELDS.fullmatch(raw.strip())
    if not fields:
        return VisualAttributes(), "Expected four named attribute fields and no extra text."
    extent, location, appearance, evidence = (value.strip() for value in fields.groups())
    extent, appearance = extent.lower(), appearance.lower()
    if extent not in get_args(Extent) or appearance not in get_args(Appearance):
        return VisualAttributes(), "Expected the specified extent and appearance labels."
    if re.search(r"[.!?;]", evidence.rstrip(".!?")):
        return VisualAttributes(), "Expected one short material description for this finding."
    evidence, reason = screen_cue(evidence)
    if not evidence:
        return VisualAttributes(), reason

    issues = []
    if location.casefold() == "uncertain":
        location = None
    elif not location_supported(location, evidence):
        location = None
        issues.append("Relative location lacked matching visible support.")
    extent_cues = {name for name, pattern in _DISTRIBUTION.items() if pattern.search(evidence)}
    observed = set(_observed_cues(evidence))
    extent_cues.update(name for name in _DISTRIBUTION if f"{name}_extent" in observed)
    if extent != "uncertain" and (extent_cues != {extent} or not _DISTRIBUTION[extent].search(evidence)):
        extent = "uncertain"
        issues.append("Extent lacked specific, consistent distribution evidence.")
    looks = {"superficial", "pronounced"}
    appearance_cues = {name for name, pattern in zip(("superficial", "pronounced"), _APPEARANCE[label], strict=True)
                       if re.search(pattern, evidence, re.I)}
    if appearance != "uncertain" and (appearance_cues != {appearance}
            or any(f"{other}_appearance" in observed for other in looks - {appearance})):
        appearance = "uncertain"
        issues.append("Appearance lacked specific, consistent material evidence for this damage type.")
    return VisualAttributes(extent, appearance, location, evidence), " ".join(issues) or None
