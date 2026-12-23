"""Provisional rules for describing the apparent extent of visible deterioration."""

from dataclasses import dataclass, replace
import re
from typing import Literal

from .structured import StructuredObservation
from .refined import uncertainty_scopes

SeverityLevel = Literal["Low", "Moderate", "High", "Uncertain"]
Extent = Literal["localized", "distributed", "widespread", "uncertain"]
Appearance = Literal["superficial", "pronounced", "uncertain"]
RUBRIC_VERSION = "provisional_visual_v1"

_QUALIFIED = re.compile(r"\b(?:no|not|without|possible|possibly|may|might|unclear whether|cannot rule out)\b", re.I)
_VIEW_LIMIT = re.compile(
    r"\b(?:blurred|blurry|out of focus|obscured|occluded|too dark|low resolution|unclear|"
    r"(?:cannot|can't) (?:see|tell|determine|assess))\b", re.I,
)
_CLAUSES = re.compile(r"[,;.!?]|\b(?:but|however|although|whereas)\b", re.I)
_CUES = {
    "localized_extent": re.compile(r"\b(?:localized|localised|isolated|confined to|single small patch|one small area)\b", re.I),
    "distributed_extent": re.compile(
        r"\b(?:multiple|several|repeated|scattered) (?:visible )?(?:cracks?|patches|areas|spots|locations|pits)\b", re.I,
    ),
    "widespread_extent": re.compile(r"\b(?:widespread|extensive|across (?:most|much) of|over a broad area)\b", re.I),
    "superficial_appearance": re.compile(r"\b(?:superficial|shallow|hairline|surface[- ]only)\b", re.I),
    "pronounced_appearance": re.compile(
        r"\b(?:deep (?:cavity|cavities|voids?|pits|recess(?:es)?)|large (?:missing|detached) (?:sections|pieces|fragments)|"
        r"(?:concrete|fragments?|pieces?) (?:visibly )?(?:displaced|hanging)|(?:displaced|hanging) (?:concrete|fragments?|pieces?))\b",
        re.I,
    ),
}


@dataclass(frozen=True)
class SeverityAssessment:
    level: SeverityLevel
    justification: str
    rules_fired: tuple[str, ...]
    rubric_version: str = RUBRIC_VERSION
    supporting_visible_evidence: str | None = None


@dataclass(frozen=True)
class VisualAttributes:
    extent: Extent = "uncertain"
    appearance: Appearance = "uncertain"
    location: str | None = None
    evidence: str | None = None
    incomplete_description: bool = False
    physical_observations: tuple[str, ...] = ()


def _observed_cues(evidence: str) -> tuple[str, ...]:
    clauses = _CLAUSES.split(evidence)
    return tuple(
        key for key, pattern in _CUES.items()
        if any(not _QUALIFIED.search(clause) and pattern.search(clause) for clause in clauses)
    )


def assess_severity(observation: StructuredObservation, *, attributes: VisualAttributes | None = None) -> SeverityAssessment:
    if attributes is not None:
        observation = replace(observation, damage_location=attributes.location,
                              visible_evidence=attributes.evidence)
    return replace(_apply_rules(observation, attributes), supporting_visible_evidence=observation.visible_evidence)


def _apply_rules(observation: StructuredObservation, attributes: VisualAttributes | None) -> SeverityAssessment:
    if attributes and attributes.incomplete_description:
        return SeverityAssessment("Uncertain", "Only partial material evidence was usable. A complete observation is needed.",
                                  ("incomplete_material_description",))
    if observation.response_status != "parsed" or "uncertain" in observation.damage_types:
        return SeverityAssessment("Uncertain", "The observation is uncertain or failed validation.", ("uncertain_observation",))
    if observation.uncertainty_reason:
        scopes = uncertainty_scopes(observation.uncertainty_reason)
        if not scopes or "identity" in scopes:
            return SeverityAssessment("Uncertain", "The observation is uncertain or failed validation.", ("uncertain_observation",))
        if scopes.keys() & {"extent", "image_quality"}:
            return SeverityAssessment("Uncertain", "The visible finding is retained, with insufficient detail to assess its extent or material effects.", ("limited_extent_or_view",))
    evidence = observation.visible_evidence
    if not evidence or _VIEW_LIMIT.search(evidence):
        return SeverityAssessment("Uncertain", "Visible evidence is missing or the view is limited.", ("insufficient_view",))
    if observation.damage_types == ("no_visible_damage",):
        return SeverityAssessment(
            "Low", "The observation describes a clear view with no visible deterioration in the photographed area.",
            ("clear_view_no_visible_damage",),
        )
    if not observation.damage_types or not observation.damage_location:
        return SeverityAssessment("Uncertain", "A damage label and visible location are required.", ("missing_damage_or_location",))

    cues = _observed_cues(evidence) if attributes is None else tuple(
        key for key in (f"{attributes.extent}_extent", f"{attributes.appearance}_appearance") if key in _CUES
    )
    localized, distributed, widespread, superficial, pronounced = (key in cues for key in _CUES)
    if (localized and (distributed or widespread)) or (superficial and pronounced):
        return SeverityAssessment(
            "Uncertain", "The evidence gives conflicting extent or appearance cues that cannot be separated reliably.",
            ("conflicting_visual_cues", *cues),
        )
    if widespread and pronounced:
        return SeverityAssessment(
            "High", "The observation describes both widespread deterioration and pronounced visible material effects.",
            ("widespread_and_pronounced", *cues),
        )
    if widespread or distributed or pronounced:
        return SeverityAssessment(
            "Moderate", "The evidence describes distributed deterioration or pronounced visible material effects.",
            ("distributed_or_pronounced", *cues),
        )
    if localized and superficial:
        return SeverityAssessment(
            "Low", "The evidence describes deterioration as both localized and superficial.",
            ("localized_and_superficial", *cues),
        )
    return SeverityAssessment(
        "Uncertain", "The evidence does not establish enough about apparent extent or appearance to assign visual severity.",
        ("insufficient_extent_or_appearance", *cues),
    )
