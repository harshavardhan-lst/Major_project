"""Trace image observations to retrieved context without inventing engineering claims."""

from collections import defaultdict
from dataclasses import dataclass

from ..retrieval.references import RetrievalResult
from ..vision.structured import StructuredObservation


@dataclass(frozen=True)
class EvidenceLink:
    source_id: str
    locator: str
    category: str
    relationship: str
    shared_damage_types: tuple[str, ...]


@dataclass(frozen=True)
class EvidenceReasoning:
    status: str
    explanation: str
    links: tuple[EvidenceLink, ...]
    cautions: tuple[str, ...]


def ground_observation(observation: StructuredObservation, retrieval: RetrievalResult) -> EvidenceReasoning:
    cautions = ["The provisional visual severity comes from the image observation and its rules."]
    if observation.response_status != "parsed":
        cautions.append("The image observation remains uncertain. Retrieved context cannot resolve the photographed condition.")
    if not retrieval.references:
        return EvidenceReasoning("insufficient_evidence", retrieval.explanation, (), tuple(cautions))

    positions = defaultdict(set)
    links = []
    for reference in retrieval.references:
        overlap = tuple(sorted(set(observation.damage_types).intersection(reference.damage_types)))
        relationship = "shared_damage_tag" if overlap else "general_context"
        if reference.category == "historical_case":
            relationship = "historical_comparison"
        links.append(EvidenceLink(reference.source_id, reference.locator, reference.category, relationship, overlap))
        if reference.review_topic and reference.review_position:
            positions[reference.review_topic].add(reference.review_position)
    conflicts = sorted(topic for topic, values in positions.items() if len(values) > 1)
    if conflicts:
        cautions.append("Curated sources differ on: " + ", ".join(conflicts) + ". An engineer must resolve applicability.")
    if any(reference.category == "historical_case" for reference in retrieval.references):
        cautions.append("Historical findings apply to the cited case bridge.")
    if any(reference.provenance == "synthetic" for reference in retrieval.references):
        cautions.append("Synthetic source material is present for testing only.")
    cautions.append("Confirm source edition, jurisdiction and component scope before applying any guidance.")
    return EvidenceReasoning(
        "conflicting_context" if conflicts else "attributed_context",
        "The links show how cataloged source sections relate to the observation. "
        "The displayed engineering context is limited to the attributable excerpts.",
        tuple(links), tuple(cautions),
    )
