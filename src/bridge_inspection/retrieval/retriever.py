"""Retrieve attributable sections using validated visual context."""

from .knowledge import DAMAGE_TYPES
from .references import EngineeringReference, RetrievalResult
from .vector import Embedder, VectorIndex
from ..vision.severity import SeverityAssessment
from ..vision.structured import StructuredObservation


def build_query(observation: StructuredObservation, severity: SeverityAssessment) -> str:
    if observation.response_status not in {"parsed", "model_uncertain"}:
        return ""
    cues = sorted(set(severity.rules_fired) & {
        "localized_extent", "distributed_extent", "widespread_extent", "superficial_appearance", "pronounced_appearance",
    })
    pieces = [
        observation.bridge_component, ", ".join(observation.damage_types).replace("_", " "),
        observation.damage_location, observation.visible_evidence, " ".join(cues).replace("_", " "),
        observation.uncertainty_reason,
    ]
    return " ".join(piece for piece in pieces if piece)[:1600]


class FaissKnowledgeRetriever:
    def __init__(self, index: VectorIndex | None, embedder: Embedder, *, top_k: int = 3, min_score: float = 0.35):
        if not 1 <= top_k <= 50 or not 0 <= min_score <= 1:
            raise ValueError("Use top-k 1–50 and a similarity threshold from 0 to 1.")
        self.index, self.embedder, self.top_k, self.min_score = index, embedder, top_k, min_score

    def retrieve(self, observation: StructuredObservation, severity: SeverityAssessment) -> RetrievalResult:
        if self.index is None:
            return RetrievalResult("unavailable", "No verified vector index is available.")
        query = build_query(observation, severity)
        if not query:
            return RetrievalResult("no_matches", "The validated observation did not provide a usable retrieval query.")
        try:
            candidates = self.index.search(query, self.embedder)
        except (ImportError, OSError, RuntimeError, ValueError):
            return RetrievalResult("unavailable", "The configured index or query embedding is unavailable.")
        defects = set(observation.damage_types) & DAMAGE_TYPES
        selected, seen = [], set()
        for record, score in candidates:
            if score < self.min_score or (record.damage_types and not defects.intersection(record.damage_types)):
                continue
            key = (record.source_id, record.locator)
            if key in seen:
                continue
            seen.add(key)
            selected.append(EngineeringReference(
                record.title, record.source_url or record.document_ref or "", record.locator,
                source_id=record.source_id, category=record.category, excerpt=record.text, source_url=record.source_url,
                similarity_score=round(score, 5), author=record.author, year=record.year,
                damage_types=record.damage_types, provenance=record.provenance,
                review_topic=record.review_topic, review_position=record.review_position,
            ))
            if len(selected) == self.top_k:
                break
        if not selected:
            return RetrievalResult("no_matches", "No verified section met the similarity and damage-scope filters.")
        return RetrievalResult("retrieved", "Retrieved general engineering context for inspector review.", tuple(selected))
