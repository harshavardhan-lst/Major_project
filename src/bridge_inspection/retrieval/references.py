"""Optional evidence source for future engineering retrieval."""

from dataclasses import dataclass
from typing import Protocol

from ..vision.severity import SeverityAssessment
from ..vision.structured import StructuredObservation


@dataclass(frozen=True)
class EngineeringReference:
    title: str
    source: str
    locator: str
    source_id: str = ""
    category: str = ""
    excerpt: str = ""
    source_url: str | None = None
    similarity_score: float | None = None
    author: str = ""
    year: int | None = None
    damage_types: tuple[str, ...] = ()
    provenance: str = "authentic"
    review_topic: str | None = None
    review_position: str | None = None


@dataclass(frozen=True)
class RetrievalResult:
    status: str
    explanation: str
    references: tuple[EngineeringReference, ...] = ()


class KnowledgeRetriever(Protocol):
    def retrieve(
        self, observation: StructuredObservation, severity: SeverityAssessment,
    ) -> RetrievalResult | tuple[EngineeringReference, ...]:
        """Return verifiable source and section identifiers for independent review."""
