"""Typed request and response contracts for React and Swagger."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.bridge_inspection.reporting.inspection import ImageMetadata
from src.bridge_inspection.reporting.reasoning import EvidenceReasoning
from src.bridge_inspection.retrieval.references import EngineeringReference
from src.bridge_inspection.vision.inspection import RunKind, VisionResult
from src.bridge_inspection.vision.severity import SeverityAssessment, SeverityLevel
from src.bridge_inspection.vision.target_assessment import TargetReview

from .config import InferenceMode

ReviewStatus = Literal["pending", "in_review", "reviewed", "needs_follow_up"]
ServiceState = Literal["not_initialized", "initializing", "ready", "degraded", "unavailable", "failed"]
KnowledgeState = Literal["initializing", "ready", "missing", "invalid", "failed", "degraded"]


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


class ReviewUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: ReviewStatus | None = None
    notes: str | None = Field(default=None, max_length=4000)

    @model_validator(mode="after")
    def require_update(self):
        if self.status is None and self.notes is None:
            raise ValueError("A review status or notes is required.")
        return self


class Review(BaseModel):
    status: ReviewStatus
    notes: str
    updated_at_utc: str | None


class ReviewHistoryEntry(Review):
    review_id: int


class ModelInfo(BaseModel):
    name: str
    revision: str


class Report(BaseModel):
    schema_version: int
    inspection_id: UUID
    inspected_at_utc: str
    run_kind: RunKind
    inference_mode: InferenceMode
    inference_provenance: str
    adapter_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    image_sha256: str | None = Field(default=None, exclude_if=lambda value: value is None)
    visual_extent: str | None = Field(default=None, exclude_if=lambda value: value is None)
    target_review: TargetReview | None = Field(default=None, exclude_if=lambda value: value is None)
    image: ImageMetadata
    model: ModelInfo
    vision: VisionResult
    visual_severity: SeverityAssessment
    limitations: tuple[str, ...]
    inspection_concerns: tuple[str, ...]
    suggested_inspection_follow_up: str
    reference_status: str
    retrieved_engineering_references: tuple[EngineeringReference, ...]
    reasoning: EvidenceReasoning | None
    human_inspector_review_required: Literal[True]


class Inspection(BaseModel):
    report: Report
    review: Review


class ComparisonCitation(BaseModel):
    title: str
    source: str
    locator: str
    excerpt: str
    source_url: str | None


class ComparisonFinding(BaseModel):
    inspection_id: UUID
    image_filename: str | None
    run_kind: RunKind
    level: SeverityLevel
    visual_rationale: str
    damage_types: list[str]
    bridge_component: str | None
    damage_location: str | None
    visual_extent: Literal["Localized", "Distributed", "Widespread", "Uncertain"]
    target_review: TargetReview | None = Field(default=None, exclude_if=lambda value: value is None)
    visible_evidence: str | None
    uncertainty_reason: str | None
    limitations: list[str]
    reference_status: str
    citations: list[ComparisonCitation]


class ScreeningReference(BaseModel):
    title: str | None
    locator: str
    url: str
    excerpt: str | None
    damage_types: list[str]
    reference_scope: str | None = None
    scope_note: str | None = None


class PhotoScreen(BaseModel):
    count: int
    score: int
    screening_level: str
    supported: list[str]
    additional_candidates: list[str]
    references: list[ScreeningReference]


class VisualScreening(BaseModel):
    method: str
    scope: str
    A: PhotoScreen
    B: PhotoScreen
    priority: Literal["A_FIRST", "B_FIRST", "EQUAL"]
    explanation: tuple[str, str, str]


class InspectionComparison(BaseModel):
    visual_screening: VisualScreening | None = Field(default=None, exclude_if=lambda value: value is None)
    screening_error: str | None = Field(default=None, exclude_if=lambda value: value is None)
    basis: Literal["model", "engineer_review"] = "model"
    explanation: tuple[str, str, str]
    status: Literal["suggested", "tie", "review_required"]
    higher_review_priority: UUID | None
    inspections: tuple[ComparisonFinding, ComparisonFinding]
    reason: str
    human_inspector_review_required: Literal[True]


class InspectionSummary(BaseModel):
    inspection_id: UUID
    inspected_at_utc: str
    inference_mode: InferenceMode
    review_status: ReviewStatus
    image_filename: str
    run_kind: RunKind
    visual_severity: SeverityLevel
    damage_types: tuple[str, ...]


class InspectionPage(BaseModel):
    items: list[InspectionSummary]
    total: int
    limit: int
    offset: int


class DashboardStatistics(BaseModel):
    total: int
    reviewed: int
    by_run_kind: dict[str, int]
    by_severity: dict[str, int]
    by_damage: dict[str, int]
    recent: list[InspectionSummary]


class KnowledgeStatus(BaseModel):
    status: KnowledgeState
    explanation: str
    embedding_model: str
    index_state: ServiceState
    embedding_state: ServiceState
    source_count: int = 0
    record_count: int = 0
    categories: list[str] = Field(default_factory=list)
    embedding_dimensions: int | None = None


class UploadLimits(BaseModel):
    max_bytes: int
    max_edge: int
    max_pixels: int


class Readiness(BaseModel):
    status: ServiceState
    database: ServiceState
    inference: ServiceState
    knowledge: ServiceState
    accepts_inspections: bool


class RemoteGpuStatus(BaseModel):
    connectivity: Literal["unknown", "connected", "unreachable"]
    model: ServiceState
    code: str
    busy: bool


class LocalMemory(BaseModel):
    commit_available_bytes: int | None = Field(default=None, ge=0)
    available_bytes: int = Field(ge=0)
    required_bytes: int = Field(gt=0)
    can_start: bool


class SystemInfo(BaseModel):
    inference_mode: InferenceMode
    inference_status: ServiceState
    synthetic: bool
    model: ModelInfo
    knowledge: KnowledgeStatus
    upload_limits: UploadLimits
    readiness: Readiness
    inspection_timeout_seconds: float
    remote_gpu: RemoteGpuStatus | None = None
    local_memory: LocalMemory | None = None


class Health(BaseModel):
    status: Literal["ok"]
