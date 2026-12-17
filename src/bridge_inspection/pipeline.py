"""Connect validated image input, observation, severity, and report assembly."""

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image

from .reporting.inspection import ImageMetadata, InspectionReport
from .reporting.reasoning import ground_observation
from .retrieval.references import KnowledgeRetriever, RetrievalResult
from .timing import measure
from .vision.images import load_image
from .vision.inspection import VisionBackend, VisionResult, observe_image
from .vision.severity import SeverityAssessment, assess_severity
from .vision.structured import StructuredObservation
from .vision.target_assessment import confirm_overall_grade, enrich_target_vision, target_review, target_visual_extent

_LIMITATIONS = (
    "Image observations and visual severity require human confirmation.",
    "The provisional visual rubric describes the photographed surface. Structural condition and capacity require engineering review.",
)


def _follow_up(observation: StructuredObservation, severity: SeverityAssessment) -> str:
    if severity.level == "Uncertain":
        return "Have an inspector review the image and obtain a clearer close-up or an additional view where needed."
    if observation.damage_types == ("no_visible_damage",):
        return "Have an inspector confirm the visible area and review any surfaces outside the photographed view."
    return "Have an inspector verify the indicated location, apparent extent, and visible damage in additional views or on site."


def _concerns(observation: StructuredObservation, severity: SeverityAssessment) -> tuple[str, ...]:
    if observation.response_status != "parsed":
        return ("The image did not establish a definite damage observation.",)
    if observation.damage_types == ("no_visible_damage",):
        return ("The observation covers only the photographed surface.",)
    labels = ", ".join(observation.damage_types)
    return (f"Confirm the reported {labels} and its extent at the indicated location.", severity.justification)


class InspectionPipeline:
    def __init__(
        self,
        backend: VisionBackend,
        *,
        severity_assessor: Callable[[StructuredObservation], SeverityAssessment] = assess_severity,
        retriever: KnowledgeRetriever | None = None,
        observer: Callable[..., VisionResult] = observe_image,
        image_loader: Callable[[Path], tuple[Image.Image, tuple[int, int]]] = load_image,
    ):
        self.backend = backend
        self.severity_assessor = severity_assessor
        self.retriever = retriever
        self.observer = observer
        self.image_loader = image_loader

    def inspect(self, image_path: Path) -> InspectionReport:
        """Inspect a single local image and return a draft report."""
        image_path = Path(image_path)
        with measure("image_preprocessing"):
            image, original = self.image_loader(image_path)
        with image:
            image.info.clear()
            image_metadata = ImageMetadata(image_path.name, original, image.size, image.mode)
            vision = self.observer(self.backend, image)
        review = target_review(vision) if self.backend.run_kind == "model" else None
        with measure("severity_assessment"):
            if review is not None:
                vision, review = enrich_target_vision(vision, review)
            observation = vision.observation
            severity = self.severity_assessor(observation)
            if review is not None:
                severity = confirm_overall_grade(severity, review)
        if self.retriever is None:
            retrieval = RetrievalResult("not_configured", "No retrieval service is configured.")
        else:
            with measure("retrieval"):
                result = self.retriever.retrieve(observation, severity)
            retrieval = result if isinstance(result, RetrievalResult) else RetrievalResult(
                "retrieved" if result else "no_matches", "No matching sources were returned." if not result
                else "Retrieved context requires engineer review.", result,
            )
        limitations = _LIMITATIONS
        if retrieval.status == "unavailable":
            limitations += ("Engineering knowledge retrieval was unavailable. No engineering references informed this report.",)
        if image_metadata.oriented_dimensions != image_metadata.processed_dimensions:
            limitations += ("The supplied view was downscaled. Fine details may be harder to distinguish.",)
        if self.backend.run_kind == "synthetic":
            limitations += ("Synthetic demonstration using a generated image and a scripted model response.",)
        with measure("evidence_reasoning"):
            reasoning = ground_observation(observation, retrieval)
        with measure("report_assembly"):
            return InspectionReport(
                inspection_id=str(uuid4()),
                inspected_at_utc=datetime.now(timezone.utc).isoformat(),
                run_kind=self.backend.run_kind,
                image=image_metadata,
                model=self.backend.model_spec,
                vision=vision,
                visual_severity=severity,
                limitations=limitations,
                suggested_inspection_follow_up=_follow_up(observation, severity),
                reference_status=retrieval.status,
                retrieved_engineering_references=retrieval.references,
                reasoning=reasoning,
                inspection_concerns=_concerns(observation, severity),
                inference_mode=getattr(self.backend, "inference_mode", self.backend.run_kind),
                inference_provenance=getattr(
                    self.backend, "inference_provenance",
                    "synthetic_fixture" if self.backend.run_kind == "synthetic" else "validated_image_observation",
                ),
                target_review=review,
                visual_extent=target_visual_extent(observation, review) if review else None,
            )
