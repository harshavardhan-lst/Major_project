"""Inspection report data and independent JSON and Markdown rendering."""

from dataclasses import asdict, dataclass, field
import html
import json
import re

from ..retrieval.references import EngineeringReference
from ..vision.inspection import RunKind, VisionResult
from ..vision.models import ModelSpec
from ..vision.severity import SeverityAssessment
from ..vision.target_assessment import TargetReview
from .reasoning import EvidenceReasoning


@dataclass(frozen=True)
class ImageMetadata:
    filename: str
    oriented_dimensions: tuple[int, int]
    processed_dimensions: tuple[int, int]
    color_mode: str


@dataclass(frozen=True)
class InspectionReport:
    inspection_id: str
    inspected_at_utc: str
    run_kind: RunKind
    image: ImageMetadata
    model: ModelSpec
    vision: VisionResult
    visual_severity: SeverityAssessment
    limitations: tuple[str, ...]
    suggested_inspection_follow_up: str
    reference_status: str
    retrieved_engineering_references: tuple[EngineeringReference, ...] = ()
    reasoning: EvidenceReasoning | None = None
    inspection_concerns: tuple[str, ...] = ()
    inference_mode: str = "model"
    inference_provenance: str = "validated_image_observation"
    adapter_sha256: str | None = None
    image_sha256: str | None = None
    visual_extent: str | None = None
    target_review: TargetReview | None = None
    human_inspector_review_required: bool = field(default=True, init=False)
    schema_version: int = field(default=2, init=False)


def render_json(report: InspectionReport) -> str:
    document = asdict(report)
    for field_name in ("adapter_sha256", "image_sha256", "visual_extent", "target_review"):
        if document[field_name] is None:
            del document[field_name]
    document["model"] = {"name": report.model.repo_id, "revision": report.model.revision}
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _text(value: str | None) -> str:
    if not value:
        return "Unavailable"
    plain = " ".join(value.split())
    return re.sub(r"([\\`*_{}\[\]()#!|])", r"\\\1", html.escape(plain))


def _dimensions(size: tuple[int, int]) -> str:
    return f"{size[0]} × {size[1]} px"


def render_review_markdown(status: str, notes: str, updated_at_utc: str | None) -> str:
    lines = ["", "## Engineer review", "", f"- Review status — {_text(status)}"]
    if updated_at_utc:
        lines.append(f"- Last updated (UTC) — {_text(updated_at_utc)}")
    if notes:
        lines.append(f"- Engineer notes — {_text(notes)}")
    return "\n".join(lines) + "\n"


def render_markdown(report: InspectionReport) -> str:
    observation = report.vision.observation
    severity = report.visual_severity
    lines = ["# Draft bridge image inspection", ""]
    if report.run_kind == "synthetic":
        lines += ["> **SYNTHETIC DEMONSTRATION — mocked output on a generated test image.**", ""]
    lines += [
        "**Human inspector review required.**", "",
        f"- Inspection ID — {_text(report.inspection_id)}",
        f"- Inspection time (UTC) — {_text(report.inspected_at_utc)}",
        f"- Image — {_text(report.image.filename)}",
        f"- Image dimensions — {_dimensions(report.image.oriented_dimensions)} original, "
        f"{_dimensions(report.image.processed_dimensions)} processed ({_text(report.image.color_mode)})",
        f"- Model — {_text(report.model.repo_id)} at {_text(report.model.revision)}",
        f"- Inference mode — {_text(report.inference_mode)}",
        f"- Inference provenance — {_text(report.inference_provenance)}",
        "", "## Image observations", "",
        f"- Structural component — {_text(observation.bridge_component)}",
        f"- Damage types — {_text(', '.join(observation.damage_types))}",
        f"- Damage location — {_text(observation.damage_location)}",
        f"- Visible evidence — {_text(observation.visible_evidence)}",
        f"- Validation — {_text(observation.response_status)} ({len(report.vision.attempts)} generation attempts)",
        "", "## Visual severity", "",
        f"**{severity.level}** — {_text(severity.justification)}",
        "",
        f"- Rubric — {_text(severity.rubric_version)}",
        f"- Rules applied — {_text(', '.join(severity.rules_fired))}",
        "", "## Uncertainty and limitations", "",
    ]
    if observation.uncertainty_reason:
        lines.append(f"- Observation uncertainty — {_text(observation.uncertainty_reason)}")
    lines += [*(f"- {_text(item)}" for item in report.limitations),
              "", "## Inspection concerns", "",
              *(f"- {_text(item)}" for item in report.inspection_concerns),
              "", "## Suggested inspection follow-up", "",
              _text(report.suggested_inspection_follow_up), "", "## Retrieved engineering references", ""]
    if report.retrieved_engineering_references:
        for item in report.retrieved_engineering_references:
            year = f", {item.year}" if item.year is not None else ""
            score = f" · retrieval similarity {item.similarity_score:.3f}" if item.similarity_score is not None else ""
            lines.append(f"- {_text(item.source_id)} — {_text(item.title)} · {_text(item.author)}{year} · "
                         f"{_text(item.locator)} · {_text(item.category)}{score} · {_text(item.source)}")
            if item.excerpt:
                lines.append(f"  - Catalog excerpt — {_text(item.excerpt)}")
    elif report.reference_status == "not_configured":
        lines.append("No references retrieved. Engineering retrieval is pending integration.")
    elif report.reasoning:
        lines.append(_text(report.reasoning.explanation))
    if report.reasoning:
        lines += ["", "## Evidence-grounded reasoning", "", _text(report.reasoning.explanation), ""]
        for link in report.reasoning.links:
            relation = link.relationship.replace("_", " ")
            labels = f" ({', '.join(link.shared_damage_types)})" if link.shared_damage_types else ""
            lines.append(f"- {_text(link.source_id)}, {_text(link.locator)} — {_text(relation + labels)}")
        lines += [f"- {_text(caution)}" for caution in report.reasoning.cautions]
    if report.target_review:
        lines += ["", "## Trained damage checks", "",
                  "Model predictions for engineer review. Positive answers can lack supporting visible evidence.", "",
                  *(f"- {_text(label.replace('_', ' ').capitalize())} — {_text(answer.capitalize())}"
                    for label, answer in report.target_review.predictions.items()),
                  f"- Model-reported view quality — {_text(report.target_review.view_quality.capitalize())}"]
        if report.target_review.unresolved_damage_types:
            lines.append(f"- Unresolved target checks — {_text(', '.join(report.target_review.unresolved_damage_types))}")
        if report.target_review.findings:
            lines += ["", "## Provisional severity by finding", ""]
        for finding in report.target_review.findings:
            grade = finding.visual_severity
            lines += [
                f"- {_text(finding.damage_type)} — **{grade.level}**. {_text(grade.justification)}",
                f"  - Component — {_text(finding.bridge_component)}",
                f"  - Location — {_text(finding.damage_location)}",
                f"  - Visual extent — {_text(finding.visual_extent)}",
            ]
            if finding.visible_span:
                lines.append(f"  - Visible span — {_text(finding.visible_span)}")
            if finding.visual_attributes:
                lines += [
                    f"  - Validated appearance — {_text(finding.visual_attributes.appearance)}",
                    f"  - Supporting material evidence — {_text(finding.visual_attributes.evidence)}",
                ]
    return "\n".join(lines) + "\n"
