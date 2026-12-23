"""Session-only visual review. Never replace immutable model findings."""
from dataclasses import asdict, replace
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.bridge_inspection.vision.severity import Extent, VisualAttributes, assess_severity
from .schemas import Report

EFFECTS = {
    "crack": {"hairline": "superficial", "displaced concrete": "pronounced"},
    "spalling": {"shallow chipping": "superficial", "large detached pieces": "pronounced"},
    "corrosion": {"surface-only rust": "superficial", "deep pits in metal": "pronounced"},
    "exposed_reinforcement": {"deep pits in exposed bars": "pronounced"},
}


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    extent: Extent
    location: Literal["upper", "middle", "lower", "across the frame", "uncertain"]
    effect: str = Field(max_length=40)


class PhotoReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    inspection_id: UUID
    confirmed: bool = Field(strict=True)
    findings: dict[str, Observation] = Field(min_length=1, max_length=4)


def reviewed_snapshot(snapshot, review):
    report = Report.model_validate(snapshot)
    source = report.vision.observation
    if (report.run_kind != "model" or report.inspection_id != review.inspection_id
            or set(source.damage_types) != set(review.findings) or not set(review.findings) <= EFFECTS.keys()
            or source.response_status != "parsed" or not source.visible_evidence):
        raise ValueError("Only supported findings may be reviewed.")
    grades, cues = [], []
    for label, item in review.findings.items():
        effect = EFFECTS[label].get(item.effect, "uncertain" if item.effect == "uncertain" else None)
        if not effect:
            raise ValueError("Material effect does not match this finding.")
        cue = f"{label.replace('_', ' ')} ({item.location}, spread {item.extent}, effect {item.effect})"
        cues.append(cue)
        attrs = VisualAttributes(item.extent, effect, item.location if item.location != "uncertain" else None, cue)
        observation = replace(source, damage_types=(label,), uncertainty_reason=None)
        grade = assess_severity(observation, attributes=attrs)
        if not review.confirmed or item.extent == "uncertain" or effect == "uncertain":
            grade = replace(grade, level="Uncertain", rules_fired=("review_incomplete",),
                            justification="Confirm visibility, all findings, spread and material effects.")
        grades.append(grade)
    # A missing grade takes precedence over even a pronounced individual finding.
    highest = max(grades, key=lambda x: ("Low", "Moderate", "High", "Uncertain").index(x.level))
    text = "Engineer observations: " + "; ".join(cues)
    observation = replace(source, visible_evidence=text, damage_location=None,
                          uncertainty_reason=highest.justification if highest.level == "Uncertain" else None)
    return snapshot | {"visual_severity": asdict(highest), "vision": snapshot["vision"] | {"observation": asdict(observation)},
                       "target_review": None, "visual_extent": "Uncertain" if len(grades) > 1 else
                       next(iter(review.findings.values())).extent.capitalize()}
