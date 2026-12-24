"""Session-only visual review. Never replace immutable model findings."""
from dataclasses import asdict, replace
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from src.bridge_inspection.reporting.comparison import describe_bridge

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
    grades, cues, missing = [], [], []
    for label, item in review.findings.items():
        effect = EFFECTS[label].get(item.effect, "uncertain" if item.effect == "uncertain" else None)
        if not effect:
            raise ValueError("Material effect does not match this finding.")
        cue = f"{label.replace('_', ' ')} ({item.location}, spread {item.extent}, effect {item.effect})"
        cues.append(cue)
        attrs = VisualAttributes(item.extent, effect, item.location if item.location != "uncertain" else None, cue)
        observation = replace(source, damage_types=(label,), uncertainty_reason=None)
        grade = assess_severity(observation, attributes=attrs)
        gaps = [name for name, value in (("position", item.location), ("spread", item.extent),
                                        ("material effect", effect)) if value == "uncertain"]
        if gaps:
            missing.append(f"{label.replace('_', ' ')} ({', '.join(gaps)})")
        grades.append(grade)
    # A missing grade takes precedence over even a pronounced individual finding.
    highest = max(grades, key=lambda x: ("Low", "Moderate", "High", "Uncertain").index(x.level))
    if missing or not review.confirmed:
        reason = ("Unresolved details for " + ", ".join(missing) + "." if missing else
                  "The engineer has not confirmed the view and findings.")
        highest = replace(highest, level="Uncertain", rules_fired=("review_incomplete",),
                          justification=reason, supporting_visible_evidence=None)
        text = "Unconfirmed entries: " + "; ".join(cues)
    else:
        text = "Engineer-confirmed observations: " + "; ".join(cues)
    observation = replace(source, visible_evidence=text, damage_location=None,
                          uncertainty_reason=highest.justification if highest.level == "Uncertain" else None)
    return snapshot | {"visual_severity": asdict(highest), "vision": snapshot["vision"] | {"observation": asdict(observation)},
                       "target_review": None, "visual_extent": "Uncertain" if len(grades) > 1 or missing or not review.confirmed else
                       next(iter(review.findings.values())).extent.capitalize()}


def review_result(comparison, snapshots):
    """Keep the automated comparison intact and label the basis of each line."""
    lines = []
    incomplete = False
    for index, snapshot in enumerate(snapshots):
        if "review_incomplete" in snapshot["visual_severity"]["rules_fired"]:
            incomplete = True
            lines.append(f"Bridge {index + 1} still needs a complete, confirmed review.")
        else:
            lines.append(describe_bridge(index + 1, comparison["inspections"][index], reviewed=True))
    if comparison["higher_review_priority"] == snapshots[1]["inspection_id"]:
        lines.reverse()
    lines.append("Both reviews must be complete before the bridges can be ranked."
                 if incomplete else comparison["explanation"][2])
    return comparison | {"basis": "engineer_review", "explanation": lines}
