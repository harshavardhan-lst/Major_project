"""BI-RD-001. Provisional visual assessment, independent of model scores and masks."""
from dataclasses import dataclass
from itertools import product
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

Damage = Literal["crack", "corrosion", "spalling", "exposed_reinforcement"]
LABELS = {"crack": "cracking", "corrosion": "corrosion", "spalling": "concrete loss",
          "exposed_reinforcement": "exposed reinforcing bars"}
GRADES = ("Low", "Moderate", "High")
EXTENT = ("localized", "distributed", "widespread")
EFFECT = ("superficial", "pronounced")


@dataclass(frozen=True)
class Rubric:
    version: str
    matrix: tuple[tuple[int, int], ...]


CI = Rubric("BVDI-CI-v1.0-PROVISIONAL", ((1, 2), (2, 2), (2, 3)))


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Finding(Inputs):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    damage: Damage
    presence: Literal["present", "absent", "unresolved"]
    extent: int | None = Field(strict=True, ge=1, le=3)
    effect: int | None = Field(strict=True, ge=1, le=2)
    location: str = Field(max_length=160)
    contradictory: StrictBool
    confirmed: StrictBool


class Photo(Inputs):
    inspection_id: UUID
    visibility: Literal["adequate", "limited", "poor", "unknown"]
    findings: list[Finding] = Field(max_length=16)

    @model_validator(mode="after")
    def unique_ids(self):
        if len({f.id for f in self.findings}) != len(self.findings):
            raise ValueError("Finding identifiers must be unique within an inspection.")
        return self


class Review(Inputs):
    photos: tuple[Photo, Photo]
    comparable: StrictBool
    confirmed: StrictBool
    save: StrictBool

    @model_validator(mode="after")
    def explicit_save(self):
        if self.save and not self.confirmed:
            raise ValueError("Confirm the review before saving.")
        return self


def interval(extent, effect, rubric=CI):
    if rubric != CI:
        raise ValueError("Unknown BVDI configuration")
    values = [rubric.matrix[e - 1][t - 1] for e, t in product(
        range(1, 4) if extent is None else (extent,), (1, 2) if effect is None else (effect,)
    )]
    return min(values), max(values)


def names(bounds):
    return [GRADES[i - 1] for i in bounds] if bounds else None


def clarification(rows):
    """Suggest one range-sensitive field. Never infer a missing value or authorize a grade."""
    if any(set(row["missing"]) - {"extent", "material effect", "confirmation"} for row in rows):
        return None
    present = [row for row in rows if row["presence"] == "present"]
    bounds = [interval(r["extent"], r["effect"]) for r in present]
    floor = max((lo for lo, _ in bounds), default=0)
    # CI-3 takes the maximum. A row capped at the current floor cannot move it.
    # Resolve the largest remaining upper bound first, including ties.
    for row, (lo, hi) in sorted(zip(present, bounds), key=lambda item: -item[1][1]):
        if hi > floor and hi > lo:
            return {"id": row["id"], "field": "extent" if row["extent"] is None else "effect"}
    return None


def assess(photo, confirmed, required):
    """Keep partial mathematical bounds separate from eligibility to grade."""
    missing, rows, candidates = [], [], []
    if photo.visibility != "adequate":
        missing.append("adequate visibility")
    if not confirmed:
        missing.append("reviewer confirmation")
    absent = {f.damage for f in photo.findings if f.presence == "absent"}
    omitted = set(required) - {f.damage for f in photo.findings}
    for damage in sorted(omitted):
        missing.append("review of " + LABELS[damage])
    for f in photo.findings:
        label = LABELS[f.damage]
        accepted = confirmed and f.confirmed
        gaps = []
        if not f.confirmed:
            gaps.append("confirmation")
        if f.presence == "unresolved":
            gaps.append("presence")
        if (f.contradictory or (f.presence == "present" and f.damage in absent)
                or (f.presence != "present" and (f.extent or f.effect))):
            gaps.append("resolution of conflicting observations")
        bounds = None
        if f.presence == "present":
            if f.location.lower().strip(" .-") in {"", "unknown", "uncertain", "unavailable", "none", "n/a", "na", "unresolved"}:
                gaps.append("location")
            if f.extent is None:
                gaps.append("extent")
            if f.effect is None:
                gaps.append("material effect")
            # Unconfirmed values can be previewed but never contribute to the grade.
            bounds = interval(f.extent, f.effect)
            if accepted:
                candidates.append((bounds, f))
        missing.extend(f"{label} {gap}" for gap in gaps)
        rows.append(f.model_dump() | {
            "source": "engineer", "provenance": "CONFIRMED" if accepted else "UNAVAILABLE",
            "interval": names(bounds) if accepted else None, "preview_interval": names(bounds),
            "missing": gaps,
        })
    if not candidates:
        missing.append("a confirmed visible finding")
    bounds = tuple(max(b[j] for b, _ in candidates) for j in (0, 1)) if candidates else None
    grade = GRADES[bounds[0]-1] if not missing and bounds and bounds[0] == bounds[1] else "Uncertain"
    leading = max(candidates, key=lambda pair: pair[0])[1] if candidates else None
    return {
        "inspection_id": str(photo.inspection_id), "visibility": photo.visibility,
        "findings": rows, "interval": names(bounds), "grade": grade, "missing": list(dict.fromkeys(missing)),
        "complete": grade != "Uncertain", "governing_id": leading.id if leading and not missing else None,
        "unreviewed": sorted(omitted),
        "clarification": clarification(rows) if not omitted and photo.visibility == "adequate" else None,
    }


def describe(side, photo):
    if photo["governing_id"]:
        row = next(r for r in photo["findings"] if r["id"] == photo["governing_id"])
        return (f"Bridge {side} shows {EXTENT[row['extent']-1]} {LABELS[row['damage']]} "
                f"with {EFFECT[row['effect']-1]} visible deterioration.")
    return f"Bridge {side} still needs {photo['missing'][0]}."


def compare(review, required):
    a, b = [assess(p, review.confirmed, labels) for p, labels in zip(review.photos, required, strict=True)]
    priority = "INSUFFICIENT"
    reason = "The missing observations prevent a reliable inspection order."
    if not review.comparable:
        reason = "An engineer must confirm that both views can be compared before ranking them."
    elif a["complete"] and b["complete"]:
        low_a, high_a = map(GRADES.index, a["interval"])
        low_b, high_b = map(GRADES.index, b["interval"])
        if low_a > high_b or low_b > high_a:
            side = "A" if low_a > high_b else "B"
            priority = side + "_FIRST"
            reason = (f"Bridge {side} merits earlier inspection because its confirmed spread and material "
                      "condition give a higher provisional grade.")
        elif low_a == high_a == low_b == high_b:
            priority = "EQUAL"
            reason = "Both have equal visual priority because their spread and material effects give the same provisional grade."
    return {
        "version": CI.version, "method": "Completion-Interval Severity Assessment",
        "mode": "engineer-assisted" if review.confirmed else "preview",
        "photos": [a, b], "priority": priority, "rationale": reason,
        "explanation": [describe("A", a), describe("B", b), reason],
        "rules": ["CI-1 matrix", "CI-2 completions", "CI-3 maximum", "CI-4 evidence gate", "CI-5 " + priority],
        "inputs": review.model_dump(mode="json"), "saved": False, "reviewed_at": None,
    }
