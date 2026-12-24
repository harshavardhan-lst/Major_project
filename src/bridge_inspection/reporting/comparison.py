"""Compare two already-authorized real inspection reports for engineer review."""

from ..vision.refined import uncertainty_scopes
from ..vision.target_assessment import visual_extent

ORDER = {"Low": 0, "Moderate": 1, "High": 2}

FEATURES = {"crack": "cracking", "corrosion": "corrosion", "spalling": "concrete loss",
            "exposed_reinforcement": "exposed reinforcing steel"}


def incomplete_review(item):
    """Recheck stored target reports before relying on an overall grade."""
    review = item.get("target_review")
    if not review:
        return False  # Legacy reports and separately confirmed engineer snapshots.
    findings = review.get("findings") or ()
    labels = {finding["damage_type"] for finding in findings}
    levels = [finding["visual_severity"]["level"] for finding in findings]
    return (review.get("view_quality") != "clear" or bool(review.get("unresolved_damage_types"))
            or not levels or labels != set(item["damage_types"])
            or any(level not in ORDER for level in levels)
            or max(levels, key=ORDER.get) != item["level"])


def describe_bridge(number, item, *, reviewed=False):
    subject = f"Bridge {number}"
    if item["run_kind"] != "model":
        return f"{subject} has only a demonstration report."
    if item["damage_types"] == ["no_visible_damage"]:
        return f"{subject} has no target damage identified in this view."
    features = [FEATURES[label] for label in item["damage_types"] if label in FEATURES]
    if not features or not item["visible_evidence"]:
        return f"{subject} needs clearer evidence to identify damage."
    description = " and ".join([", ".join(features[:-1]), features[-1]]) if len(features) > 1 else features[0]
    if reviewed:
        return f"The reviewer reported {description} on {subject}."
    return f"The photo of {subject} suggests {description}."


def explain(result, reports):
    ordered = list(enumerate(result["inspections"], 1))
    if result["higher_review_priority"] == ordered[1][1]["inspection_id"]:
        ordered.reverse()
    first, second = (item for _, item in ordered)
    if result["status"] == "suggested":
        number = ordered[0][0]
        rules = reports[number - 1]["visual_severity"].get("rules_fired", ())
        if "widespread_and_pronounced" in rules:
            cause = "the damage covers much of the visible surface and shows marked material changes"
        elif "distributed_extent" in rules:
            cause = "damage appears in several areas"
        elif "pronounced_appearance" in rules:
            cause = "the visible material changes are pronounced"
        elif "widespread_extent" in rules:
            cause = "damage covers much of the visible surface"
        else:
            cause = f"its {first['level'].lower()} visual grade exceeds the other bridge's {second['level'].lower()} grade"
        last = f"Review Bridge {number} first because {cause}."
    elif result["status"] == "tie":
        last = f"Both photos have the same {first['level'].lower()} visual grade, so neither takes priority."
    elif any(item["run_kind"] != "model" for _, item in ordered):
        last = "Two real inspections are required to compare priority."
    elif "conflicting" in result["reason"]:
        last = "An engineer needs to resolve conflicting guidance before ranking these bridges."
    elif any((item.get("target_review") or {}).get("view_quality", "clear") != "clear" for _, item in ordered):
        last = "A clearer view of the affected surfaces is needed to compare how far the damage spreads."
    elif any((item.get("target_review") or {}).get("unresolved_damage_types") for _, item in ordered):
        last = "An engineer must check the unresolved damage indications before ranking the bridges."
    elif any(item["level"] == "Uncertain" or incomplete_review(item) for _, item in ordered):
        last = "More evidence of damage spread or material changes is needed to compare severity."
    else:
        last = "Relevant engineering guidance is missing for at least one bridge."
    return [describe_bridge(*entry) for entry in ordered] + [last]


def compare_inspections(first, second):
    """Compare observed follow-up needs using relevant authentic RAG context."""
    if first["inspection_id"] == second["inspection_id"]:
        raise ValueError("Select two distinct inspection reports.")
    if first.get("image_sha256") and first["image_sha256"] == second.get("image_sha256"):
        raise ValueError("Select reports from two distinct images.")
    result = {"status": "review_required", "higher_review_priority": None, "inspections": [],
              "human_inspector_review_required": True}
    positions = {}
    for report in (first, second):
        observation = report["vision"]["observation"]
        severity = report["visual_severity"]
        relevant = [
            reference
            for reference in report.get("retrieved_engineering_references", ())
            if (reference.get("provenance") == "authentic" and reference.get("source") and reference.get("locator")
                and reference.get("excerpt") and set(reference.get("damage_types", ())).intersection(observation["damage_types"]))
        ]
        for reference in relevant:
            topic = reference.get("review_topic")
            position = reference.get("review_position")
            if topic and position:
                positions.setdefault(topic.strip().casefold(), set()).add(position.strip().casefold())
        explicit_extent = report.get("visual_extent")
        uncertainty = observation.get("uncertainty_reason")
        scopes = uncertainty_scopes(uncertainty)
        if uncertainty and (not scopes or scopes.keys() & {"identity", "extent", "image_quality"}):
            explicit_extent = "Uncertain"
        result["inspections"].append({
            "inspection_id": report["inspection_id"], "level": severity["level"], "run_kind": report["run_kind"],
            "image_filename": (report.get("image") or {}).get("filename"),
            "visual_rationale": severity["justification"], "damage_types": observation["damage_types"],
            "bridge_component": observation.get("bridge_component"), "damage_location": observation.get("damage_location"),
            "visual_extent": explicit_extent if explicit_extent in {"Localized", "Distributed", "Widespread", "Uncertain"}
            else visual_extent(observation.get("visible_evidence")),
            "visible_evidence": observation.get("visible_evidence"), "uncertainty_reason": uncertainty,
            "limitations": report.get("limitations", ()), "reference_status": report.get("reference_status", "not_configured"),
            "citations": [{key: reference.get(key) for key in ("title", "source", "locator", "excerpt", "source_url")}
                          for reference in relevant],
        })
        if report.get("target_review"):
            result["inspections"][-1]["target_review"] = report["target_review"]
    left, right = result["inspections"]
    if any(report.get("run_kind") != "model" for report in (first, second)):
        result["reason"] = "A synthetic demonstration report is selected. Use two real image inspections for a maintenance recommendation."
    elif (any(len(values) > 1 for values in positions.values())
          or any((report.get("reasoning") or {}).get("status") == "conflicting_context" for report in (first, second))):
        result["reason"] = "An engineer must resolve conflicting retrieved guidance."
    elif any(item["level"] not in ORDER for item in (left, right)):
        result["reason"] = "At least one visual severity is uncertain. Review its image and limitations before assigning priority."
    elif any(incomplete_review(item) for item in (left, right)):
        result["reason"] = "The individual findings or visibility do not support the saved overall grade. Request engineer review."
    elif any(not item["citations"] for item in (left, right)):
        result["reason"] = "Relevant engineering evidence was unavailable for at least one inspection."
    elif left["level"] == right["level"]:
        result["status"] = "tie"
        result["reason"] = f"Both reports have a {left['level']} provisional visual grade. Review the cited evidence and site context before scheduling work."
    else:
        higher = max((left, right), key=lambda item: ORDER[item["level"]])
        lower = right if higher is left else left
        side = "A" if higher is left else "B"
        result.update(status="suggested", higher_review_priority=higher["inspection_id"],
                      reason=f"Inspection {side} has a {higher['level']} provisional visual grade versus {lower['level']}. "
                      "Review it first and confirm how the cited engineering context applies to both findings.")
    result["explanation"] = explain(result, (first, second))
    return result
