"""Deterministic educational photo-screening index for BridgeInspect.

The index counts distinct supported target categories. It does not estimate
physical damage extent, structural condition, urgency, or remaining capacity.
"""
from collections.abc import Mapping

VERSION = "visual_category_count_v1"
LABELS = {
    "crack": "cracking",
    "corrosion": "corrosion",
    "spalling": "concrete spalling",
    "exposed_reinforcement": "exposed reinforcement",
}
SCOPE = "Educational photo-screening index; not a structural condition or maintenance urgency rating."


def _names(labels):
    return ", ".join(LABELS[k] for k in labels)


def score_photo(report):
    """Accept an existing saved model report, without modifying it."""
    if not isinstance(report, Mapping):
        raise ValueError("Expected an inspection report.")
    review = report.get("target_review")
    if not isinstance(review, Mapping):
        raise ValueError("Model inspection report has not completed.")
    predictions = review.get("predictions")
    findings = review.get("findings")
    if not isinstance(predictions, Mapping) or not isinstance(findings, list):
        raise ValueError("Incomplete damage screening response.")
    if set(LABELS) - set(predictions):
        raise ValueError("Missing target decisions.")
    if any(predictions[k] not in ("yes", "no", "uncertain") for k in LABELS):
        raise ValueError("Invalid target decision.")
    observed = {f.get("damage_type") for f in findings if isinstance(f, Mapping)}
    supported = [k for k in LABELS if k in observed and predictions[k] == "yes"]
    candidates = [k for k in LABELS if predictions[k] == "yes" and k not in supported]
    count = len(supported)
    level = ("No supported indicators" if count == 0 else
             "Low" if count == 1 else "Moderate" if count == 2 else "High")
    sources = []
    seen = set()
    for ref in report.get("retrieved_engineering_references") or []:
        if not isinstance(ref, Mapping):
            continue
        tags = ref.get("damage_types")
        if not isinstance(tags, list):
            continue
        matched = [k for k in supported if k in tags]
        url = ref.get("source_url") or ref.get("source")
        locator = ref.get("locator")
        if (not matched or ref.get("provenance") != "authentic" or
            not isinstance(url, str) or
            not url.startswith("https://www.fhwa.dot.gov/") or not locator):
            continue
        key = (url, str(locator))
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "title": ref.get("title"),
            "locator": locator,
            "url": url,
            "excerpt": ref.get("excerpt"),
            "damage_types": matched,
        })
    return {
        "count": count, "score": count * 25, "screening_level": level,
        "supported": supported, "additional_candidates": candidates,
        "references": sources,
    }


def compare_photos(report_a, report_b):
    """Produce a pairwise photo-screening order and exactly three sentences."""
    a, b = score_photo(report_a), score_photo(report_b)
    def line(label, item):
        description = (_names(item["supported"]) if item["count"]
                       else "no supported target damage indicators")
        return (f"Photo {label} shows {description} "
                f"(screening score {item['score']}/100).")
    if a["count"] == b["count"]:
        priority = "EQUAL"
        reason = ("Both photographs have the same supported category count, "
                  "so their photo-screening scores are equal.")
    else:
        priority = "A_FIRST" if a["count"] > b["count"] else "B_FIRST"
        winner, other = ("A", "B") if priority == "A_FIRST" else ("B", "A")
        reason = (f"Photo {winner} has the higher photo-screening score because "
                  f"it has more supported damage categories than Photo {other}.")
    return {
        "method": VERSION, "scope": SCOPE, "A": a, "B": b,
        "priority": priority,
        "explanation": [line("A", a), line("B", b), reason],
    }
