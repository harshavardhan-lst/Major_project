"""Render a summary-first download from the saved JSON without changing the snapshot."""

import re
from urllib.parse import quote, urlsplit

from .inspection import _dimensions, _text, render_review_markdown


def _link(value):
    try:
        target = urlsplit(value or "")
        if target.scheme in ("http", "https") and target.hostname and target.username is None and target.password is None:
            escaped = quote(value, safe=":/?#[]@!$&'*+,;=%~")
            return f"[Open source](<{escaped}>)"
    except ValueError:
        pass
    return None


def _verbatim(value):
    fence = "~" * max(3, max((len(run) for run in re.findall(r"~+", value)), default=0) + 1)
    return [fence, value, fence]


def render_presentation_export(report: dict, review: dict) -> str:
    image = report["image"]
    observation = report["vision"]["observation"]
    severity = report["visual_severity"]
    reasoning = report["reasoning"]
    references = report["retrieved_engineering_references"]
    concerns = report["inspection_concerns"]
    attempts = report["vision"]["attempts"]
    lines = ["# Draft bridge image inspection", ""]
    if report["run_kind"] == "synthetic":
        lines.extend(["> **SYNTHETIC DEMONSTRATION — mocked output on a generated test image.**", ""])
    if report["reference_status"] in ("unavailable", "not_configured"):
        lines.extend(["> Engineering references unavailable. This draft contains no retrieved engineering references.", ""])
    lines.extend([
        "**Human inspector review required.** Visual severity describes the photographed area. "
        "Assess structural safety and maintenance priority through engineering review.",
        "", "## Inspection summary", "",
        f"- Inspection ID — {_text(report['inspection_id'])}",
        f"- Inspection time (UTC) — {_text(report['inspected_at_utc'])}",
        f"- Inference mode and provenance — {_text(report['inference_mode'])} · {_text(report['inference_provenance'])}",
        f"- Structural component — {_text(observation['bridge_component'])}",
        f"- Damage types — {_text(', '.join(observation['damage_types']))}",
        f"- Visual severity — {_text(severity['level'])}",
        f"- Key findings — {_text(observation['visible_evidence'] or severity['justification'])}",
        f"- Suggested inspection follow-up — {_text(report['suggested_inspection_follow_up'])}",
    ])
    if observation["uncertainty_reason"]:
        lines.append(f"- Observation uncertainty — {_text(observation['uncertainty_reason'])}")
    lines.extend([
        render_review_markdown(review["status"], review["notes"], review["updated_at_utc"]),
        "## Detailed observations", "",
        f"- Damage location — {_text(observation['damage_location'])}",
        f"- Validation — {_text(observation['response_status'])}",
        *(f"- Inspection concern — {_text(concern)}" for concern in concerns),
        "", "## Severity assessment and rubric", "",
        _text(severity["justification"]), "",
        f"- Supporting visible evidence — {_text(severity['supporting_visible_evidence'])}",
        f"- Rubric — {_text(severity['rubric_version'])}",
        f"- Rules applied — {_text(', '.join(severity['rules_fired']))}",
        "", "## Engineering references", "",
        f"- Retrieval status — {_text(report['reference_status'])}",
    ])
    for reference in references:
        lines.extend([
            "", f"### {_text(reference['title'])}", "",
            f"- Source and section — {_text(reference['source_id'])} · {_text(reference['locator'])}",
            f"- Attribution — {_text(reference['author'])} · {_text(str(reference['year']) if reference['year'] is not None else None)}",
            f"- Category and provenance — {_text(reference['category'])} · {_text(reference['provenance'])}",
            f"- Catalog excerpt — {_text(reference['excerpt'])}",
        ])
        if url := _link(reference["source_url"]) or _link(reference["source"]):
            lines.append(f"- {url}")
        if reference["source"]:
            lines.append(f"- Source reference — {_text(reference['source'])}")
        if reference["similarity_score"] is not None:
            lines.append(f"- Retrieval similarity — {reference['similarity_score']}")
        for label in ("damage_types", "review_topic", "review_position"):
            value = reference[label]
            if value:
                lines.append(f"- {label.replace('_', ' ').capitalize()} — {_text(', '.join(value) if isinstance(value, list) else value)}")
    lines.extend(["", "## Evidence-grounded reasoning", ""])
    if reasoning:
        lines.extend([f"- Reasoning status — {_text(reasoning['status'])}", _text(reasoning["explanation"])])
        for link in reasoning["links"]:
            lines.append(f"- {_text(link['source_id'])} · {_text(link['locator'])} · {_text(link['category'])} "
                         f"— {_text(link['relationship'])} · {_text(', '.join(link['shared_damage_types']))}")
    else:
        lines.append("No reasoning recorded.")
    lines.extend(["", "## Uncertainty and limitations", "",
                  *(f"- {_text(item)}" for item in dict.fromkeys((*report["limitations"], *(reasoning or {}).get("cautions", [])))),
                  "", "## Model provenance and technical trace", "",
                  f"- Report schema — {report['schema_version']}",
                  f"- Run kind — {_text(report['run_kind'])}",
                  f"- Image — {_text(image['filename'])}",
                  f"- Image dimensions — {_dimensions(image['oriented_dimensions'])} original, "
                  f"{_dimensions(image['processed_dimensions'])} processed ({_text(image['color_mode'])})",
                  f"- Model — {_text(report['model']['name'])}",
                  f"- Revision — {_text(report['model']['revision'])}"])
    for index, attempt in enumerate(attempts, 1):
        lines.extend(["", f"### Attempt {index} · {_text(attempt['prompt_variant'])}", "",
                      f"- Status — {_text(attempt['status'])}"])
        if attempt["validation_reason"]:
            lines.append(f"- Validation reason — {_text(attempt['validation_reason'])}")
        if attempt["raw_response"]:
            lines.extend(["", *_verbatim(attempt["raw_response"])])
    raw = observation["raw_model_response"]
    if raw and all(raw != attempt["raw_response"] for attempt in attempts):
        lines.extend(["", "### Raw observation response", "", *_verbatim(raw)])
    return "\n".join(lines) + "\n"
