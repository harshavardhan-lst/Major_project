"""Controlled material and geometry relations for the four target findings."""

import re

from experiments.phase14d.evidence import enum, object_schema, strict_object
from experiments.phase14e.fusion import ALTERNATIVE, HEDGE, LIMIT, OUTSIDE, explicit_negative, has

VOCABULARY = {
    "concrete": "concrete cement mortar",
    "surface": "surface slab wall column pier pillar deck soffit face pavement masonry asphalt concrete cement beam girder",
    "split": "crack cracks cracked fracture fractures fractured fissure fissures split splits separation discontinuity",
    "trace": "vertical horizontal diagonal branching branched branches jagged irregular hairline linear zigzag running traverses extends",
    "loss": "removed removal missing lost loss detached detachment chipped chipping broken broke crumbled crumbling separated flaked",
    "boundary": "rough jagged ragged recess cavity void uneven irregular stepped gap aggregate interior recessed",
    "metal": "iron steel metal metallic bar bars rod rods rebar rebars reinforcement rail railing bolt bolts plate plates pipe",
    "oxide": "rust rusty rusted rusting oxidation oxidized oxidised oxide pitted pitting pits corroded corrosion",
    "bar": "bar bars rod rods rebar rebars reinforcement",
    "rebar": "rebar rebars reinforcing reinforcement",
    "emerges": "protruding protrudes protrude emerging emerges emerge embedded exposed exposing revealed revealing uncovered visible showing extends extending sticks sticking",
    "anchor": "surface edge edges corner base middle center centre lower upper top bottom beneath along around near inside within from face",
    "external_hardware": "rail railing bolt bolts fastener fixture hardware conduit pipe cable drain fencing bracket",
}
VOCABULARY = {key: frozenset(values.split()) for key, values in VOCABULARY.items()}
POSITIVE_FEATURE = {"crack": "surface_discontinuity", "spalling": "missing_or_detached_concrete",
                    "exposed_reinforcement": "metal_emerging_from_concrete", "corrosion": "oxidation_on_metal"}
ALTERNATIVE_FEATURE = {"crack": "joint_or_mark_only", "spalling": "intact_cover_or_line_only",
                       "exposed_reinforcement": "external_hardware_only", "corrosion": "stain_on_nonmetal_only"}
PHYSICAL_QUESTION = {
    "crack": "a branching, open or irregular fracture trace in the solid surface versus a joint, shadow or mark",
    "spalling": "concrete cover visibly missing or detached with a rough boundary, recess or exposed aggregate versus an intact surface with a line",
    "exposed_reinforcement": "a metal bar emerging from or embedded in exposed concrete versus attached exterior hardware",
    "corrosion": "rust or oxide physically on a named metal object versus a rust-colored deposit on concrete alone",
}


def positions(words, concept):
    return [i for i, token in enumerate(words) if token in VOCABULARY[concept]]


def linked(left, right, distance):
    return any(abs(a - b) <= distance for a in left for b in right)


def read_observation(label, cue):
    """Return traceable physical features independently of any detector or JSON feature choice."""
    cue = cue or ""
    result = {"status": "no_indication", "features": [], "cue": cue or None}
    if not cue:
        return result
    if len(cue) > 150 or has(OUTSIDE, cue) or re.search(r"[|=\r\n]", cue):
        return result | {"status": "unsupported_assertion"}
    if has(LIMIT, cue):
        return result | {"status": "insufficient_visibility"}
    if explicit_negative(label, cue) and not has(HEDGE, cue):
        return result | {"status": "negative_observation"}
    if has(HEDGE, cue) or re.search(r"\b(?:or|possibly)\s+(?:a\s+)?(?:stain|shadow|joint|bolt|seam)\b", cue, re.I):
        return result | {"status": "unsupported_assertion"}

    for clause in re.split(r"[.;]", cue.casefold()):
        words = re.findall(r"[a-z]+", clause)
        P = {name: positions(words, name) for name in VOCABULARY}
        features = []
        if label == "crack" and not has(ALTERNATIVE[label], clause):
            if linked(P["split"], P["surface"], 14) and linked(P["split"], P["trace"], 10):
                features = ["surface_discontinuity", "anchored_fracture_trace"]
        elif label == "spalling":
            separation = [i for i, word in enumerate(words[:-1]) if word in {"break", "breaking", "broke"}
                          and words[i + 1] in {"away", "off"}]
            loss = [i for i in P["loss"] + separation if linked([i], P["concrete"], 7)
                    and not set(words[max(0, i - 3):i]) & {"not", "never", "without", "no"}]
            if loss and (linked(loss, P["boundary"], 13) or linked(loss, P["bar"], 12) and P["emerges"]):
                features = ["missing_or_detached_concrete", "material_loss_boundary_or_exposure"]
        elif label == "corrosion":
            # A nearby steel object does not turn a stain on concrete into metal oxidation.
            on_nonmetal = has(ALTERNATIVE[label], clause) or re.search(r"\b(?:rust\w*|oxid\w*)[^,]{0,24}\bon (?:the )?(?:concrete|masonry|wall)\b", clause)
            attached = [(metal, oxide) for metal in P["metal"] for oxide in P["oxide"]
                        if abs(metal - oxide) <= 7 and not any(min(metal, oxide) < wrong < max(metal, oxide) for wrong in P["concrete"])]
            if attached and not on_nonmetal:
                named_substrate = any(words[metal] not in {"metal", "metallic", "steel", "iron"} for metal, _ in attached)
                if named_substrate or P["anchor"] or P["boundary"]:
                    features = ["oxidation_on_metal", "visible_metal_substrate"]
        elif label == "exposed_reinforcement" and not P["external_hardware"]:
            emerged_from_concrete = any(linked([i], P["bar"], 6) and linked([i], P["concrete"], 7)
                                        for i in P["emerges"] if words[i] not in {"visible", "showing"})
            if emerged_from_concrete and (P["metal"] or P["rebar"]):
                features = ["visible_metal_bar", "metal_emerging_from_concrete"]
        if features:
            return result | {"status": "positive_visual_support", "features": features}
    if has(ALTERNATIVE[label], cue):
        return result | {"status": "contradictory_visual_evidence"}
    return result | {"status": "unsupported_assertion"}


def clarification_schema(labels):
    return object_schema({label: object_schema({
        "feature": enum((POSITIVE_FEATURE[label], ALTERNATIVE_FEATURE[label], "outside_view", "uncertain")),
        "cue": {"anyOf": [{"type": "string", "maxLength": 100}, {"type": "null"}]},
    }) for label in labels})


def clarification_prompt(labels, cropped):
    checks = "; ".join(f"{label}: {PHYSICAL_QUESTION[label]}" for label in labels)
    return (f"Review this {'region' if cropped else 'full photo'}. Check {checks}. "
            "Choose a physical feature only if visible. Name its material and actual shape or attachment in cue. "
            "Use outside_view or uncertain where needed. Avoid damage labels alone, dimensions, and severity.")


def parse_clarification(raw, labels):
    schema = clarification_schema(labels)["properties"]
    result = strict_object(raw, schema)
    for label, item in result.items():
        if (not isinstance(item, dict) or item.keys() != {"feature", "cue"}
                or item["feature"] not in schema[label]["properties"]["feature"]["enum"]
                or item["cue"] is not None and (not isinstance(item["cue"], str) or len(item["cue"]) > 100)):
            raise ValueError(f"Invalid physical observation for {label}.")
    return result


def examine_clarification(label, item):
    if item is None:
        return {"status": "not_checked", "features": [], "cue": None}
    feature = item["feature"]
    observed = read_observation(label, item.get("cue"))
    status = observed["status"]
    if feature in ("outside_view", "uncertain"):
        picked = "insufficient_visibility" if feature == "outside_view" else "crop_uncertainty"
    elif feature == POSITIVE_FEATURE[label] and status == "positive_visual_support":
        picked = status
    elif feature == ALTERNATIVE_FEATURE[label] and status in ("contradictory_visual_evidence", "negative_observation"):
        picked = "contradictory_visual_evidence"
    elif (feature == ALTERNATIVE_FEATURE[label] and status == "positive_visual_support"
          or feature == POSITIVE_FEATURE[label] and status in ("contradictory_visual_evidence", "negative_observation")):
        picked = "contradictory_structured_response"
    else:
        picked = "unsupported_assertion"
    return observed | {"status": picked, "feature_choice": feature}


def decide(label, detector, survey, clarified):
    mark = survey[label]
    whole = read_observation(label, mark["cue"] if mark else None)
    local = examine_clarification(label, clarified)
    positive = "positive_visual_support"
    contrary = ("negative_observation", "contradictory_visual_evidence")
    full_status, local_status = whole["status"], local["status"]
    cue = None

    if ((full_status == positive and local_status in contrary) or (local_status == positive and full_status in contrary)
            or local_status == "contradictory_structured_response"):
        state, reason = "Uncertain", "Physical observations or their structured fields disagree."
    elif detector == "yes" and (full_status == positive or local_status == positive):
        state, reason = "Supported", "A detector candidate has an independently described physical feature."
        cue = whole["cue"] if full_status == positive else local["cue"]
    elif detector != "yes" and (full_status == positive or local_status == positive):
        state, reason = "Uncertain", "Independent visual evidence and the detector disagree."
    elif full_status in contrary or local_status in contrary:
        state, reason = "Rejected", "The physical description indicates absence or an alternative."
    elif detector == "no" and full_status == "no_indication" and survey["view"] == "clear" and not survey["ambiguous"]:
        state, reason = "Rejected", "No target indication in the clear-view survey or detector."
    else:
        state, reason = "Uncertain", "The available views did not establish the required physical feature."
    decision = "yes" if state == "Supported" else (
        "no" if state == "Rejected" and detector == "no" and survey["view"] == "clear" and not survey["ambiguous"] else "uncertain"
    )
    return {"state": state, "decision": decision, "reason": reason, "detector": detector, "evidence": cue,
            "full_image": whole | {"region": mark["region"] if mark else None}, "clarification": local}
