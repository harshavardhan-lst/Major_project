"""Preliminary photo-review order. Never writes a grade or a reviewer observation."""
from .bvdi import EFFECT, EXTENT, GRADES, LABELS, interval, names
from .retrieval.scope import PROTOCOLS, applicable
from .vision.refined import evidence_by_damage, uncertainty_scopes

CHECK = {
    "crack": "Trace the line on the element and check its direction and opening in the field",
    "spalling": "Map each patch of missing concrete on the affected face",
    "exposed_reinforcement": "Record exposed bars separately from the missing concrete",
    "corrosion": "Check the steel surface for pitting and coating damage",
}
PLAIN = dict(crack="cracks", corrosion="rust", spalling="missing concrete",
             exposed_reinforcement="exposed steel bars")


def join(items):
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


def consolidate(report, retrieval, diagnostic):
    """Read only screened per-class fields. Do not mine raw text for measurements."""
    obs, target = report.vision.observation, report.target_review
    try:
        cues = evidence_by_damage(obs)
    except ValueError:
        cues = {}
    component = obs.bridge_component
    rows = []
    unresolved = set(target.unresolved_damage_types or ()) if target else set()
    predictions = target.predictions if target else {}
    notes = (target.screening_notes or {}) if target else {}
    findings = {f.damage_type: f for f in target.findings} if target else {}
    for label in LABELS:
        f = findings.get(label)
        positive = predictions.get(label) == "yes"
        supported = bool(positive and f and label in obs.damage_types and cues.get(label)
                         and obs.response_status == "parsed"
                         and label not in unresolved and label not in notes)
        if not supported and (positive or predictions.get(label) == "uncertain" or label in obs.damage_types):
            unresolved.add(label)
        layer = (diagnostic or {}).get("classes", {}).get(label, {})
        if label not in unresolved and not supported and not layer.get("pixels"):
            continue
        attr = f.visual_attributes if supported else None
        conflict = bool(f and any("conflict" in rule or "mixed_damage" in rule
                                  for rule in f.visual_severity.rules_fired))
        usable = bool(attr and attr.evidence and not attr.incomplete_description and not conflict
                      and target.view_quality == "clear")
        extent = attr.extent if usable and attr.extent in EXTENT and f.visual_extent.lower() == attr.extent else None
        effect = attr.appearance if usable and attr.appearance in EFFECT else None
        location = f.damage_location if supported and not conflict else None
        note = notes.get(label)
        if attr and attr.incomplete_description:
            note = "The focused description was incomplete. Check the position, spread and material change."
            # Older saved reports could copy a clipped reply's location into
            # the finding. Keep its cue visible without pre-filling that site.
            if location == attr.location:
                location = None
        rows.append(dict(damage=label, screened=supported, detector=predictions.get(label),
                         cue=cues.get(label) if supported else None, conflict=conflict, note=note,
                         region=("detector + mask" if layer.get("supported") else "mask only")
                         if layer.get("pixels") else None,
                         location=location,
                         extent=extent, effect=effect, attribute_evidence=attr.evidence if attr else None,
                         features=list(attr.physical_observations) if attr else []))
    links = []
    for r in retrieval.references:
        if (retrieval.status != "retrieved" or r.source_id not in PROTOCOLS or r.category != "guideline"
                or r.provenance != "authentic" or not r.excerpt or not r.source_url
                or not r.locator.startswith(PROTOCOLS[r.source_id][0]) or not applicable(r.source_id, component)):
            continue
        for item in rows:
            label = item["damage"]
            if not item["screened"] or label not in r.damage_types:
                continue
            check = CHECK[label]
            if r.source_id == "fhwa-ltbp-deck-spalls":
                check = "Record the deck location and describe the affected patch"
            if (label == "exposed_reinforcement" and r.source_id == "fhwa-ltbp-structural-concrete-spalls"
                    and any(row["screened"] and row["damage"] == "corrosion" for row in rows)):
                check = ("Verify whether the rust indication is on these bars and check for metal loss "
                         "in the field if applicable (§ 3.5.5)")
            links.append(dict(damage=label, source_id=r.source_id, locator=r.locator, url=r.source_url,
                              title=r.title, excerpt=r.excerpt, check=check))
    return dict(component=component, view=target.view_quality if target else None, rows=rows,
                unresolved=sorted(unresolved & LABELS.keys()), guidance=links, uncertainty=obs.uncertainty_reason,
                model_ready=bool(target and obs.response_status == "parsed" and not unresolved
                                 and target.view_quality == "clear" and set(predictions) == set(LABELS)
                                 and all(x in ("yes", "no") for x in predictions.values())
                                 and set(findings) == set(obs.damage_types)
                                 and (not obs.uncertainty_reason or
                                      set(uncertainty_scopes(obs.uncertainty_reason)) == {"extent"})))


def summarize(side, card, reviewed):
    if reviewed:
        labels = [f["damage"] for f in reviewed["findings"]
                  if f["confirmed"] and f["presence"] == "present" and not f["contradictory"]
                  and "resolution of conflicting observations" not in f["missing"]]
        intro = "the reviewer reported"
    else:
        labels = [r["damage"] for r in card["rows"] if r["screened"]]
        intro = "the photo suggests"
    if not labels:
        return f"Bridge {side} lacks a clear finding to compare."
    description = join(list(dict.fromkeys(PLAIN[k] for k in labels)))
    if reviewed and reviewed["complete"]:
        return f"On Bridge {side}, {intro} {description} with a {reviewed['grade'].lower()} provisional grade."
    if not reviewed and card["unresolved"]:
        return f"On Bridge {side}, {intro} {description} but other signs need checking."
    checks = {x["damage"] for x in card["guidance"] if x["damage"] in labels}
    if "exposed_reinforcement" in checks and "spalling" in checks:
        relevance = "map the bare bars and concrete loss separately"
    elif "crack" in checks:
        relevance = "trace their path on the surface" if len(labels) == 1 else "trace the crack path"
    elif "spalling" in checks:
        relevance = "check the location of each patch"
    elif "corrosion" in checks:
        relevance = "check the metal for pitting"
    elif "exposed_reinforcement" in checks:
        relevance = "record where the bars are visible"
    else:
        relevance = "check how much of the surface is affected"
    return f"On Bridge {side}, {intro} {description}, so {relevance}."


def deciding_feature(card, review, lower):
    """Identify a single supported reason for the winning lower bound."""
    rows = review["findings"] if review else card["rows"]
    for row in rows:
        if review:
            if row["presence"] != "present":
                continue
            e, t = row["extent"], row["effect"]
        else:
            if not row["screened"]:
                continue
            e = EXTENT.index(row["extent"]) + 1 if row["extent"] else None
            t = EFFECT.index(row["effect"]) + 1 if row["effect"] else None
        if interval(e, t)[0] != lower:
            continue
        if lower == 3:
            return "widespread damage and marked material changes occur together"
        if e in (2, 3):
            return "the damage extends beyond a single area"
        return "the material shows marked deterioration"
    raise ValueError("No governing evidence for the comparison")


def bounds_for(card, review, draft):
    """Only extent/effect may be unknown in a relative comparison."""
    if review:
        if review["visibility"] != "adequate":
            return None, "a clearer view"
        if review["unreviewed"] or any(not f["confirmed"] or f["presence"] == "unresolved"
                                       for f in review["findings"]):
            return None, "confirmation of the possible damage"
        if any("resolution of conflicting observations" in f["missing"] for f in review["findings"]):
            return None, "resolution of conflicting observations"
        findings = [f for f in review["findings"] if f["presence"] == "present"]
        if any("location" in f["missing"] for f in findings):
            return None, "the location of each affected area"
        bounds = [interval(f["extent"], f["effect"]) for f in findings]
    else:
        if card["view"] != "clear":
            return None, "a clearer view of the affected surface"
        if card["unresolved"]:
            return None, "a check for " + join([PLAIN[k] for k in card["unresolved"]])
        if not card["model_ready"] or any(r["conflict"] for r in card["rows"]):
            return None, "an independent check of the visual evidence"
        if draft.visibility != "unknown" or any(f.presence != "unresolved" or f.confirmed or
                f.contradictory or f.location or f.extent or f.effect for f in draft.findings):
            return None, "confirmation of the edited observations"
        findings = [r for r in card["rows"] if r["screened"]]
        if set(f.damage for f in draft.findings) != {r["damage"] for r in findings}:
            return None, "review of all possible findings"
        if any(not r["location"] for r in findings):
            return None, "the location of each affected area"
        bounds = [interval(EXTENT.index(r["extent"])+1 if r["extent"] else None,
                           EFFECT.index(r["effect"])+1 if r["effect"] else None) for r in findings]
    if not bounds:
        return None, "a supported visible finding"
    linked = {ref["damage"] for ref in card["guidance"]}
    if any(f["damage"] not in linked for f in findings):
        return None, "matching guidance for " + join(list(dict.fromkeys(
            PLAIN[f["damage"]] for f in findings if f["damage"] not in linked
        ))) + " on this component"
    return tuple(max(values) for values in zip(*bounds)), None


def preliminary(reports, retrievals, masks, inputs, bvdi):
    cards, lines, issues, bounds = [], [], {}, []
    positions = {}
    conflict = False
    for side, report, retrieval, mask, photo, draft in zip(
            "AB", reports, retrievals, masks, bvdi["photos"], inputs.photos, strict=True):
        card = consolidate(report, retrieval, mask)
        cards.append(card)
        reviewed = photo if inputs.confirmed else None
        lines.append(summarize(side, card, reviewed))
        pair, gap = bounds_for(card, reviewed, draft)
        if gap:
            issues.setdefault(gap, []).append(side)
        bounds.append(pair)
        card["range"] = names(pair)
        card["gap"] = gap
        conflict |= bool(report.reasoning and report.reasoning.status == "conflicting_context")
        for ref in retrieval.references:
            if ref.review_topic and ref.review_position:
                positions.setdefault(ref.review_topic, set()).add(ref.review_position)
    a, b = bounds
    outcome = "INSUFFICIENT"
    if conflict or any(len(x) > 1 for x in positions.values()):
        reason = "Conflicting guidance must be resolved before either bridge can be put first."
    elif len(issues) == 2:
        reason = f"Before ranking, Bridge A needs {cards[0]['gap']} and Bridge B needs {cards[1]['gap']}."
    elif issues:
        gap, sides = next(iter(issues.items()))
        subject = "both bridges need" if len(sides) == 2 else f"Bridge {sides[0]} needs"
        reason = f"To set an inspection order, {subject} {gap}."
    elif not inputs.comparable:
        reason = "Check whether both views show comparable surfaces before setting an inspection order."
    elif a[0] > b[1] or b[0] > a[1]:
        side = "A" if a[0] > b[1] else "B"
        outcome = side + "_FIRST"
        i = 0 if side == "A" else 1
        feature = deciding_feature(cards[i], bvdi["photos"][i] if inputs.confirmed else None, bounds[i][0])
        reason = (f"Consider Bridge {side} first because {feature} there and the other bridge "
                  f"rates at most {GRADES[bounds[1-i][1]-1].lower()}.")
    elif all(p["complete"] for p in bvdi["photos"]) and a == b and a[0] == a[1]:
        outcome = "EQUAL"
        reason = "Neither comes first because both have the same reviewed visual grade."
    else:
        reason = "The possible grades overlap, so check the missing spread or material details before ranking."
        for card, photo in zip(cards, bvdi["photos"], strict=True):
            if inputs.confirmed:
                rows = [r for r in photo["findings"] if r["presence"] == "present"]
            else:
                rows = [r for r in card["rows"] if r["screened"]]
            # Ask only for an unresolved input on a potentially governing finding.
            for r in rows:
                e, t = r["extent"], r["effect"]
                if not inputs.confirmed:
                    e = EXTENT.index(e)+1 if e else None
                    t = EFFECT.index(t)+1 if t else None
                lower, upper = interval(e, t)
                if lower < upper and upper > GRADES.index(card["range"][0])+1:
                    field = "spread" if not e else "material change"
                    card["gap"] = f"check {field} for {PLAIN[r['damage']]}"
                    break
        if not any(c["gap"] for c in cards):
            reason = "The ranges coincide, so verify the outstanding observations before treating the bridges as comparable."
    return dict(version="relative-ci-1", basis="engineer" if inputs.confirmed else "screened_model",
                outcome=outcome, explanation=lines + [reason], cards=cards, approval_required=True)
