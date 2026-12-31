"""Preliminary photo-review order. Never writes a grade or a reviewer observation."""
import json
import re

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


def display_cue(cue):
    """Do not present inferred causes or a visibly truncated reply as field evidence."""
    if not cue:
        return None
    if re.search(r"\b(?:and|or|with|the|a|an|of|to|in|on)(?:\s+[a-z]\d*)?[. ]*$", cue, re.I):
        return None
    visual = re.split(r",\s*(?:indicating|suggesting|implying|caused by|due to)\b", cue, flags=re.I)[0]
    if re.search(r"\b(?:stress|capacity|structural|unsafe|safe|collapse|failure|imminent|load-bearing)\b", visual, re.I):
        return None
    return visual.strip()


def reported_zone(cue):
    """Quoted position only. Never used as a measured extent or a confirmed location."""
    zones = re.findall(
        r"\b(?:upper|lower|middle|central|top|bottom|left|right|centre|center|base)"
        r"(?: (?:left|right|section|portion|side|edge|corner))? of (?:the |a )?"
        r"(?:pillar|column|pier|beam|girder|deck|wall|abutment|surface|image|frame)\b",
        cue or "", re.I)
    return zones[0] if len(set(z.lower() for z in zones)) == 1 else None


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
        if label not in unresolved and label not in notes and not supported and not layer.get("pixels"):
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
        peak = (layer.get("peak") or {}).get("region") if layer.get("supported") else None
        raw = cues.get(label) if supported else None
        visual = display_cue(raw)
        if raw and not visual:
            note = (note or "") + " Incomplete or interpretive model wording withheld. Verify visually."
        rows.append(dict(damage=label, candidate_zone=peak, display_cue=visual, screened=supported, detector=predictions.get(label),
                         cue=cues.get(label) if supported else None, conflict=conflict, note=note,
                         region=("detector + mask" if layer.get("supported") else "mask only")
                         if layer.get("pixels") else None,
                         reported_zone=reported_zone(visual) if supported and not conflict else None,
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
    # Follow the evidence rows, even when the catalog uses a different source order.
    links.sort(key=lambda ref: tuple(LABELS).index(ref["damage"]))
    scopes = set(uncertainty_scopes(obs.uncertainty_reason))
    allowed = {"extent", "identity"} if unresolved else {"extent"}
    return dict(component=component, view=target.view_quality if target else None, rows=rows,
                unresolved=sorted(unresolved & LABELS.keys()), guidance=links, uncertainty=obs.uncertainty_reason,
                model_ready=bool(target and obs.response_status == "parsed"
                                 and target.view_quality == "clear" and set(predictions) == set(LABELS)
                                 and all(x in ("yes", "no", "uncertain") for x in predictions.values())
                                 and set(findings) == set(obs.damage_types)
                                 and (not obs.uncertainty_reason or (scopes and scopes <= allowed))))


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
        # A detector or mask alone is not a visual assessment of that class.
        documented = {r["damage"] for r in card["rows"] if r["note"]}
        if not documented.issuperset(card["unresolved"]):
            return f"On Bridge {side}, {intro} {description} but other signs need checking."
        pending = join([PLAIN[k] for k in card["unresolved"]])
        return f"On Bridge {side}, {intro} {description} but the evidence for {pending} is inconclusive."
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
    """Only supported rows set the floor. Possible additional damage can raise the ceiling."""
    if review:
        if review["visibility"] != "adequate":
            return None, "a clearer view"
        if review["unreviewed"] or any(not f["confirmed"] for f in review["findings"]):
            return None, "confirmation of the possible damage"
        if any("resolution of conflicting observations" in f["missing"] for f in review["findings"]):
            return None, "resolution of conflicting observations"
        findings = [f for f in review["findings"] if f["presence"] == "present"]
        pending = {f["damage"] for f in review["findings"] if f["presence"] == "unresolved"}
        if any("location" in f["missing"] for f in findings):
            return None, "the location of each affected area"
        bounds = [interval(f["extent"], f["effect"]) for f in findings]
    else:
        if card["view"] != "clear":
            return None, "a clearer view of the affected surface"
        pending = set(card["unresolved"])
        if pending and not any(r["screened"] for r in card["rows"]):
            return None, "a check for " + join([PLAIN[k] for k in sorted(pending)])
        if not card["model_ready"] or any(r["conflict"] for r in card["rows"]):
            return None, "an independent check of the visual evidence"
        if draft.visibility != "unknown" or any(f.presence != "unresolved" or f.confirmed or
                f.contradictory or f.location or f.extent or f.effect for f in draft.findings):
            return None, "confirmation of the edited observations"
        findings = [r for r in card["rows"] if r["screened"]]
        if set(f.damage for f in draft.findings) != {r["damage"] for r in findings} | pending:
            return None, "review of all possible findings"
        pending.update(r["damage"] for r in card["rows"] if r["note"] and r["detector"] == "no")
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
    if pending:
        card["possible_additions"] = sorted(pending)
        bounds.append((0, len(GRADES)))  # absent through High, never a grade
    return tuple(max(values) for values in zip(*bounds)), None


_BAR = r"(?:rebar|(?:steel |metal )?(?:reinforcing |reinforcement )?bars?)"
_OXIDE = r"(?:rust(?:ed|ing|y)?|corro(?:ded|sion|ding)|oxidi[sz]ed)"
_BAR_RUST = re.compile(
    rf"\b(?:{_OXIDE} (?:on (?:the )?)?{_BAR}|{_BAR}(?:,? which)? (?:is|are|with|show|showing) (?:visible )?{_OXIDE})\b", re.I)
_DOUBT = re.compile(
    r"\b(?:no|not|without|never|cannot|uncertain|unclear|might|could|possibly|possible|may|"
    r"stain\w*|paint\w*|railing\w*|scaffold\w*|pipe\w*|shadow\w*|instead|or|unlikely|free)\b", re.I)
_MEMBER = re.compile(r"\b(pillar|column|pier|abutment|beam|girder|wall|footing)\b", re.I)


def check_candidate(report, mask, card, draft):
    """Eligibility for a specific field task only. Do not infer section loss or overall risk."""
    steel = {"corrosion", "exposed_reinforcement"}
    pending = set(card["unresolved"])
    if (getattr(report, "run_kind", None) != "model" or report.inference_mode != "local_cpu_validation"
            or card["view"] not in {"clear", "limited"} or pending & steel
            or draft.visibility != "unknown" or not mask or mask.get("method") != "qwen_gate"
            or any(f.presence != "unresolved" or f.confirmed or f.contradictory or f.location
                   or f.extent or f.effect for f in draft.findings)):
        return None
    rows = {r["damage"]: r for r in card["rows"] if r["screened"]}
    if (not rows or (set(rows) | pending) != {f.damage for f in draft.findings}
            or pending != {r["damage"] for r in card["rows"] if not r["screened"]
                           and r.get("detector") in {"yes", "uncertain"}}
            or any(r["conflict"] or r["region"] != "detector + mask" for r in rows.values())
            or any(r["note"] and r.get("detector") == "no" and r["damage"] in
                   {"corrosion", "exposed_reinforcement"} for r in card["rows"])
            or set(report.target_review.predictions) != set(LABELS)
            or {k for k, v in report.target_review.predictions.items() if v == "yes"} - pending != set(rows)):
        return None
    parts = _MEMBER.findall(card["component"] or "")
    if len(parts) != 1:
        return None
    member = parts[0].lower()
    if member in {"pillar", "column"}:
        member = "column"
    surveys = [a for a in report.vision.attempts if a.prompt_variant == "blind_survey"]
    if len(surveys) != 1 or surveys[0].status != "parsed":
        return None
    try:
        survey = json.loads(surveys[0].raw_response)
    except (TypeError, ValueError):
        return None
    if not isinstance(survey, dict) or survey.get("ambiguous") is not False or survey.get("view") != card["view"]:
        return None
    linked = {ref["damage"] for ref in card["guidance"]}
    # A disputed concrete finding cannot supply steel evidence. Block the task
    # if its description itself raises a competing reinforcement concern.
    for label in pending:
        item = survey.get(label)
        if not isinstance(item, dict) or not item.get("cue") or re.search(
                r"\b(?:rust\w*|corro\w*|steel|metal|reinforc\w*|rebar|bars?|displac\w*|loose|falling)\b",
                str(item["cue"]), re.I):
            return None
    if not steel.intersection(rows):
        # Unknown or competing steel indications cannot serve as a negative comparator.
        if any(report.target_review.predictions[k] != "no" for k in steel) or not rows.keys() <= linked:
            return None
        if any(r["note"] or re.search(r"\b(?:displac\w*|offset|separat\w*|shift\w*|buckl\w*|deform\w*|loose|falling)\b",
                         r["cue"], re.I) or r["effect"] == "pronounced" or r["extent"] == "widespread"
               for r in rows.values()):
            return None
        return member, False
    if not steel <= rows.keys() or not rows.keys() - {"corrosion"} <= linked:
        return None
    # The member protocol covers a field check on exposed reinforcement, not a
    # generic steel-girder rule or a claim that steel has already been lost.
    if not any(ref["damage"] == "exposed_reinforcement" and
               ref["source_id"] == "fhwa-ltbp-structural-concrete-spalls" and
               ref["url"] == "https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/048.cfm"
               for ref in card["guidance"]):
        return None
    zones = set()
    for label in steel:
        region = survey.get(label)
        if not isinstance(region, dict) or not isinstance(region.get("region"), str):
            return None
        if region["region"] not in (rows[label].get("candidate_zone") or "").split():
            return None
        zones.add(region["region"])
        cue = rows[label]["cue"]
        if (rows[label]["note"] or display_cue(cue) != cue or
                _DOUBT.search(cue) or not _BAR_RUST.search(cue)):
            return None
    if len(zones) != 1 or not zones <= {"upper", "middle", "lower", "left", "right", "center"}:
        return None
    if not any(set(o["classes"]) == steel and o["intersection_pixels"] > 0
               for o in mask.get("pairwise_overlap", ())):
        return None
    return member, True


def field_check(reports, masks, cards, inputs):
    if inputs.confirmed:
        return None
    a, b = [check_candidate(*args) for args in zip(reports, masks, cards, inputs.photos, strict=True)]
    if not a or not b or a[0] != b[0] or a[1] == b[1]:
        return None
    return "A" if a[1] else "B"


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
    elif any(c.get("possible_additions") for c in cards):
        gaps = []
        for side, card in zip("AB", cards):
            if card.get("possible_additions"):
                card["gap"] = "a check for " + join([PLAIN[k] for k in card["possible_additions"]])
                gaps.append(f"Bridge {side} needs {card['gap']}")
        reason = "The possible grades overlap, so " + join(gaps) + "."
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
    # A focused verification queue is independent of the BVDI condition comparison.
    # It may only answer where to verify this specific mechanism, never which bridge is worse.
    check = None
    if (outcome == "INSUFFICIENT" and not conflict
            and all(len(x) <= 1 for x in positions.values())):
        check = field_check(reports, masks, cards, inputs)
    verification = None
    if check:
        source = next(ref for ref in cards["AB".index(check)]["guidance"]
                      if ref["damage"] == "exposed_reinforcement"
                      and ref["source_id"] == "fhwa-ltbp-structural-concrete-spalls")
        verification = dict(
            side=check, protocol=source["locator"].split()[0], section="3.5.5", url=source["url"],
            question="Is the rust on exposed reinforcing bars in the concrete member?",
            action=source["check"],
            limitation=reason,
        )
        reason = (f"Check Bridge {check} first for possible metal loss because only its photo "
                  "shows signs of rust on exposed reinforcing bars.")
    return dict(version="relative-ci-1", field_check=verification, basis="engineer" if inputs.confirmed else "screened_model",
                outcome=outcome, explanation=lines + [reason], cards=cards, approval_required=True)
