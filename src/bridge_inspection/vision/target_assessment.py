"""Assemble trained detections and screened pretrained observations for the visual rubric."""

from dataclasses import dataclass, replace
import re
from typing import Literal

from .decomposed import Answer, QUESTIONS, parse_answer
from .inspection import ObservationAttempt, VisionResult
from .refined import (
    _CONCRETE, _EXPOSURE, _FEATURES, _FRACTURE_AT_JOINT, _HEDGED, _JOINT, _NEGATED,
    _UNSUPPORTED_BAR, _claimed_defects, _supports, evidence_by_damage, uncertainty_scopes,
)
from .severity import SeverityAssessment, VisualAttributes, _observed_cues, assess_severity
from .severity_attributes import METAL_PIT_EFFECT, attribute_prompt, spatial_words, validate_attributes
from .structured import _LIMITED_VIEW, _OUT_OF_SCOPE, _optional, StructuredObservation

ViewQuality = Literal["clear", "limited", "uncertain"]
VIEW_PROMPT = ("Classify the visibility of the photographed surface. Clear if its edges and texture are visible. "
               "Limited if blur, darkness, or an obstruction hides detail. Otherwise Uncertain. Reply with one word.")
_VIEW_ANSWER = re.compile(r"(?:answer\s*:\s*)?(clear|limited|uncertain)[.!]?", re.I)
_NETWORK = re.compile(r"\b(?:network of (?:\w+ ){0,2}cracks?|(?:crack|fracture)\w* (?:\w+ ){0,3}branch\w*)\b", re.I)
_SPALL_TERM = re.compile(r"\bspall\w*\b", re.I)
_CONCRETE_LOSS = re.compile(
    r"\b(?:concrete (?:is |has |has been )?(?:missing|lost|chipp\w*|detach\w*|broken[ -]away)|"
    r"(?:missing|chipped|detached|broken[ -]away) (?:surface )?concrete|"
    r"(?:missing|detached) (?:sections?|pieces?|fragments?) of concrete|concrete loss|loss of concrete|exposed aggregate)\b", re.I,
)
_METAL_RUST = re.compile(rf"\b(?:rust\w*|oxid\w*|pitt\w*)\b|{METAL_PIT_EFFECT}", re.I)
_BARE_STAIN = re.compile(r"\b(?:stain\w*|discolor\w*|rust[- ]colou?red)\b", re.I)
_METAL_EFFECT = re.compile(r"\b(?:pit\w*|flak\w*|scal(?:y|ing|ed)|oxid\w*|corrod\w*|rusted|rust buildup)\b", re.I)
_CONCRETE_STAIN = re.compile(r"\b(?:stain\w*|rust\w*|discolor\w*)\b[^.!?;]{0,38}\b(?:on|across) (?:the )?concrete\b", re.I)
_LOCATION = re.compile(r"\b(?:left|right|center|centre|central|top|bottom|base|underside|upper|lower|edge|corner|"
                       r"end|middle|midspan|face|joint)\b|"
                       r"\b(?:above|below|under|beneath) (?:the )?(?:bearing|deck|girder|beam)\b", re.I)
_COMPONENT = re.compile(r"\b(?:deck|girder|beam|pier|pillar|column|abutment|bearing|parapet|railing|"
                        r"wall|soffit|slab|connection|joint|cable|truss|foundation|footing)\b", re.I)
_NAMED_PART = rf"(?:(?:concrete|steel|masonry|timber|stone) )?{_COMPONENT.pattern}"
_COMPONENT_CONTEXT = re.compile(rf"\b(?:of|on|in|along|across|from|through) (?:the |an? )?(?P<part>{_NAMED_PART})", re.I)
_ZONE = (r"(?:(?:upper|lower) (?:left|right)|upper|lower|left|right|central) (?:edge|corner|face|end|section|side)|"
         r"top|bottom|base|underside|midspan|cent(?:er|re)|(?:left|right) side")
_SPAN = re.compile(
    rf"\bfrom (?:the )?(?:{_ZONE})(?: of (?:the |an? )?{_NAMED_PART})? "
    rf"(?:(?:down|up) )?to (?:the )?(?:{_ZONE})(?: of (?:the |an? )?{_NAMED_PART})?\b", re.I,
)
_ZONE_CONTEXT = re.compile(
    rf"\b(?:at|near|on|in|along|around|(?:across|over) (?:most|much) of) (?:the )?(?:{_ZONE})(?: of (?:the |an? )?{_NAMED_PART})?\b", re.I,
)
_NON_OBSERVATION = re.compile(r"\b(?:answer only|say uncertain|give no|caused by|due to|collapse|"
                              r"structural (?:failure|stability|strength)|should be closed|"
                              r"metres?|meters?|inches?|feet|centimet(?:er|re)s?|millimet(?:er|re)s?)\b", re.I)

FEATURE_QUESTIONS = {
    "crack": "What shape and spread does the surface fracture have?",
    "corrosion": "What texture or material change is visible on the metal itself?",
    "spalling": "What concrete is chipped away or missing? Describe the visible patch or edge.",
    "exposed_reinforcement": "What reinforcing bars are visible, and how are they exposed?",
}
_GRADES = ("Low", "Moderate", "High")


@dataclass(frozen=True)
class ScreenedFinding:
    damage_type: str
    bridge_component: str | None
    damage_location: str | None
    visual_extent: str
    visible_span: str | None
    visual_severity: SeverityAssessment
    visual_attributes: VisualAttributes | None = None


@dataclass(frozen=True)
class TargetReview:
    predictions: dict[str, Answer]
    view_quality: ViewQuality
    findings: tuple[ScreenedFinding, ...] = ()
    unresolved_damage_types: tuple[str, ...] = ()
    screening_notes: dict[str, str] | None = None


def target_review(vision: VisionResult) -> TargetReview | None:
    """Expose detector answers independently of the screened observation."""
    replies = {item.prompt_variant: item.raw_response for item in vision.attempts}
    if "view_quality" not in replies:
        return None
    quality = _VIEW_ANSWER.fullmatch((replies["view_quality"] or "").strip())
    return TargetReview(
        {label: parse_answer(label, prompt, replies.get(label) or "").answer for label, prompt in QUESTIONS},
        quality[1].lower() if quality else "uncertain",
    )


def _screen(raw, *, field, label=None, positives=()):
    value = _optional(raw.strip())
    if not value or value.casefold().rstrip(".") == "uncertain":
        return None, "No usable detail was returned."
    if len(value) > 300 or len(value.splitlines()) != 1 or any(char in value for char in "|="):
        return None, "Expected one brief observation."
    if _OUT_OF_SCOPE.search(value) or _NON_OBSERVATION.search(value):
        return None, "The response contains instructions, measurements or claims outside visible inspection."
    if _HEDGED.search(value) or _NEGATED.search(value) or _LIMITED_VIEW.search(value):
        return None, "The response does not describe a clearly visible feature."
    claims = _claimed_defects(value)
    if label is None:
        pattern = _COMPONENT if field == "component" else _LOCATION
        if not pattern.search(value) or claims or len(value.split()) > 12:
            return None, f"Expected a short {field} phrase without additional damage claims."
    else:
        concrete_loss = _CONCRETE_LOSS.search(value)
        visible_bars = (_FEATURES["exposed_reinforcement"].search(value) and _EXPOSURE.search(value)
                        and not _UNSUPPORTED_BAR.search(value))
        if concrete_loss:
            claims.add("spalling")
        # Flaking metal or rust is not a concrete-loss claim.
        elif not _CONCRETE.search(value) and not _SPALL_TERM.search(value):
            claims.discard("spalling")
        if visible_bars:
            claims.add("exposed_reinforcement")
        if claims - set(positives):
            return None, "The response adds a defect the detector did not support."
        supported = _supports(label, value, None, None)
        if label == "crack":
            supported = bool(supported or (_NETWORK.search(value) and
                                           (not _JOINT.search(value) or _FRACTURE_AT_JOINT.search(value))))
        elif label == "corrosion":
            # Check the physical cue without treating a second, positively detected defect as a contradiction.
            supported = any(_FEATURES[label].search(clause) and _METAL_RUST.search(clause)
                            and not _CONCRETE_STAIN.search(clause)
                            and (not _BARE_STAIN.search(clause) or _METAL_EFFECT.search(clause))
                            for clause in re.split(r"[.!?;]", value))
        elif label == "spalling":
            supported = bool(concrete_loss)
        elif label == "exposed_reinforcement":
            supported = bool(visible_bars)
        if not supported:
            return None, "No concrete, class-specific physical cue was identified."
    return value, None


def visual_extent(evidence):
    cues = set(_observed_cues(evidence or ""))
    labels = [label for label in ("localized", "distributed", "widespread") if f"{label}_extent" in cues]
    return labels[0].capitalize() if len(labels) == 1 else "Uncertain"


def target_visual_extent(observation, review: TargetReview | None = None):
    scopes = uncertainty_scopes(observation.uncertainty_reason)
    if scopes.keys() & {"extent", "image_quality", "identity"}:
        return "Uncertain"
    if review and any(item.visual_attributes is not None for item in review.findings):
        extents = {item.visual_extent for item in review.findings}
        return next(iter(extents)) if len(extents) == 1 else "Uncertain"
    extent = visual_extent(observation.visible_evidence)
    if review is not None and any(finding.visual_extent != extent for finding in review.findings):
        return "Uncertain"
    return extent


def assess_target_severity(observation):
    if observation.damage_types == ("no_visible_damage",):
        return SeverityAssessment("Uncertain", "The model checked four target damage types. Other conditions and their severity remain unassessed.",
                                  ("target_scope_only",), supporting_visible_evidence=observation.visible_evidence)
    scopes = uncertainty_scopes(observation.uncertainty_reason)
    evidence = observation.visible_evidence
    if "image_quality" in scopes:
        return SeverityAssessment("Uncertain", scopes["image_quality"], ("view_quality_limited_or_unknown",),
                                  supporting_visible_evidence=evidence)
    if "extent" in scopes and "identity" not in scopes:
        return SeverityAssessment("Uncertain", scopes["extent"], ("incomplete_visual_coverage",),
                                  supporting_visible_evidence=evidence)
    assessment = assess_severity(observation)
    if assessment.level == "High":
        high_cues = {"widespread_extent", "pronounced_appearance"}
        try:
            labeled_cues = evidence_by_damage(observation).values()
        except ValueError:
            labeled_cues = ()
        if not any(high_cues <= set(_observed_cues(cue)) for cue in labeled_cues):
            return SeverityAssessment("Uncertain", "Widespread extent and pronounced effects could not be linked to the same finding.",
                                      ("extent_appearance_link_uncertain",), supporting_visible_evidence=evidence)
    return assessment


def _shared_text(values):
    """Use a shared phrase only when the supplied wording agrees."""
    unique = {value.casefold(): value for value in values if value}
    return next(iter(unique.values())) if len(unique) == 1 else None


def _material_claims(cue):
    claims = _claimed_defects(cue)
    if _CONCRETE_LOSS.search(cue):
        claims.add("spalling")
    elif not _CONCRETE.search(cue) and not _SPALL_TERM.search(cue):
        claims.discard("spalling")
    if (_FEATURES["exposed_reinforcement"].search(cue) and _EXPOSURE.search(cue)
            and not _UNSUPPORTED_BAR.search(cue)):
        claims.add("exposed_reinforcement")
    return claims


def _read_attributes(label, raw):
    def screen_cue(evidence):
        return _screen(evidence, field="evidence", label=label, positives=(label,))

    def location_supported(location, evidence):
        if not _screen(location, field="location")[0]:
            return False
        requested = spatial_words(location)
        positioned = [spatial_words(match[0]) for pattern in (_SPAN, _ZONE_CONTEXT) for match in pattern.finditer(evidence)]
        if requested and any(f" {requested} " in f" {phrase} " for phrase in positioned):
            return location
        # Keep only the shared quadrant, never an unmatched component or surface.
        quadrant = r"(?:upper|lower) (?:left|right)"
        match = re.fullmatch(rf"({quadrant}) (?:section|portion|area) of (?:image|frame|concrete|surface|concrete surface)", requested)
        positions = re.findall(rf"\b(?:in|at|on) ({quadrant}) (?:section|portion|area)\b", spatial_words(evidence))
        return match[1] if match and positions == [match[1]] else None

    return validate_attributes(label, raw, screen_cue=screen_cue, location_supported=location_supported)


def enrich_target_vision(vision: VisionResult, review: TargetReview) -> tuple[VisionResult, TargetReview]:
    """Recover explicit spatial detail from accepted cues and grade each finding independently."""
    observation = vision.observation
    cues = (evidence_by_damage(observation) if observation.response_status == "parsed"
            and observation.damage_types != ("no_visible_damage",) else {})
    unresolved = tuple(label for label, answer in review.predictions.items()
                       if answer == "uncertain" or (answer == "yes" and label not in cues))
    scopes = uncertainty_scopes(observation.uncertainty_reason)
    replies = {attempt.prompt_variant: attempt.raw_response or "" for attempt in vision.attempts}
    findings = []
    for label in observation.damage_types:
        cue = cues.get(label)
        if cue is None:
            continue
        mixed_cues = bool(_material_claims(cue) - {label})
        component = span = location = None
        parts = {match["part"].casefold(): match["part"] for match in _COMPONENT_CONTEXT.finditer(cue)}
        if not mixed_cues and len(parts) <= 1:
            component = _shared_text(parts.values())
            span = _shared_text(match[0] for match in _SPAN.finditer(cue))
            location = span or _shared_text(match[0] for match in _ZONE_CONTEXT.finditer(cue))
        if len(observation.damage_types) == 1 and not unresolved and len(parts) <= 1:
            component = component or observation.bridge_component
            location = location or observation.damage_location
        # A mention of another defect can support context, while its extent and effects remain unassigned.
        finding_observation = replace(
            observation, bridge_component=component, damage_types=(label,), damage_location=location,
            visible_evidence=cue, uncertainty_reason=(
                "image_quality: Surface visibility is limited or unresolved." if review.view_quality != "clear" else None
            ),
        )
        variant = f"attributes_{label}"
        attributes = _read_attributes(label, replies[variant])[0] if variant in replies else None
        extent = visual_extent(cue) if not mixed_cues and review.view_quality == "clear" else "Uncertain"
        if attributes is not None:
            severity = assess_severity(finding_observation, attributes=attributes)
            conflicting_extent = (extent != "Uncertain" and attributes.extent != "uncertain"
                                  and extent.casefold() != attributes.extent)
            conflicting_location = bool(attributes.location and location and
                                        not any(f" {short} " in f" {long} " for short, long in (
                                            (spatial_words(attributes.location), spatial_words(location)),
                                            (spatial_words(location), spatial_words(attributes.location)),
                                        )))
            if conflicting_extent or conflicting_location:
                severity = replace(severity, level="Uncertain", rules_fired=("conflicting_attribute_evidence",),
                                   justification="The focused answers disagree with earlier visible evidence.")
            # A clipped reply can retain a diagnostic cue, but cannot fill a
            # review field. Preserve independent survey evidence unless disputed.
            if conflicting_extent:
                extent = "Uncertain"
            elif review.view_quality == "clear" and not attributes.incomplete_description:
                extent = attributes.extent.capitalize()
            if conflicting_location:
                location = None
            elif not attributes.incomplete_description:
                location = attributes.location or location
        else:
            severity = assess_severity(finding_observation)
        if attributes is None and review.view_quality == "clear" and mixed_cues and _observed_cues(cue):
            severity = SeverityAssessment(
                "Uncertain", "The extent or material effects cannot be attributed to this finding alone.",
                ("mixed_damage_cues",), supporting_visible_evidence=cue,
            )
        findings.append(ScreenedFinding(label, component, location, extent, span, severity, attributes))

    if findings:
        component = observation.bridge_component or _shared_text(item.bridge_component for item in findings)
        location = observation.damage_location
        if len(findings) == 1 and findings[0].visual_attributes is not None:
            location = findings[0].damage_location
        if not location and all(item.damage_location for item in findings):
            location = _shared_text(item.damage_location for item in findings)
        for name, value in (("component", component), ("location", location)):
            if value:
                scopes.pop(name, None)
        if unresolved:
            scopes["extent"] = "One or more target damage predictions remain unresolved for the overall inspection."
        elif (scopes.get("extent") == "The crop and survey do not establish full-component extent."
              and review.view_quality == "clear" and "identity" not in scopes
              and all(item.visual_attributes and item.visual_extent != "Uncertain"
                      and item.visual_severity.level != "Uncertain" for item in findings)):
            # Focused full-frame observations establish spread on the photographed surface only.
            scopes.pop("extent")
        if review.view_quality != "clear" and "image_quality" not in scopes:
            scopes["image_quality"] = "Surface visibility is limited or unresolved."
        observation = replace(observation, bridge_component=component, damage_location=location,
                              uncertainty_reason=" | ".join(f"{key}: {reason}" for key, reason in scopes.items()) or None)
    return replace(vision, observation=observation), replace(
        review, findings=tuple(findings), unresolved_damage_types=unresolved,
    )


def confirm_overall_grade(severity: SeverityAssessment, review: TargetReview) -> SeverityAssessment:
    # A grade for one clear detail cannot resolve an ambiguous whole-image survey.
    if review.view_quality != "clear" or review.unresolved_damage_types:
        if severity.level == "Uncertain":
            return severity
        return replace(severity, level="Uncertain", rules_fired=("incomplete_finding_assessment",),
                       justification="Confirm visibility and resolve outstanding damage checks before grading.")
    if severity.level == "Uncertain" and set(severity.rules_fired) & {
        "uncertain_observation", "limited_extent_or_view", "incomplete_visual_coverage",
        "view_quality_limited_or_unknown", "insufficient_view",
    }:
        return severity
    if any(finding.visual_attributes is not None for finding in review.findings):
        if any(
            finding.visual_attributes is None or finding.visual_severity.level == "Uncertain" for finding in review.findings
        ):
            return replace(severity, level="Uncertain", rules_fired=("incomplete_attribute_assessment",),
                           justification="At least one visible finding, target check or view remains unresolved.")
        highest = max(review.findings, key=lambda item: _GRADES.index(item.visual_severity.level))
        return replace(highest.visual_severity,
                       justification=f"Highest supported finding was {highest.damage_type.replace('_', ' ')}. "
                                     f"{highest.visual_severity.justification}",
                       rules_fired=("highest_supported_finding", *highest.visual_severity.rules_fired))
    if severity.level == "Uncertain":
        return severity
    if any(finding.visual_severity.level == "Uncertain" for finding in review.findings):
        return replace(severity, level="Uncertain",
                       justification="At least one finding or target damage prediction still requires review.",
                       rules_fired=("incomplete_finding_assessment",))
    if not review.findings or max((finding.visual_severity.level for finding in review.findings),
                                  key=_GRADES.index) != severity.level:
        return replace(severity, level="Uncertain",
                       justification="The overall grade lacks a single finding with all of its required visual cues.",
                       rules_fired=("unattributed_rubric_cues",))
    return severity


def observe_targets(image, detector, describe, question, *, direct_attributes=False):
    attempts = []

    def answer(label, prompt, generate):
        parsed = parse_answer(label, prompt, generate(image, prompt, 12))
        attempts.append(ObservationAttempt(label, parsed.raw_model_response, parsed.response_status,
                                           "Expected Yes, No or Uncertain." if parsed.response_status != "parsed" else None))
        return parsed.answer

    def description(field, prompt, *, label=None, positives=()):
        raw = describe(image, prompt, 48)
        value, reason = _screen(raw, field=field, label=label, positives=positives)
        attempts.append(ObservationAttempt(field, raw, "parsed" if value else "fallback", reason))
        return value

    decisions = {label: answer(label, question(label), detector) for label, _ in QUESTIONS}
    raw_quality = describe(image, VIEW_PROMPT, 12)
    quality = _VIEW_ANSWER.fullmatch(raw_quality.strip())
    view = quality[1].lower() if quality else "uncertain"
    attempts.append(ObservationAttempt("view_quality", raw_quality, "parsed" if quality else "fallback",
                                       None if quality else "Expected Clear, Limited or Uncertain."))

    scope = {}
    if view != "clear":
        scope["image_quality"] = ("Surface visibility was reported as limited." if view == "limited" else
                                  "Surface visibility could not be established.")
    positives = tuple(label for label, decision in decisions.items() if decision == "yes")
    evidence = {}
    for label in positives:
        cue = description(f"evidence_{label}", f"{FEATURE_QUESTIONS[label]} "
                          "Describe the visible feature and its spread in one short phrase, or answer Uncertain. No measurements.",
                          label=label, positives=positives)
        if cue:
            evidence[label] = cue

    component = location = visible_evidence = None
    if evidence:
        labels = tuple(evidence)
        component = description("component", "What bridge part is visible? Give only the component name or Uncertain.")
        location = description("location", "Where on the photographed part is the visible deterioration? "
                               "Give only a relative location or Uncertain.")
        if set(positives) - evidence.keys() or "uncertain" in decisions.values():
            scope["extent"] = "Additional damage checks or their supporting visual cues remain unresolved."
        if not location:
            scope["location"] = "A relative location could not be established."
        if not component:
            scope["component"] = "The bridge component could not be established."
        if direct_attributes and view == "clear":
            for label in labels:
                raw = describe(image, attribute_prompt(label), 96)
                attributes, reason = _read_attributes(label, raw)
                status = "fallback" if attributes.evidence is None else "partial" if reason else "parsed"
                attempts.append(ObservationAttempt(f"attributes_{label}", raw, status, reason))
        status = "parsed"
        visible_evidence = " | ".join(f"{label}={cue}" for label, cue in evidence.items())
    elif view == "clear" and all(decision == "no" for decision in decisions.values()):
        labels, status, visible_evidence = ("no_visible_damage",), "parsed", "Four target damage checks returned No in the visible area."
    else:
        labels, status = ("uncertain",), "model_uncertain"
        scope["identity"] = ("Positive detector answers lacked sufficiently specific visible cues." if positives else
                             "The four checks and view did not establish a visible finding.")
    limitations = " | ".join(f"{key}: {reason}" for key, reason in scope.items()) or None
    observed = StructuredObservation(component, labels, location, visible_evidence, limitations,
                                     "\n".join(f"{item.prompt_variant}: {item.raw_response}" for item in attempts), status)
    return VisionResult(observed, tuple(attempts))
