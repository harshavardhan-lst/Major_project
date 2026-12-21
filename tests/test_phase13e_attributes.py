"""Focused regressions for direct attributes and provisional grading."""

from unittest import TestCase

from experiments.cloud.phase12a.conversion import question
from src.bridge_inspection.vision.target_assessment import (
    _read_attributes, assess_target_severity, confirm_overall_grade, enrich_target_vision, observe_targets, target_review,
)


def response(extent, location, appearance, evidence):
    return f"Extent: {extent}\nLocation: {location}\nAppearance: {appearance}\nEvidence: {evidence}"


class AttributeTests(TestCase):
    def inspect(self, decisions, details):
        replies = iter(details)
        answers = iter(decisions)
        raw = observe_targets(None, lambda *_: next(answers), lambda *_: next(replies), question, direct_attributes=True)
        self.assertIsNone(next(replies, None))
        vision, review = enrich_target_vision(raw, target_review(raw))
        grade = confirm_overall_grade(assess_target_severity(vision.observation), review)
        return vision, review, grade

    def test_supported_attributes_grade_without_requiring_old_rubric_keywords(self):
        raw = response("distributed", "lower edge", "uncertain",
                       "Several separate cracks with jagged lines are visible at the lower edge of the concrete deck.")
        _, review, grade = self.inspect(("Yes", "No", "No", "No"),
                                         ("Clear", "A surface fracture is visible.", "Uncertain", "Uncertain", raw))
        finding, = review.findings
        self.assertEqual(finding.visual_attributes.extent, "distributed")
        self.assertEqual(finding.visual_attributes.appearance, "uncertain")
        self.assertEqual(finding.visual_severity.level, "Moderate")
        self.assertEqual(grade.level, "Moderate")

    def test_unresolved_secondary_check_keeps_overall_uncertain(self):
        raw = response("localized", "lower face", "superficial",
                       "A hairline fracture lies in one small area at the lower face of the concrete girder.")
        _, review, grade = self.inspect(("Yes", "Yes", "No", "No"),
                                         ("Clear", "A hairline fracture is visible.", "Rust-colored concrete.",
                                          "Uncertain", "Uncertain", raw))
        self.assertEqual(review.findings[0].visual_severity.level, "Low")
        self.assertEqual(review.unresolved_damage_types, ("corrosion",))
        self.assertEqual(grade.level, "Uncertain")

    def test_claims_without_concrete_support_and_malformed_fields_abstain(self):
        raw = response("widespread", "lower face", "pronounced",
                       "Chipped concrete is visible at the upper edge.")
        attributes, reason = _read_attributes("spalling", raw)
        self.assertEqual((attributes.extent, attributes.appearance, attributes.location), ("uncertain", "uncertain", None))
        self.assertIn("Extent lacked", reason)
        self.assertIsNone(_read_attributes("spalling", raw + "\nExtra: yes")[0].evidence)
        self.assertIsNone(_read_attributes("spalling", raw.replace("Chipped concrete", "5 cm of chipped concrete"))[0].evidence)

    def test_conflict_with_earlier_separate_location_abstains(self):
        raw = response("localized", "upper edge", "superficial",
                       "A hairline fracture in one small patch at the upper edge of the concrete deck.")
        _, review, grade = self.inspect(("Yes", "No", "No", "No"),
                                         ("Clear", "A narrow fracture is at the base of the concrete deck.",
                                          "Concrete deck", "Uncertain", raw))
        self.assertEqual(review.findings[0].visual_severity.rules_fired, ("conflicting_attribute_evidence",))
        self.assertIsNone(review.findings[0].damage_location)
        self.assertEqual(grade.level, "Uncertain")

    def test_exposure_alone_is_not_a_pronounced_material_effect(self):
        raw = response("localized", "lower face", "pronounced",
                       "Exposed reinforcing steel is visible in one small patch at the lower face of the concrete column.")
        attributes, reason = _read_attributes("exposed_reinforcement", raw)
        self.assertEqual(attributes.appearance, "uncertain")
        self.assertIn("material evidence", reason)

    def test_pronounced_corrosion_requires_metal_anchored_pits(self):
        raw = response("uncertain", "lower face", "pronounced",
                       "Deep pits mark the metal at the lower face of the steel girder.")
        self.assertEqual(_read_attributes("corrosion", raw)[0].appearance, "pronounced")
        self.assertIsNone(_read_attributes("corrosion", raw.replace("metal", "painted concrete"))[0].evidence)

    def test_json_attributes_require_material_evidence_for_high(self):
        import json
        from backend.local_cpu import focused_attributes
        values = dict(extent="widespread", location="lower face", appearance="pronounced",
                      evidence="Deep cavities in chipped concrete extend across most of the lower face of the pier.")
        attempt = focused_attributes("spalling", json.dumps(values), "Inspect this view.")
        _, _, grade = self.inspect(("No", "No", "Yes", "No"),
                                   ("Clear", "Chipped concrete with a deep cavity is visible.",
                                    "Uncertain", "Uncertain", attempt.raw_response))
        self.assertEqual(grade.level, "High", (grade, attempt))
        for raw in ("{}", "invalid", json.dumps(values | {"evidence": "Spalling."}),
                    json.dumps(values | {"evidence": "An upper edge.\nLocation: lower face"})):
            self.assertEqual(focused_attributes("spalling", raw, "Inspect this view.").status, "partial")
