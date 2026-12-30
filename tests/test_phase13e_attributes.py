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

    def test_partial_description_keeps_only_first_cue_without_grading(self):
        raw = response("localized", "lower face", "superficial",
                       "A hairline fracture in one small patch at the lower face of the concrete deck. The surface is")
        _, review, grade = self.inspect(("Yes", "No", "No", "No"),
                                      ("Clear", "A hairline fracture is visible.", "Uncertain", "Uncertain", raw))
        attr = review.findings[0].visual_attributes
        self.assertTrue(attr.incomplete_description)
        self.assertIsNone(review.findings[0].damage_location)
        self.assertEqual(review.findings[0].visual_extent, "Uncertain")
        self.assertEqual(attr.physical_observations, ("crack_distribution_localized",))
        self.assertNotIn("surface is", attr.evidence)
        self.assertEqual(grade.level, "Uncertain")
        self.assertIsNone(_read_attributes("crack", raw + " not cracked.")[0].evidence)

    def test_json_field_errors_are_isolated_and_evidence_stays_mandatory(self):
        import json
        from backend.local_cpu import focused_attributes
        fields = dict(extent=None, appearance="pronounced", location="lower face",
                      evidence="Deep pits mark the metal at the lower face of the steel girder.")
        attempt = focused_attributes("corrosion", json.dumps(fields), "Check.")
        attrs, _ = _read_attributes("corrosion", attempt.raw_response)
        self.assertEqual((attrs.extent, attrs.appearance, attrs.location), ("uncertain", "pronounced", "lower face"))
        self.assertFalse(attrs.physical_observations)
        self.assertEqual(attempt.status, "partial")
        for evidence in (None, " ", "Rust.\n", "Rust.\nLocation: top"):
            self.assertFalse(focused_attributes("corrosion", json.dumps(fields | dict(evidence=evidence)), "Check.").raw_response)

    def test_unknown_appearance_retains_supported_extent_only(self):
        raw = response("distributed", "lower edge", "bad",
                       "Several separate cracks with jagged lines at the upper edge of the concrete deck.")
        attrs, reason = _read_attributes("crack", raw)
        self.assertEqual((attrs.extent, attrs.appearance, attrs.location), ("distributed", "uncertain", None))
        self.assertIn("Invalid appearance", reason)

    def test_quadrant_keeps_only_shared_position(self):
        raw = response("uncertain", "lower left section of the surface", "uncertain",
                       "Exposed reinforcing bars are visible in the lower left portion of the concrete.")
        attrs, _ = _read_attributes("exposed_reinforcement", raw)
        self.assertEqual(attrs.location, "lower left")
        self.assertEqual(attrs.physical_observations, ("reinforcement_visible",))
        self.assertIsNone(_read_attributes("exposed_reinforcement", raw.replace("left section", "right section"))[0].location)
