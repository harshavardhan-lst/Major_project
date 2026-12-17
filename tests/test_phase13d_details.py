"""Regression checks for evidence-derived spatial details and scoped severity."""

from PIL import Image
from unittest import TestCase

from experiments.cloud.phase12a.conversion import question
from src.bridge_inspection.vision.target_assessment import (
    assess_target_severity, confirm_overall_grade, enrich_target_vision, observe_targets, target_review,
)


class FindingDetailsTests(TestCase):
    def examine(self, decisions, descriptions):
        with Image.new("RGB", (24, 24)) as image:
            answers = iter(decisions)
            replies = iter(descriptions)
            original = observe_targets(image, lambda *_: next(answers), lambda *_: next(replies), question)
        vision, review = enrich_target_vision(original, target_review(original))
        self.assertEqual(vision.attempts, original.attempts)
        grade = confirm_overall_grade(assess_target_severity(vision.observation), review)
        return vision.observation, review, grade

    def test_a_directional_span_does_not_establish_a_severity_category(self):
        observation, review, grade = self.examine(
            ("Yes", "No", "No", "No"),
            ("Clear", "A narrow fracture runs from the top of the concrete pier down to the base.",
             "Uncertain", "Uncertain"),
        )
        finding, = review.findings
        self.assertEqual(observation.bridge_component, "concrete pier")
        self.assertEqual(observation.damage_location, "from the top of the concrete pier down to the base")
        self.assertEqual(finding.visible_span, observation.damage_location)
        self.assertEqual(finding.visual_extent, "Uncertain")
        self.assertEqual(grade.rules_fired, ("insufficient_extent_or_appearance",))

    def test_a_supported_grade_survives_unresolved_secondary_prediction(self):
        observation, review, grade = self.examine(
            ("Yes", "Yes", "No", "No"),
            ("Clear", "A localized hairline fracture is visible at the lower corner of the concrete girder.",
             "Rust-colored staining on concrete.", "Uncertain", "Uncertain"),
        )
        self.assertEqual(observation.damage_types, ("crack",))
        self.assertEqual(review.unresolved_damage_types, ("corrosion",))
        self.assertEqual(review.findings[0].visual_severity.level, "Low")
        self.assertEqual(grade.rules_fired, ("incomplete_visual_coverage",))

    def test_component_alone_cannot_supply_location_or_extent(self):
        observation, review, grade = self.examine(
            ("No", "No", "Yes", "Yes"),
            ("Clear", "Concrete is missing next to exposed rebar.",
             "Exposed reinforcing steel protrudes from the surface of the concrete column.",
             "Uncertain", "Uncertain"),
        )
        self.assertEqual(observation.bridge_component, "concrete column")
        self.assertIsNone(observation.damage_location)
        self.assertTrue(all(finding.visual_severity.level == "Uncertain" for finding in review.findings))
        self.assertEqual(grade.level, "Uncertain")

    def test_limited_view_blocks_individual_grade_despite_known_spatial_details(self):
        _, review, grade = self.examine(
            ("Yes", "No", "No", "No"),
            ("Limited", "An isolated hairline fracture lies at the lower corner of the concrete deck.",
             "Uncertain", "Uncertain"),
        )
        self.assertEqual(review.findings[0].damage_location, "at the lower corner of the concrete deck")
        self.assertEqual(review.findings[0].visual_severity.level, "Uncertain")
        self.assertEqual(grade.level, "Uncertain")

    def test_competing_components_cannot_anchor_finding_location(self):
        _, review, grade = self.examine(
            ("Yes", "No", "No", "No"),
            ("Clear", "A localized hairline fracture lies on the girder, at the base of the concrete column.",
             "Uncertain", "Uncertain"),
        )
        finding, = review.findings
        self.assertIsNone(finding.bridge_component)
        self.assertIsNone(finding.damage_location)
        self.assertEqual(grade.level, "Uncertain")
