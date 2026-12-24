from dataclasses import replace
from unittest import TestCase

from src.bridge_inspection.reporting.comparison import incomplete_review
from src.bridge_inspection.vision.severity import SeverityAssessment, VisualAttributes
from src.bridge_inspection.vision.target_assessment import (
    ScreenedFinding, TargetReview, confirm_overall_grade,
)


class QualitativeReviewTests(TestCase):
    def test_detail_cannot_override_whole_view_uncertainty(self):
        grade = SeverityAssessment("High", "Test", ("widespread_and_pronounced",))
        detail = ScreenedFinding("spalling", "pier", "base", "Widespread", None,
                                 grade, VisualAttributes("widespread", "pronounced"))
        review = TargetReview({"spalling": "yes"}, "clear", (detail,))
        for reason in ("uncertain_observation", "limited_extent_or_view", "insufficient_view"):
            overall = SeverityAssessment("Uncertain", "Test", (reason,))
            self.assertEqual(confirm_overall_grade(overall, review), overall)
        for blocked in (replace(review, view_quality="limited"),
                        replace(review, unresolved_damage_types=("crack",))):
            self.assertEqual(confirm_overall_grade(grade, blocked).level, "Uncertain")

    def test_inconsistent_saved_grades_are_withheld(self):
        row = dict(damage_type="crack", visual_severity=dict(level="Low"))
        data = dict(view_quality="clear", findings=[row], unresolved_damage_types=[])
        report = dict(level="Low", damage_types=["crack"], target_review=data)
        self.assertFalse(incomplete_review(report))
        self.assertTrue(incomplete_review(report | dict(level="High")))
        self.assertTrue(incomplete_review(report | dict(damage_types=["crack", "spalling"])))
        for change in (dict(view_quality="limited"), dict(findings=[]),
                       dict(unresolved_damage_types=["corrosion"])):
            self.assertTrue(incomplete_review(report | dict(target_review=data | change)))
