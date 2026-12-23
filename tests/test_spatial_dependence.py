import unittest

from experiments.spatial_dependence import interpret


class SpatialDependenceTests(unittest.TestCase):
    def setUp(self):
        self.answers = {"control": "no"}
        for axis, target in (("x", 2), ("y", 0)):
            for i in range(3):
                self.answers[f"{axis}{i}_only"] = "yes" if i == target else "no"
                self.answers[f"{axis}{i}_without"] = "no" if i == target else "yes"

    def test_consistent_reversals_give_only_a_candidate(self):
        self.assertEqual(interpret(self.answers), {"status": "candidate_only", "column": 2, "row": 0})

    def test_control_must_be_negative(self):
        for answer in ("yes", "uncertain", None):
            self.assertEqual(interpret(dict(self.answers, control=answer))["status"], "blur_control_inconclusive")

    def test_missing_or_conflicting_views_do_not_localize(self):
        for field in ("x2_only", "y0_without", "x1_only"):
            for answer in ("yes", "no", "uncertain", None):
                if self.answers[field] != answer:
                    result = interpret({**self.answers, field: answer})
                    self.assertEqual(result, {"status": "not_uniquely_localized"})
