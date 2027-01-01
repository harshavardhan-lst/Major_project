import json
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from backend.photo_estimate import STAGE, ask, comparison, decode, estimate
from src.bridge_inspection.vision.inspection import ObservationAttempt


def sample(grade):
    raw = json.dumps(dict(grade=grade, finding="crack", detail="visible"))
    attempt = ObservationAttempt(STAGE, raw, "parsed", None)
    report = NS(run_kind="model", inference_mode="local_cpu_validation",
                vision=NS(attempts=[attempt]), reasoning=None)
    card = dict(component="concrete pier", view="limited", unresolved=[],
                rows=[dict(damage="crack", screened=True, conflict=False, display_cue="branching line")],
                guidance=[dict(damage="crack", check="Trace the line on the element")])
    return report, card


class PhotoEstimateTests(TestCase):
    def test_order_is_symmetric_and_three_lines_use_only_matched_checks(self):
        a, b = sample("High"), sample("Low")
        for pair, expected in [((a, b), "A_FIRST"), ((b, a), "B_FIRST"), ((a, a), "EQUAL")]:
            result = comparison(*zip(*pair))
            self.assertEqual(result["outcome"], expected)
            self.assertEqual(len(result["explanation"]), 3)
            for line in result["explanation"][:2]:
                self.assertIn("trace the line", line)
                self.assertEqual(line.count("."), 1)

    def test_missing_reference_preserves_grade_but_not_order(self):
        a, b = sample("Low"), sample("High")
        b[1]["guidance"][0]["damage"] = "spalling"
        result = comparison(*zip(a, b))
        self.assertEqual(result["photos"][1]["grade"], "High")
        self.assertEqual(result["outcome"], "INSUFFICIENT")
        self.assertNotIn("trace", result["explanation"][1])

    def test_incompatible_or_ambiguous_views(self):
        a, b = sample("High"), sample("Low")
        b[1]["component"] = "steel beam"
        self.assertEqual(comparison(*zip(a, b))["outcome"], "INSUFFICIENT")
        b[1]["component"] = "concrete pier"
        for change in (dict(view="uncertain"), dict(unresolved=["crack"])):
            self.assertEqual(estimate(a[0], a[1] | change)["grade"], "Uncertain")
        for field, value in (("conflict", True), ("screened", False), ("display_cue", None)):
            self.assertEqual(estimate(a[0], a[1] | {"rows": [a[1]["rows"][0] | {field: value}]})["grade"],
                             "Uncertain")

    def test_legacy_and_corrupt_responses_cannot_create_a_grade(self):
        report, card = sample("High")
        report.vision.attempts = []
        self.assertIsNone(comparison([report, report], [card, card]))
        for raw in ("", "High", '{"finding":"crack","detail":"visible","grade":"High","grade":"Low"}'):
            self.assertIsNone(decode(raw))
        self.assertEqual(estimate(*sample("Uncertain"))["grade"], "Uncertain")

    def test_unscreened_answer_is_retained_but_rejected(self):
        job = Mock()
        raw = sample("High")[0].vision.attempts[0].raw_response
        job.request.return_value = {"raw": raw}
        row = dict(_full_frame="pixels", survey={"ambiguous": False},
                   evidence_fusion={"crack": {"decision": "uncertain"}, "corrosion": {"decision": "yes"}})
        answer = ask(job, None, row)
        self.assertEqual(answer.status, "fallback")
        self.assertEqual(answer.raw_response, raw)
        self.assertTrue(job.request.call_args.args[4].endswith("Candidates: corrosion"))
