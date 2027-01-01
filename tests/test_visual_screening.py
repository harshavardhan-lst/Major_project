import copy
import json
import unittest
import zipfile
import os
from backend.visual_screening import LABELS, compare_photos, score_photo


def report(supported=(), candidates=()):
    return {"target_review": {
        "predictions": {k: "yes" if k in supported or k in candidates else "no" for k in LABELS},
        "findings": [{"damage_type": k} for k in supported],
    }}


class TestScreening(unittest.TestCase):
    def test_original_pattern(self):
        a, b = report(["crack"]), report(["corrosion", "spalling", "exposed_reinforcement"])
        result = compare_photos(a, b)
        self.assertEqual((result["A"]["score"], result["B"]["score"], result["priority"]), (25, 75, "B_FIRST"))
        self.assertEqual(result["B"]["screening_level"], "High")
        self.assertEqual(len(result["explanation"]), 3)
        self.assertEqual(compare_photos(b, a)["priority"], "A_FIRST")

    def test_count_duplicate_once(self):
        self.assertEqual(score_photo(report(["crack", "crack"]))["score"], 25)

    def test_unconfirmed_not_counted(self):
        a = score_photo(report([], ["spalling"]))
        self.assertEqual(a["score"], 0)
        self.assertEqual(a["additional_candidates"], ["spalling"])

    def test_no_indicators(self):
        a = score_photo(report())
        self.assertEqual(a["screening_level"], "No supported indicators")
        self.assertEqual(compare_photos(report(), report())["priority"], "EQUAL")

    def test_equal_nonzero(self):
        self.assertEqual(compare_photos(report(["crack"]), report(["spalling"]))["priority"], "EQUAL")

    def test_invalid_report(self):
        with self.assertRaises(ValueError):
            score_photo({})
        r = report()
        del r["target_review"]["predictions"]["crack"]
        with self.assertRaises(ValueError):
            score_photo(r)

    def test_contradictory_negative(self):
        r = report(["crack"])
        r["target_review"]["predictions"]["crack"] = "no"
        self.assertEqual(score_photo(r)["count"], 0)

    def test_sources(self):
        r = report(["crack"])
        ref = dict(damage_types=["crack"], provenance="authentic",
                   source_url="https://www.fhwa.dot.gov/example", locator="example")
        r["retrieved_engineering_references"] = [ref, ref, ref | {"damage_types": ["corrosion"]}, ref | {"source_url": "https://example.com"}]
        self.assertEqual(len(score_photo(r)["references"]), 1)

    def test_no_mutation(self):
        r = report(["spalling"])
        before = copy.deepcopy(r)
        compare_photos(r, r)
        self.assertEqual(before, r)

    def test_archived_real_pairs(self):
        path = os.environ.get("BRIDGEINSPECT_REPLAY_ZIP")
        if not path:
            self.skipTest("Set BRIDGEINSPECT_REPLAY_ZIP to run saved-report checks.")
        want = {"Original": (25, 75, "B_FIRST"), "External": (75, 25, "A_FIRST"),
                "Similar": (0, 25, "B_FIRST"), "Ambiguous": (0, 0, "EQUAL"), "Negative": (0, 0, "EQUAL")}
        with zipfile.ZipFile(path) as z:
            for pair, expected in want.items():
                a, b = json.loads(z.read(pair + "/genuine_inspection_results.json"))["reports"]
                r = compare_photos(a, b)
                self.assertEqual((r["A"]["score"], r["B"]["score"], r["priority"]), expected, pair)
                self.assertEqual(compare_photos(b, a)["priority"], {"A_FIRST":"B_FIRST","B_FIRST":"A_FIRST","EQUAL":"EQUAL"}[r["priority"]])


if __name__ == "__main__":
    unittest.main()
