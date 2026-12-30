"""Synthetic software fixtures only. No human annotations or inference claims."""
from itertools import product
from unittest import TestCase
from uuid import uuid4

from pydantic import ValidationError

from src.bridge_inspection.bvdi import CI, Finding, Review, compare, interval


def finding(e=1, t=1, **changes):
    return dict(id="f1", damage="crack", presence="present", extent=e, effect=t,
                location="upper", contradictory=False, confirmed=True) | changes


def photo(*findings, visibility="adequate"):
    return dict(inspection_id=str(uuid4()), visibility=visibility, findings=list(findings))


def result(a, b, required=((), ()), **changes):
    params = dict(photos=[a, b], comparable=True, confirmed=True, save=False) | changes
    return compare(Review.model_validate(params), required)


class BvdiTests(TestCase):
    def test_matrix_and_monotonicity(self):
        self.assertEqual(CI.version, "BVDI-CI-v1.0-PROVISIONAL")
        for e, t in product((1, 2, 3), (1, 2)):
            g = 1 if (e,t) == (1,1) else 3 if (e,t) == (3,2) else 2
            self.assertEqual(interval(e, t), (g, g))
            for x, y in product(range(e,4), range(t,3)):
                self.assertGreaterEqual(interval(x, y)[0], g)
        with self.assertRaises(ValueError):
            interval(1, 1, None)

    def test_missing_values_cannot_narrow_bounds(self):
        for e, t in product((1, 2, 3), (1, 2)):
            for x, y in [(e, None), (None, t), (None, None)]:
                lo, hi = interval(x, y)
                self.assertLessEqual(lo, interval(e, t)[0])
                self.assertGreaterEqual(hi, interval(e, t)[1])
        self.assertEqual(interval(None, None), (1, 3))

    def test_incomplete_point_interval_does_not_grade(self):
        pair = result(photo(finding(2, None)), photo(finding(None, 2, damage="spalling")))
        self.assertEqual([p["interval"] for p in pair["photos"]], [["Moderate", "Moderate"], ["Moderate", "High"]])
        self.assertEqual([p["grade"] for p in pair["photos"]], ["Uncertain"]*2)
        self.assertEqual(pair["priority"], "INSUFFICIENT")

    def test_prompt_only_for_a_field_that_can_change_photo_bounds(self):
        partial = finding(1, None)
        major = finding(None, 2, damage="spalling", id="other")
        def prompt(*rows):
            data = result(photo(*rows), photo(finding()), confirmed=False)["photos"][0]
            self.assertEqual(data["grade"], "Uncertain")
            self.assertIsNone(data["interval"])
            return data["clarification"]
        self.assertEqual(prompt(partial), {"id": "f1", "field": "effect"})
        self.assertEqual(prompt(partial, major), {"id": "other", "field": "extent"})
        self.assertIsNone(prompt(partial, finding(2, None, id="second", damage="spalling")))
        self.assertIsNone(prompt(finding(None, None, contradictory=True)))
        self.assertIsNone(prompt(finding(None, None, location="unknown")))
        self.assertIsNone(prompt(finding(None, None, presence="unresolved")))

    def test_all_pairs_and_swap(self):
        levels = {(1,1):1, (1,2):2, (2,1):2, (2,2):2, (3,1):2, (3,2):3}
        for x, y in product(levels, repeat=2):
            a, b = photo(finding(*x)), photo(finding(*y, damage="spalling"))
            expected = "A_FIRST" if levels[x] > levels[y] else "B_FIRST" if levels[x] < levels[y] else "EQUAL"
            self.assertEqual(result(a,b)["priority"], expected)
            self.assertEqual(result(b,a)["priority"], {"A_FIRST":"B_FIRST","B_FIRST":"A_FIRST","EQUAL":"EQUAL"}[expected])
            lines = result(a,b)["explanation"]
            self.assertEqual(len(lines),3)
            self.assertTrue(all(s.endswith(".") and s.count(".")==1 for s in lines))

    def test_absence_unresolved_and_conflicts(self):
        absent = finding(None, None, id="f2", presence="absent")
        other = photo(finding())
        for p in (photo(), photo(absent), photo(finding(), absent), photo(finding(contradictory=True)),
                  photo(finding(location="unknown")), photo(finding(confirmed=False)),
                  photo(finding(), finding(None, None, id="f2", presence="unresolved")),
                  *(photo(finding(), visibility=v) for v in ("limited", "poor", "unknown"))):
            r = result(p,other)
            self.assertEqual(r["priority"], "INSUFFICIENT")
            self.assertEqual(r["photos"][0]["grade"], "Uncertain")
            self.assertTrue(r["photos"][0]["missing"])
        self.assertEqual(result(other,other,comparable=False)["priority"],"INSUFFICIENT")
        self.assertEqual(result(other,other,required=(("spalling",),()))["priority"],"INSUFFICIENT")

    def test_repeat_and_maximum(self):
        a = photo(finding(),finding(3,2,id="x",damage="corrosion"))
        b = photo(finding(3,2),finding(3,2,id="copy"))
        r = result(a,b)
        self.assertEqual(r["priority"], "EQUAL")
        self.assertEqual([p["grade"] for p in r["photos"]],["High","High"])
        with self.assertRaises(ValidationError):
            result(photo(finding(),finding()),b)

    def test_invalid_values_missing_confirmation_and_diagnostics(self):
        for invalid in (finding(4),finding(1,0),finding(True),finding(damage="other"),
                        finding(pixels=33),finding(provenance="DIAGNOSTIC"),
                        {k:v for k,v in finding().items() if k != "confirmed"}):
            with self.assertRaises(ValidationError):
                Finding.model_validate(invalid)
        a = photo(finding())
        self.assertEqual(result(a,a,confirmed=False)["priority"],"INSUFFICIENT")
        with self.assertRaises(ValidationError):
            result(a,a,confirmed=False,save=True)
