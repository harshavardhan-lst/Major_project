"""Software-only fixtures. No inference or engineering ground truth."""
from itertools import product
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

from backend.local_cpu import InspectionJob
from src.bridge_inspection.bvdi import Review, compare, interval
from src.bridge_inspection.priority import preliminary
from src.bridge_inspection.retrieval.references import EngineeringReference, RetrievalResult
from src.bridge_inspection.retrieval.scope import applicable
from test_bvdi import finding, photo


def context():
    ref = EngineeringReference("Fixture", "source", "FLD-DC-VIC-005 § 3", category="guideline",
                               source_url="https://www.fhwa.dot.gov/", excerpt="Fixture",
                               damage_types=("crack",), source_id="fhwa-ltbp-concrete-cracks")
    return RetrievalResult("retrieved", "", (ref,))


def sample(extent="localized", effect="superficial"):
    attr = NS(evidence="fixture", incomplete_description=False, extent=extent,
              appearance=effect, physical_observations=())
    item = NS(damage_type="crack", damage_location="upper", visual_attributes=attr,
              visual_extent=extent.title(), visual_severity=NS(rules_fired=[]))
    target = NS(view_quality="clear", predictions=dict(crack="yes", corrosion="no",
                spalling="no", exposed_reinforcement="no"), findings=[item],
                screening_notes=None, unresolved_damage_types=[])
    obs = NS(response_status="parsed", damage_types=["crack"], visible_evidence="crack=vertical line",
             uncertainty_reason=None, bridge_component="concrete pillar")
    return NS(vision=NS(observation=obs), target_review=target, reasoning=None)


def evaluate(pair, *, reports=None, refs=None, masks=(None,None), comparable=True, confirmed=True):
    review = Review(photos=pair, comparable=comparable, confirmed=confirmed, save=False)
    result = compare(review, [{"crack"}, {"crack"}])
    extra = preliminary(reports or [sample(),sample()], refs or [context(),context()], masks, review, result)
    return result, extra


class EvidencePriorityTests(TestCase):
    def test_all_completions_and_reversal(self):
        cells = list(product((None,1,2,3), (None,1,2)))
        for a,b in product(cells, repeat=2):
            bvdi, screen = evaluate([photo(finding(*a)),photo(finding(*b))])
            left, right = interval(*a), interval(*b)
            expected = ("A_FIRST" if left[0] > right[1] else "B_FIRST" if right[0] > left[1]
                        else "EQUAL" if None not in (*a,*b) and left == right else "INSUFFICIENT")
            self.assertEqual(screen["outcome"], expected)
            if None in (*a,*b):
                self.assertEqual(bvdi["priority"], "INSUFFICIENT")
            self.assertEqual(len(screen["explanation"]), 3)
            for line in screen["explanation"]:
                self.assertRegex(line, r"^[^.!?]+\.$")

    def test_missing_evidence_and_contradictions_block_even_disjoint_intervals(self):
        pair = [photo(finding(3,2)),photo(finding())]
        for kwargs in (dict(comparable=False), dict(refs=[context(),RetrievalResult("unavailable","")]),
                       dict(confirmed=False)):
            self.assertEqual(evaluate(pair,**kwargs)[1]["outcome"], "INSUFFICIENT")
        for override in (dict(visibility="limited"), dict(findings=[finding(3,2,location="unknown")]),
                         dict(findings=[finding(3,2,contradictory=True)]),dict(findings=[])):
            self.assertEqual(evaluate([pair[0] | override,pair[1]])[1]["outcome"], "INSUFFICIENT")

    def test_diagnostic_pixels_and_unsupported_predictions_cannot_supply_damage(self):
        reports = [sample(),sample()]
        reports[0].target_review.predictions["spalling"] = "yes"
        mask = {"classes":{"spalling":{"pixels":123,"supported":True}}}
        pair = [photo(finding(3,2)),photo(finding())]
        _, screen = evaluate(pair, reports=reports, masks=(mask,None), confirmed=False)
        self.assertEqual(screen["outcome"],"INSUFFICIENT")
        self.assertFalse(screen["cards"][0]["rows"][-1]["screened"])
        self.assertNotIn("missing concrete",screen["explanation"][0])

    def test_model_only_screen_is_separate_and_requires_comparability(self):
        pair = [photo(finding(None,None,presence="unresolved",location="",confirmed=False),
                      visibility="unknown") for _ in range(2)]
        reports = [sample("widespread","uncertain"),sample()]
        opts = dict(reports=reports,confirmed=False)
        base,screen = evaluate(pair,**opts)
        self.assertEqual((base["priority"],screen["outcome"]),("INSUFFICIENT","A_FIRST"))
        self.assertEqual(evaluate(pair,comparable=False,**opts)[1]["outcome"],"INSUFFICIENT")
        reports[0].target_review.view_quality = "limited"
        self.assertEqual(evaluate(pair,**opts)[1]["outcome"],"INSUFFICIENT")

    def test_partial_attribute_location_cannot_prefill_a_saved_report(self):
        pair = [photo(finding(None, None, presence="unresolved", location="", confirmed=False),
                      visibility="unknown") for _ in range(2)]
        report = sample()
        attr = report.target_review.findings[0].visual_attributes
        attr.incomplete_description = True
        attr.location = "upper"
        _, screen = evaluate(pair, reports=[report, sample()], confirmed=False)
        card = screen["cards"][0]
        row, = card["rows"]
        self.assertTrue(row["screened"])
        self.assertEqual((row["location"], row["extent"], row["effect"]), (None, None, None))
        self.assertIn("location", card["gap"])
        self.assertIn("incomplete", row["note"])
        # A separate survey location can still stand on its own.
        attr.location = None
        _, screen = evaluate(pair, reports=[report, sample()], confirmed=False)
        self.assertEqual(screen["cards"][0]["rows"][0]["location"], "upper")

    def test_scope(self):
        self.assertFalse(applicable("fhwa-ltbp-steel-corrosion","bridge pillar"))
        self.assertFalse(applicable("fhwa-ltbp-deck-spalls","concrete column"))
        self.assertFalse(applicable("fhwa-ltbp-concrete-cracks","steel girder"))
        self.assertTrue(applicable("fhwa-ltbp-structural-concrete-spalls","pier"))
        self.assertTrue(applicable("fhwa-ltbp-steel-corrosion","steel girder"))

    def test_conflicting_guidance_and_inapplicable_components(self):
        pair = [photo(finding(3,2)),photo(finding())]
        refs = [replace(context(), references=(replace(context().references[0],
                review_topic="check", review_position=value),)) for value in ("one", "two")]
        screen = evaluate(pair, refs=refs)[1]
        self.assertEqual(screen["outcome"], "INSUFFICIENT")
        self.assertIn("Conflicting",screen["explanation"][2])
        other = sample()
        other.vision.observation.bridge_component = "steel girder"
        screen = evaluate(pair, reports=[sample(),other])[1]
        self.assertEqual(screen["outcome"], "INSUFFICIENT")
        self.assertFalse(screen["cards"][1]["guidance"])

    def test_missing_fields_do_not_force_an_equal_grade_or_ask_about_a_dominated_finding(self):
        pair = [photo(finding(3,2),finding(1,None,id="other")),photo(finding(3,None))]
        screen = evaluate(pair)[1]
        self.assertEqual(screen["outcome"], "INSUFFICIENT")
        self.assertIsNone(screen["cards"][0]["gap"])
        self.assertIn("material change",screen["cards"][1]["gap"])

    def test_probe_reuse_withholds_on_failed_switch(self):
        for failed in (False,True):
            job = InspectionJob.__new__(InspectionJob)
            job.data,job.options = {},NS(cold_detector=False)
            job.request = Mock(side_effect=lambda *a,**kw: dict(raw="Yes" if kw["adapter_on"] and not failed else "No"))
            row = {"image":"fixture", "requests":[]}
            if failed:
                with self.assertRaises(ValueError):
                    job.guarded_detection(None,row,"pixels")
                self.assertNotIn("predictions",row)
            else:
                self.assertEqual(len(job.guarded_detection(None,row,"pixels")),4)
                self.assertEqual(set(row["predictions"].values()),{"yes"})
            self.assertEqual(job.request.call_count,6)
            self.assertEqual([c.kwargs["adapter_on"] for c in job.request.call_args_list if c.kwargs.get("probe")],
                             [False,True,False])
