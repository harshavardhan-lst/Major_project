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
    def test_secondary_uncertainty_can_raise_only_the_upper_bound(self):
        pending = finding(None, None, id="other", damage="spalling", presence="unresolved", location="")
        high = photo(finding(3, 2), pending)
        low = photo(finding())
        for pair, expected in [([high, low], "A_FIRST"), ([low, high], "B_FIRST"),
                               ([photo(finding(3, 2)), photo(finding(), pending)], "INSUFFICIENT")]:
            base, result = evaluate(pair)
            self.assertEqual(base["priority"], "INSUFFICIENT")
            self.assertEqual(result["outcome"], expected)
        self.assertEqual(result["cards"][1]["range"], ["Low", "High"])
        self.assertIn("missing concrete", result["explanation"][2])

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

    def test_display_cue_does_not_claim_structural_effect_or_finish_clipped_text(self):
        from src.bridge_inspection.priority import display_cue
        self.assertEqual(display_cue("A line on the pier, indicating stress"), "A line on the pier")
        self.assertIsNone(display_cue("Rusted bars with the t1"))
        self.assertIsNone(display_cue("Evidence of structural failure"))
        self.assertEqual(display_cue("Rust on steel bars"), "Rust on steel bars")

    def test_field_task_is_reversible_and_never_grades_or_overrides_review(self):
        from src.bridge_inspection.priority import field_check
        def bundle(steel):
            labels = ["corrosion", "exposed_reinforcement"] if steel else ["crack"]
            rows = [dict(damage=k, candidate_zone="lower right", screened=True, conflict=False, note=None, region="detector + mask",
                         effect=None, extent=None, cue="rust on the steel reinforcing bars") for k in labels]
            card = dict(view="limited", unresolved=[], rows=rows, component="concrete column",
                        guidance=[dict(damage=labels[-1], source_id="fhwa-ltbp-structural-concrete-spalls",
                          url="https://www.fhwa.dot.gov/publications/research/infrastructure/structures/ltbp/16007/048.cfm")])
            s = sample()
            s.run_kind, s.inference_mode = "model", "local_cpu_validation"
            s.target_review.predictions = {k: "yes" if k in labels else "no" for k in s.target_review.predictions}
            s.vision.attempts = [NS(prompt_variant="blind_survey", status="parsed",
                raw_response='{"ambiguous":false,"view":"limited","corrosion":{"region":"lower"},'
                             '"exposed_reinforcement":{"region":"lower"}}')]
            mask = dict(method="qwen_gate", pairwise_overlap=[dict(classes=labels, intersection_pixels=5)])
            draft = photo(*(finding(None,None,id=k, damage=k, presence="unresolved",location="",confirmed=False)
                            for k in labels), visibility="unknown")
            return s, mask, card, draft

        def screen(x, y):
            reports, masks, cards, photos = zip(x, y)
            inputs = Review(photos=photos, comparable=False, confirmed=False, save=False)
            return field_check(reports, masks, cards, inputs)
        a, b = bundle(True), bundle(False)
        self.assertEqual(screen(a,b), "A")
        self.assertEqual(screen(b,a), "B")
        self.assertIsNone(screen(a,a))
        self.assertIsNone(screen(b,b))
        peer = bundle(False)
        peer[0].target_review.predictions["spalling"] = "yes"
        peer[0].vision.attempts[0].raw_response = '{"ambiguous":false,"view":"limited","spalling":{"cue":"line only"}}'
        peer[2]["unresolved"] = ["spalling"]
        peer[2]["rows"].append(dict(screened=False, damage="spalling", detector="yes", note="unresolved"))
        peer[3]["findings"].append(peer[3]["findings"][0] | dict(id="extra", damage="spalling"))
        self.assertEqual(screen(a,peer), "A")
        self.assertEqual(screen(peer,a), "B")
        peer[0].vision.attempts[0].raw_response = '{"ambiguous":false,"view":"limited","spalling":{"cue":"possible steel"}}'
        self.assertIsNone(screen(a,peer))
        peer[2]["unresolved"].append("corrosion")
        self.assertIsNone(screen(a,peer))
        for invalid in ["no rust on reinforcing bars", "rust on a railing near steel bars",
                        "rusted bars or pipes", "painted bars with rust", "the concrete has stains"]:
            x = bundle(True)
            x[2]["rows"][0]["cue"] = invalid
            self.assertIsNone(screen(x,b))
        for change in (lambda x: x[1].update(pairwise_overlap=[]),
                       lambda x: x[2].update(guidance=[]),
                       lambda x: x[2]["rows"][0].update(candidate_zone="upper left"),
                       lambda x: x[2].update(unresolved=["crack"]),
                       lambda x: x[2]["rows"][0].update(conflict=True),
                       lambda x: x[2].update(component="concrete wall"),
                       lambda x: x[3].update(visibility="poor"),
                       lambda x: setattr(x[0].vision.attempts[0], "raw_response", "{}")):
            x = bundle(True)
            change(x)
            self.assertIsNone(screen(x,b))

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
