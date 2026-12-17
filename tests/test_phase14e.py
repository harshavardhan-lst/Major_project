from unittest import TestCase

from experiments.phase14d.evidence import LABELS
from experiments.phase14e.fusion import assess_cue, assemble, fuse, parse_crop
from experiments.phase14e.score import tally


def survey(label, cue, *, view="limited"):
    return dict.fromkeys(LABELS) | {"view": view, "ambiguous": False, "component": "concrete column",
                                   label: {"region": "middle", "cue": cue}}


class Phase14EFusionTests(TestCase):
    def test_positive_full_view_survives_uncertain_or_outside_crop(self):
        whole = survey("crack", "A vertical crack down the center of the concrete column with branching lines.")
        for status in ("uncertain", "outside_view"):
            crop = {"assessment": status, "cue": None, "location": None}
            item = fuse("crack", "yes", whole, crop)
            self.assertEqual(item["state"], "Supported")
            self.assertEqual(item["decision"], "yes")

    def test_sited_physical_contradiction_blocks_promotion(self):
        whole = survey("crack", "A vertical crack along the center of the concrete column.")
        crop = {"assessment": "contradiction", "cue": "A construction joint on the concrete column.", "location": "column"}
        result = fuse("crack", "yes", whole, crop)
        self.assertEqual(result["state"], "Uncertain")
        self.assertEqual(result["crop"]["status"], "contradictory_visual_evidence")

    def test_contradiction_enum_alone_cannot_overrule_an_observation(self):
        whole = survey("crack", "A vertical crack along the center of the concrete column.")
        crop = {"assessment": "contradiction", "cue": "A crack in concrete.", "location": None}
        self.assertEqual(fuse("crack", "yes", whole, crop)["state"], "Supported")

    def test_one_anchored_description_can_support_multiple_defects(self):
        cue = "Concrete is breaking away at the lower edge of the column, exposing reinforcing bars protruding from the concrete."
        for label in ("spalling", "exposed_reinforcement"):
            self.assertEqual(assess_cue(label, cue), "positive_visual_support")
        self.assertNotEqual(assess_cue("corrosion", cue), "positive_visual_support")

    def test_no_credit_for_unanchored_rust_or_generic_concrete_loss(self):
        self.assertNotEqual(assess_cue("corrosion", "A rusty patch on concrete beside a steel rail."), "positive_visual_support")
        self.assertNotEqual(assess_cue("spalling", "Chipped concrete with a crack."), "positive_visual_support")
        self.assertEqual(assess_cue("spalling", "Concrete is not missing at the jagged edge."), "negative_observation")

    def test_rejected_limited_view_claim_is_not_a_negative_reference(self):
        whole = survey("spalling", "No visible spalling on the concrete column.")
        result = fuse("spalling", "no", whole, None)
        self.assertEqual((result["state"], result["decision"]), ("Rejected", "uncertain"))

    def test_observation_can_support_damage_with_extent_unresolved(self):
        whole = survey("crack", "A vertical crack in the center of a concrete column.")
        findings = {label: fuse(label, "yes" if label == "crack" else "no", whole, None) for label in LABELS}
        observation = assemble(whole, findings, []).observation
        self.assertEqual(observation.damage_types, ("crack",))
        self.assertIn("extent:", observation.uncertainty_reason)

    def test_crop_json_requires_all_fields(self):
        with self.assertRaises(ValueError):
            parse_crop('{"assessment":"present","cue":"chipped concrete"}')

    def test_precision_and_recall_distinguish_abstentions_and_unknown_labels(self):
        metrics = tally([("yes", "Yes"), ("yes", "No"), ("uncertain", "Yes"), ("uncertain", "No"), ("yes", None)])
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["fn_including_abstentions"], 1)
        self.assertEqual(metrics["abstention_rate"], 0.5)
        self.assertEqual(metrics["unknown_reference"], 1)
