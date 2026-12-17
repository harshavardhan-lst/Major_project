from unittest import TestCase

from PIL import Image

from experiments.phase14d.evidence import LABELS
from experiments.phase14f.semantic import decide, examine_clarification, parse_clarification, read_observation
from experiments.phase14f.validate import targeted_box


def survey(label, cue):
    return dict.fromkeys(LABELS) | {"view": "clear", "ambiguous": False, "component": "concrete beam",
                                   label: {"cue": cue, "region": "lower"}}


class SemanticEvidenceTests(TestCase):
    def test_equivalent_loss_with_physical_boundary(self):
        for cue in ("A section of concrete has been partially removed with exposed aggregate.",
                    "A patch of broken concrete has a rough, jagged boundary.",
                    "Concrete is breaking away exposing steel reinforcement."):
            result = read_observation("spalling", cue)
            self.assertEqual(result["status"], "positive_visual_support")
            self.assertIn("missing_or_detached_concrete", result["features"])

    def test_material_loss_requires_more_than_label_edge_or_stain(self):
        for cue in ("Concrete spalling.", "A crack with a broken edge indicating spalling.",
                    "Concrete is not removed but exposed aggregate is visible.", "Chipped concrete with a crack."):
            self.assertNotEqual(read_observation("spalling", cue)["status"], "positive_visual_support")

    def test_oxidation_attaches_to_metal_without_a_severity_adjective(self):
        self.assertEqual(read_observation("corrosion", "Rust on the lower edge of a metal rail.")["status"],
                         "positive_visual_support")
        self.assertNotEqual(read_observation("corrosion", "Rust-colored deposits on concrete beside a steel rail.")["status"],
                            "positive_visual_support")

    def test_reinforcement_distinguished_from_external_hardware(self):
        self.assertEqual(read_observation("exposed_reinforcement", "Steel bars protruding from damaged concrete.")["status"],
                         "positive_visual_support")
        self.assertNotEqual(read_observation("exposed_reinforcement", "A bolt and metal bar attached to concrete railing.")["status"],
                            "positive_visual_support")

    def test_disagreement_keeps_uncertainty_even_with_positive_detector(self):
        whole = survey("spalling", "Missing concrete and exposed aggregate at the bottom.")
        item = {"feature": "intact_cover_or_line_only", "cue": "Broken concrete with exposed aggregate."}
        self.assertEqual(examine_clarification("spalling", item)["status"], "contradictory_structured_response")
        self.assertEqual(decide("spalling", "yes", whole, item)["state"], "Uncertain")

    def test_detector_only_and_option_only_do_not_publish(self):
        whole = survey("spalling", "Concrete spalling.")
        item = {"feature": "missing_or_detached_concrete", "cue": "exposed aggregate"}
        self.assertEqual(decide("spalling", "yes", whole, item)["state"], "Uncertain")

    def test_grounded_clarification_can_resolve_insufficient_full_view(self):
        whole = survey("spalling", "A broken line.")
        option = {"feature": "missing_or_detached_concrete", "cue": "Missing concrete with a jagged recess."}
        self.assertEqual(decide("spalling", "yes", whole, option)["state"], "Supported")
        self.assertEqual(decide("spalling", "no", whole, option)["state"], "Uncertain")

    def test_controlled_schema_does_not_accept_a_class_name_as_a_feature(self):
        with self.assertRaises(ValueError):
            parse_clarification('{"spalling":{"feature":"spalling","cue":null}}', ["spalling"])

    def test_crop_falls_back_to_whole_image_for_disagreement_or_unrelated_class(self):
        with Image.new("RGB", (100, 100)) as image:
            self.assertIsNone(targeted_box(image, ["spalling"], survey("spalling", "A missing patch at top edge.")))
            self.assertIsNone(targeted_box(image, ["corrosion"], survey("corrosion", "Rust on the lower rail.")))
            self.assertEqual(targeted_box(image, ["spalling"], survey("spalling", "A missing patch near the base.")),
                             (0, 32, 100, 100))
