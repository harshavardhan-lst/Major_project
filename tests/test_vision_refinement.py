import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from PIL import Image

from src.bridge_inspection.vision.inspection import observe_image
from src.bridge_inspection.vision.refined import (
    CONTRACT, INITIAL_VARIANT, PROMPTS, evidence_by_damage, uncertainty_scopes, validate,
)
from src.bridge_inspection.vision.severity import assess_severity
from src.bridge_inspection.vision.structured import parse_observation


def response(labels="spalling", evidence="spalling=Visible loss of concrete surface material at an edge.",
             limitation="none", location="lower edge", component="concrete pier"):
    return (f"Component: {component}\nDamage: {labels}\nLocation: {location}\n"
            f"Evidence: {evidence}\nUncertainty: {limitation}")


class RefinedObservationTests(TestCase):
    def test_spalling_with_extent_uncertainty_preserves_damage(self):
        observation, failure = validate(response(limitation="extent: The depth and overall extent cannot be determined."))
        self.assertIsNone(failure)
        self.assertEqual(observation.response_status, "parsed")
        self.assertEqual(observation.damage_types, ("spalling",))
        self.assertEqual(assess_severity(observation).rules_fired, ("limited_extent_or_view",))
        self.assertEqual(assess_severity(observation).level, "Uncertain")

    def test_corrosion_with_uncertain_material_loss(self):
        observation, failure = validate(response("corrosion", "corrosion=Orange rust around a steel bolt.",
                                                "extent: Material loss cannot be determined.", component="steel connection"))
        self.assertIsNone(failure)
        self.assertEqual(observation.damage_types, ("corrosion",))
        self.assertEqual(assess_severity(observation).level, "Uncertain")

    def test_component_location_and_quality_are_distinct(self):
        observation, failure = validate(response(
            evidence="spalling=Localized shallow chipped concrete.",
            limitation="component: The wider assembly is outside the frame.", component="none",
        ))
        self.assertIsNone(failure)
        self.assertEqual(assess_severity(observation).level, "Low")
        observation, failure = validate(response(
            location="none", limitation="location: Orientation outside the frame is unclear. | image_quality: Fine details are blurred.",
        ))
        self.assertIsNone(failure)
        self.assertEqual(set(uncertainty_scopes(observation.uncertainty_reason)), {"location", "image_quality"})
        self.assertEqual(assess_severity(observation).level, "Uncertain")

    def test_identity_uncertainty_abstains(self):
        observation, failure = validate(response("uncertain", "none", "identity: A seam and fracture cannot be distinguished."))
        self.assertIsNone(failure)
        self.assertEqual(observation.damage_types, ("uncertain",))
        self.assertEqual(observation.response_status, "model_uncertain")
        for limitation in ("identity: Spalling cannot be confirmed.", "extent: Cannot confirm exposed reinforcement.",
                           "extent: Unclear whether there is a crack."):
            with self.subTest(limitation=limitation):
                observation, failure = validate(response(limitation=limitation))
                self.assertEqual(failure, "uncertainty")
                self.assertEqual(observation.damage_types, ("uncertain",))

    def test_multilabel_requires_individual_evidence(self):
        observation, failure = validate(response(
            "crack, spalling", "spalling=Missing concrete exposes rough aggregate. | crack=A jagged fracture crosses the joint.",
            location="along the joint",
        ))
        self.assertIsNone(failure)
        self.assertEqual(observation.damage_types, ("crack", "spalling"))
        self.assertEqual(evidence_by_damage(observation)["crack"], "A jagged fracture crosses the joint.")

    def test_valid_visible_reinforcement(self):
        observation, failure = validate(response("exposed_reinforcement", "exposed_reinforcement=Ribbed steel bars protrude through a concrete cavity."))
        self.assertIsNone(failure)
        self.assertEqual(observation.damage_types, ("exposed_reinforcement",))

    def test_rejects_unsubstantiated_and_out_of_scope_evidence(self):
        cases = (
            response(evidence="none"), response(evidence="Damage is visible along the edge."),
            response(evidence="spalling=There is visible spalling."),
            response(evidence="spalling=The concrete is not chipped along this edge."),
            response("spalling, crack"),
            response(evidence="spalling=Missing concrete and a jagged crack at the edge."),
            response("crack", "crack=A straight joint divides two surfaces."),
            response("crack", "crack=A narrow line along the joint."),
            response("corrosion", "corrosion=Orange-brown stains on concrete."),
            response("exposed_reinforcement", "exposed_reinforcement=Exposed steel bars might be shadows."),
            response(evidence="spalling=Missing concrete is 30 mm deep."),
            response(location="next to visible cracks"),
        )
        for raw in cases:
            with self.subTest(raw=raw):
                observation, failure = validate(raw)
                self.assertEqual(failure, "evidence")
                self.assertEqual(observation.damage_types, ("uncertain",))
                self.assertIsNone(observation.visible_evidence)

    def test_no_visible_damage_rules_and_malformed_responses(self):
        clear = "no_visible_damage=The photographed concrete surface is intact."
        observation, failure = validate(response("no_visible_damage", clear, location="none"))
        self.assertIsNone(failure)
        self.assertEqual(observation.damage_types, ("no_visible_damage",))
        cases = (
            (response("no_visible_damage, spalling"), "labels"), (response("spalling, uncertain"), "labels"),
            (response("spalling, spalling"), "labels"), ("", "fields"), ("Yes.", "fields"),
            (response() + "\nExtra: fabricated", "fields"), (response(limitation="The angle is unclear."), "uncertainty"),
            (response(limitation="unknown"), "uncertainty"), (response(limitation=""), "uncertainty"),
            (response("no_visible_damage", clear, "image_quality: The edge is blurry.", "none"), "uncertainty"),
            (response("no_visible_damage", "no_visible_damage=Unclear if the concrete surface is intact.", location="none"), "evidence"),
            (response("no_visible_damage", "no_visible_damage=The image does not show a continuous surface.", location="none"), "evidence"),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                observation, failure = validate(raw)
                self.assertEqual(failure, expected)
                self.assertEqual(observation.response_status, "fallback")

    def test_correction_uses_failure_selector_and_keeps_only_supported_label(self):
        backend = Mock(observation_contract=CONTRACT)
        backend.generate.side_effect = (response("spalling, crack"), response())
        with Image.new("RGB", (12, 12)) as image:
            result = observe_image(backend, image)
        selector = f"{CONTRACT}_fix_evidence"
        self.assertEqual([attempt.prompt_variant for attempt in result.attempts], [INITIAL_VARIANT, selector])
        self.assertEqual(result.observation.damage_types, ("spalling",))
        self.assertEqual(backend.generate.call_args_list[1].args, (image, PROMPTS[selector]))
        self.assertEqual(backend.generate.call_args.kwargs, {"max_new_tokens": 150})

    def test_hosted_failure_responses_remain_safe_without_a_new_model_answer(self):
        path = Path(__file__).parent / "fixtures/phase11g_hosted_responses.json"
        fixture = json.loads(path.read_text(encoding="utf-8"))
        raws = fixture["responses"]
        self.assertEqual([parse_observation(raw).uncertainty_reason for raw in raws], fixture["legacy_reasons"])
        backend = Mock(observation_contract=CONTRACT)
        backend.generate.side_effect = raws
        with Image.new("RGB", (12, 12)) as image:
            result = observe_image(backend, image)
        self.assertEqual([attempt.raw_response for attempt in result.attempts], raws)
        self.assertEqual(result.attempts[1].prompt_variant, f"{CONTRACT}_fix_fields")
        self.assertEqual(result.observation.damage_types, ("uncertain",))
        self.assertEqual(result.observation.response_status, "fallback")
        self.assertEqual(backend.generate.call_count, 2)
