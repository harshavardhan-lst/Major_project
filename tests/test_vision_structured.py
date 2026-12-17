from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import Mock, patch

from src.bridge_inspection.vision.__main__ import main
from src.bridge_inspection.vision.structured import STRUCTURED_PROMPT, parse_observation


def response(damage="crack", evidence="A thin branching fissure.", location="Lower pier face", uncertainty="none"):
    return f"Component: pier\nDamage: {damage}\nLocation: {location}\nEvidence: {evidence}\nUncertainty: {uncertainty}"


class StructuredParsingTests(unittest.TestCase):
    def test_parses_one_label_and_retains_unmodified_raw_response(self):
        raw = "  \n" + response() + "\n"
        obs = parse_observation(raw)
        self.assertEqual(obs.damage_types, ("crack",))
        self.assertEqual(obs.bridge_component, "pier")
        self.assertEqual(obs.damage_location, "Lower pier face")
        self.assertEqual(obs.visible_evidence, "A thin branching fissure.")
        self.assertIsNone(obs.uncertainty_reason)
        self.assertEqual(obs.response_status, "parsed")
        self.assertEqual(obs.raw_model_response, raw)

    def test_multiple_labels_with_support_and_plain_text_fence(self):
        fence = chr(96) * 3
        raw = response("Spalling, exposed_reinforcement", "Chipped concrete around exposed steel bars.")
        obs = parse_observation(f"{fence}text\n{raw}\n{fence}")
        self.assertEqual(obs.response_status, "parsed")
        self.assertEqual(obs.damage_types, ("spalling", "exposed_reinforcement"))

    def test_reasoned_uncertainty_does_not_require_damage_location_or_evidence(self):
        obs = parse_observation(response("uncertain", "none", "none", "Shadow hides the pier face."))
        self.assertEqual(obs.damage_types, ("uncertain",))
        self.assertEqual(obs.response_status, "model_uncertain")
        self.assertEqual(obs.uncertainty_reason, "Shadow hides the pier face.")
        self.assertIsNone(obs.visible_evidence)

    def test_explicit_negative_requires_clear_surface_evidence(self):
        obs = parse_observation(response(
            "no_visible_damage", "The visible face is intact, without cracks or flaking.", "none"
        ))
        self.assertEqual(obs.damage_types, ("no_visible_damage",))
        self.assertEqual(obs.response_status, "parsed")

    def test_invalid_responses_abstain_without_inventing_evidence(self):
        cases = {
            "empty": " \n",
            "yes": "Yes.",
            "no": "No!",
            "prompt echo": STRUCTURED_PROMPT,
            "old partial echo": "Yes, the visible structural component if possible.",
            "malformed": "definitely a crack",
            "truncated": response().split("\nUncertainty:")[0],
            "duplicate field": response() + "\nDamage: corrosion",
            "unsupported": response("mold"),
            "repeated label": response("crack, crack"),
            "negative with damage": response("no_visible_damage, crack"),
            "uncertain with damage": response("uncertain|crack"),
            "uncertain without reason": response("uncertain"),
            "definite despite uncertainty": response(uncertainty="View blocked by a beam."),
            "missing evidence": response(evidence="none"),
            "missing location": response(location="unknown"),
            "negated evidence": response(evidence="No visible fissure on the pier."),
            "negated suffix": response(evidence="Fissures are not visible on this pier."),
            "unlisted evidence": response(evidence="A thin fissure beside rusty stains."),
            "missing support for one label": response("crack,spalling"),
            "negative contradicts evidence": response("no_visible_damage", "A visible fissure.", "none"),
            "negative despite blur": response("no_visible_damage", "Surface is smooth but blurry.", "none"),
            "negative despite broken surface": response("no_visible_damage", "The surface is not intact.", "none"),
            "negative without description": response("no_visible_damage", "No visible damage.", "none"),
            "measurement": response(evidence="A 3 mm fissure."),
            "confidence": response(evidence="A branching fissure with 95% confidence."),
            "hidden damage": response(evidence="A fissure extends into hidden corrosion."),
            "safety": response(evidence="A fissure makes the pier unsafe."),
            "maintenance": response(evidence="A fissure requires repair."),
        }
        for name, raw in cases.items():
            with self.subTest(name=name):
                obs = parse_observation(raw)
                self.assertEqual(obs.damage_types, ("uncertain",))
                self.assertEqual(obs.response_status, "fallback")
                self.assertEqual(obs.raw_model_response, raw)
                self.assertTrue(obs.uncertainty_reason)
                self.assertIsNone(obs.bridge_component)
                self.assertIsNone(obs.damage_location)
                self.assertIsNone(obs.visible_evidence)


class StructuredRoutingTests(unittest.TestCase):
    def test_generation_switches_prompt_without_switching_settings(self):
        from src.bridge_inspection.vision import inference

        image = Mock()
        processor = Mock()
        model = Mock()
        processor.return_value.to.return_value = {"input_ids": inference.torch.tensor([[1, 2]])}
        model.generate.return_value = inference.torch.tensor([[1, 2, 3]])
        processor.decode.return_value = "\n" + response() + "\n"
        for run, expected in ((inference.describe_image, inference.INSPECTION_PROMPT),
                              (inference.identify_damage, STRUCTURED_PROMPT)):
            with self.subTest(prompt=expected):
                result = run(processor, model, image)
                message = processor.apply_chat_template.call_args.args[0][0]["content"]
                self.assertEqual(message, [{"type": "image"}, {"type": "text", "text": expected}])
                self.assertEqual(processor.call_args.kwargs["images"], [image])
                self.assertEqual(processor.call_args.kwargs["size"], {"longest_edge": 1024})
                kwargs = model.generate.call_args.kwargs.copy()
                kwargs.pop("input_ids")
                self.assertEqual(kwargs, {"max_new_tokens": 150, "do_sample": False, "num_beams": 1})
                self.assertEqual(processor.decode.call_args.args[0].tolist(), [3])
                if run is inference.describe_image:
                    self.assertEqual(result, response())
                else:
                    self.assertEqual(result.raw_model_response, "\n" + response() + "\n")

    def test_structured_cli_is_cache_only_and_prints_json_even_for_empty_response(self):
        from src.bridge_inspection.vision import inference

        image = Mock(width=20, height=10)
        stdout, stderr = StringIO(), StringIO()
        with (
            patch("sys.argv", ["vision", "--structured", "fixture.jpg"]),
            patch("src.bridge_inspection.vision.__main__.load_image", return_value=(image, (20, 10))),
            patch.object(inference, "load_model", return_value=("processor", "model")) as loader,
            patch.object(inference, "_generate_response", return_value=""),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 0)
        loader.assert_called_once_with("256m", local_files_only=True)
        self.assertEqual(json.loads(stdout.getvalue())["damage_types"], ["uncertain"])
        self.assertIn("Inference time:", stderr.getvalue())

    def test_structured_cli_rejects_500m_before_opening_image(self):
        with (
            patch("sys.argv", ["vision", "--structured", "--model", "500m", "fixture.jpg"]),
            patch("src.bridge_inspection.vision.__main__.load_image") as load_image,
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as stopped,
        ):
            main()
        self.assertEqual(stopped.exception.code, 2)
        load_image.assert_not_called()
