from contextlib import redirect_stdout
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import UUID

from PIL import Image

from experiments.cloud.phase5_7.qwen_adapter import Qwen3VLAdapter
from experiments.cloud.phase5_8.batch import REFINED_PROMPT
from src.bridge_inspection.__main__ import main
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json, render_markdown
from src.bridge_inspection.synthetic_demo import SYNTHETIC_RESPONSE, SyntheticDemoBackend, create_synthetic_image
from src.bridge_inspection.vision.inspection import VisionBackendError, observe_image
from src.bridge_inspection.vision.qwen import CachedQwenBackend
from src.bridge_inspection.vision.severity import assess_severity
from src.bridge_inspection.vision.structured import parse_observation


def synthetic_observation(damage, evidence, location="lower edge", uncertainty="none"):
    return (
        f"Component: synthetic test panel\nDamage: {damage}\nLocation: {location}\n"
        f"Evidence: {evidence}\nUncertainty: {uncertainty}"
    )


def scripted_backend(*responses):
    backend = SyntheticDemoBackend()
    backend.generate = Mock(side_effect=responses)
    return backend


class ObservationTests(unittest.TestCase):
    def test_uses_exact_refined_prompt_and_accepts_valid_labels_without_retry(self):
        raw = synthetic_observation("crack, spalling", "An isolated hairline crack beside shallow chipped concrete.")
        backend = scripted_backend(raw)
        with Image.new("RGB", (32, 32)) as image:
            result = observe_image(backend, image)
            backend.generate.assert_called_once_with(image, REFINED_PROMPT, max_new_tokens=150)
        self.assertEqual(result.observation.damage_types, ("crack", "spalling"))
        self.assertEqual(result.attempts[0].raw_response, raw)

    def test_retry_after_inconsistent_evidence_preserves_both_raw_responses(self):
        inconsistent = synthetic_observation("spalling", "Chipped concrete and exposed reinforcement.")
        backend = scripted_backend(inconsistent, SYNTHETIC_RESPONSE)
        with Image.new("RGB", (32, 32)) as image:
            result = observe_image(backend, image)
        self.assertEqual(result.observation.damage_types, ("spalling",))
        self.assertEqual([attempt.raw_response for attempt in result.attempts], [inconsistent, SYNTHETIC_RESPONSE])
        self.assertIn("did not list", result.attempts[0].validation_reason)
        self.assertIn("Inspect the image again", backend.generate.call_args.args[1])
        self.assertNotIn(inconsistent, backend.generate.call_args.args[1])
        self.assertEqual(backend.generate.call_count, 2)

    def test_two_malformed_responses_abstain(self):
        backend = scripted_backend("Yes.", "Damage: no_visible_damage, crack")
        with Image.new("RGB", (32, 32)) as image:
            result = observe_image(backend, image)
        self.assertEqual(result.observation.damage_types, ("uncertain",))
        self.assertEqual(result.observation.response_status, "fallback")
        self.assertIsNone(result.observation.visible_evidence)
        self.assertEqual(len(result.attempts), 2)

    def test_explicit_uncertainty_is_accepted_without_retry(self):
        backend = scripted_backend(synthetic_observation("uncertain", "none", "none", "Blurred image texture."))
        with Image.new("RGB", (32, 32)) as image:
            result = observe_image(backend, image)
        self.assertEqual(result.observation.response_status, "model_uncertain")
        self.assertEqual(assess_severity(result.observation).level, "Uncertain")
        backend.generate.assert_called_once()

    def test_backend_error_is_uncertain_and_does_not_retry(self):
        backend = scripted_backend(VisionBackendError("synthetic timeout"))
        with Image.new("RGB", (32, 32)) as image:
            result = observe_image(backend, image)
        self.assertEqual(result.observation.damage_types, ("uncertain",))
        self.assertEqual(result.observation.response_status, "backend_error")
        self.assertIsNone(result.attempts[0].raw_response)
        backend.generate.assert_called_once()


class SeverityTests(unittest.TestCase):
    def test_same_damage_type_has_different_severity_with_different_evidence(self):
        for evidence, expected, rule in (
            ("Localized shallow spalling.", "Low", "localized_and_superficial"),
            ("Repeated patches of spalling.", "Moderate", "distributed_or_pronounced"),
            ("Extensive spalling with deep cavities.", "High", "widespread_and_pronounced"),
            ("Chipped concrete is visible.", "Uncertain", "insufficient_extent_or_appearance"),
            ("Localized spalling and widespread spalling.", "Uncertain", "conflicting_visual_cues"),
            ("Localized spalling with a deep cavity.", "Moderate", "distributed_or_pronounced"),
            ("Extensive spalling. No deep cavities.", "Moderate", "distributed_or_pronounced"),
            ("Spalling with possible extensive material loss.", "Uncertain", "insufficient_extent_or_appearance"),
            ("Spalling in a blurred area.", "Uncertain", "insufficient_view"),
        ):
            with self.subTest(evidence=evidence):
                observation = parse_observation(synthetic_observation("spalling", evidence))
                self.assertEqual(observation.response_status, "parsed")
                result = assess_severity(observation)
                self.assertEqual(result.level, expected)
                self.assertIn(rule, result.rules_fired)
                self.assertTrue(result.justification)

    def test_clear_view_without_damage_is_low_and_contradictions_are_uncertain(self):
        clear = parse_observation(synthetic_observation("no_visible_damage", "The concrete face is smooth and intact.", "none"))
        contradictory = parse_observation(synthetic_observation("no_visible_damage", "A visible crack in a smooth surface.", "none"))
        self.assertEqual(assess_severity(clear).rules_fired, ("clear_view_no_visible_damage",))
        self.assertEqual(assess_severity(contradictory).level, "Uncertain")


class PipelineTests(unittest.TestCase):
    def test_end_to_end_json_and_markdown_keep_model_trace_and_synthetic_marker(self):
        backend = scripted_backend("unparseable mock response", SYNTHETIC_RESPONSE)
        with TemporaryDirectory() as directory:
            image_path = Path(directory) / "synthetic_test_panel.png"
            with Image.new("L", (1600, 800)) as image:
                image.save(image_path)
            report = InspectionPipeline(backend).inspect(image_path)
        data = json.loads(render_json(report))
        self.assertEqual(data["run_kind"], "synthetic")
        self.assertEqual(data["model"], {"name": "synthetic/scripted-fixture", "revision": "demo-v1"})
        self.assertEqual(data["image"]["oriented_dimensions"], [1600, 800])
        self.assertEqual(data["image"]["processed_dimensions"], [1024, 512])
        self.assertEqual(data["image"]["color_mode"], "RGB")
        self.assertEqual(data["vision"]["attempts"][0]["raw_response"], "unparseable mock response")
        self.assertEqual(data["vision"]["attempts"][1]["raw_response"], SYNTHETIC_RESPONSE)
        self.assertTrue(data["human_inspector_review_required"])
        self.assertTrue(UUID(data["inspection_id"]).version == 4)
        self.assertIsNotNone(datetime.fromisoformat(data["inspected_at_utc"]).tzinfo)
        self.assertEqual(data["reference_status"], "not_configured")
        self.assertEqual(data["retrieved_engineering_references"], [])
        self.assertEqual(data["visual_severity"]["level"], "Low")
        markdown = render_markdown(report)
        self.assertIn("SYNTHETIC DEMONSTRATION", markdown)
        self.assertIn("Human inspector review required", markdown)
        self.assertIn("No references retrieved", markdown)
        self.assertNotIn("unparseable mock response", markdown)
        for call in backend.generate.call_args_list:
            self.assertNotIn(image_path.name, call.args[1])

    def test_invalid_image_stops_before_backend(self):
        backend = scripted_backend(SYNTHETIC_RESPONSE)
        with TemporaryDirectory() as directory:
            invalid = Path(directory) / "invalid.png"
            invalid.write_text("synthetic invalid bytes", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Cannot decode image"):
                InspectionPipeline(backend).inspect(invalid)
        backend.generate.assert_not_called()

    def test_retrieval_port_receives_validated_observation_and_severity(self):
        retriever = Mock()
        retriever.retrieve.return_value = ()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.png"
            create_synthetic_image(path)
            report = InspectionPipeline(SyntheticDemoBackend(), retriever=retriever).inspect(path)
        retriever.retrieve.assert_called_once_with(report.vision.observation, report.visual_severity)
        self.assertEqual(report.reference_status, "no_matches")

    def test_synthetic_cli_writes_both_reports(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            output = Path(directory)
            self.assertEqual(main(["synthetic-demo", "--output-dir", directory]), 0)
            result, = output.glob("synthetic_*.json")
            self.assertEqual(json.loads(result.read_text(encoding="utf-8"))["run_kind"], "synthetic")
            self.assertIn("SYNTHETIC DEMONSTRATION", result.with_suffix(".md").read_text(encoding="utf-8"))

    def test_qwen_wrapper_reuses_lazily_loaded_offline_model(self):
        processor, model = object(), object()
        with (
            TemporaryDirectory() as directory,
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache") as cleanup,
            patch.object(Qwen3VLAdapter, "load", return_value=(processor, model)) as load,
            patch.object(Qwen3VLAdapter, "generate", return_value=(SYNTHETIC_RESPONSE, {})) as generate,
            Image.new("RGB", (32, 32)) as image,
        ):
            cache = Path(directory)
            with CachedQwenBackend(cache) as backend:
                load.assert_not_called()
                backend.generate(image, "synthetic prompt", max_new_tokens=150)
                backend.generate(image, "synthetic retry", max_new_tokens=150)
            load.assert_called_once_with(cache, local_files_only=True)
            self.assertEqual(generate.call_count, 2)
            self.assertTrue(all(call.args[:2] == (processor, model) for call in generate.call_args_list))
            cleanup.assert_called_once()
