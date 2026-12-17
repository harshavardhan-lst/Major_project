import ast
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from experiments.cloud.phase5_5 import colab_pilot
from experiments.cloud.phase5_6 import build_package, compare_pilots
from src.bridge_inspection.vision import inference
from src.bridge_inspection.vision.decomposed import QUESTIONS, parse_answer, summarize_answers
from src.bridge_inspection.vision.structured import parse_observation


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class CloudComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = build_package.select_pilot(build_package.ROOT)[1]

    def capture(self, key, answer, seconds):
        adapter = colab_pilot.ADAPTERS[key]
        responses = dict.fromkeys(dict(QUESTIONS), "No")
        responses["spalling"] = answer
        questions = tuple(parse_answer(label, prompt, responses[label]) for label, prompt in QUESTIONS)
        structured = "Answer: wood."
        metrics = {
            "seconds": seconds, "allocated_before_bytes": 100, "peak_allocated_bytes": 150,
            "peak_reserved_bytes": 200, "additional_peak_allocated_bytes": 50,
        }
        return {
            "status": "completed", "image_id": self.reference["image_id"],
            "image_sha256": self.reference["image_sha256"], "adapter": key,
            "model": adapter.spec.repo_id, "revision": adapter.spec.revision,
            "prompts": adapter.prompts, "settings": adapter.settings,
            "original_dimensions": [480, 640], "preprocessed_dimensions": [480, 640],
            "runtime": {
                "device": "cuda:0", "fp16_smoke_check": "passed", "device_name": "Tesla T4",
                "compute_capability": [7, 5], "python": "3.13",
                "libraries": {"transformers": "5.24.1"}, "cuda_build": "13.0",
            },
            "model_load": metrics,
            "results": {
                "narrative": {"raw_model_response": "Yes.", "parsed_result": None, "inference": metrics},
                "structured": {
                    "raw_model_response": structured, "parsed_result": asdict(parse_observation(structured)),
                    "inference": metrics,
                },
                "decomposed": {
                    "raw_model_response": responses, "parsed_result": asdict(summarize_answers(questions)),
                    "inference": metrics,
                },
            },
        }

    def comparison_inputs(self):
        baseline = self.capture("smolvlm-256m", "Uncertain.", 1.0)
        candidate = self.capture("smolvlm-500m", "Yes.", 2.0)
        candidate["runtime"]["python"] = "3.12"
        previous = write(self.root / "raw_256.json", baseline)
        scored = write(self.root / "evaluation_256.json", colab_pilot.evaluate_capture(baseline, self.reference))
        reference = write(self.root / "reference.json", self.reference)
        return candidate, previous, scored, reference

    def test_comparison_retains_raw_and_distinguishes_uncertainty_from_definite_answers(self):
        candidate, previous, scored, reference = self.comparison_inputs()
        raw = write(self.root / "raw_500.json", candidate)
        inputs = (raw, previous, scored, reference)
        checksums = [sha256(path.read_bytes()).hexdigest() for path in inputs]
        comparison = compare_pilots.compare(*inputs)
        report = json.loads(comparison.read_text(encoding="utf-8"))
        self.assertEqual(list(report["input_sha256"].values()), checksums)
        self.assertEqual(report["runtime_differences"]["python"]["phase5_6"], "3.12")
        self.assertTrue(report["human_visual_review_required"])
        narrative = report["comparison"]["narrative"]["phase5_6"]
        self.assertEqual(narrative["raw_model_response"], "Yes.")
        self.assertIsNone(narrative["format_compliance"])
        structured = report["comparison"]["structured"]["phase5_6"]
        self.assertFalse(structured["format_compliance"])
        self.assertIsNone(structured["exact_label_set_agreement"])
        decomposed = report["comparison"]["decomposed"]
        self.assertIsNone(decomposed["phase5_5"]["exact_label_set_agreement"])
        self.assertEqual(decomposed["phase5_5"]["uncertain_damage_types"], ["spalling"])
        self.assertTrue(decomposed["phase5_6"]["exact_label_set_agreement"])
        self.assertEqual(decomposed["phase5_6"]["predicted_reference_labels"], ["spalling"])
        self.assertEqual(decomposed["inference_delta_500m_minus_256m"]["seconds"], 1)
        with self.assertRaises(FileExistsError):
            compare_pilots.compare(*inputs)
        self.assertEqual([sha256(path.read_bytes()).hexdigest() for path in inputs], checksums)

    def test_rejects_mismatched_prompt_image_parser_and_baseline_evaluation(self):
        candidate, previous, scored, reference = self.comparison_inputs()
        for field, value, message in (
            ("prompts", {}, "settings differ"),
            ("image_sha256", "different", "differs from the baseline"),
            ("status", "failed", "complete pinned"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                raw = write(self.root / "raw_500.json", candidate | {field: value})
                compare_pilots.compare(raw, previous, scored, reference)
        candidate["results"]["structured"]["parsed_result"]["damage_types"] = ["crack"]
        with self.assertRaisesRegex(ValueError, "parsing differs"):
            raw = write(self.root / "raw_500.json", candidate)
            compare_pilots.compare(raw, previous, scored, reference)
        write(scored, {})
        with self.assertRaisesRegex(ValueError, "evaluation does not match"):
            compare_pilots.compare(raw, previous, scored, reference)

    def test_preserved_baseline_is_byte_identical_and_cannot_be_overwritten(self):
        baseline = self.capture("smolvlm-256m", "Uncertain.", 1.0)
        package = self.root / "baseline.zip"
        package.write_bytes(b"package checksum fixture")
        baseline["runtime"]["package_sha256"] = sha256(package.read_bytes()).hexdigest()
        raw, scoring = build_package.BASELINE_EXPORTS
        write(self.root / raw, baseline)
        write(self.root / scoring, colab_pilot.evaluate_capture(baseline, self.reference))
        output = self.root / "preserved"
        preserve = build_package.preserve_baseline
        preserve(self.root, output, self.reference, package)
        preserve(self.root, output, self.reference, package)
        for name in (raw, scoring):
            self.assertEqual((self.root / name).read_bytes(), (output / name).read_bytes())
        (self.root / raw).write_bytes((self.root / raw).read_bytes() + b"\n")
        with self.assertRaises(FileExistsError):
            preserve(self.root, output, self.reference, package)

    def test_notebook_and_portable_package_match_without_reference_or_baseline_results(self):
        notebook = build_package.CLOUD / "phase5_6_colab.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        code = {cell["id"]: "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"}
        for name, source in code.items():
            compile(source, name, "exec")
        statement = next(item for item in ast.parse(code["upload-pilot"]).body if isinstance(item, ast.Assign)
                         and isinstance(item.targets[0], ast.Name) and item.targets[0].id == "allowed")
        self.assertIn('adapter_key="smolvlm-500m"', code["capture"])
        self.assertNotIn("reference", code["capture"])
        self.assertLess(list(code).index("download-raw"), list(code).index("post-evaluate"))
        package, reference = build_package.build(build_package.ROOT, self.root)
        with ZipFile(package) as archive, ZipFile(build_package.BASELINE_PACKAGE) as baseline:
            self.assertCountEqual(archive.namelist(), ast.literal_eval(statement.value))
            config = json.loads(archive.read("pilot_config.json"))
            self.assertNotIn("damage_types", config)
            self.assertEqual(config["model_revision"], inference.MODEL_SPECS["500m"].revision)
            self.assertEqual(config["image_sha256"], self.reference["image_sha256"])
            for member in (*build_package.MODULES, build_package.IMAGE_MEMBER):
                self.assertEqual(archive.read(member), baseline.read(member))
        self.assertEqual(json.loads(reference.read_text(encoding="utf-8")), self.reference)

    def test_adapter_requests_only_pinned_500m_in_fp16_and_reuses_baseline_settings(self):
        adapter = colab_pilot.SmolVLM500Adapter
        self.assertIs(adapter.prompts, colab_pilot.SmolVLM256Adapter.prompts)
        self.assertIs(adapter.settings, colab_pilot.SmolVLM256Adapter.settings)
        torch = inference.torch
        model = Mock(device=torch.device("cuda:0"), dtype=torch.float16, training=False)
        with (
            patch.object(inference, "snapshot_download", return_value="cached") as fetch,
            patch.object(inference.AutoProcessor, "from_pretrained"),
            patch.object(inference.AutoModelForMultimodalLM, "from_pretrained", return_value=model) as load,
        ):
            adapter.load(self.root)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args, (adapter.spec.repo_id,))
        self.assertEqual(fetch.call_args.kwargs["revision"], adapter.spec.revision)
        self.assertEqual(load.call_args.kwargs["device_map"], {"": "cuda:0"})
        self.assertEqual(load.call_args.kwargs["dtype"], torch.float16)
        self.assertFalse(load.call_args.kwargs["trust_remote_code"])
        model.eval.assert_called_once_with()

    def test_capture_requires_explicit_500m_selection_and_runs_all_modes_on_one_model(self):
        config, _, image = build_package.select_pilot(build_package.ROOT)
        adapter = colab_pilot.SmolVLM500Adapter
        model = Mock()
        config.update(adapter="smolvlm-500m", model_repo=adapter.spec.repo_id, model_revision=adapter.spec.revision)
        write(self.root / "pilot_config.json", config)
        (self.root / "pilot").mkdir()
        (self.root / "pilot" / "input.jpg").write_bytes(image)
        with (
            patch.object(adapter, "load", return_value=(Mock(), model)) as load,
            patch.object(adapter, "observe", return_value={"raw_model_response": "Yes.", "parsed_result": None}) as observe,
            patch.object(colab_pilot, "timed_cuda", side_effect=lambda operation: (operation(), {"seconds": 1})),
            patch.object(colab_pilot.torch, "cuda") as cuda,
        ):
            cuda.memory_allocated.return_value = 0
            arguments = (self.root, self.root / "results", self.root / "cache", {})
            with self.assertRaisesRegex(ValueError, "unexpected model revision"):
                colab_pilot.run_pilot(*arguments)
            load.assert_not_called()
            output = colab_pilot.run_pilot(*arguments, adapter_key="smolvlm-500m", run_prefix="phase5_6_")
        load.assert_called_once()
        self.assertEqual([call.args[0] for call in observe.call_args_list], list(colab_pilot.VARIANTS))
        self.assertTrue(all(call.args[2] is model for call in observe.call_args_list))
        saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(output.parent.name.startswith("phase5_6_"))
        self.assertEqual(saved["status"], "completed")
        self.assertNotIn("reference", saved)
