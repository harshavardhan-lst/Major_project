import ast
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from experiments.cloud.phase5_5 import build_package, colab_pilot
from src.bridge_inspection.vision import inference


class ColabPackageTests(unittest.TestCase):
    def test_notebook_and_archive_whitelist_agree_and_reference_is_separate(self):
        notebook = json.loads((build_package.CLOUD / "phase5_5_colab.ipynb").read_text(encoding="utf-8"))
        code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for cell in code:
            self.assertEqual(cell["outputs"], [])
            compile("".join(cell["source"]), cell["id"], "exec")
        upload = next(cell for cell in code if cell["id"] == "upload-pilot")
        allowed = next(statement for statement in ast.parse("".join(upload["source"])).body
                       if isinstance(statement, ast.Assign) and any(
                           isinstance(target, ast.Name) and target.id == "allowed" for target in statement.targets))
        with TemporaryDirectory() as directory:
            output = Path(directory)
            package, reference_file = build_package.build(build_package.ROOT, output)
            with ZipFile(package) as archive:
                self.assertEqual(set(archive.namelist()), ast.literal_eval(allowed.value))
                self.assertEqual(len(archive.namelist()), 9)
                config = json.loads(archive.read("pilot_config.json"))
                self.assertEqual(config["image_sha256"], sha256(archive.read("pilot/input.jpg")).hexdigest())
                self.assertEqual(config["model_revision"], inference.MODEL_SPECS["256m"].revision)
                self.assertNotIn("damage_types", config)
                self.assertNotIn("spalling", json.dumps(config))
                self.assertIn("CC BY-NC 4.0", config["attribution"]["license"])
            reference = json.loads(reference_file.read_text(encoding="utf-8"))
            self.assertEqual(reference["damage_types"], ["spalling"])
            self.assertEqual(reference["image_sha256"], config["image_sha256"])
            with self.assertRaises(FileExistsError):
                build_package.build(build_package.ROOT, output)

    def test_cuda_timing_brackets_work_and_distinguishes_allocated_and_reserved(self):
        calls = []
        cuda = Mock()
        cuda.synchronize.side_effect = lambda device: calls.append(("sync", device))
        cuda.reset_peak_memory_stats.side_effect = lambda device: calls.append(("reset", device))
        cuda.memory_allocated.return_value = 100
        cuda.max_memory_allocated.return_value = 175
        cuda.max_memory_reserved.return_value = 225
        with patch.object(colab_pilot.torch, "cuda", cuda):
            result, metrics = colab_pilot.timed_cuda(lambda: calls.append(("work", None)) or "result")
        self.assertEqual(calls, [("sync", "cuda:0"), ("reset", "cuda:0"), ("work", None), ("sync", "cuda:0")])
        self.assertEqual(result, "result")
        self.assertEqual(metrics["additional_peak_allocated_bytes"], 75)
        self.assertEqual(metrics["peak_reserved_bytes"], 225)

    def test_gpu_path_casts_pixels_without_casting_token_ids(self):
        class Batch(dict):
            def to(self, device):
                self.device = device
                return self

        pixels = Mock()
        tokens = inference.torch.tensor([[1, 2]])
        batch = Batch(pixel_values=pixels, input_ids=tokens)
        processor = Mock(return_value=batch)
        model = Mock(dtype=inference.torch.float16)
        model.generate.return_value = inference.torch.tensor([[1, 2, 3]])
        inference._generate_response(processor, model, Mock(), "Question?", device="cuda:0")
        pixels.to.assert_called_once_with(dtype=inference.torch.float16)
        self.assertEqual(batch.device, "cuda:0")
        self.assertIs(model.generate.call_args.kwargs["input_ids"], tokens)
        self.assertEqual(processor.decode.call_args.args[0].tolist(), [3])

    def test_pilot_saves_capture_before_evaluation_and_releases_model(self):
        config, reference, image_bytes = build_package.select_pilot(build_package.ROOT)
        responses = {
            "narrative": {"raw_model_response": "Yes.", "parsed_result": None},
            "structured": {"raw_model_response": "spalling", "parsed_result": {
                "damage_types": ["spalling"], "response_status": "parsed",
            }},
            "decomposed": {"raw_model_response": {"spalling": "Uncertain"}, "parsed_result": {
                "damage_types": ["uncertain"], "uncertain_damage_types": ["spalling"], "response_status": "uncertain",
            }},
        }
        adapter = Mock()
        adapter.spec = SimpleNamespace(repo_id=config["model_repo"], revision=config["model_revision"])
        adapter.settings, adapter.prompts = {"precision": "float16"}, {}
        adapter.load.return_value = (Mock(), Mock())
        adapter.observe.side_effect = lambda mode, processor, model, image: responses[mode]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pilot").mkdir()
            (root / "pilot" / "input.jpg").write_bytes(image_bytes)
            (root / "pilot_config.json").write_text(json.dumps(config), encoding="utf-8")
            with (
                patch.dict(colab_pilot.ADAPTERS, {config["adapter"]: adapter}),
                patch.object(colab_pilot, "timed_cuda", side_effect=lambda operation: (operation(), {"seconds": 1.0})),
                patch.object(colab_pilot.torch, "cuda") as cuda,
            ):
                cuda.memory_allocated.return_value = 0
                raw = colab_pilot.run_pilot(root, root / "results", root / "cache", {"device": "mock"})
                cuda.empty_cache.assert_called_once()
            adapter.load.assert_called_once()
            capture = json.loads(raw.read_text(encoding="utf-8"))
            self.assertEqual(capture["status"], "completed")
            self.assertEqual(list(capture["results"]), list(colab_pilot.VARIANTS))
            self.assertNotIn("reference", capture)
            reference_path = root / "reference.json"
            reference_path.write_text(json.dumps(reference), encoding="utf-8")
            scored = colab_pilot.evaluate(raw, reference_path)
            comparison = json.loads(scored.read_text(encoding="utf-8"))["comparison"]
            self.assertTrue(comparison["structured"]["exact_label_set_agreement"])
            self.assertIsNone(comparison["decomposed"]["exact_label_set_agreement"])
            self.assertEqual(comparison["narrative"]["status"], "manual_narrative_mapping_required")

    def test_adapter_loads_only_the_pinned_256m_checkpoint_as_cuda_fp16(self):
        torch = inference.torch
        gpu_model = Mock(device=torch.device("cuda:0"), dtype=torch.float16, training=False)
        with (
            patch.object(inference, "snapshot_download", return_value="cached") as download,
            patch.object(inference.AutoProcessor, "from_pretrained", return_value="processor") as processor,
            patch.object(inference.AutoModelForMultimodalLM, "from_pretrained", return_value=gpu_model) as load,
        ):
            self.assertEqual(colab_pilot.SmolVLM256Adapter.load(Path("test-cache")), ("processor", gpu_model))
        self.assertEqual(download.call_args.args, ("HuggingFaceTB/SmolVLM-256M-Instruct",))
        self.assertEqual(download.call_args.kwargs["revision"], inference.MODEL_SPECS["256m"].revision)
        self.assertEqual(download.call_args.kwargs["allow_patterns"], inference.MODEL_FILES)
        self.assertEqual(load.call_args.kwargs["device_map"], {"": "cuda:0"})
        self.assertIs(load.call_args.kwargs["dtype"], torch.float16)
        self.assertTrue(load.call_args.kwargs["local_files_only"])
        self.assertTrue(processor.call_args.kwargs["local_files_only"])
        gpu_model.eval.assert_called_once_with()
