import ast
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import warnings
from zipfile import ZipFile

import torch

from experiments.cloud.phase5_5 import colab_pilot
from experiments.cloud.phase5_7 import build_package, qwen_adapter, review


class QwenAdapterTests(unittest.TestCase):
    def test_pinned_load_forces_fp16_eager_cuda_and_greedy_configuration(self):
        model = Mock(device=torch.device("cuda:0"), dtype=torch.float16, training=False)
        model.generation_config = SimpleNamespace(do_sample=True, temperature=0.7, eos_token_id=[151645, 151643])

        class Processor:
            chat_template = "template"

        processor = Processor()
        transformers = SimpleNamespace(
            AutoProcessor=Mock(), Qwen3VLProcessor=Processor, Qwen3VLForConditionalGeneration=Mock(),
        )
        transformers.AutoProcessor.from_pretrained.return_value = processor
        load = transformers.Qwen3VLForConditionalGeneration.from_pretrained
        load.return_value = model
        hub = SimpleNamespace(snapshot_download=Mock(return_value="cached"))
        with (
            patch.dict(sys.modules, {"transformers": transformers, "huggingface_hub": hub}),
            patch.object(torch.cuda, "mem_get_info", return_value=(12 * 2**30, 14 * 2**30)),
        ):
            loaded = qwen_adapter.Qwen3VLAdapter.load(Path("cache"))
        self.assertEqual(loaded, (processor, model))
        hub.snapshot_download.assert_called_once()
        self.assertEqual(hub.snapshot_download.call_args.args, ("Qwen/Qwen3-VL-2B-Instruct",))
        self.assertEqual(hub.snapshot_download.call_args.kwargs["revision"], qwen_adapter.MODEL_SPEC.revision)
        self.assertEqual(load.call_args.kwargs["attn_implementation"], "eager")
        self.assertEqual(load.call_args.kwargs["dtype"], torch.float16)
        self.assertEqual(load.call_args.kwargs["device_map"], {"": "cuda:0"})
        self.assertTrue(load.call_args.kwargs["local_files_only"])
        self.assertFalse(transformers.AutoProcessor.from_pretrained.call_args.kwargs["trust_remote_code"])
        model.eval.assert_called_once_with()
        self.assertFalse(model.generation_config.do_sample)
        self.assertIsNone(model.generation_config.temperature)
        self.assertEqual(model.generation_config.eos_token_id, [151645, 151643])

    def test_token_slicing_after_qwen_template_and_vision_grid(self):
        class Batch(dict):
            def to(self, device):
                self.device = device
                return self

        batch = Batch(input_ids=torch.tensor([[1, 2, 3]]), pixel_values=torch.ones(1),
                      image_grid_thw=torch.tensor([[1, 40, 30]]))
        processor = Mock(image_processor=SimpleNamespace(patch_size=16))
        processor.apply_chat_template.return_value = batch
        processor.decode.return_value = " Yes."
        model = Mock()

        def generate(**kwargs):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertIs(kwargs["input_ids"], batch["input_ids"])
            self.assertEqual(kwargs["image_grid_thw"].dtype, torch.int64)
            self.assertEqual(kwargs["pixel_values"].dtype, torch.float16)
            self.assertEqual(kwargs["max_new_tokens"], 12)
            self.assertFalse(kwargs["do_sample"])
            self.assertEqual(kwargs["num_beams"], 1)
            return torch.tensor([[1, 2, 3, 4, 5]])

        model.generate.side_effect = generate
        image = object()
        with patch.object(qwen_adapter, "require_free_memory", return_value=5 * 2**30):
            raw, metadata = qwen_adapter.Qwen3VLAdapter.generate(processor, model, image, "Question?", 12)
        self.assertEqual(raw, " Yes.")
        self.assertEqual(batch.device, "cuda:0")
        self.assertEqual(processor.decode.call_args.args[0].tolist(), [4, 5])
        self.assertFalse(processor.decode.call_args.kwargs["clean_up_tokenization_spaces"])
        args, kwargs = processor.apply_chat_template.call_args
        self.assertEqual(args[0], [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": "Question?"},
        ]}])
        self.assertTrue(kwargs["add_generation_prompt"])
        self.assertEqual(metadata["image_grid_thw"], [1, 40, 30])
        self.assertEqual(metadata["model_image_dimensions"], [480, 640])

    def test_memory_guard_refuses_to_generate_below_floor(self):
        processor = Mock()
        with (
            patch.object(torch.cuda, "mem_get_info", return_value=(1024, 14 * 2**30)),
            self.assertRaisesRegex(RuntimeError, "free CUDA memory"),
        ):
            qwen_adapter.Qwen3VLAdapter.generate(processor, Mock(), object(), "Question?", 12)
        processor.apply_chat_template.assert_not_called()

    def test_all_four_decomposed_prompts_reuse_model_and_keep_uncertainty(self):
        adapter = qwen_adapter.Qwen3VLAdapter
        model = object()
        replies = [("Yes.", {}), ("Rust", {}), ("Yes.", {}), ("Uncertain.", {})]
        with patch.object(adapter, "generate", side_effect=replies) as generate:
            result = adapter.observe("decomposed", Mock(), model, object())
        self.assertTrue(all(call.args[1] is model and call.args[-1] == 12 for call in generate.call_args_list))
        self.assertEqual(result["parsed_result"]["damage_types"], ("crack", "spalling"))
        self.assertEqual(result["parsed_result"]["uncertain_damage_types"], ("corrosion", "exposed_reinforcement"))


class QwenPackageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        self.package, self.bundle = build_package.build(build_package.ROOT, self.output)

    def test_notebook_compiles_and_uploads_one_archive_into_unique_directory(self):
        notebook = build_package.CLOUD / "phase5_7_colab.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        code = {cell["id"]: "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"}
        for name, source in code.items():
            compile(source, name, "exec")
        upload = ast.parse(code["upload-pilot"])
        whitelist = next(item.value for item in upload.body if isinstance(item, ast.Assign)
                         and isinstance(item.targets[0], ast.Name) and item.targets[0].id == "allowed")
        upload_function = next(item for item in upload.body if isinstance(item, ast.FunctionDef))
        files = Mock()
        files.upload.side_effect = [{"renamed (1).zip": b"payload"}, {"first.zip": b"one", "second.zip": b"two"}]
        namespace = {"files": files, "mkdtemp": Mock(side_effect=["first_dir", "second_dir"])}
        exec(compile(ast.Module(body=[upload_function], type_ignores=[]), "upload-function", "exec"), namespace)
        self.assertEqual(namespace["upload_one_zip"](), b"payload")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            namespace["upload_one_zip"]()
        self.assertEqual([call.kwargs["target_dir"] for call in files.upload.call_args_list], ["first_dir", "second_dir"])
        with ZipFile(self.package) as archive:
            self.assertCountEqual(archive.namelist(), ast.literal_eval(whitelist))
            config = json.loads(archive.read("pilot_config.json"))
            self.assertEqual(config["image_sha256"], sha256(archive.read("pilot/input.jpg")).hexdigest())
            self.assertNotIn("damage_types", config)
        self.assertLess(list(code).index("download-raw"), list(code).index("post-evaluate"))

    def test_review_checksums_preserve_both_baselines_and_reject_duplicates(self):
        contents = review.read_review_bundle(self.bundle.read_bytes())
        verified = review.validate_review_inputs(contents)
        self.assertEqual(verified["reference"]["damage_types"], ["spalling"])
        self.assertEqual(verified["phase5_6_raw"]["adapter"], "smolvlm-500m")
        self.assertEqual(verified["phase5_5_raw"]["adapter"], "smolvlm-256m")
        with self.assertRaisesRegex(ValueError, "checksum"):
            review.validate_review_inputs(contents | {"phase5_6_raw": b"{}"})
        altered = BytesIO()
        with ZipFile(altered, "w") as archive:
            for key, (name, _) in review.REVIEW_FILES.items():
                archive.writestr(name, contents[key])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr("reference.json", contents["reference"])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            review.read_review_bundle(altered.getvalue())

    def test_three_way_comparison_preserves_raw_text_and_rejects_protocol_drift(self):
        bundle = self.bundle.read_bytes()
        original = json.loads(review.read_review_bundle(bundle)["phase5_6_raw"])
        # Use the existing outputs as fixture text. This never runs Qwen.
        candidate = original | {
            "adapter": qwen_adapter.ADAPTER_KEY, "model": qwen_adapter.MODEL_SPEC.repo_id,
            "revision": qwen_adapter.MODEL_SPEC.revision, "settings": qwen_adapter.Qwen3VLAdapter.settings,
        }
        raw = self.output / "raw_results.json"
        raw.write_text(json.dumps(candidate), encoding="utf-8")
        output = review.compare_three(raw, bundle)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(set(report["models"]), {"phase5_5", "phase5_6", "phase5_7"})
        self.assertEqual(report["comparison"]["narrative"]["phase5_7"]["raw_model_response"], " Cracks.")
        self.assertEqual(report["comparison"]["structured"]["phase5_7"]["status"], "fallback")
        self.assertFalse(report["comparison"]["decomposed"]["phase5_7"]["exact_label_set_agreement"])
        self.assertTrue(report["human_visual_review_required"])
        with self.assertRaises(FileExistsError):
            review.compare_three(raw, bundle)
        candidate["image_sha256"] = "wrong"
        raw.write_text(json.dumps(candidate), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from phase5_5"):
            review.compare_three(raw, bundle)

    def test_oom_records_failed_stage_preserves_prior_mode_and_releases_gpu_cache(self):
        with ZipFile(self.package) as archive:
            archive.extractall(self.output / "package")
        result = {"raw_model_response": " Yes.", "parsed_result": None}
        with (
            patch.object(qwen_adapter.Qwen3VLAdapter, "load", return_value=(Mock(), Mock())) as load,
            patch.object(qwen_adapter.Qwen3VLAdapter, "observe", side_effect=[result, torch.OutOfMemoryError("OOM")]),
            patch.object(colab_pilot, "timed_cuda", side_effect=lambda operation: (operation(), {"seconds": 1})),
            patch.object(torch, "cuda") as cuda,
        ):
            cuda.max_memory_allocated.return_value = 123
            cuda.max_memory_reserved.return_value = 456
            cuda.memory_allocated.return_value = 0
            raw = qwen_adapter.run_qwen(self.output / "package", self.output / "results", self.output / "cache", {})
        load.assert_called_once()
        cuda.empty_cache.assert_called_once()
        report = json.loads(raw.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"]["stage"], "structured")
        self.assertEqual(report["error"]["peak_allocated_bytes"], 123)
        self.assertEqual(list(report["results"]), ["narrative"])
        self.assertNotIn("reference", report)
