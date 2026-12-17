"""Check local staging and Kaggle orchestration without credentials or a GPU."""

from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from experiments.cloud.phase12a.prepare import digest, read_json
from experiments.cloud.phase13c import kaggle_retest as runner
from experiments.cloud.phase13c import kaggle_gpu_preflight as preflight
from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC


class KaggleRetestTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.training = self.root / "training"
        adapter = self.training / "adapter_epoch_2"
        adapter.mkdir(parents=True)
        (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
        self.checksum = digest(b"fixture")
        self.model = {"name": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision}
        runner.write_json(self.training / "training_results.json", {
            "mode": "full", "status": "passed", "config": {}, "best_adapter": adapter.name,
            "epochs": [{"epoch": 2, "validation_loss": 0.2, "adapter": adapter.name, "adapter_sha256": self.checksum}],
            "private_original_training_metrics": "must not be staged",
        })
        self.photos = [self.root / "first.png", self.root / "second.png"]
        for photo, color in zip(self.photos, ("red", "blue"), strict=True):
            with Image.new("RGB", (24, 24), color) as image:
                image.save(photo)
        self.reports = [{"run_kind": "model", "adapter_sha256": self.checksum, "model": self.model,
                         "image_sha256": digest(photo.read_bytes()), "raw_model_response": "private original result"}
                        for photo in self.photos]
        self.baseline = self.root / "original.json"
        runner.write_json(self.baseline, {"reports": self.reports})
        verifier = patch.object(runner, "verify_adapter", return_value=({}, adapter, self.checksum))
        staging = patch.object(runner, "ARTIFACT_ROOT", self.root / "kaggle")
        for override in (verifier, staging):
            override.start()
            self.addCleanup(override.stop)

    def stage(self):
        path = runner.stage("owner", self.training, self.baseline, self.photos[::-1])
        return path, read_json(path / "run.json")

    def test_stage_reuses_verified_inputs_and_keeps_old_responses_local(self):
        with patch.object(runner, "kaggle") as api:
            path, record = self.stage()
        api.assert_not_called()
        self.assertEqual(set(record["inventory"]), {
            "dataset/source.b64", "dataset/baseline.json", "dataset/training_results.json",
            "dataset/adapter_config.json", "dataset/adapter_model.safetensors",
            "dataset/retest-photo-1.png", "dataset/retest-photo-2.png", "dataset/dataset-metadata.json",
            "notebook/kernel-metadata.json", "notebook/phase13c_kaggle.ipynb",
        })
        original = read_json(path / "dataset/baseline.json")["reports"]
        self.assertEqual(record["image_sha256"], [item["image_sha256"] for item in original])
        self.assertNotIn("raw_model_response", original[0])
        self.assertNotIn("private_original_training_metrics", read_json(path / "dataset/training_results.json"))
        notebook = read_json(path / "notebook/phase13c_kaggle.ipynb")
        compile("".join(notebook["cells"][0]["source"]), "test.ipynb", "exec")
        settings = read_json(path / "notebook/kernel-metadata.json")
        self.assertIs(settings["is_private"], True)
        self.assertEqual(settings["machine_shape"], runner.ACCELERATOR)
        self.assertEqual(settings["dataset_sources"], [record["dataset"]])

    def test_refuses_upload_without_approval_or_with_extra_files(self):
        path, record = self.stage()
        with patch.object(runner, "kaggle") as api:
            with self.assertRaisesRegex(ValueError, "Confirm"):
                runner.submit(path, record, approved=False)
            (path / "dataset/unrelated.txt").write_bytes(b"unrelated")
            with self.assertRaisesRegex(ValueError, "changed"):
                runner.submit(path, record, approved=True)
        api.assert_not_called()

    def test_preflight_requires_gpu_quota(self):
        with patch.object(runner, "kaggle", return_value="resource,used,remaining,total,refreshAt\nGPU,2.00h,8.00h,10.00h,"):
            self.assertEqual(runner.quota(), 8)
        with patch.object(runner, "kaggle", return_value="No quota information available"):
            with self.assertRaisesRegex(RuntimeError, "did not report"):
                runner.quota()

    def test_approved_remote_flow_waits_and_downloads_using_cli(self):
        path, record = self.stage()
        def reply(*args, **_):
            if args[:2] == ("kernels", "output"):
                runner.write_json(path / "results" / runner.REPORT, {
                    "status": "completed", "observation_contract": LORA_OBSERVATION, "precision": "float16",
                    "baseline_export_sha256": record["baseline_export_sha256"], "reports": self.reports,
                })
            return next(responses)

        kernel = record["kernel"]
        responses = iter(("resource,remaining\nGPU,10.00h", "Dataset created", "blobs_decompressed", "ready",
                          "Kernel version 1 successfully pushed", f'{kernel} has status "KernelWorkerStatus.QUEUED"',
                          f'{kernel} has status "KernelWorkerStatus.COMPLETE"', "File downloaded"))
        with patch.object(runner, "kaggle", Mock(side_effect=reply)) as api, patch.object(runner, "sleep"):
            runner.submit(path, record, approved=True)
            self.assertEqual([call.args[:2] for call in api.call_args_list],
                             [("quota", "--csv"), ("datasets", "create"), ("datasets", "status"), ("datasets", "status"),
                              ("kernels", "push"), ("kernels", "status"), ("kernels", "status"), ("kernels", "output")])
            self.assertEqual(api.call_args.args[2], f"{kernel}/1")
            with self.assertRaisesRegex(ValueError, "already attempted"):
                runner.submit(path, record, approved=True)
        self.assertTrue((path / "results" / runner.REPORT).is_file())

    def test_insufficient_free_quota_stops_before_upload(self):
        path, record = self.stage()
        with patch.object(runner, "kaggle", return_value="resource,remaining\nGPU,0.00h") as api:
            with self.assertRaisesRegex(RuntimeError, "below"):
                runner.submit(path, record, approved=True)
        api.assert_called_once_with("quota", "--csv")
        self.assertFalse((path / "dataset-requested").exists())

    def test_recovery_pins_official_gpu_image_and_reuses_existing_dataset(self):
        path, record = self.stage()
        runner.write_json(path / "submission.json", {"version": 1})
        gpu_image = "gcr.io/kaggle-gpu-images/python@sha256:" + "a" * 64
        with patch.object(runner, "kaggle") as api:
            with self.assertRaisesRegex(ValueError, "official GPU"):
                runner.prepare_retry(path, record, gpu_image.replace("kaggle-gpu-images", "kaggle-images"))
            retry = runner.prepare_retry(path, record, gpu_image)
        api.assert_not_called()
        metadata = read_json(retry / "kernel-metadata.json")
        self.assertEqual(metadata["docker_image"], gpu_image)
        self.assertEqual(metadata["id"], record["kernel"])
        self.assertEqual(metadata["dataset_sources"], [record["dataset"]])
        self.assertIs(metadata["is_private"], True)
        original = read_json(path / "notebook/phase13c_kaggle.ipynb")
        updated = read_json(retry / "phase13c_kaggle.ipynb")
        self.assertEqual(updated["cells"][1:], original["cells"])
        compile("".join(updated["cells"][0]["source"]), "gpu_preflight", "exec")

    def test_preflight_checks_driver_and_torch_and_rejects_incompatible_runtime(self):
        for name, available, status, expected in (
            ("Tesla T4", False, 0, "usable NVIDIA"),
            ("Tesla T4", True, 1, "usable NVIDIA"),
            ("NVIDIA A100", True, 0, "approved T4"),
        ):
            with self.subTest(device=name, cuda=available, returncode=status):
                cuda = Mock()
                cuda.is_available.return_value = available
                cuda.get_device_name.return_value = name
                torch = SimpleNamespace(cuda=cuda, __version__="test", version=SimpleNamespace(cuda="test"))
                response = CompletedProcess(["nvidia-smi"], status, name, "")
                with (patch.dict("sys.modules", {"torch": torch}),
                      patch.object(preflight, "which", return_value="/bin/nvidia-smi"),
                      patch.object(preflight.subprocess, "run", return_value=response) as smi,
                      self.assertRaisesRegex(RuntimeError, expected)):
                    preflight.verify_t4()
                self.assertEqual(smi.call_args.args[0][0], "/bin/nvidia-smi")
                cuda.is_available.assert_called_once()
