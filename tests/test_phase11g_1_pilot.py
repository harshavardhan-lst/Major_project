from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from experiments.cloud.phase11g_1.build_package import CLOUD, ROOT, build
from experiments.cloud.phase11g_1.evaluate import compare
from experiments.cloud.phase11g_1.pilot import IMAGE_IDS, run, verified_inputs
from src.bridge_inspection.vision.inspection import VisionBackendError
from src.bridge_inspection.vision.refined import CONTRACT
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC


class FakeBackend:
    model_spec = QWEN_SPEC
    run_kind = "model"
    observation_contract = CONTRACT

    def __init__(self, fail_on=None):
        self.attempts = []
        self.calls = 0
        self.fail_on = fail_on

    def generate(self, image, prompt, *, max_new_tokens):
        self.calls += 1
        if self.calls == self.fail_on:
            self.attempts.append({"failure": "gpu_out_of_memory"})
            raise VisionBackendError("Simulated memory guard")
        raw = ("Component: concrete pier\nDamage: spalling\nLocation: lower edge\n"
               "Evidence: spalling=Missing concrete exposes aggregate.\nUncertainty: extent: Depth cannot be judged.")
        self.attempts.append({"raw_response": raw, "runtime_seconds": 0.25, "peak_allocated_bytes": 1024})
        return raw


class Phase11gPilotTests(TestCase):
    def test_notebook_and_packages_separate_reference_and_validate_images(self):
        notebook = json.loads((CLOUD / "phase11g_1_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), "<colab>", "exec")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, reference, checksums = build(ROOT, root)
            self.assertIn(sha256(archive.read_bytes()).hexdigest(), checksums.read_text(encoding="ascii"))
            with ZipFile(archive) as zipped:
                self.assertEqual(len([name for name in zipped.namelist() if name.endswith(".jpg")]), 4)
                self.assertFalse(any("reference.json" in name or name.endswith(".csv") for name in zipped.namelist()))
                self.assertNotIn(b'"damage_types"', zipped.read("pilot_config.json"))
                zipped.extractall(root)
            self.assertEqual(list(IMAGE_IDS), [row["image_id"] for row in verified_inputs(root)])
            self.assertEqual([row["damage_types"] for row in json.loads(reference.read_text())["images"]],
                             [["spalling"], ["corrosion"], ["crack", "spalling"], ["no_visible_damage"]])
            (root / "pilot/1/input.jpg").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                verified_inputs(root)
            with self.assertRaises(FileExistsError):
                build(ROOT, root)

    def test_sequential_capture_preserves_prior_result_on_memory_failure(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive, reference, _ = build(ROOT, root)
            with ZipFile(archive) as zipped:
                zipped.extractall(root)
            for failure_on, expected_count in ((None, 4), (2, 2)):
                with self.subTest(failure_on=failure_on):
                    backend = FakeBackend(failure_on)

                    @contextmanager
                    def worker(*_):
                        yield backend, SimpleNamespace(environment={"mock": True}, model_load={"seconds": 0.5})

                    output = root / f"test-{failure_on}.json"
                    with patch("experiments.cloud.phase11g_1.pilot.hosted_worker", side_effect=worker) as hosted:
                        run(root, output, root / "cache")
                        hosted.assert_called_once()
                    saved = json.loads(output.read_text(encoding="utf-8"))
                    self.assertEqual(backend.calls, expected_count)
                    self.assertEqual(len(saved["images"]), expected_count)
                    first = saved["images"][0]
                    self.assertEqual(first["peak_allocated_bytes"], 1024)
                    self.assertEqual(first["inference_seconds"], 0.25)
                    self.assertIn("spalling", first["damage_specific_evidence"])
                    self.assertEqual(first["report"]["visual_severity"]["level"], "Uncertain")
                    self.assertEqual(first["report"]["reference_status"], "not_configured")
                    review = compare(saved, json.loads(reference.read_text(encoding="utf-8")))
                    self.assertEqual(review["images"][0]["matching_labels"], ["spalling"])
                    if failure_on:
                        self.assertEqual(saved["status"], "incomplete")
                        self.assertEqual(saved["images"][1]["generation_attempts"][0]["failure"], "gpu_out_of_memory")
                        self.assertEqual(review["unprocessed"], sorted(IMAGE_IDS[2:]))
                    else:
                        self.assertEqual(saved["status"], "completed")
                        self.assertEqual(review["images"][1]["additional_unconfirmed"], ["spalling"])
