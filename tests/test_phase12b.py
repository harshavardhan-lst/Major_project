import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from zipfile import ZipFile

from PIL import Image

from experiments.cloud.phase12a.conversion import question
from experiments.cloud.phase12a.model_io import CONFIG
from experiments.cloud.phase12a.prepare import digest, read_json
from experiments.cloud.phase12a.smoke import save_training_report
from experiments.cloud.phase12b.hosted import completed_adapter, inspect
from experiments.cloud.phase12b.review import load_verified, severity_metrics, worksheet
from src.bridge_inspection.reporting.comparison import compare_inspections
from src.bridge_inspection.vision.models import ModelSpec
from src.bridge_inspection.vision.target_assessment import assess_target_severity, observe_targets, visual_extent


class Phase12BTests(TestCase):
    def assess(self, answers, detail):
        with Image.new("RGB", (24, 24)) as image:
            predictions, descriptions = iter(answers), iter(detail)
            return observe_targets(image, lambda *_: next(predictions), lambda *_: next(descriptions), question)

    def test_damage_evidence_and_rule_derived_severity(self):
        result = self.assess(["No", "No", "Yes", "No"], ["Clear", "Localized shallow chipped concrete is visible.",
                                                         "Concrete pier", "Lower left corner"])
        observation = result.observation
        self.assertEqual(observation.damage_types, ("spalling",))
        self.assertEqual(observation.damage_location, "Lower left corner")
        self.assertEqual(visual_extent(observation.visible_evidence), "Localized")
        self.assertEqual(assess_target_severity(observation).level, "Low")

    def test_uncertain_and_scope_only_detections(self):
        scoped = self.assess(["No"] * 4, ["Clear"]).observation
        self.assertEqual(scoped.damage_types, ("no_visible_damage",))
        self.assertEqual(assess_target_severity(scoped).rules_fired, ("target_scope_only",))
        unclear = self.assess(["No"] * 4, ["Uncertain"]).observation
        self.assertEqual(unclear.damage_types, ("uncertain",))
        unsupported = self.assess(["No", "No", "Yes", "No"], ["Clear", "The concrete looks damaged."]).observation
        self.assertEqual(unsupported.damage_types, ("uncertain",))

    def test_report_keeps_real_provenance_and_correct_dimensions(self):
        observation = self.assess(["No"] * 4, ["Clear"])

        class FakeBackend:
            run_kind = "model"
            inference_mode = "hosted_cuda"
            inference_provenance = "qwen_lora_damage_sha256:abc"
            model_spec = ModelSpec("Qwen/Qwen3-VL-2B-Instruct", "test")
            config = {"image_edge": 640}
            adapter_sha = "abc"

            def observe(self, image):
                return observation

        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "test.jpg"
            with Image.new("RGB", (1280, 640)) as pixels:
                pixels.save(photo)
            report = inspect(FakeBackend(), photo)
        self.assertEqual(report["image"]["processed_dimensions"], [640, 320])
        self.assertEqual(report["adapter_sha256"], "abc")
        self.assertEqual(report["run_kind"], "model")

    def test_completed_adapter_checks_weights_and_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = root / "adapter_epoch_2"
            adapter.mkdir()
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"fixture")
            epochs = [{"epoch": epoch, "validation_loss": loss, "adapter": f"adapter_epoch_{epoch}",
                       "adapter_sha256": digest(b"fixture")} for epoch, loss in enumerate((0.5, 0.2, 0.3), 1)]
            payload = {"status": "passed", "mode": "full", "config": read_json(CONFIG), "best_adapter": adapter.name, "epochs": epochs}
            save_training_report(root, payload | {"status": "in_progress"})
            with self.assertRaises(ValueError):
                completed_adapter(root)
            save_training_report(root, payload)
            self.assertEqual(completed_adapter(root)[1], adapter)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "weights"):
                completed_adapter(root)

    def test_only_verified_severity_references_are_scored(self):
        rows = [{"image_id": "held", "image_path": "images/held.jpg", "sha256": "hash", "split": "test"}]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            worksheet(rows, path)
            self.assertEqual(load_verified(path, rows), {})
            with path.open(newline="") as stream:
                row = next(csv.DictReader(stream))
            row.update(verified="yes", severity="Moderate", reviewer="Reviewer", evidence="Visible chipped concrete",
                       visible_extent="Distributed", material_effects="Small pieces detached", limitations="Only one view")
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, list(row))
                writer.writeheader()
                writer.writerow(row)
            self.assertEqual(load_verified(path, rows), {"held": "Moderate"})
        grades = severity_metrics([{"reference": "Moderate", "predicted": "Uncertain"}])
        self.assertEqual(grades["prediction_coverage"], 0)
        self.assertEqual(grades["exact_grade_agreement"], 0)

    def test_pairwise_comparison_requires_real_grounded_reports(self):
        def report(name, level):
            return {"inspection_id": name, "run_kind": "model", "visual_severity": {"level": level, "justification": "Cue"},
                    "vision": {"observation": {"damage_types": ["spalling"]}}, "retrieved_engineering_references": [
                        {"title": "Example", "source": "Engineering manual", "locator": "Section 1", "excerpt": "Visible defects warrant review.",
                         "provenance": "authentic", "damage_types": ["spalling"]}]}
        first, second = report("one", "High"), report("two", "Low")
        self.assertEqual(compare_inspections(first, second)["higher_review_priority"], "one")
        self.assertIsNone(compare_inspections(first, second | {"run_kind": "synthetic"})["higher_review_priority"])
        self.assertIsNone(compare_inspections(first, second | {"retrieved_engineering_references": []})["higher_review_priority"])
        with self.assertRaises(ValueError):
            compare_inspections(first, first)

    def test_notebook_and_package(self):
        folder = Path(__file__).resolve().parents[1] / "experiments/cloud/phase12b"
        notebook = read_json(folder / "phase12b_colab.ipynb")
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "<colab>", "exec")
        package = folder / "dist/phase12b_colab.zip"
        if not package.is_file():
            self.skipTest("Build the archive to verify the actual payload.")
        with ZipFile(package) as zipped:
            self.assertIsNone(zipped.testzip())
            smoke = json.loads(zipped.read("verified_smoke.json"))
            self.assertEqual(smoke["manifest_sha256"], digest(zipped.read("dataset/split_manifest.json")))
            self.assertFalse(any(name.endswith((".jpg", ".safetensors")) for name in zipped.namelist()))
