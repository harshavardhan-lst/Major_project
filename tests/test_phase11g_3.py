import json
import sys
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from experiments.cloud.phase11g_3.assessment import NARRATIVE, QUESTIONS, assess
from experiments.cloud.phase11g_3.evaluate import compare
from experiments.cloud.phase11g_3.pilot import checked_config, inspect_one
from experiments.cloud.phase11g_3.protocol import CONTRACT, IMAGE_IDS, MODEL_SPECS

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "experiments/cloud/phase11g_3"


def scripted(answers):
    responses = iter(answers)
    return assess(lambda prompt, limit: {"prompt": prompt, "max_new_tokens": limit, "raw_response": next(responses)})


class AssessmentTests(TestCase):
    def test_all_negative_requires_a_valid_adequate_view(self):
        result = scripted(["There is extensive damage.", *["No."] * 4, "Yes."])
        self.assertEqual(result["damage_types"], ["no_visible_damage"])
        self.assertEqual(result["narrative"]["raw_response"], "There is extensive damage.")
        self.assertEqual(result["narrative"]["prompt"], NARRATIVE)
        for answer in ("No", "Uncertain", "Yes and no", ""):
            with self.subTest(view=answer):
                result = scripted(["", *["No"] * 4, answer])
                self.assertEqual(result["damage_types"], ["uncertain"])
                self.assertEqual(set(result["uncertain_damage_types"]), set(QUESTIONS))

    def test_malformed_answer_is_independently_uncertain(self):
        result = scripted(["", "Yes/No", "No", "No", "No", "Yes"])
        self.assertEqual(result["observation_status"], "uncertain")
        self.assertEqual(result["damage_decisions"]["crack"], "uncertain")
        self.assertEqual(result["answers"]["crack"]["response_status"], "fallback")
        self.assertEqual(result["answers"]["corrosion"]["response_status"], "parsed")

    def test_positive_followups_and_partial_result(self):
        result = scripted(["Narrative only", "Yes", "No", "Yes", "Unsure", "Yes",
                           "A jagged fracture crosses the center of the pier face.",
                           "Concrete is chipped away at the bottom edge of the pier."])
        self.assertEqual(result["damage_types"], ["crack", "spalling"])
        self.assertEqual(result["uncertain_damage_types"], ["exposed_reinforcement"])
        self.assertEqual(result["observation_status"], "partial")
        self.assertEqual(result["damage_specific_evidence"]["spalling"]["text_status"], "accepted")

    def test_unvalidated_followup_never_counts_as_positive_or_negative(self):
        cases = ("Uncertain", "A straight joint divides the pier face.", "A jagged fracture is 10 mm wide at the edge.",
                 "A jagged fracture shows the bridge is unsafe.")
        for evidence in cases:
            with self.subTest(evidence=evidence):
                result = scripted(["Cracked pier", "Yes", "No", "No", "No", "Yes", evidence])
                finding = result["damage_specific_evidence"]["crack"]
                self.assertEqual(result["damage_types"], ["uncertain"])
                self.assertEqual(result["answers"]["crack"]["answer"], "yes")
                self.assertIsNone(finding["evidence_text"])
                self.assertEqual(finding["generation"]["raw_response"], evidence)

    def test_evaluator_distinguishes_missed_and_abstained(self):
        reference = {"contract": CONTRACT, "images": [
            {"image_id": image_id, "image_sha256": "checksum", "damage_types": ["crack", "spalling"],
             "verification_status": "verified", "evaluation_split": "development"} for image_id in IMAGE_IDS
        ]}
        assessment = scripted(["Only an example", "No", "Yes", "Uncertain", "No", "Yes", "Visible rust on a steel bolt at the lower edge."])
        capture = {"contract": CONTRACT, "status": "incomplete", "model": MODEL_SPECS["qwen2b"], "sanity": [], "images": [
            {"image_id": IMAGE_IDS[0], "image_sha256": "checksum", "status": "completed", "assessment": assessment,
             "total_seconds": 2, "generation_seconds": 1, "peak_allocated_bytes": 1024},
        ]}
        result = compare(capture, reference)
        row = result["images"][0]
        self.assertEqual(row["additional_unconfirmed"], ["corrosion"])
        self.assertEqual(row["missed"], ["crack"])
        self.assertEqual(row["unresolved"], ["spalling"])
        self.assertEqual(result["counts"]["determinate_damage_answers"], 3)
        self.assertEqual(result["unprocessed_images"], sorted(IMAGE_IDS[1:]))

    def test_failure_preserves_prior_generation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with Image.new("RGB", (16, 16)) as image:
                image.save(root / "input.jpg")
            source = {"image_id": "example", "image_sha256": "test", "image_path": "input.jpg", "attribution": {}}
            first = {"raw_response": "An image.", "timing": {"seconds": 0.1, "peak_allocated_bytes": 128}}
            with patch("experiments.cloud.phase11g_3.pilot.generate", side_effect=[first, RuntimeError("GPU memory guard")]):
                result = inspect_one(root, source, object(), object())
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["completed_calls"], [first])
            self.assertEqual(result["peak_allocated_bytes"], 128)

    def test_existing_adapter_slices_input_ids_before_decode(self):
        import torch
        from transformers import BatchFeature
        from experiments.cloud.phase5_7.qwen_adapter import Qwen3VLAdapter

        class Processor:
            image_processor = SimpleNamespace(patch_size=16)

            def apply_chat_template(processor, messages, **kwargs):
                self.assertEqual([item["type"] for item in messages[0]["content"]], ["image", "text"])
                self.assertTrue(kwargs["add_generation_prompt"] and kwargs["return_dict"] and kwargs["tokenize"])
                return BatchFeature({"input_ids": torch.tensor([[11, 22, 33]]), "pixel_values": torch.ones(1, 1),
                                     "image_grid_thw": torch.tensor([[1, 2, 2]])})

            def decode(processor, tokens, **kwargs):
                self.assertEqual(tokens.tolist(), [444, 151645])
                self.assertTrue(kwargs["skip_special_tokens"])
                return "Yes."

        class Model:
            def generate(model, **kwargs):
                self.assertEqual(kwargs["pixel_values"].dtype, torch.float16)
                self.assertFalse(kwargs["do_sample"])
                self.assertEqual(kwargs["num_beams"], 1)
                return torch.tensor([[11, 22, 33, 444, 151645]])

        with patch("experiments.cloud.phase5_7.qwen_adapter.DEVICE", "cpu"), patch(
            "experiments.cloud.phase5_7.qwen_adapter.require_free_memory", return_value=2**30,
        ):
            response, metadata = Qwen3VLAdapter.generate(Processor(), Model(), object(), "Example", 12)
        self.assertEqual(response, "Yes.")
        self.assertEqual(metadata["generated_token_count"], 2)

    def test_pilot_package_and_notebook(self):
        notebook = json.loads((PHASE / "phase11g_3_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), "<colab>", "exec")
        package = PHASE / "dist/phase11g_3_colab_pilot.zip"
        if not package.is_file():
            self.skipTest("Build the local licensed pilot to verify the actual ZIP.")
        self.assertIn(sha256(package.read_bytes()).hexdigest(), (package.parent / "SHA256SUMS.txt").read_text())
        with TemporaryDirectory() as tmp, ZipFile(package) as zipped:
            root = Path(tmp)
            self.assertFalse(any("reference.json" in name or name.endswith((".csv", ".safetensors")) for name in zipped.namelist()))
            self.assertNotIn(b'"damage_types"', zipped.read("pilot_config.json"))
            zipped.extractall(root)
            self.assertEqual(len(checked_config(root)["images"]), 4)
            subprocess.run([sys.executable, "-m", "experiments.cloud.phase11g_3.pilot", "--help"], cwd=root,
                           check=True, capture_output=True)
            (root / "sanity/1.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                checked_config(root)
