import json
from pathlib import Path
import re
from types import SimpleNamespace
from unittest import TestCase
from zipfile import ZipFile

from experiments.cloud.phase12a.conversion import annotation_targets, examples, QUESTIONS
from experiments.cloud.phase12a.evaluate import score
from experiments.cloud.phase12a.model_io import assistant_labels
from experiments.cloud.phase12a.prepare import candidates, digest
from experiments.cloud.phase12a.smoke import TARGET_MODULES, smoke_rows
from src.bridge_inspection.vision.refined import _supports

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "experiments/cloud/phase12a"


def record(*labels, split="train", number=1234):
    name = f"dacl10k_v2_{split}_{number:04d}"
    return {"tags": [split], "name": name, "filepath": f"data/data_0/{name}.jpg",
            "semseg_ground_truth_filled": {"polylines": [
                {"label": name, "closed": True, "filled": True, "points": [[[0, 0], [0.5, 0], [0.5, 0.5]]]}
                for name in labels
            ]}, "multi_ground_truth": {"classifications": [{"label": name} for name in labels]}}


class Phase12aTests(TestCase):
    def test_no_targets_from_empty_unlabeled_or_inconsistent_annotations(self):
        self.assertIsNone(annotation_targets(record()))
        self.assertIsNone(annotation_targets(record("Crack", split="testdev")))
        broken = record("Crack")
        broken["multi_ground_truth"]["classifications"][0]["label"] = "Weathering"
        self.assertIsNone(annotation_targets(broken))

    def test_multilabel_targets_and_other_damage_are_retained(self):
        labels = annotation_targets(record("ACrack", "Rust", "Spalling", "ExposedRebars", "Graffiti"))
        self.assertEqual(labels["targets"], dict.fromkeys(QUESTIONS, "Yes"))
        self.assertEqual(labels["other_damage"], ["Graffiti"])
        negative = annotation_targets(record("Graffiti", "Bearing"))
        self.assertTrue(negative["no_visible_target_damage"])
        self.assertEqual(negative["other_damage"], ["Graffiti"])
        overlap = annotation_targets(record("Cavity", "WConccor"))
        self.assertIsNone(overlap["targets"]["spalling"])
        self.assertEqual(overlap["targets"]["corrosion"], "No")
        self.assertFalse(overlap["no_visible_target_damage"])
        rows = list(examples([overlap | {"image_id": "example", "image_path": "images/example.jpg"}]))
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(item["answer"] == "No" for item in rows))

    def test_samples_remain_in_their_designated_upstream_split(self):
        excluded = record("Spalling", number=4700)
        rows, _, _ = candidates([excluded, record("Rust", split="validation"), record("Crack", number=1111)], {excluded["name"]})
        self.assertEqual([item["source_split"] for item in rows["test"]], ["validation"])
        self.assertTrue(all(item["source_split"] == "train" for name in ("train", "validation") for item in rows[name]))
        self.assertNotIn(excluded["name"], {item["image_id"] for pool in rows.values() for item in pool})

    def test_masks_prompt_image_padding_and_trailing_tokens(self):
        import torch

        tokenizer = SimpleNamespace(eos_token_id=151645, all_special_ids=[151643, 151645, 151655],
                                    decode=lambda ids: "Yes" if ids == [555] else "unexpected")
        prefix = torch.tensor([[77, 151655, 88]])
        full = {"input_ids": torch.tensor([[77, 151655, 88, 555, 151645, 999, 151643]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0]]),
                "mm_token_type_ids": torch.tensor([[0, 1, 0, 0, 0, 0, 0]])}
        self.assertEqual(assistant_labels(full, prefix, tokenizer, "Yes").tolist(), [[-100, -100, -100, 555, 151645, -100, -100]])
        with self.assertRaisesRegex(ValueError, "prefix"):
            assistant_labels(full, torch.tensor([[66, 66]]), tokenizer, "Yes")
        with self.assertRaisesRegex(ValueError, "expected answer alone"):
            assistant_labels(full, prefix, tokenizer, "No")
        full["mm_token_type_ids"][0, 3] = 1
        with self.assertRaisesRegex(ValueError, "non-text"):
            assistant_labels(full, prefix, tokenizer, "Yes")

    def test_lora_scope_only_matches_language_attention(self):
        for name in ("model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.8.self_attn.v_proj"):
            self.assertIsNotNone(re.fullmatch(TARGET_MODULES, name))
        for name in ("model.visual.blocks.3.attn.q_proj", "model.language_model.layers.2.mlp.up_proj", "lm_head"):
            self.assertIsNone(re.fullmatch(TARGET_MODULES, name))

    def test_metrics_keep_model_abstentions_and_unknown_references_explicit(self):
        rows = [{"reference": {"crack": "Yes", "corrosion": "No", "spalling": None, "exposed_reinforcement": "No"},
                 "predictions": {"crack": "uncertain", "corrosion": "yes", "spalling": "yes", "exposed_reinforcement": "uncertain"},
                 "seconds": 1.0, "peak_allocated_bytes": 1024}]
        metrics = score(rows)
        self.assertEqual(metrics["per_class"]["crack"]["fn"], 1)
        self.assertEqual(metrics["per_class"]["corrosion"]["fp"], 1)
        self.assertEqual(metrics["per_class"]["spalling"]["unknown_reference"], 1)
        self.assertEqual(metrics["micro"]["abstained_known_reference"], 2)
        self.assertEqual(metrics["micro"]["coverage"], 1 / 3)
        self.assertIsNone(metrics["exact_match"])

    def test_real_4b_evidence_remains_conservative(self):
        mixed = ("A vertical crack and exposed aggregate at the joint between the concrete abutment and the "
                 "superstructure indicate missing or detached concrete.")
        self.assertFalse(_supports("spalling", mixed, None, None))
        self.assertTrue(_supports("spalling", "Exposed aggregate at the joint indicates missing concrete.", None, None))
        self.assertTrue(_supports("spalling", "Concrete material loss is visible along the edge.", None, None))
        self.assertFalse(_supports("spalling", "The concrete is crumbling at the joint.", None, None))
        self.assertFalse(_supports("crack", "A vertical crack and crumbling concrete at the joint between the abutment "
                                           "and the bridge deck support a surface fracture.", None, None))

    def test_packaged_smoke_has_only_training_and_validation_photos(self):
        notebook = json.loads((PHASE / "phase12a_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                compile("".join(cell["source"]), "<colab>", "exec")
        dist = PHASE / "dist"
        archive = dist / "phase12a_colab_smoke.zip"
        if not archive.is_file():
            self.skipTest("Build the local package for archive validation.")
        self.assertIn(digest(archive.read_bytes()), (dist / "SHA256SUMS.txt").read_text())
        with ZipFile(archive) as zipped:
            self.assertIsNone(zipped.testzip())
            manifest = json.loads(zipped.read("dataset/split_manifest.json"))
            rows = manifest["rows"]
            seen = {row["image_id"] for row in rows}
            self.assertEqual((len(rows), len(seen)), (640, 640))
            expected = {row["image_id"] for row in smoke_rows(rows, "train", 12) + smoke_rows(rows, "validation", 8)}
            images = [name for name in zipped.namelist() if name.endswith(".jpg")]
            self.assertEqual({Path(name).stem for name in images}, expected)
            image_checksums = {f"dataset/{row['image_path']}": row["sha256"] for row in rows if row["image_id"] in expected}
            self.assertTrue(all(digest(zipped.read(name)) == image_checksums[name] for name in images))
            self.assertTrue(all(row["split"] != "test" for row in rows if row["image_id"] in expected))
