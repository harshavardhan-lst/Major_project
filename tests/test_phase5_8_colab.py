import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import torch

from experiments.cloud.phase5_8 import batch, build_package, evaluate
from src.bridge_inspection.vision.decomposed import QUESTIONS


class DevelopmentBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.workspace = Path(temp.name)
        cls.package, cls.references, cls.checksums = build_package.build(build_package.ROOT, cls.workspace)
        with ZipFile(cls.package) as archive:
            cls.config = json.loads(archive.read("batch_config.json"))
            archive.extractall(cls.workspace / "package")
        cls.plan = batch.make_plan(cls.config, "baseline", batch.digest(cls.package.read_bytes()))

    def test_packages_bind_references_and_exclude_labels_from_inference(self):
        self.assertEqual(len(self.plan["trials"]), 81)
        refined = batch.make_plan(self.config, batch.REFINED, self.plan["package_sha256"])
        self.assertEqual(len(refined["trials"]), 9)
        self.assertNotEqual(refined["models"]["qwen3-vl-2b"]["prompts"]["structured"],
                            self.plan["models"]["qwen3-vl-2b"]["prompts"]["structured"])
        self.assertNotIn("reference", self.config)
        with ZipFile(self.package) as archive:
            images = [name for name in archive.namelist() if name.startswith("images/")]
            self.assertEqual(len(images), 9)
            self.assertEqual(set(images), {f"images/{case}.jpg" for case in self.plan["cases"]})
            for name in images:
                self.assertEqual(batch.digest(archive.read(name)), self.plan["cases"][Path(name).stem])
        reference = evaluate.read_references(self.references.read_bytes(), self.plan)["references"]
        self.assertEqual(len(reference), 9)
        self.assertEqual(sum("spalling" in row["damage_types"] for row in reference.values()), 4)
        self.assertFalse(any("exposed_reinforcement" in row["damage_types"] for row in reference.values()))
        with self.assertRaisesRegex(ValueError, "another inference package"):
            evaluate.read_references(self.references.read_bytes(), self.plan | {"package_sha256": "wrong"})

    def test_notebooks_compile_and_use_isolated_uploads(self):
        for name in ("phase5_8_colab.ipynb", "phase5_8_qwen_refined_colab.ipynb"):
            with self.subTest(name=name):
                cells = json.loads((build_package.CLOUD / name).read_bytes())["cells"]
                codes = {cell["id"]: "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"}
                for key, code in codes.items():
                    compile(code, key, "exec")
                function = next(node for node in ast.parse(codes["upload-pilot"]).body if isinstance(node, ast.FunctionDef))
                files = Mock()
                files.upload.side_effect = [{"renamed (1).zip": b"ok"}, {"first": b"1", "second": b"2"}]
                scope = {"files": files, "mkdtemp": Mock(side_effect=["one", "two"])}
                exec(compile(ast.Module(body=[function], type_ignores=[]), "upload", "exec"), scope)
                self.assertEqual(scope["upload_one"](), b"ok")
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    scope["upload_one"]()
                self.assertEqual([call.kwargs["target_dir"] for call in files.upload.call_args_list], ["one", "two"])
                self.assertLess(list(codes).index("download-raw"), list(codes).index("post-evaluate"))

    def test_interruption_and_resume_keep_completed_trials_and_load_metadata(self):
        # Keep three planned trials to exercise two model loads without actual inference.
        wanted = ("smolvlm-256m__image_001__narrative", "smolvlm-256m__image_002__narrative",
                  "smolvlm-500m__image_001__narrative")
        plan = self.plan | {"trials": {key: self.plan["trials"][key] for key in wanted}}
        metrics = {"seconds": 1, "peak_allocated_bytes": 100}
        replies = {"raw_model_response": "raw fixture", "parsed_result": None, "model_inputs": {}}
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            journal = batch.Journal(root, plan)
            with (
                patch.object(torch, "cuda") as cuda,
                patch.object(batch, "require_free_memory", return_value=2**34),
                patch.object(batch, "timed_cuda", side_effect=lambda operation: (operation(), metrics)),
                patch.object(batch, "observe", side_effect=[replies, torch.OutOfMemoryError("fixture")]) as observe,
                patch.object(batch.MODELS["smolvlm-256m"], "load", return_value=(object(), object())),
            ):
                cuda.max_memory_allocated.return_value = 100
                cuda.max_memory_reserved.return_value = 200
                cuda.memory_allocated.return_value = 0
                batch.capture(self.workspace / "package", journal, root, {})
                self.assertEqual(observe.call_count, 2)
                cuda.empty_cache.assert_called_once()
            saved_trial = (root / "trials" / f"{wanted[0]}.json").read_bytes()
            resumed = batch.Journal(root, plan)
            self.assertEqual(list(resumed.trials), [wanted[0]])
            with (
                patch.object(torch, "cuda") as cuda,
                patch.object(batch, "require_free_memory", return_value=2**34),
                patch.object(batch, "timed_cuda", side_effect=lambda operation: (operation(), metrics)),
                patch.object(batch, "observe", return_value=replies) as observe,
                patch.object(batch.MODELS["smolvlm-256m"], "load", return_value=(object(), object())),
                patch.object(batch.MODELS["smolvlm-500m"], "load", return_value=(object(), object())),
            ):
                cuda.memory_allocated.return_value = 0
                batch.capture(self.workspace / "package", resumed, root, {})
                self.assertEqual(observe.call_count, 2)
                self.assertEqual(cuda.empty_cache.call_count, 2)
            exported = json.loads(resumed.export(root / "exports").read_bytes())
            self.assertEqual(set(exported["trials"]), set(wanted))
            self.assertEqual(len(exported["loads"]), 3)
            self.assertEqual((root / "trials" / f"{wanted[0]}.json").read_bytes(), saved_trial)
            with self.assertRaisesRegex(ValueError, "Saved plan differs"):
                batch.Journal(root, plan | {"package_sha256": "changed"})

    def test_partial_export_evaluates_without_relabeling_missing_trials(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            journal = batch.Journal(root, self.plan)
            raw = journal.export(root)
            result = json.loads(evaluate.evaluate(raw, self.references.read_bytes(), root).read_bytes())
            summary = result["summary"]["smolvlm-256m"]["modes"]["narrative"]
            self.assertEqual(result["completed_trials"], 0)
            self.assertEqual(summary["full_prediction_coverage"], 0)
            self.assertIsNone(summary["exact_label_set_agreement"])
            self.assertIsNone(summary["micro_defect_scores"]["f1"])


class DevelopmentMetricsTests(unittest.TestCase):
    def test_partial_labels_score_known_decisions_and_leave_abstentions_unscored(self):
        refs = {
            "first": {"damage_types": ["spalling"]}, "second": {"damage_types": ["crack", "spalling"]},
            "third": {"damage_types": ["uncertain"]},
        }

        def observation(case, answers):
            return {"case_id": case, "mode": "decomposed", "parsed_result": {
                "questions": [{"damage_type": label, "answer": answer, "response_status": "parsed"}
                              for (label, _), answer in zip(QUESTIONS, answers)],
            }, "inference": {"seconds": 2, "peak_allocated_bytes": 5}}

        result = evaluate.summarize({
            "a": observation("first", ["yes", "no", "yes", "yes"]),
            "b": observation("second", ["uncertain", "no", "no", "no"]),
            "c": observation("third", ["no", "no", "uncertain", "no"]),
        }, refs, {})
        self.assertEqual(result["exact_scored_trials"], 1)
        self.assertEqual(result["full_prediction_coverage"], 0.5)
        self.assertEqual(result["additional_positive_labels"], 2)
        self.assertEqual(result["missed_reference_labels"], 1)
        self.assertEqual(result["per_class"]["crack"]["fn"], 0)
        self.assertEqual(result["per_class"]["exposed_reinforcement"]["fp"], 1)
        self.assertIsNone(result["per_class"]["exposed_reinforcement"]["f1"])
        self.assertEqual(result["macro_classes_scored"], ["spalling"])
        self.assertEqual(result["uncertain_reference_abstained"], 1)

    def test_narrative_omissions_and_structured_fallback_stay_unknown(self):
        narrative = {"mode": "narrative", "parsed_result": None, "raw_model_response": "A crack."}
        mapped = evaluate.decisions(narrative, {"crack": "yes"})
        self.assertIs(mapped["crack"], True)
        self.assertIsNone(mapped["spalling"])
        self.assertIsNone(evaluate.decisions(narrative)["crack"])
        self.assertTrue(all(value is None for value in evaluate.decisions({"mode": "structured", "parsed_result": {
            "damage_types": ["uncertain"], "response_status": "fallback",
        }}).values()))
        with self.assertRaisesRegex(ValueError, "contradicts"):
            evaluate.decisions(narrative, {"crack": "yes", "no_visible_damage": "yes"})
