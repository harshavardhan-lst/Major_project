"""CPU regressions for screened observations over scripted VLM answers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase
from zipfile import ZipFile

import httpx
from PIL import Image

from experiments.cloud.phase12a.conversion import question
from experiments.cloud.phase12a.prepare import digest
from experiments.cloud.phase13c.build_package import SOURCES, build
from experiments.cloud.phase13c.retest import match_photos
from src.bridge_inspection.vision import target_assessment as target
from src.bridge_inspection.vision.refined import uncertainty_scopes
from src.bridge_inspection.vision.remote import RemoteFineTunedBackend
from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC


class EvidenceTests(TestCase):
    def observe(self, decisions, details):
        replies = iter(details)
        detector_questions = []
        answers = iter(decisions)

        def detect(_, prompt, limit):
            detector_questions.append((prompt, limit))
            return next(answers)

        with Image.new("RGB", (32, 20)) as image:
            result = target.observe_targets(image, detect, lambda *_: next(replies), question)
        self.assertEqual(detector_questions, [(question(label), 12) for label, _ in target.QUESTIONS])
        self.assertIsNone(next(replies, None))
        return result

    def test_crack_morphology_survives_limited_quality(self):
        result = self.observe(("Yes", "No", "No", "No"),
                              ("Limited", "A network of smaller cracks at the lower face.",
                               "Concrete pier", "Lower face"))
        self.assertEqual(result.observation.damage_types, ("crack",))
        scopes = uncertainty_scopes(result.observation.uncertainty_reason)
        self.assertEqual(set(scopes), {"image_quality"})
        self.assertEqual(target.target_review(result).predictions["crack"], "yes")
        self.assertEqual(target.assess_target_severity(result.observation).rules_fired, ("view_quality_limited_or_unknown",))

    def test_multilabel_material_context(self):
        result = self.observe(("No", "Yes", "Yes", "Yes"),
                              ("Clear", "Flaky rust on the steel bars in several patches at the base.",
                               "At the base the concrete is missing next to exposed rebar.",
                               "Exposed reinforcing steel forms a row of rusted metal bars through the concrete.",
                               "Concrete column", "Base of the column"))
        observation = result.observation
        self.assertEqual(observation.damage_types, ("corrosion", "spalling", "exposed_reinforcement"))
        self.assertEqual(target.target_visual_extent(observation), "Distributed")
        self.assertEqual(target.assess_target_severity(observation).level, "Moderate")

    def test_binary_adequacy_reply_cannot_be_reinterpreted(self):
        result = self.observe(("No",) * 4, ("No",))
        self.assertEqual(result.attempts[-1].status, "fallback")
        self.assertEqual(target.target_review(result).view_quality, "uncertain")
        self.assertEqual(result.observation.damage_types, ("uncertain",))
        self.assertEqual(target.target_review(result).predictions, dict.fromkeys(dict(target.QUESTIONS), "no"))

    def test_positive_without_cue_remains_visible_as_prediction(self):
        result = self.observe(("No", "Yes", "No", "No"),
                              ("Clear", "Rust-colored staining on the concrete next to a metal bracket."))
        self.assertEqual(target.target_review(result).predictions["corrosion"], "yes")
        self.assertEqual(result.observation.damage_types, ("uncertain",))
        self.assertIsNone(result.observation.visible_evidence)
        self.assertIn("class-specific", result.attempts[-1].validation_reason)
        self.assertEqual(set(uncertainty_scopes(result.observation.uncertainty_reason)), {"identity"})

    def test_partial_support_and_unresolved_extent_do_not_erase_visible_cue(self):
        result = self.observe(("Yes", "Uncertain", "Yes", "No"),
                              ("Clear", "A localized hairline fracture on the concrete.",
                               "The structure is probably damaged.", "Concrete beam", "Lower left edge"))
        self.assertEqual(result.observation.damage_types, ("crack",))
        self.assertEqual(target.target_review(result).predictions["spalling"], "yes")
        self.assertEqual(target.target_visual_extent(result.observation), "Uncertain")
        self.assertEqual(target.assess_target_severity(result.observation).rules_fired, ("incomplete_visual_coverage",))

    def test_missing_location_blocks_even_strong_extent_and_appearance(self):
        result = self.observe(("No", "No", "Yes", "No"),
                              ("Clear", "Widespread broken-away concrete around a deep cavity.",
                               "Concrete girder", "Uncertain"))
        self.assertEqual(result.observation.damage_types, ("spalling",))
        self.assertEqual(target.assess_target_severity(result.observation).rules_fired, ("missing_damage_or_location",))

    def test_unrelated_extent_and_material_effects_do_not_combine_into_high(self):
        result = self.observe(("Yes", "No", "Yes", "No"),
                              ("Clear", "Widespread branching lines on the concrete.",
                               "Broken-away concrete around a deep cavity.",
                               "Concrete girder", "Lower face"))
        self.assertEqual(result.observation.damage_types, ("crack", "spalling"))
        self.assertEqual(target.assess_target_severity(result.observation).rules_fired,
                         ("extent_appearance_link_uncertain",))

    def test_unsupported_claims_still_fail_screening(self):
        for label, raw in (
            ("crack", "A straight seam follows the joint."),
            ("corrosion", "A rust-colored stain is visible on the metal."),
            ("spalling", "Flaky rust on the steel surface."),
            ("spalling", "Spalling."),
            ("spalling", "The bridge is unsafe because concrete is missing."),
            ("crack", "A 2 mm hairline fracture."),
            ("exposed_reinforcement", "Visible dark shadows across an edge."),
            ("spalling", "Concrete is missing with exposed rebar."),
            ("crack", "A network of small cracks surrounds an area where concrete is missing."),
            ("spalling", "Concrete is missing around exposed reinforcing steel."),
        ):
            with self.subTest(label=label, raw=raw):
                accepted, reason = target._screen(raw, field="evidence", label=label, positives=(label,))
                self.assertIsNone(accepted)
                self.assertTrue(reason)

    def test_tuned_client_rejects_previous_selector_before_upload(self):
        for contract in (None, "phase12b_observation_v1", "phase13c_observation_v2", LORA_OBSERVATION):
            with self.subTest(contract=contract):
                def handler(request):
                    self.assertEqual(request.method, "GET")
                    response = dict(state="ready", model_id=QWEN_SPEC.repo_id, revision=QWEN_SPEC.revision,
                                    precision="float16", busy=False, server_time=time(), max_seconds=45,
                                    adapter_sha256="a" * 64)
                    if contract:
                        response["observation_contract"] = contract
                    return httpx.Response(200, json=response)

                backend = RemoteFineTunedBackend("https://worker.example.test", "fixture", adapter_sha256="a" * 64,
                                                 transport=httpx.MockTransport(handler))
                try:
                    backend.refresh()
                    self.assertEqual(backend.status().code,
                                     "ready" if contract == LORA_OBSERVATION else "observation_contract_mismatch")
                finally:
                    backend.close()


class RetestTests(TestCase):
    def test_package_keeps_only_allowlisted_source_and_has_matching_checksum(self):
        with TemporaryDirectory() as directory:
            archive, checksum = build(Path(directory))
            with ZipFile(archive) as package:
                self.assertEqual(tuple(package.namelist()), SOURCES)
                self.assertIsNone(package.testzip())
            self.assertEqual(checksum.read_text().split()[0], digest(archive.read_bytes()))
            with self.assertRaises(FileExistsError):
                build(Path(directory))

    def test_baseline_photo_and_adapter_matching_is_content_based(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "first.photo", root / "second.photo"]
            for path, color in zip(paths, ("red", "blue"), strict=True):
                with Image.new("RGB", (24, 24), color) as image:
                    image.save(path, format="PNG")
            adapter = "a" * 64
            reports = [
                {"run_kind": "model", "adapter_sha256": adapter,
                 "model": {"name": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision},
                 "image_sha256": digest(path.read_bytes())}
                for path in paths
            ]
            export = root / "original.json"
            export.write_text(json.dumps({"reports": reports}), encoding="utf-8")
            self.assertEqual(match_photos(export, paths[::-1], adapter), (paths, digest(export.read_bytes())))
            with self.assertRaisesRegex(ValueError, "both original"):
                match_photos(export, [paths[0], paths[0]], adapter)
            with self.assertRaisesRegex(ValueError, "verified base and adapter"):
                match_photos(export, paths, "b" * 64)
