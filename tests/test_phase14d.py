from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from PIL import Image

from experiments.phase14d.evidence import (
    LABELS, adds_detail, assemble, crop_region, material_cue, strict_object, validate_crop,
)
from experiments.phase14d.validate import Job


class Phase14DEvidenceTests(TestCase):
    def test_missing_concrete_claim_without_material_detail_rejected(self):
        cue, reason = material_cue("spalling", "The concrete is chipped away or missing, with a vertical crack.")
        self.assertIsNone(cue)
        self.assertTrue(reason)
        self.assertIn("visible material feature", material_cue("spalling", "The concrete is chipped away or missing.")[1])
        self.assertEqual(material_cue("spalling", "Chipped concrete and exposed aggregate."),
                         ("Chipped concrete and exposed aggregate.", None))

    def test_same_words_do_not_supply_corroboration(self):
        self.assertFalse(adds_detail("Chipped concrete. Exposed aggregate.", "Exposed aggregate and chipped concrete."))
        self.assertTrue(adds_detail("Chipped concrete and exposed aggregate.", "Chipped concrete at a jagged boundary."))

    def test_crop_extent_cannot_become_full_photo_extent(self):
        raw = ('{"visible":"yes","extent":"widespread","appearance":"uncertain",'
               '"location":null,"cue":"Chipped concrete exposing coarse exposed aggregate."}')
        cue, legacy, _ = validate_crop("spalling", raw)
        self.assertTrue(cue)
        self.assertIn("Extent: uncertain", legacy)
        self.assertIsNone(validate_crop("spalling", raw.replace('"yes"', '"uncertain"'))[0])

    def test_reject_duplicate_json_fields(self):
        with self.assertRaises(ValueError):
            strict_object('{"view":"clear","view":"limited"}', {"view": None})

    def test_ambiguous_marks_block_no_damage_assertion(self):
        survey = dict.fromkeys(LABELS) | {"view": "clear", "component": None, "ambiguous": True}
        vision = assemble(dict.fromkeys(LABELS, "no"), survey, {}, [])
        self.assertEqual(vision.observation.damage_types, ("uncertain",))

    def test_crop_region_stays_within_real_image(self):
        with Image.new("RGB", (100, 101)) as image:
            region, box = crop_region(image, "lower")
            with region:
                self.assertEqual(box, (0, 52, 100, 101))
                self.assertEqual(region.size, (100, 49))


class Phase14DJobTests(TestCase):
    def test_cancellation_marker_and_deadline(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            options = SimpleNamespace(strategy="switchable", job_timeout=10, request_timeout=4, cold_detector=False)
            job = Job(path, options)
            job.check()
            marker = path / "cancel"
            marker.touch()
            with self.assertRaises(InterruptedError):
                job.check()
            marker.unlink()
            job.deadline = 0
            with self.assertRaises(TimeoutError):
                job.check()
