import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from src.bridge_inspection.dataset.validate import FIELDS, validate_manifest


class DatasetValidationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = self.root / "annotations.csv"
        Image.new("RGB", (8, 8), "red").save(self.root / "sample.png")

    def row(self, **changes):
        return {
            "image_id": "example-001",
            "image_path": "sample.png",
            "dataset_source": "Synthetic unit-test fixture",
            "source_url": "n/a",
            "license_or_permission": "Unit-test fixture",
            "bridge_component": "Test component",
            "visible_damage_types": "crack|spalling",
            "damage_location": "Test location",
            "visual_evidence_description": "Synthetic annotation used to test the parser.",
            "image_quality": "good",
            "verification_status": "verified",
            "reviewer_notes": "Test reviewer",
            "evaluation_split": "test",
            **changes,
        }

    def validate(self, *rows):
        with self.manifest.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return validate_manifest(self.manifest, self.root)

    def test_accepts_verified_multilabel_row_and_counts_unverified(self):
        Image.new("RGB", (8, 8), "blue").save(self.root / "intake.png")
        intake = self.row(
            image_id="example-002", image_path="intake.png", visible_damage_types="",
            license_or_permission="", verification_status="unverified", evaluation_split="unassigned",
        )
        report = self.validate(self.row(), intake)
        self.assertEqual(report.errors, [])
        self.assertEqual(report.counts, {"verified": 1, "unverified": 1})
        self.assertEqual(len(report.warnings), 1)
        self.assertIn("license_or_permission", report.warnings[0])

    def test_rejects_missing_image(self):
        report = self.validate(self.row(image_path="missing.jpg"))
        self.assertIn("missing image file", report.errors[0])

    def test_rejects_corrupt_image_and_mislabeled_extension(self):
        (self.root / "broken.jpg").write_bytes(b"not a picture")
        (self.root / "mismatch.jpg").write_bytes((self.root / "sample.png").read_bytes())
        report = self.validate(
            self.row(image_path="broken.jpg"),
            self.row(image_id="example-002", image_path="mismatch.jpg"),
        )
        self.assertEqual(len(report.errors), 2)
        self.assertTrue(all("invalid image format or content" in error for error in report.errors))

    def test_rejects_duplicate_id_and_byte_identical_copy(self):
        (self.root / "copy.png").write_bytes((self.root / "sample.png").read_bytes())
        report = self.validate(self.row(), self.row(image_id="EXAMPLE-001", image_path="copy.png"))
        self.assertEqual(len(report.errors), 2)
        self.assertIn("duplicate image ID", report.errors[0])
        self.assertIn("duplicate image content", report.errors[1])

    def test_rejects_unknown_and_conflicting_labels(self):
        for label, error in (("unknown", "invalid damage labels"),
                             ("no_visible_damage|crack", "must each stand alone"),
                             ("uncertain|spalling", "must each stand alone")):
            with self.subTest(label=label):
                report = self.validate(self.row(visible_damage_types=label))
                self.assertIn(error, report.errors[0])

    def test_flags_incomplete_verification_and_unverified_test_row(self):
        report = self.validate(self.row(visual_evidence_description=""))
        self.assertIn("visual_evidence_description", report.errors[0])
        report = self.validate(self.row(verification_status="unverified"))
        self.assertIn("only verified rows", report.errors[0])

    def test_rejects_escaping_paths(self):
        report = self.validate(self.row(image_path="../outside.png"))
        self.assertIn("outside data/", report.errors[0])

    def test_rejects_missing_manifest_columns(self):
        self.manifest.write_text("image_id,image_path\n", encoding="utf-8")
        report = validate_manifest(self.manifest, self.root)
        self.assertIn("Invalid manifest header", report.errors[0])
