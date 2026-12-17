import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.bridge_inspection.dataset.review import ReviewManifest, apply_review
from src.bridge_inspection.dataset.validate import FIELDS


class AnnotationReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "annotations.csv"
        self.rows = [
            dict.fromkeys(FIELDS, "") | {
                "image_id": f"image-{index}", "image_path": f"sample-{index}.jpg",
                "dataset_source": "Test source", "source_url": "https://example.org/dataset",
                "license_or_permission": "Test permission",
                "verification_status": "unverified", "evaluation_split": "unassigned",
            }
            for index in range(2)
        ]
        with self.path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        self.complete = {
            "bridge_component": "Test component", "damage_location": "Lower edge",
            "visual_evidence_description": "First line, with punctuation.\nSecond line with μ.",
            "image_quality": "good", "reviewer_notes": "Test reviewer, date",
            "visible_damage_types": "crack|spalling", "verification_status": "verified",
        }

    def test_review_requires_fields_and_explicit_permission(self):
        with self.assertRaisesRegex(ValueError, "visual_evidence_description"):
            apply_review(self.rows[0], {"verification_status": "verified"}, permission_confirmed=True)
        with self.assertRaisesRegex(ValueError, "usage permission"):
            apply_review(self.rows[0], self.complete, permission_confirmed=False)
        updated = apply_review(self.rows[0], self.complete, permission_confirmed=True)
        self.assertEqual(updated["visible_damage_types"], "crack|spalling")
        self.assertEqual(updated["evaluation_split"], "unassigned")

    def test_review_uses_validator_labels_and_split_rules(self):
        for labels in ("no_visible_damage|crack", "uncertain|spalling", "invented"):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                apply_review(self.rows[0], {"visible_damage_types": labels}, permission_confirmed=False)
        with self.assertRaisesRegex(ValueError, "only verified"):
            apply_review(self.rows[0], {"evaluation_split": "test"}, permission_confirmed=False)
        with self.assertRaisesRegex(ValueError, "Read-only"):
            apply_review(self.rows[0], {"image_id": "changed"}, permission_confirmed=False)

    def test_save_backs_up_original_and_preserves_other_rows(self):
        manifest = ReviewManifest(self.path)
        self.assertEqual(manifest.next_unverified(), 0)
        before = self.path.read_bytes()
        backup = manifest.save(0, self.complete, permission_confirmed=True)
        self.assertEqual(backup.parent, self.path.parent / "backups")
        self.assertEqual(backup.read_bytes(), before)
        reread = ReviewManifest(self.path)
        self.assertTrue(self.path.read_bytes().startswith(b"\xef\xbb\xbf"))
        self.assertEqual(reread.rows[0], self.rows[0] | self.complete)
        self.assertEqual(reread.rows[1], self.rows[1])
        self.assertEqual(reread.next_unverified(), 1)
        self.assertIsNone(reread.next_unverified(after=1))
        statuses, splits = reread.counts()
        self.assertEqual((statuses["verified"], statuses["unverified"], splits["unassigned"]), (1, 1, 2))

    def test_save_rejects_stale_or_locked_manifest(self):
        manifest = ReviewManifest(self.path)
        lock = self.path.with_name(self.path.name + ".lock")
        lock.touch()
        with self.assertRaisesRegex(ValueError, "lock file"):
            manifest.save(0, self.complete, permission_confirmed=True)
        self.assertTrue(lock.exists())
        lock.unlink()
        changed = self.path.read_bytes() + b"\n"
        self.path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "changed on disk"):
            manifest.save(0, self.complete, permission_confirmed=True)
        self.assertEqual(self.path.read_bytes(), changed)
        self.assertFalse(lock.exists())
        self.assertFalse((self.path.parent / "backups").exists())

    def test_failed_atomic_replace_leaves_original_and_backup(self):
        manifest = ReviewManifest(self.path)
        original = self.path.read_bytes()
        with patch("src.bridge_inspection.dataset.review.os.replace", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                manifest.save(0, self.complete, permission_confirmed=True)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(manifest.rows[0], self.rows[0])
        backups = list((self.path.parent / "backups").glob("*.csv"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)
        self.assertEqual(list(self.path.parent.glob("*.tmp")), [])
        self.assertEqual(list(self.path.parent.glob("*.lock")), [])
