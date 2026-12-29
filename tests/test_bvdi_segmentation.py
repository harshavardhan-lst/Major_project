"""Diagnostic invariants and local saved-mask regressions. No detector execution."""

from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageColor

from backend import segmentation as seg
from src.bridge_inspection.bvdi_features import combined_features, image_statistics, mask_features


def decode(uri):
    prefix, encoded = uri.split(",", 1)
    if prefix != "data:image/png;base64":
        raise ValueError("Expected inline PNG")
    with Image.open(BytesIO(b64decode(encoded, validate=True)), formats=["PNG"]) as png:
        return np.asarray(png.convert("RGBA"))


class FeatureTests(unittest.TestCase):
    def test_topology_uses_eight_neighbors_and_occupied_cells(self):
        mask = np.zeros((8, 8), bool)
        mask[0, 0] = mask[1, 1] = mask[-1, -1] = True
        result = mask_features(mask)
        self.assertEqual(result["components"], 2)
        self.assertEqual(result["largest_share"], 2 / 3)
        self.assertEqual(result["dispersion"], 2 / 16)
        self.assertEqual(result["fraction"], 3 / 64)

    def test_empty_mask_and_empty_union(self):
        mask = np.zeros((2, 5), bool)
        result = mask_features(mask, crack=True)
        self.assertEqual(result["components"], 0)
        for name in ("largest_share", "dispersion", "skeleton"):
            self.assertIsNone(result[name])
        totals = combined_features({"a": mask, "b": mask}, mask.shape)
        self.assertEqual(totals["union_pixels"], 0)
        self.assertIsNone(totals["pairwise_overlap"][0]["iou"])
        self.assertIsNone(totals["component_coverage"])

    def test_crack_line_including_frame_boundary(self):
        mask = np.zeros((5, 10), bool)
        mask[0] = True
        result = mask_features(mask, crack=True)["skeleton"]
        self.assertEqual((result["pixels"], result["endpoint_pixels"]), (10, 2))

    def test_pairwise_and_higher_overlaps_are_unique(self):
        masks = {str(i): np.arange(5)[None, :] > i for i in range(4)}
        result = combined_features(masks, (1, 5))
        self.assertEqual(result["class_pixel_sum"], 10)
        self.assertEqual(result["union_pixels"], 4)
        self.assertEqual(result["frame_fraction"], 4 / 5)
        self.assertEqual(result["excess_pixels"], 6)
        self.assertEqual(result["shared_pixels"], 3)
        self.assertEqual(result["triple_pixels"], 2)
        self.assertEqual(result["quadruple_pixels"], 1)
        self.assertEqual(len(result["pairwise_overlap"]), 6)
        self.assertEqual(result["pairwise_overlap"][0]["iou"], 3 / 4)

    def test_component_coverage_needs_nonempty_aligned_region(self):
        mask = np.eye(4, dtype=bool)
        def coverage(region):
            return combined_features({"crack": mask}, mask.shape,
                                     verified_component=region)["component_coverage"]
        self.assertIsNone(coverage(None))
        self.assertIsNone(coverage(np.zeros_like(mask)))
        self.assertEqual(coverage(~mask), 0)
        self.assertEqual(coverage(np.tri(4, dtype=bool)), 4 / 10)
        with self.assertRaises(ValueError):
            coverage(mask[:, :-1])
        with self.assertRaises(ValueError):
            combined_features({"crack": mask}, (1, 4))

    def test_native_image_statistics(self):
        gray = Image.new("L", (8, 8), 50)
        self.assertEqual(image_statistics(gray)["laplacian_variance"], 0)
        gray.paste(0, (0, 0, 4, 8))
        gray.paste(255, (4, 0, 8, 8))
        stats = image_statistics(gray)
        self.assertEqual(stats["black_fraction"], .5)
        self.assertEqual(stats["white_fraction"], .5)
        self.assertEqual(stats["mean_luminance"], 127.5)
        self.assertGreater(stats["laplacian_variance"], 0)


class SegmentationTests(unittest.TestCase):
    def test_detector_gate_does_not_erase_or_filter_raw_masks(self):
        masks = {label: np.zeros((60, 60), bool) for label in seg.THRESHOLDS}
        masks["crack"][1:10, 1:10] = True
        masks["crack"][-1, -1] = True
        masks["spalling"][10:40, 10:40] = True
        masks["corrosion"][0, 0] = True  # Too sparse to pass the density check
        result = seg._diagnostics(masks, ["crack", "corrosion", "exposed_reinforcement"])
        self.assertEqual(result["union_pixels"], 82)
        self.assertEqual(result["shared_pixels"], 0)
        self.assertIsNone(result["component_coverage"])
        self.assertEqual(result["provenance"], "DIAGNOSTIC")
        for label, mask in masks.items():
            item = result["classes"][label]
            self.assertIs(item["supported"], label == "crack")
            rgba = decode(item["mask"])
            np.testing.assert_array_equal(rgba[:, :, 3], mask * 255)
            self.assertTrue(np.all(rgba[mask, :3] == ImageColor.getrgb(seg.COLORS[label])))
        self.assertEqual(seg._diagnostics(masks, [])["union_pixels"], 0)

    @patch.object(seg, "_session")
    def test_exif_orientation_padding_thresholds_and_independent_channels(self, session):
        data = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (800, 400), "white").save(data, "JPEG", exif=exif)
        logits = np.full((1, 4, 160, 160), 2, np.float32)
        logits[:, :, :, 80:] = -30  # right padding
        logits[:, 1] = 0  # sigmoid(0) exceeds only the corrosion threshold
        session.return_value.run.return_value = [logits]
        result = seg.diagnose(data.getvalue(), list(seg.THRESHOLDS))
        tensor = session.return_value.run.call_args.args[1]["pixels"]
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertTrue((tensor[:, :, :, :320] > 0).all())
        self.assertFalse(tensor[:, :, :, 320:].any())
        self.assertEqual((result["width"], result["height"]), (320, 640))
        self.assertEqual(result["classes"]["corrosion"]["pixels"], 320 * 640)
        self.assertEqual(result["classes"]["exposed_reinforcement"]["pixels"], 0)
        self.assertGreater(result["triple_pixels"], .98 * 320 * 640)
        self.assertEqual(result["classes"]["crack"]["pixels"], result["triple_pixels"])
        json.dumps(result, allow_nan=False)

    @patch.object(seg, "_session")
    def test_bad_logits_raise_without_substitute_masks(self, session):
        data = BytesIO()
        Image.new("RGB", (80, 40)).save(data, "PNG")
        for logits in (np.zeros((1, 4, 128, 128)), np.full((1, 4, 160, 160), np.nan)):
            session.return_value.run.return_value = [logits]
            with self.assertRaisesRegex(ValueError, "logits"):
                seg.diagnose(data.getvalue(), [])

    @patch.object(seg, "_session")
    @patch.object(seg.psutil, "virtual_memory")
    def test_low_memory_stops_before_loading_model(self, memory, session):
        memory.return_value.available = 2**30 - 1
        with self.assertRaises(MemoryError):
            seg.diagnose(b"", [])
        session.assert_not_called()

    def test_checkpoint_is_pinned_independently_of_zip_metadata(self):
        model = b"other model"
        digest = sha256(model).hexdigest()
        metadata = {"sha256": digest, "classes": list(seg.THRESHOLDS), "edge": 640,
                    "selected": {"epoch": 14, "thresholds": list(seg.THRESHOLDS.values())}}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.zip"
            def write():
                with ZipFile(path, "w") as archive:
                    archive.writestr("selection.json", json.dumps(metadata))
                    archive.writestr("damage.onnx", model)
            write()
            with self.assertRaisesRegex(ValueError, "verification"):
                seg._verified_model(path)
            with patch.object(seg, "MODEL_SHA256", digest):
                self.assertEqual(seg._verified_model(path), model)
                metadata["selected"]["thresholds"][0] = .1
                write()
                with self.assertRaisesRegex(ValueError, "verification"):
                    seg._verified_model(path)


SAVED = Path(__file__).resolve().parents[1] / "outputs" / "segformer-refined" / "masks"


@unittest.skipUnless(SAVED.is_dir(), "Private SegFormer masks unavailable")
class SavedMaskTests(unittest.TestCase):
    def test_original_summaries(self):
        for name, shape, counts, supported, totals in (
            ("crack_1", (360, 640), [8646, 140, 0, 0], ["crack"], [8646, 8646, 0, 0, 0]),
            ("spalling_1", (410, 640), [180, 23809, 27683, 1086],
             ["corrosion", "spalling", "exposed_reinforcement"], [52578, 43993, 8585, 7606, 979]),
        ):
            with self.subTest(name=name):
                masks = {}
                for label in seg.THRESHOLDS:
                    with Image.open(SAVED / f"{name}-{label}.png") as image:
                        masks[label] = np.asarray(image, dtype=bool)
                        self.assertEqual(masks[label].shape, shape)
                result = seg._diagnostics(masks, supported)
                self.assertEqual([c["pixels"] for c in result["classes"].values()], counts)
                keys = ("class_pixel_sum", "union_pixels", "excess_pixels", "shared_pixels", "triple_pixels")
                self.assertEqual([result[key] for key in keys], totals)
                self.assertEqual(result["frame_fraction"], totals[1] / (shape[0] * shape[1]))
                json.dumps(result, allow_nan=False)
