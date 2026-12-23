from unittest import TestCase

import numpy as np
from PIL import Image

from experiments.validate_pixel_cues import reference
from src.bridge_inspection.vision.pixel_cues import masks, summarize


class PixelCuesTest(TestCase):
    def test_uniform_pixels_cannot_supply_a_region(self):
        for level in (0, 128, 255):
            with Image.new("RGB", (128, 96), (level,) * 3) as image:
                for mask in masks(image).values():
                    self.assertIsNone(summarize(mask))

    def test_frame_axes_and_region(self):
        mask = np.zeros((120, 240), dtype=bool)
        mask[8:36, 190:220] = True
        result = summarize(mask)
        self.assertEqual(result["frame_wh"], [240, 120])
        self.assertEqual(result["region"], "upper right")
        x, y = result["peak_xy"]
        self.assertTrue(mask[y, x])

    def test_multilabel_ground_truth_does_not_merge_classes(self):
        shape = {"label": "Rust", "points": [[(.1, .1), (.3, .1), (.3, .3), (.1, .3)]]}
        row = {"semseg_ground_truth_filled": {"polylines": [shape, shape | {"label": "ExposedRebars"}]}}
        for label in ("corrosion", "exposed_reinforcement"):
            mask = reference(row, label, (100, 200))
            self.assertTrue(mask[40, 20])
            self.assertFalse(mask[20, 40])
        self.assertFalse(reference(row, "crack", (100, 200)).any())
