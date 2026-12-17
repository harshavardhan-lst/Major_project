from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from src.bridge_inspection.vision.images import MAX_IMAGE_EDGE, load_image


class LoadImageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.png"

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_image(self.path)

    def test_invalid_file(self):
        self.path.write_bytes(b"This is not an image.")
        with self.assertRaisesRegex(ValueError, "Cannot decode image"):
            load_image(self.path)

    def test_small_grayscale_image_becomes_rgb_without_upscaling(self):
        Image.new("L", (45, 20), 128).save(self.path)
        image, original_size = load_image(self.path)
        self.assertEqual(original_size, (45, 20))
        self.assertEqual(image.size, original_size)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.getpixel((0, 0)), (128, 128, 128))

    def test_large_image_preserves_aspect_ratio(self):
        Image.new("RGB", (MAX_IMAGE_EDGE * 2, MAX_IMAGE_EDGE)).save(self.path)
        image, original_size = load_image(self.path)
        self.assertEqual(original_size, (MAX_IMAGE_EDGE * 2, MAX_IMAGE_EDGE))
        self.assertEqual(image.size, (MAX_IMAGE_EDGE, MAX_IMAGE_EDGE // 2))

    def test_exif_rotation_is_applied_before_recording_dimensions(self):
        source = Image.new("RGB", (40, 20))
        exif = source.getexif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        path = self.path.with_suffix(".jpg")
        source.save(path, exif=exif)
        image, original_size = load_image(path)
        self.assertEqual(original_size, (20, 40))
        self.assertEqual(image.size, original_size)
