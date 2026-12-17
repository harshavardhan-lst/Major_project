"""Validate and prepare local images for the VLM."""

from pathlib import Path

from PIL import Image, ImageOps

MAX_IMAGE_EDGE = 1024
MAX_SOURCE_PIXELS = 40_000_000


def load_image(path: Path) -> tuple[Image.Image, tuple[int, int]]:
    """Return an RGB image and its dimensions before resizing (after EXIF rotation)."""
    if not path.is_file():
        raise FileNotFoundError(f"No image file at {path}")

    try:
        with Image.open(path) as source:
            if source.width * source.height > MAX_SOURCE_PIXELS:
                raise ValueError(f"Image exceeds the {MAX_SOURCE_PIXELS:,}-pixel input limit.")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Provide a single-frame image.")
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot decode image {path}: {exc}") from exc

    original_size = image.size
    image.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
    return image, original_size
