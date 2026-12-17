"""Synthetic pipeline demonstration with no model calls or real inspection data."""

from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw

from .vision.models import ModelSpec

SYNTHETIC_RESPONSE = (
    "Component: synthetic concrete panel\n"
    "Damage: spalling\n"
    "Location: lower left of the panel\n"
    "Evidence: One localized patch of shallow chipped concrete.\n"
    "Uncertainty: none"
)


class SyntheticDemoBackend:
    model_spec = ModelSpec("synthetic/scripted-fixture", "demo-v1")
    run_kind: Literal["synthetic"] = "synthetic"

    def generate(self, image: Image.Image, prompt: str, *, max_new_tokens: int) -> str:
        return SYNTHETIC_RESPONSE


def create_synthetic_image(path: Path) -> None:
    with Image.new("RGB", (640, 360), "#b1b2b0") as image:
        drawing = ImageDraw.Draw(image)
        drawing.polygon([(44, 248), (80, 232), (98, 250), (90, 271), (51, 275)], fill="#777875")
        drawing.text((24, 18), "SYNTHETIC TEST IMAGE", fill="black")
        image.save(path)
