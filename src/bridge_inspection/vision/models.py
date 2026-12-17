"""Supported SmolVLM checkpoints and their pinned Hugging Face revisions."""

from typing import NamedTuple


class ModelSpec(NamedTuple):
    repo_id: str
    revision: str


DEFAULT_MODEL = "256m"
MODEL_SPECS = {
    "256m": ModelSpec(
        "HuggingFaceTB/SmolVLM-256M-Instruct",
        "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
    ),
    "500m": ModelSpec(
        "HuggingFaceTB/SmolVLM-500M-Instruct",
        "753c1752602b5e739af7a7fa6947a635051897a3",
    ),
}
