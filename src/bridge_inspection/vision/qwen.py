"""Application backend for the Qwen CUDA FP16 adapter verified in Phase 5.7."""

import gc
from pathlib import Path
from typing import Literal

from PIL import Image

from .inspection import VisionBackendError
from .refined import CONTRACT


class CachedQwenBackend:
    run_kind: Literal["model"] = "model"
    inference_mode = "hosted_cuda"
    observation_contract = CONTRACT

    def __init__(self, cache_dir: Path):
        import torch
        from experiments.cloud.phase5_7.qwen_adapter import Qwen3VLAdapter

        if not torch.cuda.is_available():
            raise VisionBackendError("Cached Qwen requires a compatible CUDA GPU runtime.")
        if not cache_dir.is_dir():
            raise VisionBackendError(f"Qwen cache directory does not exist: {cache_dir}")
        self._adapter = Qwen3VLAdapter
        self._cache_dir = cache_dir
        self._processor = self._model = None
        self._closed = False
        self.model_spec = Qwen3VLAdapter.spec

    def warmup(self) -> None:
        if self._closed:
            raise VisionBackendError("The Qwen backend has already been closed.")
        if self._model is None:
            try:
                self._processor, self._model = self._adapter.load(self._cache_dir, local_files_only=True)
            except Exception as exc:
                raise VisionBackendError("Qwen could not load the cached checkpoint.") from exc

    def generate(self, image: Image.Image, prompt: str, *, max_new_tokens: int) -> str:
        self.warmup()
        try:
            response, _ = self._adapter.generate(self._processor, self._model, image, prompt, max_new_tokens)
        except Exception as exc:
            raise VisionBackendError("Qwen could not load or generate from the cached checkpoint.") from exc
        return response

    def close(self) -> None:
        import torch

        if self._closed:
            return
        self._closed = True
        self._model = self._processor = None
        gc.collect()
        torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
