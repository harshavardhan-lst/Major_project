"""One reusable CUDA FP16 Qwen runtime. CUDA imports occur only on the GPU host."""

from pathlib import Path
import json
from time import monotonic, perf_counter

from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC


class GpuFailure(RuntimeError):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class DeadlineModel:
    """Apply a cooperative token deadline while preserving the existing adapter."""

    def __init__(self, model, deadline):
        self.model, self.deadline = model, deadline

    def generate(self, **kwargs):
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        deadline = self.deadline
        if monotonic() >= deadline:
            raise GpuFailure("gpu_timeout")

        class StopAtDeadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return input_ids.new_full((input_ids.shape[0],), monotonic() >= deadline, dtype=torch.bool)

        return self.model.generate(**kwargs, stopping_criteria=StoppingCriteriaList([StopAtDeadline()]))

    def disable_adapter(self):
        return self.model.disable_adapter()


class CudaRuntime:
    def __init__(self, cache_dir: Path, *, allow_download: bool, adapter_run: Path | None = None):
        self.cache_dir, self.allow_download = cache_dir, allow_download
        self.adapter_run = adapter_run
        self.adapter_config = self.adapter_sha256 = None
        self.processor = self.model = None
        self.model_load = None
        self.environment = None

    def load(self):
        import torch

        if self.model is not None:
            return
        if not torch.cuda.is_available():
            raise GpuFailure("gpu_unavailable")
        from experiments.cloud.phase5_7.qwen_adapter import Qwen3VLAdapter, check_environment

        if Qwen3VLAdapter.spec != QWEN_SPEC:
            raise GpuFailure("checkpoint_mismatch")
        self.environment = check_environment()
        began = perf_counter()
        torch.cuda.reset_peak_memory_stats("cuda:0")
        if self.adapter_run is None:
            self.processor, self.model = Qwen3VLAdapter.load(self.cache_dir, local_files_only=not self.allow_download)
        else:
            from .lora import load_adapter

            try:
                self.processor, self.model, self.adapter_config, self.adapter_sha256 = load_adapter(
                    self.adapter_run, self.cache_dir, local_files_only=not self.allow_download,
                )
            except Exception as exc:
                raise GpuFailure("adapter_load_failed") from exc
        torch.cuda.synchronize("cuda:0")
        self.model_load = {
            "seconds": perf_counter() - began, "peak_allocated_bytes": torch.cuda.max_memory_allocated("cuda:0"),
            "spec": QWEN_SPEC._asdict(),
        }

    def generate(self, image, prompt, max_tokens, deadline):
        import torch
        from experiments.cloud.phase5_7.qwen_adapter import GENERATION_FREE_BYTES, Qwen3VLAdapter

        if self.model is None:
            raise GpuFailure("gpu_unavailable")
        if torch.cuda.mem_get_info("cuda:0")[0] < GENERATION_FREE_BYTES:
            raise GpuFailure("gpu_out_of_memory")
        if monotonic() >= deadline:
            raise GpuFailure("gpu_timeout")
        torch.cuda.synchronize("cuda:0")
        torch.cuda.reset_peak_memory_stats("cuda:0")
        started = perf_counter()
        try:
            if prompt == LORA_OBSERVATION:
                from experiments.cloud.phase12b.hosted import DamageBackend

                if not self.adapter_sha256:
                    raise GpuFailure("gpu_unavailable")
                assessor = DamageBackend(self.processor, DeadlineModel(self.model, deadline), self.adapter_config,
                                         self.adapter_sha256)
                raw = json.dumps([attempt.raw_response for attempt in assessor.observe(image).attempts], ensure_ascii=False)
            else:
                raw, _ = Qwen3VLAdapter.generate(self.processor, DeadlineModel(self.model, deadline), image, prompt, max_tokens)
            torch.cuda.synchronize("cuda:0")
        except torch.cuda.OutOfMemoryError:
            failure = "gpu_out_of_memory"
        else:
            if monotonic() >= deadline:
                raise GpuFailure("gpu_timeout")
            return raw, perf_counter() - started, torch.cuda.max_memory_allocated("cuda:0")
        torch.cuda.empty_cache()
        raise GpuFailure(failure)

    def close(self):
        import gc
        import torch

        self.model = self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
