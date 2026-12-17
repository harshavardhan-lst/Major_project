"""Shared wire contract. Importing it does not load a vision runtime."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import ModelSpec

QWEN_SPEC = ModelSpec("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203")
TOKEN_HEADER = "X-Bridge-Service-Token"
REQUEST_HEADER = "X-Request-ID"
VARIANT_HEADER = "X-Bridge-Prompt"
DEADLINE_HEADER = "X-Bridge-Deadline"
MAX_IMAGE_BYTES = 4 * 2**20
MAX_RESPONSE_BYTES = 128 * 1024
MAX_GENERATION_SECONDS = 45
LORA_OBSERVATION = "phase13e_attributes_v3"
MAX_LORA_REPLIES = 15

Variant = Literal["initial", "corrective"]
WorkerState = Literal["initializing", "ready", "failed"]


class WorkerStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    state: WorkerState
    model_id: str
    revision: str
    precision: Literal["float16"]
    busy: bool
    server_time: float = Field(ge=0, allow_inf_nan=False)
    max_seconds: int = Field(ge=1, le=MAX_GENERATION_SECONDS)
    adapter_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    observation_contract: str | None = None
    load_error: Literal["adapter_load_failed", "gpu_unavailable"] | None = None


class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    request_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    model_id: str
    revision: str
    precision: Literal["float16"]
    raw_response: str = Field(max_length=24000)
    runtime_seconds: float = Field(ge=0, allow_inf_nan=False)
    peak_allocated_bytes: int = Field(ge=0)
    adapter_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
