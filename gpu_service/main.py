"""Standalone authenticated FastAPI service for the isolated CUDA worker."""

import asyncio
from contextlib import asynccontextmanager
from io import BytesIO
import logging
import os
from pathlib import Path
import re
from secrets import compare_digest
from time import monotonic, time
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from starlette.requests import ClientDisconnect

from src.bridge_inspection.vision.images import MAX_IMAGE_EDGE
from src.bridge_inspection.vision.inspection import APPROVED_PROMPTS as PROMPTS, MAX_OBSERVATION_TOKENS
from src.bridge_inspection.vision.remote_contract import (
    DEADLINE_HEADER, LORA_OBSERVATION, MAX_GENERATION_SECONDS, MAX_IMAGE_BYTES, QWEN_SPEC, REQUEST_HEADER, TOKEN_HEADER, VARIANT_HEADER,
    GenerationResult, WorkerStatus,
)

from .runtime import CudaRuntime, GpuFailure

LOGGER = logging.getLogger("uvicorn.error")


class GpuSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    token: SecretStr
    cache_dir: Path = Path("/model-cache")
    allow_download: bool = False
    adapter_run: Path | None = None
    max_seconds: int = Field(default=MAX_GENERATION_SECONDS, ge=1, le=MAX_GENERATION_SECONDS)

    @field_validator("token")
    @classmethod
    def verify_token(cls, value):
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value.get_secret_value()):
            raise ValueError("Set a securely generated URL-safe worker token of at least 32 characters.")
        return value

    @classmethod
    def from_env(cls):
        fields = {name: os.environ[key] for name, key in {
            "token": "BRIDGE_GPU_SERVICE_TOKEN", "cache_dir": "BRIDGE_GPU_CACHE",
            "allow_download": "BRIDGE_GPU_ALLOW_DOWNLOAD", "max_seconds": "BRIDGE_GPU_MAX_SECONDS",
            "adapter_run": "BRIDGE_GPU_ADAPTER_RUN",
        }.items() if key in os.environ}
        return cls.model_validate(fields)


def reply(code, status, request_id):
    return JSONResponse({"code": code, "request_id": request_id}, status_code=status,
                        headers={"Cache-Control": "no-store"})


def decode_image(data):
    try:
        source = Image.open(BytesIO(data), formats=["PNG"])
        with source:
            if source.mode != "RGB" or max(source.size) > MAX_IMAGE_EDGE or getattr(source, "n_frames", 1) != 1:
                raise GpuFailure("invalid_image")
            source.load()
            image = source.copy()
            image.info.clear()
            return image
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise GpuFailure("invalid_image") from None


def create_gpu_app(settings=None, *, runtime=None):
    config = settings or GpuSettings.from_env()
    runtime = runtime or CudaRuntime(config.cache_dir, allow_download=config.allow_download, adapter_run=config.adapter_run)
    prompts = {LORA_OBSERVATION: LORA_OBSERVATION} if config.adapter_run is not None else PROMPTS

    @asynccontextmanager
    async def lifespan(app):
        app.state.model_state = "initializing"
        app.state.load_error = None
        app.state.busy = False
        app.state.active = None
        app.state.runtime = runtime

        async def warmup():
            try:
                await asyncio.to_thread(runtime.load)
                if config.adapter_run is not None and not getattr(runtime, "adapter_sha256", None):
                    raise GpuFailure("adapter_load_failed")
            except Exception as exc:
                app.state.model_state = "failed"
                app.state.load_error = "adapter_load_failed" if getattr(exc, "code", None) == "adapter_load_failed" else "gpu_unavailable"
                LOGGER.warning("gpu_model_start_failed error_type=%s", type(exc).__name__)
            else:
                app.state.model_state = "ready"

        loading = asyncio.create_task(warmup())
        try:
            yield
        finally:
            await loading
            if app.state.active:
                await asyncio.gather(app.state.active, return_exceptions=True)
            await asyncio.to_thread(runtime.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    secret = config.token.get_secret_value().encode("ascii")

    def authorized(request):
        supplied = request.headers.get(TOKEN_HEADER, "")
        return supplied.isascii() and len(supplied) <= 256 and compare_digest(supplied.encode("ascii"), secret)

    @app.get("/health")
    async def live():
        return {"status": "ok"}

    @app.get("/v1/status", response_model=WorkerStatus)
    async def status(request: Request):
        if not authorized(request):
            return reply("unauthorized", 401, uuid4().hex)
        state = WorkerStatus(
            state=app.state.model_state, model_id=QWEN_SPEC.repo_id, revision=QWEN_SPEC.revision,
            precision="float16", busy=app.state.busy, server_time=time(), max_seconds=config.max_seconds,
            adapter_sha256=getattr(runtime, "adapter_sha256", None), load_error=app.state.load_error,
            observation_contract=LORA_OBSERVATION if config.adapter_run is not None else None,
        )
        return JSONResponse(state.model_dump(exclude_none=True), headers={"Cache-Control": "no-store"})

    @app.post("/v1/generate", response_model=GenerationResult)
    async def generate(request: Request):
        request_id = request.headers.get(REQUEST_HEADER, "")
        if not re.fullmatch(r"[0-9a-f]{32}", request_id):
            request_id = uuid4().hex
        if not authorized(request):
            return reply("unauthorized", 401, request_id)
        length = request.headers.get("content-length", "")
        if not re.fullmatch(r"[0-9]{1,9}", length) or not 1 <= int(length) <= MAX_IMAGE_BYTES:
            return reply("invalid_image", 413, request_id)
        if request.headers.get("content-type") != "image/png":
            return reply("invalid_image", 415, request_id)
        variant = request.headers.get(VARIANT_HEADER)
        deadline_header = request.headers.get(DEADLINE_HEADER, "")
        if variant not in prompts or not re.fullmatch(r"[0-9]{1,11}", deadline_header):
            return reply("invalid_request", 422, request_id)
        remaining = int(deadline_header) - time()
        if not 0 < remaining <= config.max_seconds + 1:
            return reply("gpu_timeout", 504, request_id)
        if app.state.model_state != "ready":
            return reply(app.state.load_error or "gpu_unavailable", 503, request_id)
        if app.state.busy:
            return reply("gpu_busy", 503, request_id)
        app.state.busy = True
        task = None
        deadline = monotonic() + min(remaining, config.max_seconds)

        def work(data):
            with decode_image(data) as image:
                if variant == LORA_OBSERVATION and max(image.size) > 640:
                    raise GpuFailure("invalid_image")
                return runtime.generate(image, prompts[variant], MAX_OBSERVATION_TOKENS, deadline)

        async def own_slot(data):
            try:
                return await asyncio.to_thread(work, data)
            finally:
                app.state.busy = False
                app.state.active = None

        try:
            async with asyncio.timeout(min(remaining, config.max_seconds)):
                data = bytearray()
                async for chunk in request.stream():
                    if len(data) + len(chunk) > int(length):
                        return reply("invalid_image", 413, request_id)
                    data.extend(chunk)
                if len(data) != int(length):
                    return reply("invalid_image", 422, request_id)
                task = asyncio.create_task(own_slot(data))
                app.state.active = task
                task.add_done_callback(lambda finished: finished.exception() if not finished.cancelled() else None)
                raw, elapsed, peak = await asyncio.shield(task)
            content = GenerationResult(
                request_id=request_id, model_id=QWEN_SPEC.repo_id, revision=QWEN_SPEC.revision, precision="float16",
                raw_response=raw, runtime_seconds=elapsed, peak_allocated_bytes=peak,
                adapter_sha256=getattr(runtime, "adapter_sha256", None),
            )
            return JSONResponse(content.model_dump(exclude_none=True), headers={"Cache-Control": "no-store"})
        except (TimeoutError, ClientDisconnect):
            LOGGER.warning("gpu_timeout request_id=%s", request_id)
            return reply("gpu_timeout", 504, request_id)
        except GpuFailure as exc:
            LOGGER.warning("gpu_generation_failed code=%s request_id=%s", exc.code, request_id)
            return reply(exc.code, {"invalid_image": 422, "gpu_timeout": 504}.get(exc.code, 503), request_id)
        except Exception:
            LOGGER.warning("gpu_generation_failed code=gpu_unavailable request_id=%s", request_id)
            return reply("gpu_unavailable", 503, request_id)
        finally:
            if task is None:
                app.state.busy = False

    return app
