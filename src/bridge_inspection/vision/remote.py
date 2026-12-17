"""Pooled private-Qwen transport for the local, validated inspection pipeline."""

from dataclasses import dataclass
from io import BytesIO
import json
from threading import Event, Lock
from time import monotonic, time
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from PIL import Image

from .inspection import APPROVED_PROMPTS, MAX_OBSERVATION_TOKENS, ObservationAttempt, VisionBackendError, VisionResult
from .refined import CONTRACT
from .remote_contract import (
    DEADLINE_HEADER, LORA_OBSERVATION, MAX_IMAGE_BYTES, MAX_LORA_REPLIES, MAX_RESPONSE_BYTES, QWEN_SPEC,
    REQUEST_HEADER, TOKEN_HEADER, VARIANT_HEADER, GenerationResult, WorkerStatus,
)


@dataclass(frozen=True)
class RemoteReadiness:
    connectivity: str
    model: str
    code: str
    busy: bool = False


class RemoteQwenBackend:
    observation_contract = CONTRACT
    run_kind: Literal["model"] = "model"
    inference_mode = "remote_gpu"
    model_spec = QWEN_SPEC
    inference_provenance = "remote_qwen_fp16"
    adapter_sha256 = None

    def __init__(self, origin, token, *, connect_seconds=3.0, deadline_seconds=40, response_seconds=48.0,
                 provider_headers=None, transport=None, allow_loopback=False):
        url = urlsplit(origin)
        if url.scheme != "https" and not (allow_loopback and url.scheme == "http" and url.hostname == "127.0.0.1"):
            raise ValueError("The remote worker requires HTTPS.")
        self.client = httpx.Client(
            base_url=origin, headers={TOKEN_HEADER: token, "Accept-Encoding": "identity", **(provider_headers or {})},
            verify=True, follow_redirects=False, trust_env=False, transport=transport,
            timeout=httpx.Timeout(response_seconds, connect=connect_seconds, write=connect_seconds, pool=connect_seconds),
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
        )
        self.deadline_seconds = deadline_seconds
        self.response_seconds = response_seconds
        self.lock = Lock()
        self.readiness = RemoteReadiness("unknown", "initializing", "checking")
        self.quarantined_until = 0
        self.last_failure: str | None = None
        self.last_capture: GenerationResult | None = None

    def _read(self, method, path, *, budget, **kwargs):
        deadline = monotonic() + budget
        with self.client.stream(method, path, **kwargs) as response:
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("Unexpected content encoding")
            if response.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
                raise ValueError("Unexpected response type")
            data = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                if len(data) + len(chunk) > MAX_RESPONSE_BYTES or monotonic() > deadline:
                    raise ValueError("Remote response exceeded its bounds")
                data.extend(chunk)
            return response.status_code, bytes(data)

    def refresh(self):
        try:
            code, body = self._read("GET", "/v1/status", budget=4.0, timeout=httpx.Timeout(4.0))
            if code in (401, 403):
                state = RemoteReadiness("connected", "unavailable", "authentication_failed")
            else:
                if code != 200:
                    raise ValueError("Unexpected health response")
                status = WorkerStatus.model_validate_json(body)
                if (status.model_id, status.revision) != (QWEN_SPEC.repo_id, QWEN_SPEC.revision):
                    state = RemoteReadiness("connected", "failed", "checkpoint_mismatch")
                elif status.state == "failed" and status.load_error:
                    state = RemoteReadiness("connected", "failed", status.load_error)
                elif (status.state == "ready" or status.adapter_sha256) and status.adapter_sha256 != self.adapter_sha256:
                    state = RemoteReadiness("connected", "failed", "adapter_mismatch")
                elif self.adapter_sha256 and status.observation_contract != LORA_OBSERVATION:
                    state = RemoteReadiness("connected", "failed", "observation_contract_mismatch")
                elif status.max_seconds < self.deadline_seconds or abs(status.server_time - time()) > 5:
                    state = RemoteReadiness("connected", "failed", "deadline_configuration")
                else:
                    with self.lock:
                        if self.quarantined_until and status.server_time >= self.quarantined_until and not status.busy:
                            self.quarantined_until = 0
                        self.readiness = RemoteReadiness("connected", status.state, status.state, status.busy)
                    return
        except httpx.TransportError:
            state = RemoteReadiness("unreachable", "unavailable", "connection_failed")
        except ValueError:
            state = RemoteReadiness("unknown", "failed", "invalid_service_response")
        with self.lock:
            self.readiness = state

    def status(self) -> RemoteReadiness:
        with self.lock:
            if self.quarantined_until:
                return RemoteReadiness(self.readiness.connectivity, "unavailable", "awaiting_previous_generation", True)
            return self.readiness

    def wait_for_drain(self, stop: Event):
        # The lifespan poller revalidates a timestamped idle response after request expiry.
        while not stop.is_set():
            with self.lock:
                if not self.quarantined_until:
                    return
            stop.wait(0.25)

    def _fail(self, code, *, deadline=0):
        self.last_failure = code
        if deadline:
            with self.lock:
                self.quarantined_until = deadline
        raise VisionBackendError("Remote Qwen could not complete generation.")

    def generate(self, image, prompt: str, *, max_new_tokens: int) -> str:
        self.last_capture = None
        self.last_failure = None
        variants = {approved: variant for variant, approved in APPROVED_PROMPTS.items()}
        if prompt not in variants or max_new_tokens != MAX_OBSERVATION_TOKENS:
            self._fail("invalid_protocol")
        return self._request_generation(image, variants[prompt])

    def _request_generation(self, image, variant):
        self.last_capture = None
        self.last_failure = None
        if self.status().model != "ready":
            self._fail("remote_unavailable")
        with BytesIO() as output, Image.frombytes("RGB", image.size, image.tobytes()) as clean:
            clean.save(output, format="PNG")
            data = output.getvalue()
        if len(data) > MAX_IMAGE_BYTES:
            self._fail("image_too_large")
        request_id = uuid4().hex
        deadline = int(time()) + self.deadline_seconds
        headers = {
            "Content-Type": "image/png", REQUEST_HEADER: request_id, VARIANT_HEADER: variant,
            DEADLINE_HEADER: str(deadline), "Accept-Encoding": "identity",
        }
        try:
            code, body = self._read("POST", "/v1/generate", budget=self.response_seconds, content=data, headers=headers)
            if code == 200:
                result = GenerationResult.model_validate_json(body)
                if (result.request_id, result.model_id, result.revision) != (request_id, QWEN_SPEC.repo_id, QWEN_SPEC.revision):
                    raise ValueError("Inconsistent response provenance")
                if result.adapter_sha256 != self.adapter_sha256:
                    with self.lock:
                        self.readiness = RemoteReadiness("connected", "failed", "adapter_mismatch")
                    self._fail("adapter_mismatch", deadline=deadline)
                self.last_capture = result
                return result.raw_response
            error = json.loads(body)
            if isinstance(error, dict) and error.get("request_id") == request_id:
                kind = error.get("code")
                if kind in ("gpu_busy", "gpu_out_of_memory", "gpu_unavailable", "invalid_image", "unauthorized", "adapter_load_failed"):
                    self._fail(kind)
                if kind == "gpu_timeout":
                    self._fail(kind, deadline=deadline)
            self._fail("remote_unavailable", deadline=deadline)
        except httpx.TimeoutException:
            self._fail("remote_timeout", deadline=deadline)
        except httpx.ConnectError:
            # No request body was transmitted when the connection itself failed.
            self._fail("remote_unavailable")
        except httpx.TransportError:
            self._fail("remote_unavailable", deadline=deadline)
        except ValueError:
            self._fail("invalid_service_response", deadline=deadline)

    def close(self):
        self.client.close()


class RemoteFineTunedBackend(RemoteQwenBackend):
    inference_mode = "remote_finetuned"

    def __init__(self, origin, token, *, adapter_sha256, **kwargs):
        import re

        if not re.fullmatch(r"[0-9a-f]{64}", adapter_sha256):
            raise ValueError("The expected adapter SHA-256 is required.")
        super().__init__(origin, token, **kwargs)
        self.adapter_sha256 = adapter_sha256
        self.inference_provenance = f"remote_qwen_lora_fp16_sha256:{adapter_sha256}"

    def observe(self, image):
        from experiments.cloud.phase12a.conversion import question
        from ..timing import measure
        from .structured import StructuredObservation
        from .target_assessment import observe_targets

        try:
            with measure("vision_execution"):
                raw = self._request_generation(image, LORA_OBSERVATION)
            with measure("semantic_validation"):
                replies = json.loads(raw)
                if not isinstance(replies, list) or not 5 <= len(replies) <= MAX_LORA_REPLIES or any(
                    not isinstance(reply, str) or len(reply) > 2000 for reply in replies
                ):
                    raise ValueError("Unexpected response trace")
                pending = iter(replies)

                def replay(*_):
                    return next(pending)

                vision = observe_targets(image, replay, replay, question, direct_attributes=True)
                if next(pending, None) is not None:
                    raise ValueError("Unexpected extra responses")
                return vision
        except (ValueError, StopIteration, VisionBackendError) as exc:
            if not isinstance(exc, VisionBackendError):
                self.last_failure = "invalid_service_response"
            message = "Fine-tuned inference failed or returned an invalid response trace."
            return VisionResult(StructuredObservation(None, ("uncertain",), None, None, message, "", "backend_error"),
                                (ObservationAttempt(LORA_OBSERVATION, None, "backend_error", message),))
