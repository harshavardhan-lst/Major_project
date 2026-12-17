"""Exercise the actual service and production inspection pipeline inside hosted Colab."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from secrets import token_urlsafe
import socket
from threading import Thread
from time import monotonic, perf_counter, sleep

import httpx
import uvicorn

from gpu_service.main import GpuSettings, create_gpu_app
from gpu_service.runtime import CudaRuntime
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json
from src.bridge_inspection.timing import stages
from src.bridge_inspection.vision.remote import RemoteQwenBackend
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC


class MeasuredBackend(RemoteQwenBackend):
    observation_contract = None  # Preserve the historical single-image protocol when rebuilt.

    def __init__(self, origin, token):
        super().__init__(origin, token, allow_loopback=True)
        self.attempts = []

    def generate(self, *args, **kwargs):
        started = perf_counter()
        try:
            return super().generate(*args, **kwargs)
        finally:
            result = self.last_capture.model_dump() if self.last_capture else {"failure": self.last_failure}
            result["http_seconds"] = perf_counter() - started
            self.attempts.append(result)


@contextmanager
def hosted_worker(cache: Path, backend_type=MeasuredBackend):
    secret = token_urlsafe(48)
    runtime = CudaRuntime(cache, allow_download=True)
    app = create_gpu_app(GpuSettings(token=secret, cache_dir=cache, allow_download=True), runtime=runtime)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, proxy_headers=False))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        backend = backend_type(origin, secret)
        worker.start()
        try:
            deadline = monotonic() + 600
            while monotonic() < deadline:
                backend.refresh()
                state = backend.status().model
                if state == "ready":
                    break
                if state == "failed" or not worker.is_alive():
                    raise RuntimeError("GPU model startup failed. Check the GPU runtime, cache and dependency versions.")
                sleep(2)
            else:
                raise TimeoutError("GPU worker did not become ready in ten minutes.")
            with httpx.Client(trust_env=False, timeout=4) as unauthenticated:
                code = unauthenticated.get(origin + "/v1/status").status_code
                if code != 401:
                    raise RuntimeError("Worker authentication self-check failed.")
            yield backend, runtime
        finally:
            backend.close()
            server.should_exit = True
            worker.join(timeout=65)
            if worker.is_alive():
                raise RuntimeError("The GPU worker did not stop. Restart the Colab runtime before retrying.")


def run(root: Path, output: Path, cache: Path):
    config = json.loads((root / "pilot_config.json").read_text(encoding="utf-8"))
    image = root / "pilot/input.jpg"
    digest = sha256(image.read_bytes()).hexdigest()
    if (config["image_id"], config["image_sha256"], config["model_repo"], config["model_revision"]) != (
        "dacl10k_v2_train_2594", digest, QWEN_SPEC.repo_id, QWEN_SPEC.revision,
    ):
        raise ValueError("Unexpected pilot image or checkpoint.")
    with hosted_worker(cache) as (backend, runtime):
        timings = {}
        started = perf_counter()
        timing_token = stages.set(timings)
        try:
            report = InspectionPipeline(backend).inspect(image)
        finally:
            stages.reset(timing_token)
        success = report.vision.observation.response_status != "backend_error"
        benchmark = {
            "status": "completed" if success else "inference_failed", "image_id": config["image_id"],
            "image_sha256": digest, "attribution": config["attribution"], "model": QWEN_SPEC._asdict(),
            "precision": "float16", "runtime": runtime.environment, "model_load": runtime.model_load,
            "stage_ms": timings, "total_pipeline_seconds": perf_counter() - started,
            "generation_attempts": backend.attempts,
            "report": json.loads(render_json(report)) if success else None,
            "failure": report.vision.observation.uncertainty_reason if not success else None,
        }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(benchmark, stream, ensure_ascii=False, indent=2)
    if not success:
        raise RuntimeError("The hosted inference failed. A diagnostic capture was saved without a successful report.")
    return output
