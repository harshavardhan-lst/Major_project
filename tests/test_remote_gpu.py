from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryDirectory
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep, time
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4
from zipfile import ZipFile

import httpx
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from api_fixtures import ORIGIN, authenticated_client, seed, sign_in, transport
from backend.config import Settings
from experiments.cloud.phase11g.build_package import ROOT, build
from gpu_service.main import GpuSettings, create_gpu_app
from gpu_service.runtime import GpuFailure
from src.bridge_inspection.vision.inspection import MAX_OBSERVATION_TOKENS, REFINED_PROMPT, VisionBackendError
from src.bridge_inspection.vision.refined import CONTRACT, INITIAL_VARIANT, PROMPTS as REFINED_PROMPTS
from src.bridge_inspection.vision.remote import RemoteQwenBackend
from src.bridge_inspection.vision.remote_contract import (
    DEADLINE_HEADER, MAX_IMAGE_BYTES, QWEN_SPEC, REQUEST_HEADER, TOKEN_HEADER, VARIANT_HEADER,
)
from test_inspection_api import synthetic_png

TOKEN = token_urlsafe(40)
VALID_RESPONSE = (
    "Component: concrete pier\nDamage: spalling\nLocation: lower left edge\n"
    "Evidence: shallow chipped concrete and material loss\nUncertainty: none"
)


def worker_status(**changes):
    return {"state": "ready", "model_id": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision,
            "precision": "float16", "busy": False, "server_time": time(), "max_seconds": 45} | changes


def generated(request, **changes):
    return httpx.Response(200, json={
        "request_id": request.headers[REQUEST_HEADER], "model_id": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision,
        "precision": "float16", "raw_response": VALID_RESPONSE, "runtime_seconds": 1.25, "peak_allocated_bytes": 1000,
    } | changes)


def wait_for(predicate):
    end = monotonic() + 4
    while monotonic() < end:
        if predicate():
            return
        sleep(0.01)
    raise AssertionError("Timed out waiting for the test condition")


class RemoteClientTests(TestCase):
    def backend(self, handler, **overrides):
        backend = RemoteQwenBackend("https://gpu.example.test", TOKEN, transport=httpx.MockTransport(handler), **overrides)
        self.addCleanup(backend.close)
        return backend

    def infer(self, backend):
        with Image.new("RGB", (24, 14)) as image:
            image.info["comment"] = "PRIVATE_METADATA"
            return backend.generate(image, REFINED_PROMPT, max_new_tokens=MAX_OBSERVATION_TOKENS)

    def test_prepared_png_minimal_headers_provenance_and_no_alternate_prompt(self):
        def handler(request):
            self.assertEqual(request.headers[TOKEN_HEADER], TOKEN)
            self.assertNotIn("cookie", request.headers)
            if request.method == "GET":
                return httpx.Response(200, json=worker_status())
            self.assertEqual(request.url.path, "/v1/generate")
            self.assertEqual(request.headers[VARIANT_HEADER], "initial")
            self.assertEqual(request.headers["content-type"], "image/png")
            self.assertNotIn(b"PRIVATE_METADATA", request.content)
            with Image.open(BytesIO(request.content)) as image:
                self.assertEqual((image.mode, image.size, image.info), ("RGB", (24, 14), {}))
            return generated(request)

        backend = self.backend(handler)
        backend.refresh()
        self.assertEqual(self.infer(backend), VALID_RESPONSE)
        with Image.new("RGB", (24, 14)) as image, self.assertRaises(VisionBackendError):
            backend.generate(image, "Unapproved prompt", max_new_tokens=MAX_OBSERVATION_TOKENS)

    def test_response_schema_revision_and_no_redirect(self):
        for mode in ("schema", "revision", "redirect"):
            calls = []

            def handler(request):
                calls.append(request.url.host)
                if request.method == "GET":
                    return httpx.Response(200, json=worker_status())
                if mode == "schema":
                    return generated(request, raw_response=["invalid"])
                if mode == "revision":
                    return generated(request, revision="incorrect")
                return httpx.Response(307, headers={"Location": "https://different.example.test/"})

            backend = self.backend(handler)
            backend.refresh()
            with self.assertRaisesRegex(VisionBackendError, "Remote Qwen"):
                self.infer(backend)
            self.assertEqual(calls, ["gpu.example.test", "gpu.example.test"])

    def test_timeout_holds_reservation_until_idle_at_expiry(self):
        state = worker_status()

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json=state)
            raise httpx.ReadTimeout("sensitive internal error")

        backend = self.backend(handler, deadline_seconds=2)
        backend.refresh()
        with self.assertRaises(VisionBackendError) as caught:
            self.infer(backend)
        self.assertNotIn("sensitive", str(caught.exception))
        self.assertEqual(backend.last_failure, "remote_timeout")
        stop, drained = Event(), Event()
        with ThreadPoolExecutor() as executor:
            executor.submit(lambda: (backend.wait_for_drain(stop), drained.set()))
            try:
                state.update(busy=True, server_time=backend.quarantined_until + 1)
                backend.refresh()
                self.assertFalse(drained.is_set())
                self.assertEqual(backend.status().code, "awaiting_previous_generation")
                state.update(busy=False)
                backend.refresh()
                self.assertTrue(drained.wait(1))
                self.assertEqual(backend.status().model, "ready")
            finally:
                stop.set()

    def test_connection_and_configuration_fail_closed(self):
        def offline(_):
            raise httpx.ConnectError("private network address")

        backend = self.backend(offline)
        backend.refresh()
        self.assertEqual(backend.status().connectivity, "unreachable")
        with self.assertRaises(VisionBackendError):
            self.infer(backend)
        with self.assertRaises(ValidationError) as caught:
            Settings(gpu_origin="http://gpu.example.test", gpu_token=TOKEN)
        self.assertNotIn(TOKEN, str(caught.exception))
        with self.assertRaises(ValidationError):
            Settings(inference_mode="remote_gpu", gpu_origin="https://gpu.example.test", gpu_token=TOKEN,
                     inspection_timeout_seconds=45)


class FakeCuda:
    def __init__(self):
        self.loads = self.calls = self.closes = 0
        self.error = None
        self.entered = Event()
        self.release = Event()
        self.release.set()

    def load(self):
        self.loads += 1

    def generate(self, image, prompt, max_tokens, deadline):
        self.calls += 1
        self.last_prompt = prompt
        self.entered.set()
        if not self.release.wait(4):
            raise GpuFailure("gpu_timeout")
        if self.error:
            raise GpuFailure(self.error)
        return VALID_RESPONSE, 0.2, 1024

    def close(self):
        self.closes += 1


class GpuServiceTests(TestCase):
    def headers(self, **extra):
        return {TOKEN_HEADER: TOKEN, REQUEST_HEADER: uuid4().hex, VARIANT_HEADER: "initial",
                DEADLINE_HEADER: str(int(time()) + 10), "Content-Type": "image/png"} | extra

    @contextmanager
    def worker(self):
        runtime = FakeCuda()
        with TestClient(create_gpu_app(GpuSettings(token=TOKEN), runtime=runtime)) as client:
            wait_for(lambda: client.get("/v1/status", headers=self.headers()).json()["state"] == "ready")
            yield client, runtime
        self.assertEqual((runtime.loads, runtime.closes), (1, 1))

    def test_access_size_decode_errors_oom_and_model_reuse(self):
        with self.worker() as (client, runtime):
            self.assertEqual(client.get("/health").json(), {"status": "ok"})
            denied = client.post("/v1/generate", content=synthetic_png())
            self.assertEqual(denied.status_code, 401)
            self.assertNotIn(TOKEN, denied.text)
            self.assertEqual(client.get("/v1/status").status_code, 401)
            oversized = self.headers(**{"content-length": str(MAX_IMAGE_BYTES + 1)})
            self.assertEqual(client.post("/v1/generate", headers=oversized, content=b"x").status_code, 413)
            self.assertEqual(client.post("/v1/generate", headers=self.headers(), content=b"invalid").status_code, 422)
            self.assertEqual(runtime.calls, 0)
            runtime.error = "gpu_out_of_memory"
            result = client.post("/v1/generate", headers=self.headers(), content=synthetic_png())
            self.assertEqual((result.status_code, result.json()["code"]), (503, "gpu_out_of_memory"))
            runtime.error = None
            selector = f"{CONTRACT}_fix_evidence"
            reply = client.post("/v1/generate", headers=self.headers(**{VARIANT_HEADER: selector}), content=synthetic_png())
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(runtime.last_prompt, REFINED_PROMPTS[selector])
            self.assertEqual(runtime.calls, 2)

    def test_gpu_concurrency_is_bounded(self):
        with self.worker() as (client, runtime), ThreadPoolExecutor() as workers:
            runtime.release.clear()
            args = {"headers": self.headers(), "content": synthetic_png()}
            first = workers.submit(client.post, "/v1/generate", **args)
            try:
                self.assertTrue(runtime.entered.wait(2))
                self.assertTrue(client.get("/v1/status", headers=self.headers()).json()["busy"])
                reply = client.post("/v1/generate", **args)
                self.assertEqual(reply.json()["code"], "gpu_busy")
            finally:
                runtime.release.set()
            self.assertEqual(first.result(timeout=3).status_code, 200)


class RemoteInspectionTests(TestCase):
    def test_production_parser_retry_report_ownership_and_idempotency(self):
        variants = []

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json=worker_status())
            variant = request.headers[VARIANT_HEADER]
            variants.append((variant, request.content))
            corrected = VALID_RESPONSE.replace("Evidence: ", "Evidence: spalling=").replace(
                "Uncertainty: none", "Uncertainty: extent: The full depth is unclear."
            )
            return generated(request, raw_response="Yes." if variant == INITIAL_VARIANT else corrected)

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(database=root / "mock.sqlite3", knowledge_index=root / "missing", inference_mode="remote_gpu",
                                gpu_origin="https://gpu.example.test", gpu_token=TOKEN)
            backend = RemoteQwenBackend(settings.gpu_origin, TOKEN, transport=httpx.MockTransport(handler))
            with patch("src.bridge_inspection.vision.remote.RemoteQwenBackend", return_value=backend), authenticated_client(settings) as client:
                wait_for(lambda: client.get("/api/ready").status_code == 200)
                path = "/api/inspections"
                image = {"file": ("approved.png", synthetic_png())}
                headers = {"Idempotency-Key": "remote-inspection"}
                response = client.post(path, files=image, headers=headers)
                self.assertEqual(response.status_code, 201, response.text)
                report = response.json()["report"]
                self.assertEqual(report["vision"]["observation"]["damage_types"], ["spalling"])
                self.assertEqual(report["visual_severity"]["level"], "Uncertain")
                self.assertEqual(report["schema_version"], 2)
                self.assertEqual(report["inference_provenance"], "remote_qwen_fp16")
                self.assertEqual(report["model"]["revision"], QWEN_SPEC.revision)
                self.assertEqual([variant for variant, _ in variants], [INITIAL_VARIANT, f"{CONTRACT}_fix_fields"])
                self.assertEqual(variants[0][1], variants[1][1])
                self.assertEqual(client.post(path, files=image, headers=headers).status_code, 200)
                seed(client.app.state.auth, "remote.second@example.test")
                other = transport(client.app, headers={"Origin": ORIGIN})
                other.portal = client.portal
                try:
                    sign_in(other, "remote.second@example.test")
                    self.assertEqual(other.get(path + "/" + report["inspection_id"]).status_code, 404)
                    self.assertEqual(other.post(path, files=image, headers=headers).status_code, 201)
                finally:
                    other.close()

    def test_transport_failure_saves_no_report(self):
        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json=worker_status())
            return httpx.Response(503, json={"request_id": request.headers[REQUEST_HEADER], "code": "gpu_out_of_memory"})

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(database=root / "mock.sqlite3", knowledge_index=root / "missing", inference_mode="remote_gpu",
                                gpu_origin="https://gpu.example.test", gpu_token=TOKEN)
            backend = RemoteQwenBackend(settings.gpu_origin, TOKEN, transport=httpx.MockTransport(handler))
            with patch("src.bridge_inspection.vision.remote.RemoteQwenBackend", return_value=backend), authenticated_client(settings) as client:
                wait_for(lambda: client.get("/api/ready").status_code == 200)
                reply = client.post("/api/inspections", files={"file": ("approved.png", synthetic_png())})
                self.assertEqual(reply.json()["error"]["code"], "remote_gpu_memory")
                self.assertEqual(client.get("/api/inspections").json()["total"], 0)

    def test_ambiguous_timeout_retains_local_slot_until_remote_lease_drains(self):
        status = worker_status()

        def handler(request):
            if request.method == "GET":
                return httpx.Response(200, json=status)
            raise httpx.ReadTimeout("private transport details")

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            settings = Settings(database=root / "mock.sqlite3", knowledge_index=root / "missing", inference_mode="remote_gpu",
                                gpu_origin="https://gpu.example.test", gpu_token=TOKEN, gpu_generation_seconds=2,
                                gpu_response_seconds=5, inspection_queue=0)
            backend = RemoteQwenBackend(settings.gpu_origin, TOKEN, deadline_seconds=2, transport=httpx.MockTransport(handler))
            with patch("src.bridge_inspection.vision.remote.RemoteQwenBackend", return_value=backend), authenticated_client(settings) as client:
                wait_for(lambda: client.get("/api/ready").status_code == 200)
                path = "/api/inspections"
                with ThreadPoolExecutor() as workers:
                    first = workers.submit(client.post, path, files={"file": ("approved.png", synthetic_png())})
                    try:
                        wait_for(lambda: backend.status().code == "awaiting_previous_generation")
                        self.assertEqual(client.post(path, files={"file": ("approved.png", synthetic_png())}).json()["error"]["code"],
                                         "inspection_overloaded")
                        self.assertFalse(first.done())
                    finally:
                        status.update(busy=False, server_time=backend.quarantined_until + 1)
                        backend.refresh()
                    response = first.result(timeout=3)
                self.assertEqual(response.json()["error"]["code"], "remote_gpu_timeout")
                self.assertNotIn("private transport details", response.text)
                self.assertEqual(client.get(path).json()["total"], 0)

    def test_package_separates_reference_and_matches_historical_pilot(self):
        with TemporaryDirectory() as temporary:
            service, pilot, labels = build(ROOT, Path(temporary))
            with ZipFile(service) as archive:
                self.assertNotIn("pilot/input.jpg", archive.namelist())
            with ZipFile(pilot) as archive:
                self.assertIn("pilot/input.jpg", archive.namelist())
                self.assertFalse(any("annotations.csv" in name or "reference.json" in name for name in archive.namelist()))
                self.assertEqual(json.loads(archive.read("pilot_config.json"))["model_revision"], QWEN_SPEC.revision)
            self.assertEqual(json.loads(labels.read_text())["damage_types"], ["spalling"])
        notebook = json.loads((ROOT / "experiments/cloud/phase11g/phase11g_colab.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "<colab>", "exec")
