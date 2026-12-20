"""Profile the real local HTTP pipeline in synthetic mode with a temporary database."""

import argparse
import builtins
from contextlib import contextmanager
from functools import wraps
from http.client import HTTPConnection
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter, sleep

import psutil

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


class Profile:
    def __init__(self):
        self.phases = {}
        self.samples = []
        self.process = psutil.Process()

    @contextmanager
    def span(self, label):
        start = perf_counter()
        try:
            yield
        finally:
            self.phases.setdefault(label, []).append(round((perf_counter() - start) * 1000, 3))

    def wrap(self, fn, label):
        @wraps(fn)
        def run(*args, **kwargs):
            with self.span(label):
                return fn(*args, **kwargs)
        return run

    def sample(self):
        memory = self.process.memory_info()
        cpu = self.process.cpu_times()
        return {"rss_bytes": memory.rss, "private_bytes": getattr(memory, "private", None),
                "available_bytes": psutil.virtual_memory().available, "cpu_seconds": cpu.user + cpu.system}

    def monitor(self, stop):
        while not stop.is_set():
            self.samples.append(self.sample())
            stop.wait(0.05)

    def collect(self, before, start):
        after = self.sample()
        samples = [before, *self.samples, after]
        result = {
            "elapsed_ms": round((perf_counter() - start) * 1000, 3), "timings_ms": self.phases,
            "before": before, "after": after, "rss_peak_bytes": max(s["rss_bytes"] for s in samples),
            "min_available_bytes": min(s["available_bytes"] for s in samples),
            "process_cpu_seconds": round(after["cpu_seconds"] - before["cpu_seconds"], 4),
        }
        self.phases = {}
        self.samples = []
        return result


def request(port, path, image=None, *, headers=None, payload=None, include_headers=False):
    connection = HTTPConnection("127.0.0.1", port, timeout=185)
    try:
        headers = dict(headers or {})
        if payload is not None:
            headers["Content-Type"] = "application/json"
            connection.request("POST", path, json.dumps(payload), headers)
        elif image is None:
            connection.request("GET", path, headers=headers)
        else:
            boundary = "BridgeInspectEngineeringAuditBoundary"
            body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
                    f"filename=\"{image.name}\"\r\nContent-Type: image/jpeg\r\n\r\n").encode()
            body += image.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
            connection.request("POST", path, body, headers)
        response = connection.getresponse()
        result = response.status, response.read()
        return (*result, response.getheaders()) if include_headers else result
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-index", action="store_true")
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--screenshots", type=Path, help="Save authenticated Chrome screenshots and print output.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new diagnostic output path.")
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    profile = Profile()
    before, start = profile.sample(), perf_counter()
    stop = Event()
    sampler = Thread(target=profile.monitor, args=(stop,), daemon=True)
    sampler.start()
    with profile.span("app_import"):
        import uvicorn
        import backend.database as database
        import backend.service as service
        from backend.config import Settings
        from backend.main import create_app
        from backend.accounts import AccountStore
        from backend.auth import AuthService, PASSWORDS
        from backend.auth_schemas import Registration
        import src.bridge_inspection.pipeline as pipeline
        from src.bridge_inspection.retrieval.retriever import FaissKnowledgeRetriever
        from src.bridge_inspection.retrieval.vector import MiniLMEmbedder
        from fastapi import routing
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
        from starlette.formparsers import MultiPartParser

    def wrap(owner, attribute, label):
        setattr(owner, attribute, profile.wrap(getattr(owner, attribute), label))

    def wrap_async(owner, attribute, label):
        fn = getattr(owner, attribute)

        @wraps(fn)
        async def wrapped(*args, **kwargs):
            with profile.span(label):
                return await fn(*args, **kwargs)
        setattr(owner, attribute, wrapped)

    for owner, attribute, label in (
        (service, "open_index", "faiss_index_load"),
        (service.InspectionService, "_configure_backend", "vision_backend_init"),
        (service.InspectionService, "_warm_knowledge", "retrieval_warmup"),
        (service.InspectionService, "inspect", "inspection_service"),
        (service, "validate_upload", "upload_image_validation"),
        (service, "create_synthetic_image", "fixture_generation"),
        (service.SyntheticDemoBackend, "generate", "synthetic_observation"),
        (pipeline, "load_image", "image_preprocessing"),
        (pipeline, "assess_severity", "severity"),
        (pipeline, "ground_observation", "reasoning"),
        (pipeline.InspectionReport, "__init__", "report_assembly"),
        (FaissKnowledgeRetriever, "retrieve", "rag_retrieval"),
        (database, "render_json", "report_json"),
        (database, "render_markdown", "report_markdown"),
        (database.InspectionStore, "save", "persist_total"),
        (database.InspectionStore, "__init__", "database_init"),
        (AuthService, "get_session", "authentication"),
        (AccountStore, "authenticate", "session_database"),
        (JSONResponse, "render", "response_json_render"),
    ):
        wrap(owner, attribute, label)
    # The pipeline constructor binds the original default callable at definition time.
    inspect_pipeline = pipeline.InspectionPipeline.__init__

    @wraps(inspect_pipeline)
    def timed_pipeline(self, *args, **kwargs):
        kwargs.setdefault("severity_assessor", pipeline.assess_severity)
        inspect_pipeline(self, *args, **kwargs)
    pipeline.InspectionPipeline.__init__ = timed_pipeline

    wrap_async(routing, "serialize_response", "response_validation")
    wrap_async(MultiPartParser, "parse", "multipart_parse")
    connect = database.InspectionStore._connection

    @contextmanager
    def timed_connection(self):
        with profile.span("sqlite_connection_and_transaction"):
            with connect(self) as connection:
                yield connection
    database.InspectionStore._connection = timed_connection

    # Observe lazy imports in their original position. Pre-importing either library would hide cold latency.
    vector_encode = MiniLMEmbedder.encode
    original_import = builtins.__import__
    instrumented = set()
    targets = {"huggingface_hub": "snapshot_download", "sentence_transformers": "SentenceTransformer"}

    def timed_import(name, globals=None, locals=None, fromlist=(), level=0):
        symbol = targets.get(name)
        if symbol and fromlist and symbol in fromlist and globals and globals.get("__name__") == MiniLMEmbedder.__module__:
            with profile.span(f"lazy_import_{name}"):
                module = original_import(name, globals, locals, fromlist, level)
            if name not in instrumented:
                if name == "sentence_transformers":
                    wrap(module.SentenceTransformer, "__init__", "minilm_constructor")
                    wrap(module.SentenceTransformer, "encode", "embedding_generation")
                else:
                    wrap(module, "snapshot_download", "local_embedding_cache_lookup")
                instrumented.add(name)
            return module
        return original_import(name, globals, locals, fromlist, level)

    @wraps(vector_encode)
    def timed_encode(self, texts):
        if self.model is not None:
            with profile.span("embedder_total"):
                return vector_encode(self, texts)
        with profile.span("embedder_total"):
            builtins.__import__ = timed_import
            try:
                value = vector_encode(self, texts)
            except Exception as exc:
                profile.phases["embedding_failure"] = [type(exc).__name__, "memory_guard" if "2 GiB" in str(exc) else "other"]
                raise
            finally:
                builtins.__import__ = original_import
            return value
    MiniLMEmbedder.encode = timed_encode
    open_index = service.open_index

    class IndexTimer:
        def __init__(self, index):
            self.index = index

        def __getattr__(self, name):
            return getattr(self.index, name)

        def search(self, *args, **kwargs):
            with profile.span("faiss_search"):
                return self.index.search(*args, **kwargs)

    def timed_index(directory):
        result = open_index(directory)
        result.index = IndexTimer(result.index)
        return result
    service.open_index = timed_index

    with TemporaryDirectory(prefix="bridge-audit-") as temporary, socket.socket() as listener:
        directory = Path(temporary)
        settings = Settings(inference_mode="synthetic", database=directory / "inspection.sqlite3",
                            knowledge_index=directory / "missing-index" if args.no_index else Path("outputs/knowledge_index"))
        app = create_app(settings)
        if args.browser:
            frontend = ROOT / "frontend/dist"
            app.mount("/assets", StaticFiles(directory=frontend / "assets"))

            @app.get("/bridge-viaduct.webp")
            def portal_photo():
                return FileResponse(frontend / "bridge-viaduct.webp")

            @app.get("/")
            @app.get("/login")
            @app.get("/register")
            @app.get("/account")
            @app.get("/admin")
            @app.get("/inspections")
            @app.get("/inspections/new")
            @app.get("/inspections/{path_value}")
            def browser_app(path_value: str = ""):
                return FileResponse(frontend / "index.html")

        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", access_log=False))
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            for _ in range(1000):
                if server.started:
                    break
                if not worker.is_alive():
                    raise RuntimeError("Audit server exited during startup.")
                sleep(0.01)
            else:
                raise RuntimeError("Audit server startup timed out.")
            startup = profile.collect(before, start)
            origin = f"http://127.0.0.1:{port}"
            credentials = {}
            for name, role in (("engineer_a", "engineer"), ("engineer_b", "engineer"), ("administrator", "administrator")):
                record = {"email": f"{name}@example.test", "password": token_urlsafe(24)}
                info = Registration(full_name=name.replace("_", " ").title(), **record)
                app.state.auth.accounts.create(info, PASSWORDS.hash(record["password"]), "diagnostic-setup", role=role, status="active")
                credentials[name] = record
            login_start = perf_counter()
            status, body, response_headers = request(
                port, "/api/auth/login", headers={"Origin": origin}, payload=credentials["engineer_a"], include_headers=True,
            )
            assert status == 200
            login_ms = (perf_counter() - login_start) * 1000
            cookie = SimpleCookie(next(value for name, value in response_headers if name.lower() == "set-cookie"))
            session_headers = {
                "Origin": origin, "Cookie": next(iter(cookie.values())).OutputString().split(";", 1)[0],
                "X-CSRF-Token": json.loads(body)["csrf_token"],
            }
            warm_before, warm_start = profile.sample(), perf_counter()
            readiness = None
            for _ in range(1800):
                health_status, health = request(port, "/api/health")
                assert health_status == 200
                _, body = request(port, "/api/ready", headers=session_headers)
                readiness = json.loads(body)
                if readiness["status"] != "initializing":
                    break
                sleep(0.05)
            warming = profile.collect(warm_before, warm_start)
            ready_from_start_ms = (perf_counter() - start) * 1000
            if readiness is None or not readiness["accepts_inspections"]:
                raise RuntimeError("Diagnostic API did not reach inspection readiness.")
            if not args.no_index and readiness["status"] != "ready":
                print(f"Indexed run reached {readiness['status']} readiness. Inspect warm-up measurements.")
            measurements = []
            for name in ("spalling.jpg", "crack.jpg", "corrosion.jpg"):
                image = ROOT / "data/sample_images" / name
                before, start = profile.sample(), perf_counter()
                status, body = request(port, "/api/inspections", image, headers=session_headers)
                measured = profile.collect(before, start)
                if status != 201:
                    raise RuntimeError(f"Audit upload returned {status}.")
                report = json.loads(body)["report"]
                status, markdown = request(port, f"/api/inspections/{report['inspection_id']}/report/markdown", headers=session_headers)
                assert status == 200
                profile.collect(profile.sample(), perf_counter())
                measurements.append(measured | {
                    "fixture": name, "upload_bytes": image.stat().st_size, "response_bytes": len(body),
                    "report_markdown_bytes": len(markdown), "report_markdown_words": len(markdown.decode().split()),
                    "references": len(report["retrieved_engineering_references"]),
                    "reference_status": report["reference_status"], "provenance": report["run_kind"],
                })
            phases = [startup, warming, *measurements]
            result = {
                "logical_cpus": psutil.cpu_count(), "startup": startup, "health": json.loads(health),
                "warmup_after_listening": warming, "process_start_to_readiness_ms": round(ready_from_start_ms, 3),
                "readiness": readiness, "trials": measurements,
                "initialization_counts": {
                    key: sum(len(phase["timings_ms"].get(key, [])) for phase in phases)
                    for key in ("faiss_index_load", "retrieval_warmup", "minilm_constructor")
                },
                "model_loaded": app.state.service.retriever.embedder.model is not None,
                "login_ms": round(login_ms, 3),
            }
            for label, target in (("session_probe", "/api/auth/me"), ("protected_dashboard", "/api/inspections/statistics"),
                                  ("protected_history", "/api/inspections?limit=20&offset=0")):
                result[label] = []
                for _ in range(5):
                    before, start = profile.sample(), perf_counter()
                    status, body = request(port, target, headers=session_headers)
                    assert status == 200
                    result[label].append(profile.collect(before, start))
            if args.browser:
                before, start = profile.sample(), perf_counter()
                browser = subprocess.run(
                    ["node", str(Path(__file__).with_name("profile_browser.cjs")),
                     f"http://127.0.0.1:{port}", str(ROOT / "data/sample_images/spalling.jpg")]
                    + ([str(args.screenshots.resolve())] if args.screenshots else []),
                    input=json.dumps(credentials), capture_output=True, text=True, encoding="utf-8", timeout=200,
                )
                diagnostic = browser.stderr
                for credential in credentials.values():
                    diagnostic = diagnostic.replace(credential["password"], "[redacted]")
                result["browser"] = (json.loads(browser.stdout) if browser.returncode == 0
                                     else {"failed": True, "error": diagnostic[-1200:]})
                result["browser_server_measurement"] = profile.collect(before, start)
        finally:
            server.should_exit = True
            worker.join(timeout=8)
            stop.set()
            sampler.join(timeout=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(f"Audit timings written to {args.output}")
    if result.get("browser", {}).get("failed"):
        raise SystemExit("Chrome verification failed. See the diagnostic capture.")


if __name__ == "__main__":
    main()
