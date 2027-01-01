r"""Windows local QA. From the repo root run .\.venv\Scripts\python.exe -B tools\bvdi_browser.py

Use the current production frontend build and the existing Playwright installation.
Each invocation creates an independent run directory and discards the test DB.
"""

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
from secrets import token_urlsafe
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from time import monotonic, sleep, time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/implementation-review-1/genuine"
MODE = "local_cpu_validation"


class SetupError(RuntimeError):
    """Only use with fixed, credential-free messages."""


def browser_path():
    for relative in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
        for key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
            if os.getenv(key) and (candidate := Path(os.environ[key]) / relative).is_file():
                return candidate
    raise SetupError("No installed Chrome or Edge found in the standard Windows locations.")


def preflight(directory, names):
    dist = ROOT / "frontend/dist"
    if not (dist / "index.html").is_file() or not any(
        b"/bvdi" in asset.read_bytes() for asset in (dist / "assets").glob("*.js")
    ):
        raise SetupError("Build the BVDI frontend first with npm.cmd --prefix frontend run build.")
    if not shutil.which("node"):
        raise SetupError("Node.js is missing from PATH.")
    photos = []
    for name in names:
        if Path(name).name != name or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise SetupError("Pass two image basenames under --images.")
        file = directory / name
        if not file.is_file():
            raise SetupError(f"Missing {name}. Set --images to the directory containing both photos.")
        photos.append(dict(name=name, path=str(file), sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
    if photos[0]["sha256"] == photos[1]["sha256"]:
        raise SetupError("The two genuine photos must be different.")
    return dict(browser=str(browser_path()), photos=photos)


class Timings(logging.Handler):
    """Read only numeric stage timings from existing inspection telemetry."""

    def __init__(self, performance, traces):
        super().__init__()
        self.performance = performance
        self.traces = traces
        self.call_offset = 0

    def emit(self, record):
        try:
            event = json.loads(record.getMessage())
            if event["event"] in ("inspection_request", "inspection_work"):
                row = {
                    k: event[k] for k in ("event", "request_id", "duration_ms", "total_ms",
                                          "stages_ms", "status", "outcome") if k in event
                }
                if event["event"] == "inspection_work":
                    # LocalPair submits sequentially, so each completion delimits one photo.
                    calls = self.traces.get("completed_calls", [])
                    row["model_calls"] = [
                        {k: item.get(k) for k in ("stage", "seconds", "usage", "timings",
                                                 "adapter_on", "cache_requested")}
                        for item in calls[self.call_offset:]
                    ]
                    self.call_offset = len(calls)
                self.performance["server"].append(row)
        except (KeyError, ValueError, TypeError):
            pass


def monitor_ram(stop, samples):
    import psutil
    from backend.local_cpu import commit_headroom

    parent = psutil.Process()
    while not stop.is_set():
        memory = psutil.virtual_memory()
        sample = dict(unix_ms=round(time() * 1000), total_bytes=memory.total,
                      available_bytes=memory.available, commit_available_bytes=commit_headroom(),
                      server_rss=parent.memory_info().rss, llama_rss=0, other_children_rss=0)
        for child in parent.children(recursive=True):
            try:
                field = "llama_rss" if child.name().lower() == "llama-server.exe" else "other_children_rss"
                sample[field] += child.memory_info().rss
            except psutil.Error:
                continue  # Worker or browser subprocess already exited.
        samples.append(sample)
        stop.wait(1)


def restore_qa_pair(app, config, tmp):
    """Recheck a recorded genuine pair in a disposable database without invoking Qwen."""
    from backend.auth import PASSWORDS
    from backend.auth_schemas import Registration
    from backend.database import InspectionRequest, database_connection
    from backend.local_cpu import LocalCPU, QWEN_SPEC
    from backend.schemas import Report
    from backend.segmentation import diagnose
    from backend.service import make_preview
    from src.bridge_inspection.reporting.inspection import InspectionReport

    store = app.state.service.store
    if store.path.resolve() != (tmp / "qa.sqlite3").resolve():
        raise SetupError("Replay requires the disposable QA database.")
    old = json.loads(Path(config["replay"]).read_bytes())
    credentials = config["engineer"]
    owner = app.state.auth.accounts.create(Registration(full_name="QA Engineer", **credentials),
        PASSWORDS.hash(credentials["password"]), uuid4().hex, status="active")
    with database_connection(store.path) as db:
        version, = db.execute("SELECT auth_version FROM users WHERE user_id=?", (owner,)).fetchone()
    config["saved"] = []
    for i, (raw, photo) in enumerate(zip(old["reports"], config["photos"], strict=True)):
        report = Report.model_validate(raw)
        has_evidence = any(a.prompt_variant == "structured_evidence" for a in report.vision.attempts)
        expected_provenance = LocalCPU.inference_provenance
        if has_evidence:
            backend = app.state.service.backend
            if not getattr(backend, "evidence_adapter", None):
                raise SetupError("Replay requires the verified evidence adapter.")
            expected_provenance = backend.inference_provenance
        if (not old["checks"].get(f"fresh local model report {i}") or report.run_kind != "model"
                or report.inference_mode != MODE or report.image_sha256 != photo["sha256"]
                or report.adapter_sha256 != config["adapter"] or report.inference_provenance != expected_provenance
                or (report.model.name, report.model.revision) != QWEN_SPEC):
            raise SetupError("The recorded model, adapter or input does not match.")
        fields = dict(report)
        for key in ("human_inspector_review_required", "schema_version"):
            fields.pop(key)
        snapshot = InspectionReport(**(fields | {"model": QWEN_SPEC, "inspection_id": str(report.inspection_id)}))
        data = Path(photo["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != report.image_sha256:
            raise SetupError("The QA input changed.")
        masks = diagnose(data, [k for k, v in report.target_review.predictions.items() if v == "yes"])
        prior = old["diagnostics"][snapshot.inspection_id]["diagnostic"]
        if (masks["model_sha256"] != prior["model_sha256"] or
                any(layer["pixels"] != prior["classes"][k]["pixels"] for k, layer in masks["classes"].items())):
            raise SetupError("The new segmentation differs from the saved counts.")
        store.save(snapshot, InspectionRequest(owner, version), preview=make_preview(data),
                   diagnostics=json.dumps(masks, allow_nan=False))
        config["saved"].append(raw)


def serve(config, tmp, performance, monitor):
    import uvicorn
    from backend.auth import PASSWORDS
    from backend.auth_schemas import Registration
    from backend.config import Settings
    from backend.local_cpu import ADAPTER_SHA256
    from backend.local_validation import application

    monitor.start()
    settings = Settings(database=tmp / "qa.sqlite3", inference_mode=MODE, bvdi_enabled=True,
                        inspection_timeout_seconds=200, cpu_load_mode=performance["load_mode"])
    app = application(settings)
    if "/api/bvdi" not in app.openapi()["paths"]:
        raise SetupError("The BVDI backend routes are missing. No photos submitted.")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, access_log=False,
                                           proxy_headers=False, log_level="warning"))
    logger = logging.getLogger("uvicorn.error.bridge")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    traces = {}
    logger.addHandler(Timings(performance, traces))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        config["origin"] = f"http://127.0.0.1:{sock.getsockname()[1]}"
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 60
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise SetupError("Temporary FastAPI server did not start.")
                sleep(0.1)
            for role in ("admin", "engineer"):
                config[role] = dict(email=f"{role}-{uuid4().hex[:10]}@example.test", password=token_urlsafe(26))
            admin = Registration(full_name="QA Administrator", **config["admin"])
            if not app.state.auth.accounts.create(
                admin, PASSWORDS.hash(config["admin"]["password"]), uuid4().hex,
                role="administrator", status="active", bootstrap=True,
            ):
                raise SetupError("Temporary administrator bootstrap failed.")
            config["adapter"] = ADAPTER_SHA256
            # Enable the existing local diagnostic sink. Never persist prompts or worker logs.
            while app.state.service.backend is None and app.state.service.inference_status == "initializing":
                if not thread.is_alive() or monotonic() >= deadline:
                    raise SetupError("CPU backend initialization timed out.")
                sleep(0.1)
            if hasattr(app.state.service.backend, "diagnostics"):
                app.state.service.backend.diagnostics = traces
            if config.get("replay"):
                restore_qa_pair(app, config, tmp)
            return subprocess.run(
                ["node", str(ROOT / "tools/bvdi_browser.cjs")], cwd=ROOT,
                input=json.dumps(config).encode(), timeout=900, check=False,
            ).returncode
        finally:
            server.should_exit = True
            thread.join(240)
            performance["guard_samples"] = traces.get("workers", {}).get("switchable", {}).get("memory_samples", [])
            performance["guard_stop"] = traces.get("stop")
            for worker in traces.get("worker_runs", []):
                samples = worker["samples"]
                performance.setdefault("worker_runs", []).append({
                    "startup_seconds": worker["startup_seconds"],
                    "host": [{k: v for k, v in row.items() if not k.startswith("process_")}
                             for row in samples],
                    "worker": [{k: v for k, v in row.items()
                                if k.startswith("process_") or k == "monotonic_s"}
                               for row in samples if "process_rss_bytes" in row],
                })
            if thread.is_alive():
                raise SetupError("Server shutdown did not complete.")


def summarize_images(performance, summary):
    performance["browser"] = summary["timings"]
    performance["photos"] = []
    for photo, report in zip(summary["inputs"], summary["reports"]):
        request = next((r for r in summary["timings"]["requests"]
                        if r.get("inspection_id") == report["inspection_id"]), None)
        if not request:
            continue
        start = request["unix_ms"] - request["headers_ms"]
        window = [row for row in performance["ram_samples"] if start <= row["unix_ms"] <= request["unix_ms"]]
        data = summary["diagnostics"].get(report["inspection_id"], {}).get("diagnostic") or {}
        performance["photos"].append(dict(
            filename=photo["name"], request_id=request["request_id"], upload_to_headers_ms=request["headers_ms"],
            segmentation_seconds=data.get("seconds"), segmentation_stages_seconds=data.get("timing_seconds"),
            peak_server_plus_llama_rss_bytes=max((s["server_rss"] + s["llama_rss"] for s in window), default=None),
            minimum_available_bytes=min((s["available_bytes"] for s in window), default=None),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT.parent / "Major_projects/images")
    parser.add_argument("--pair", nargs=2, default=["crack_1.jpg", "spalling_1.jpg"])
    parser.add_argument("--replay", type=Path, help="Existing genuine browser JSON for history-only checks")
    parser.add_argument("--load-mode", choices=["none", "mmap"], default="mmap")
    parser.add_argument("--private-output", action="store_true",
                        help="Keep live QA writes in the local user profile, outside a synced checkout.")
    args = parser.parse_args()
    photos = args.images.resolve()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    # backend.main constructs a default app at import. Isolate even that configuration.
    for key in list(os.environ):
        if key.startswith(("BRIDGE_", "PWDEBUG", "DEBUG", "NODE_OPTIONS")):
            del os.environ[key]
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", NO_PROXY="127.0.0.1,localhost")
    destination = Path.home() / ".bridgeinspect-private" / "browser-qa" if args.private_output else OUTPUT
    out = destination / (("replay-" if args.replay else "run-") + uuid4().hex[:12])
    out.mkdir(parents=True)
    print("QA output", out.relative_to(Path.home() if args.private_output else ROOT), flush=True)
    perf = dict(server=[], ram_samples=[], load_mode=args.load_mode, started_unix_ms=round(time() * 1000),
                note="RSS sampled roughly once per second in bytes. Shared pages may be counted twice. "
                     "Other children include the browser. Model calls exclude worker setup.")
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_ram, args=(stop, perf["ram_samples"]), daemon=True)
    code = 1
    try:
        config = preflight(photos, args.pair)
        if args.replay:
            config["replay"] = str(args.replay.resolve())
            perf["note"] = "History replay of genuine reports. No Qwen run or new upload timings."
        with TemporaryDirectory(prefix="bvdi-browser-") as tmp:
            os.environ["BRIDGE_DB_PATH"] = str(Path(tmp) / "qa.sqlite3")
            code = serve(dict(config, out=str(out)), Path(tmp), perf, monitor)
    except Exception as exc:
        perf["error"] = str(exc) if isinstance(exc, SetupError) else type(exc).__name__
        print("QA failed.", perf["error"], file=sys.stderr)
    finally:
        stop.set()
        if monitor.is_alive():
            monitor.join()
        samples = perf["ram_samples"]
        if samples:
            perf["minimum_available_bytes"] = min(row["available_bytes"] for row in samples)
            perf["peak_server_plus_llama_rss_bytes"] = max(row["server_rss"] + row["llama_rss"] for row in samples)
        else:
            code = 1
        summary = out / "genuine_inspection_results.json"
        if summary.exists():
            summarize_images(perf, json.loads(summary.read_text(encoding="utf-8")))
        perf.update(exit_code=code, finished_unix_ms=round(time() * 1000))
        (out / "performance_report.json").write_text(json.dumps(perf, indent=2), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
