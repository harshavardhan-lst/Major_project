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


def preflight(directory):
    dist = ROOT / "frontend/dist"
    if not (dist / "index.html").is_file() or not any(
        b"/bvdi" in asset.read_bytes() for asset in (dist / "assets").glob("*.js")
    ):
        raise SetupError("Build the BVDI frontend first with npm.cmd --prefix frontend run build.")
    if not shutil.which("node"):
        raise SetupError("Node.js is missing from PATH.")
    photos = []
    for name in ("crack_1.jpg", "spalling_1.jpg"):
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
                        {"stage": item["stage"], "seconds": item["seconds"]}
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
            return subprocess.run(
                ["node", str(ROOT / "tools/bvdi_browser.cjs")], cwd=ROOT,
                input=json.dumps(config).encode(), timeout=900, check=False,
            ).returncode
        finally:
            server.should_exit = True
            thread.join(240)
            performance["guard_samples"] = traces.get("workers", {}).get("switchable", {}).get("memory_samples", [])
            performance["guard_stop"] = traces.get("stop")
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
    parser.add_argument("--load-mode", choices=["none", "mmap"], default="mmap")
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
    out = OUTPUT / ("run-" + uuid4().hex[:12])
    out.mkdir(parents=True)
    print("QA output", out.relative_to(ROOT), flush=True)
    perf = dict(server=[], ram_samples=[], load_mode=args.load_mode, started_unix_ms=round(time() * 1000),
                note="RSS sampled roughly once per second in bytes. Shared pages may be counted twice. "
                     "Other children include the browser. Model calls exclude worker setup.")
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_ram, args=(stop, perf["ram_samples"]), daemon=True)
    code = 1
    try:
        config = preflight(photos)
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
