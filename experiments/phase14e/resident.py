"""Measure isolated FastAPI, Vite, MiniLM and prototype CPU inference together."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from shutil import which
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.request import ProxyHandler, build_opener

import psutil

from experiments.phase14b.cpu_smoke import Paging
from experiments.phase14e.validate import OUT


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def process(command, log, env=None, cwd=None):
    with log.open("xb") as stream:
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                 cwd=cwd, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        yield child
    finally:
        if child.poll() is None:
            parent = psutil.Process(child.pid)
            descendants = parent.children(recursive=True)
            for item in [*reversed(descendants), parent]:
                try:
                    item.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, pending = psutil.wait_procs(descendants + [parent], timeout=5)
            for item in pending:
                try:
                    item.kill()
                except psutil.NoSuchProcess:
                    pass
            child.wait(timeout=8)


def working_set(child):
    parent = psutil.Process(child.pid)
    total = 0
    for item in [parent, *parent.children(recursive=True)]:
        try:
            total += item.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def run(photo, output, *, module="experiments.phase14e.validate"):
    output.mkdir(parents=True)
    config = {key: value for key, value in os.environ.items() if not key.startswith("BRIDGE_")}
    config.update(BRIDGE_INFERENCE_MODE="remote_gpu", BRIDGE_SECURITY_MODE="local",
                  BRIDGE_DB_PATH=str(output / "temporary-inspections.sqlite3"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    api_port, ui_port = port(), port()
    while ui_port == api_port:
        ui_port = port()
    user_agent = build_opener(ProxyHandler({}))
    record = {"status": "incomplete", "samples": [], "model_calls_through_website": False}
    backend_log = output / "backend.log"
    frontend_log = output / "frontend.log"

    def read(url):
        with user_agent.open(url, timeout=2) as response:
            return response.read(65536)

    try:
        with Paging() as paging, ExitStack() as stack:
            record["before_services"] = paging.sample()
            api = stack.enter_context(process([sys.executable, "-u", "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1",
                                               "--port", str(api_port), "--no-proxy-headers", "--no-access-log"], backend_log, config))
            frontend = Path("frontend").resolve()
            site = stack.enter_context(process([which("node") or "node", str(frontend / "node_modules/vite/bin/vite.js"),
                                                "--host", "127.0.0.1", "--port", str(ui_port), "--strictPort"], frontend_log,
                                               config | {"BRIDGE_DEV_API_TARGET": f"http://127.0.0.1:{api_port}"}, frontend))
            site_url = f"http://127.0.0.1:{ui_port}"
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if api.poll() is not None or site.poll() is not None:
                    raise RuntimeError("An application service exited before readiness.")
                for line in backend_log.read_text(encoding="utf-8", errors="replace").splitlines():
                    if '"retrieval_initialization"' in line:
                        row = json.loads(line[line.index("{"):])
                        if row["status"] != "ready":
                            raise RuntimeError("MiniLM and FAISS did not warm up successfully.")
                        record["rag_ready"] = row
                try:
                    if (record.get("rag_ready") and b'id="root"' in read(site_url)
                            and json.loads(read(f"{site_url}/api/health"))["status"] == "ok"):
                        break
                except OSError:
                    pass
                sleep(1)
            else:
                raise TimeoutError("Both application services did not become ready within 90 seconds.")
            record["frontend_ready"] = record["backend_proxy_ready"] = True
            sleep(1)
            record["warmed_before_worker"] = paging.sample() | {"fastapi_bytes": working_set(api), "vite_bytes": working_set(site)}
            validation = output / "inspection"
            model = stack.enter_context(process([sys.executable, "-u", "-m", module,
                                                 "--output", str(validation), "--job-timeout", "180", str(photo)],
                                                output / "prototype.log", config))
            while model.poll() is None:
                if api.poll() is not None or site.poll() is not None:
                    raise RuntimeError("An application service exited during the memory test.")
                sleep(2)
                record["samples"].append(paging.sample() | {"fastapi_bytes": working_set(api), "vite_bytes": working_set(site)})
            record["prototype_exit_code"] = model.returncode
            record["status"] = "completed" if model.returncode == 0 else "stopped"
            record["backend_proxy_alive_afterward"] = json.loads(read(f"{site_url}/api/health"))["status"] == "ok"
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        record.update(status="stopped", error=f"{type(exc).__name__}: {exc}")
    finally:
        with (output / "services.json").open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
    print(f"{output} {record['status']} {record.get('error', '')}", flush=True)
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    folder = OUT / datetime.now(timezone.utc).strftime("resident-%Y%m%d-%H%M%S-%f")
    raise SystemExit(run(args.image.resolve(), folder))
