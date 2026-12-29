"""Offline software-only exercise. Temporary records and random test credentials only."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import uvicorn
from api_fixtures import seed, PASSWORD, ENGINEER
from backend.config import Settings
from backend.local_validation import application
from test_bvdi_api import synthetic_report
from test_inspection_api import synthetic_png
from bvdi_browser import browser_path


def main():
    out = ROOT / "outputs/implementation-review-1/fixtures" / uuid4().hex[:8]
    out.mkdir(parents=True)
    print(out, flush=True)
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock, \
            patch("backend.local_cpu.LocalCPU.warmup"), \
            patch("backend.local_cpu.LocalCPU.inspect", side_effect=synthetic_report), \
            patch("backend.segmentation.diagnose", side_effect=ValueError("fixture")):
        app = application(Settings(database=Path(tmp)/"fixtures.db", knowledge_index=Path(tmp)/"empty",
                                   inference_mode="local_cpu_validation"))
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        thread.start()
        try:
            limit = time.monotonic() + 25
            while not server.started:
                if time.monotonic() > limit:
                    raise TimeoutError()
                time.sleep(.1)
            seed(app.state.auth, ENGINEER)
            files = []
            for width in (70,80):
                file = Path(tmp) / f"synthetic-test-{width}.png"
                file.write_bytes(synthetic_png(width))
                files.append(str(file))
            config = dict(url=f"http://127.0.0.1:{sock.getsockname()[1]}", out=str(out),
                          browser=str(browser_path()), email=ENGINEER, password=PASSWORD, files=files)
            subprocess.run(["node", "tools/bvdi_fixture_browser.cjs"], input=json.dumps(config),
                           cwd=ROOT, text=True, check=True, timeout=120)
        finally:
            server.should_exit = True
            thread.join(10)


if __name__ == "__main__":
    main()
