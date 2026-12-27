"""Open the existing loopback portal or run it in the current terminal."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from http.client import HTTPConnection


ROOT = Path(__file__).resolve().parents[1]
LOGIN = "http://127.0.0.1:8000/login"


def fetch(path):
    conn = HTTPConnection("127.0.0.1", 8000, timeout=5)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Port 8000 is busy or the portal is unavailable.")
        return response.read()
    finally:
        conn.close()


def ready():
    try:
        health = fetch("/api/health")
    except ConnectionRefusedError:
        return False
    if json.loads(health).get("status") != "ok" or fetch("/login") != (
        ROOT / "frontend/dist/index.html"
    ).read_bytes():
        raise RuntimeError("Port 8000 is serving a different website or build.")
    return True


def main():
    if ready():
        os.startfile(LOGIN)
        return
    env = dict(os.environ, BRIDGE_SECURITY_MODE="local")
    env.setdefault("BRIDGE_DB_PATH", "outputs/backend/inspections-test.sqlite3")
    if not (ROOT / env["BRIDGE_DB_PATH"]).is_file():
        raise RuntimeError("Could not find the existing inspection database.")
    with subprocess.Popen(
        [sys.executable, "-m", "backend.local_validation"], cwd=ROOT, env=env
    ) as server:
        deadline = time.monotonic() + 90
        while server.poll() is None:
            if ready():
                print(f"Open {LOGIN}. Press Ctrl+C here to stop the site.", flush=True)
                os.startfile(LOGIN)
                break
            if time.monotonic() > deadline:
                print(f"Startup is slow. Open {LOGIN} once the server is ready.")
                break
            time.sleep(0.5)
        return server.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
