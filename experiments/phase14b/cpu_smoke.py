"""Bound one base-model image request against a private Windows CPU server."""

import argparse
from base64 import b64decode, b64encode
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from hashlib import file_digest
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
from secrets import token_urlsafe
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener

import psutil
from PIL import Image, ImageOps

ROOT = Path.home() / ".bridgeinspect-private" / "phase14b"
PINS = json.loads(Path(__file__).with_name("pins.json").read_bytes())
GIB = 2**30
START_BYTES = int(3.25 * GIB)
STOP_BYTES = GIB
PROMPT = (
    "Describe the visible bridge component and any visible surface damage in one short sentence. "
    "If unclear, say uncertain."
)


class CounterValue(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("value", ctypes.c_double)]


class Paging:
    def __enter__(self):
        self.library = ctypes.WinDLL("pdh")
        h = wintypes.HANDLE
        self.library.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(h)]
        self.library.PdhAddEnglishCounterW.argtypes = [h, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(h)]
        self.library.PdhCollectQueryData.argtypes = [h]
        self.library.PdhGetFormattedCounterValue.argtypes = [
            h, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(CounterValue),
        ]
        self.library.PdhCloseQuery.argtypes = [h]
        self.query = h()
        self.check(self.library.PdhOpenQueryW(None, 0, ctypes.byref(self.query)))
        try:
            self.counters = {}
            for name, path in (
                ("page_reads_per_sec", r"\Memory\Page Reads/sec"),
                ("page_writes_per_sec", r"\Memory\Page Writes/sec"),
                ("committed_bytes", r"\Memory\Committed Bytes"),
                ("commit_limit_bytes", r"\Memory\Commit Limit"),
            ):
                handle = h()
                self.check(self.library.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(handle)))
                self.counters[name] = handle
            self.check(self.library.PdhCollectQueryData(self.query))
            sleep(1)
        except BaseException:
            self.__exit__()
            raise
        return self

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"Windows memory counter failed with 0x{code & 0xffffffff:08x}.")

    def sample(self):
        self.check(self.library.PdhCollectQueryData(self.query))
        result = {"available_physical_bytes": psutil.virtual_memory().available}
        for name, handle in self.counters.items():
            data = CounterValue()
            self.check(self.library.PdhGetFormattedCounterValue(handle, 0x200, None, ctypes.byref(data)))
            if data.status not in (0, 1):
                raise RuntimeError(f"Windows memory counter returned invalid data for {name}.")
            result[name] = data.value
        return result

    def __exit__(self, *_):
        self.library.PdhCloseQuery(self.query)


def verified(asset):
    path = ROOT / "cache" / asset["name"]
    if path.stat().st_size != asset["bytes"]:
        raise ValueError(f"Unexpected file size for {path.name}.")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}.")
    return path


def prepare_image(path):
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    with Image.open(path) as source:
        with ImageOps.exif_transpose(source).convert("RGB") as pixels, BytesIO() as buffer:
            pixels.thumbnail((640, 640), Image.Resampling.LANCZOS)
            clean = Image.frombytes("RGB", pixels.size, pixels.tobytes())
            with clean:
                clean.save(buffer, "PNG")
            return checksum, pixels.size, b64encode(buffer.getvalue()).decode("ascii")


def check_start(rows):
    if any(row["available_physical_bytes"] < START_BYTES or
           row["commit_limit_bytes"] - row["committed_bytes"] < START_BYTES for row in rows):
        raise MemoryError("Starting preflight requires 3.25 GiB of physical RAM and commit headroom.")
    if len(rows) >= 6 and all(row["page_reads_per_sec"] >= 50 or row["page_writes_per_sec"] >= 20 for row in rows):
        raise MemoryError("Sustained hard-page I/O was present before starting.")


def image_encoding_time(log, encoder_only):
    if encoder_only:
        pattern = r"mtmd batch encoding done in\s+(\d+(?:\.\d+)?)\s*ms"
    else:
        pattern = r"image (?:slice )?encoded in\s+(\d+(?:\.\d+)?)\s*ms"
    values = re.findall(pattern, log, re.I)
    return sum(map(float, values)) if values else None


def run_trial(image, threads, encoder_only=False):
    results = ROOT / datetime.now(timezone.utc).strftime("base-cpu-%Y%m%d-%H%M%S-%f")
    results.mkdir(parents=True)
    result = {
        "scope": "Official pretrained base GGUF smoke test. No trained BridgeInspect adapter.",
        "status": "incomplete", "pins": PINS, "physical_total_bytes": psutil.virtual_memory().total,
        "settings": {"context": 4096, "threads": threads, "gpu_layers": 0, "prompt": PROMPT},
    }
    result["mode"] = "cli_encoder_no_generation" if encoder_only else "localhost_server"
    if encoder_only:
        result["settings"]["max_tokens"] = 0
    else:
        result["settings"].update(host="127.0.0.1", slots=1, temperature=0, max_tokens=40)
    log_path = results / ("llama-mtmd-cli.log" if encoder_only else "llama-server.log")
    process = None
    temporary = None
    samples = []

    def sample(paging, stage):
        row = paging.sample() | {"stage": stage}
        if process is not None and process.poll() is None:
            info = psutil.Process(process.pid).memory_info()
            row.update(process_working_set_bytes=info.rss, process_peak_working_set_bytes=info.peak_wset,
                       process_private_bytes=info.private)
        samples.append(row)
        return row

    def guard(paging, stage):
        row = sample(paging, stage)
        if (row["available_physical_bytes"] <= STOP_BYTES
                or row["commit_limit_bytes"] - row["committed_bytes"] <= STOP_BYTES):
            raise MemoryError("The smoke test reached its physical or committed memory stop condition.")
        recent = samples[-8:]
        if len(recent) == 8 and all(x["page_reads_per_sec"] >= 50 or x["page_writes_per_sec"] >= 20 for x in recent):
            raise MemoryError("Windows reported sustained hard-page I/O across eight samples.")

    try:
        with Paging() as paging:
            for _ in range(6):
                sample(paging, "preflight")
                sleep(1)
            preflight = samples[-6:]
            check_start(preflight)
            language, vision = (verified(PINS[key]) for key in ("language", "vision"))
            verified(PINS["windows"])
            binary = "llama-mtmd-cli.exe" if encoder_only else "llama-server.exe"
            exe, = (ROOT / "cache" / "b12977-windows-cpu").rglob(binary)
            image_sha, size, data = prepare_image(image)
            result["input"] = {"filename": image.name, "sha256": image_sha, "processed_size": size}
            common = [str(exe), "-m", str(language), "--mmproj", str(vision), "--ctx-size", "4096",
                      "--threads", str(threads), "--threads-batch", str(threads), "--n-gpu-layers", "0",
                      "--no-mmproj-offload", "--device", "none", "--batch-size", "256", "--ubatch-size", "128",
                      "--no-warmup", "--jinja", "--offline"]
            if encoder_only:
                temporary = TemporaryDirectory(dir=results)
                prepared = Path(temporary.name) / "prepared.png"
                prepared.write_bytes(b64decode(data))
                check_start([sample(paging, "launch_preflight")])
                started = monotonic()
                with log_path.open("xb") as logs:
                    process = subprocess.Popen(common + ["--image", str(prepared), "-p", PROMPT, "-n", "0"],
                                               cwd=exe.parent, stdout=logs, stderr=subprocess.STDOUT,
                                               creationflags=subprocess.CREATE_NO_WINDOW)
                    while process.poll() is None:
                        sleep(1)
                        guard(paging, "encoder_probe")
                        if monotonic() - started > 90:
                            raise TimeoutError("The isolated encoder probe exceeded 90 seconds.")
                if process.returncode != 0:
                    raise RuntimeError(f"The isolated encoder probe exited with code {process.returncode}.")
                result.update(status="completed", generated_tokens=0, cold_total_seconds=monotonic() - started)
                return result["status"]
            payload = {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                    {"type": "text", "text": PROMPT},
                ]}], "stream": False, "temperature": 0.0, "max_tokens": 40,
            }
            with socket.socket() as local:
                local.bind(("127.0.0.1", 0))
                port = local.getsockname()[1]
            opener = build_opener(ProxyHandler({}))
            url = f"http://127.0.0.1:{port}"
            api_key = token_urlsafe(32)
            headers = {"Authorization": f"Bearer {api_key}"}
            command = common + ["--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--no-ui"]
            check_start([sample(paging, "launch_preflight")])
            start = monotonic()
            with log_path.open("xb") as logs:
                process = subprocess.Popen(command, cwd=exe.parent, stdout=logs, stderr=subprocess.STDOUT,
                                           env=os.environ | {"LLAMA_API_KEY": api_key},
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                while monotonic() - start < 65:
                    sleep(1)
                    guard(paging, "startup")
                    if process.poll() is not None:
                        raise RuntimeError(f"The local server exited during startup ({process.returncode}).")
                    try:
                        with opener.open(Request(url + "/health", headers=headers), timeout=1) as response:
                            if json.load(response).get("status") == "ok":
                                break
                    except OSError:
                        continue
                else:
                    raise TimeoutError("Local server did not become ready within 65 seconds.")
                result["startup_seconds"] = monotonic() - start
                reply = Queue()

                def inference():
                    request = Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                      headers=headers | {"Content-Type": "application/json"})
                    try:
                        with opener.open(request, timeout=120) as response:
                            reply.put(json.load(response))
                    except Exception as exc:
                        reply.put(exc)

                started = monotonic()
                Thread(target=inference, daemon=True).start()
                while monotonic() - started < 120:
                    try:
                        answer = reply.get(timeout=1)
                        break
                    except Empty:
                        guard(paging, "inference")
                        if process.poll() is not None:
                            raise RuntimeError(f"The local server exited during inference ({process.returncode}).")
                else:
                    raise TimeoutError("Single-image request exceeded 120 seconds.")
                guard(paging, "complete")
                if isinstance(answer, Exception):
                    raise answer
                result.update(status="completed", response=answer["choices"][0]["message"]["content"],
                              prompt_tokens=answer.get("usage"), timings=answer.get("timings"),
                              request_seconds=monotonic() - started, cold_total_seconds=monotonic() - start)
    except (OSError, RuntimeError, ValueError, MemoryError, TimeoutError) as exc:
        result.update(status="stopped" if isinstance(exc, (MemoryError, TimeoutError)) else "error",
                      error=f"{type(exc).__name__}: {exc}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if temporary is not None:
            temporary.cleanup()
        if log_path.is_file():
            log = log_path.read_text(encoding="utf-8", errors="replace")
            result["image_encoding_ms"] = image_encoding_time(log, encoder_only)
        result["samples"] = samples
        (results / "smoke.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(results / "smoke.json")
        print(json.dumps({key: value for key, value in result.items() if key not in {"samples", "pins"}}, indent=2))
    return result["status"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--threads", type=int, choices=(6, 10), default=6)
    parser.add_argument("--encoder-only", action="store_true", help="Measure image encoding alone with the pinned CLI.")
    args = parser.parse_args()
    raise SystemExit(0 if run_trial(args.image.resolve(), args.threads, args.encoder_only) == "completed" else 1)
