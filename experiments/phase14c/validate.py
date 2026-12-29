"""Run a serial, supervised CPU comparison. Keep generated records outside the website."""

import argparse
from base64 import b64encode
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
from secrets import token_urlsafe
import socket
import subprocess
from threading import Thread
from time import monotonic, sleep
from urllib.request import ProxyHandler, Request, build_opener

import psutil

from experiments.cloud.phase12a.conversion import question
from experiments.cloud.phase12a.model_io import CONFIG, prepared_image_with_dimensions
from experiments.phase14b.cpu_smoke import Paging, PINS, ROOT, STOP_BYTES, check_start, verified
from experiments.phase14c.artifacts import ADAPTER_SHA256, MODEL_DIR, hash_file, verify_installed
from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.reporting.inspection import render_json
from src.bridge_inspection.vision.remote_contract import MAX_LORA_REPLIES, MAX_RESPONSE_BYTES, QWEN_SPEC
from src.bridge_inspection.vision.target_assessment import assess_target_severity, observe_targets

RESULTS = ROOT.parent / "phase14c"
BASE_CACHE = ROOT / "cache"
THREADS = 6


class LocalServer:
    def __init__(self, executable, model, projector, log_path, measurements, *, mmap,
                 arguments=(), check_cancel=lambda: None, request_timeout=45):
        self.executable, self.log_path = executable, log_path
        self.model, self.projector = model, projector
        self.mmap = mmap
        self.arguments = arguments
        self.check_cancel = check_cancel
        self.request_timeout = request_timeout
        self.measurements, self.process = measurements, None
        self.guard = None  # Historical evaluation runners retain their original policy.
        self.opener = build_opener(ProxyHandler({}))

    def sample(self, stage):
        self.check_cancel()
        row = self.paging.sample() | {"stage": stage, "monotonic_s": monotonic()}
        if self.process is not None and self.process.poll() is None:
            try:
                mem = psutil.Process(self.process.pid).memory_info()
                row.update(process_peak_working_set_bytes=mem.peak_wset, process_private_bytes=mem.private,
                           process_rss_bytes=mem.rss)
            except psutil.NoSuchProcess:
                pass
        samples = self.measurements["memory_samples"]
        samples.append(row)
        if self.process is not None:
            if (row["available_physical_bytes"] <= STOP_BYTES
                    or row["commit_limit_bytes"] - row["committed_bytes"] <= STOP_BYTES):
                raise MemoryError("Physical memory or commit headroom reached the 1 GiB stop threshold.")
            if self.guard is not None:
                row["dispatch_paused"] = self.guard.observe(row, row["monotonic_s"])
                row["recovering"] = self.guard.recovering
            elif len(samples) >= 8 and all(s["page_reads_per_sec"] >= 50 or s["page_writes_per_sec"] >= 20
                                         for s in samples[-8:]):
                raise MemoryError("Windows reported sustained hard-page I/O across eight samples.")
            if self.process.poll() is not None:
                raise RuntimeError(f"llama.cpp exited with code {self.process.returncode}.")
        return row

    def request(self, route, *, payload=None, timeout):
        request = Request(self.origin + route, headers=self.headers,
                          data=None if payload is None else json.dumps(payload).encode("utf-8"))
        with self.opener.open(request, timeout=timeout) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("The local server response exceeded the configured limit.")
        return json.loads(data)

    @contextmanager
    def running(self):
        with socket.socket() as local:
            local.bind(("127.0.0.1", 0))
            port = local.getsockname()[1]
        self.origin = f"http://127.0.0.1:{port}"
        key = token_urlsafe(32)
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        command = [str(self.executable), "-m", str(self.model), "--mmproj", str(self.projector),
                   "--host", "127.0.0.1", "--port", str(port), "--parallel", "1", "--ctx-size", "4096",
                   "--threads", str(THREADS), "--threads-batch", str(THREADS), "--n-gpu-layers", "0",
                   "--no-mmproj-offload", "--device", "none", "--batch-size", "256", "--ubatch-size", "128",
                   "--no-ui", "--no-warmup", "--jinja", "--offline"]
        if not self.mmap:
            command.extend(("--load-mode", "none"))
        command.extend(self.arguments)
        with Paging() as self.paging, self.log_path.open("xb") as log:
            quiet = []
            for _ in range(30):
                row = self.sample("preflight")
                check_start([row])
                if row["page_reads_per_sec"] < 50 and row["page_writes_per_sec"] < 20:
                    quiet.append(row)
                    if len(quiet) == 6:
                        break
                else:
                    quiet.clear()
                sleep(1)
            else:
                raise MemoryError("Windows did not reach six consecutive quiet samples before launch.")
            check_start([self.sample("launch_preflight")])
            started = monotonic()
            try:
                self.process = subprocess.Popen(command, cwd=self.executable.parent, stdout=log, stderr=subprocess.STDOUT,
                                                env=os.environ | {"LLAMA_API_KEY": key},
                                                creationflags=subprocess.CREATE_NO_WINDOW)
                while monotonic() - started < 65:
                    sleep(1)
                    self.sample("startup")
                    try:
                        if self.request("/health", timeout=1).get("status") == "ok":
                            break
                    except OSError:
                        continue
                else:
                    raise TimeoutError("llama.cpp did not become ready within 65 seconds.")
                self.measurements["startup_seconds"] = monotonic() - started
                self.measurements["runtime_model_info"] = self.request("/v1/models", timeout=2)
                yield
            finally:
                if self.process is not None and self.process.poll() is None:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()

    def generate(self, image_data, prompt, limit, stage, *, options=None):
        row = self.sample(stage)
        while row.get("dispatch_paused"):
            sleep(1)
            row = self.sample("before_image_request")
        result = Queue(maxsize=1)
        payload = {"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": image_data}}, {"type": "text", "text": prompt},
        ]}], "temperature": 0, "max_tokens": limit, "stream": False, "cache_prompt": False,
            "timings_per_token": True}
        payload.update(options or {})

        def send():
            try:
                result.put(self.request("/v1/chat/completions", payload=payload, timeout=self.request_timeout))
            except Exception as exc:
                result.put(exc)

        started = monotonic()
        Thread(target=send, daemon=True).start()
        while monotonic() - started < self.request_timeout:
            try:
                answer = result.get(timeout=1)
                break
            except Empty:
                self.sample(stage)
        else:
            raise TimeoutError(f"A single image question exceeded the {self.request_timeout:g}-second limit.")
        elapsed = monotonic() - started
        self.sample(stage)
        if isinstance(answer, Exception):
            raise answer
        completion, = answer["choices"]
        raw = completion["message"]["content"]
        if not isinstance(raw, str):
            raise ValueError("The local model did not return a text completion.")
        return {"prompt": prompt, "max_tokens": limit, "raw": raw, "seconds": elapsed,
                "finish_reason": completion.get("finish_reason"), "usage": answer.get("usage"),
                "timings": answer.get("timings")} | ({"logprobs": completion.get("logprobs")} if options and options.get("logprobs") else {})


class CpuObserver:
    run_kind = "model"
    inference_mode = "local_gguf_validation"
    model_spec = QWEN_SPEC

    def __init__(self, server, variant, image_result):
        self.server, self.row = server, image_result
        self.inference_provenance = (f"phase14c_gguf_merged_lora_sha256:{ADAPTER_SHA256}" if variant == "trained"
                                     else f"official_qwen_gguf:{PINS['official_gguf_revision']}")

    def observe(self, image):
        with BytesIO() as buffer:
            image.save(buffer, "PNG")
            data = "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")
        questions = self.row["questions"]

        def generate(stage, prompt, limit):
            answer = self.server.generate(data, prompt, limit, stage)
            questions.append(answer | {"stage": stage})
            return answer["raw"]

        vision = observe_targets(image, lambda _, p, n: generate("detector", p, n),
                                 lambda _, p, n: generate("description", p, n), question, direct_attributes=True)
        answers = [item["raw"] for item in questions]
        if not 5 <= len(answers) <= MAX_LORA_REPLIES or any(len(answer) > 2000 for answer in answers):
            raise ValueError("Replies exceed the existing Phase 13E trace limits.")
        pending = iter(json.loads(json.dumps(answers)))
        replay = lambda *_: next(pending)
        if observe_targets(image, replay, replay, question, direct_attributes=True) != vision or next(pending, None) is not None:
            raise ValueError("The completion trace did not reproduce the existing Phase 13E observation.")
        for item, attempt in zip(questions, vision.attempts, strict=True):
            item["validation"] = {"variant": attempt.prompt_variant, "status": attempt.status,
                                  "reason": attempt.validation_reason}
        self.row["observation_replay"] = "passed"
        return vision


def inspect_variant(output, variant, photos, config, *, mmap):
    record = {"variant": variant, "status": "incomplete", "memory_samples": [], "images": [],
              "settings": {"device": "cpu", "threads": THREADS, "slots": 1, "context": 4096, "prompt_cache": False,
                           "temperature": 0, "mmap": mmap}}
    try:
        verified(PINS["windows"])
        executable, = (BASE_CACHE / "b12977-windows-cpu").rglob("llama-server.exe")
        model, projector = (verify_installed(MODEL_DIR) if variant == "trained"
                            else (verified(PINS["language"]), verified(PINS["vision"])))
        record["files"] = [model.name, projector.name]
        server = LocalServer(executable, model, projector, output / f"{variant}-server.log", record, mmap=mmap)
        with server.running():
            print(f"{variant} ready after {record['startup_seconds']:.2f}s", flush=True)
            for path, digest in photos:
                row = {"image_sha256": digest, "image_filename": path.name, "status": "incomplete", "questions": []}
                record["images"].append(row)
                backend = CpuObserver(server, variant, row)
                pipeline = InspectionPipeline(backend, severity_assessor=assess_target_severity,
                                              observer=lambda model, image: model.observe(image),
                                              image_loader=lambda image_path: prepared_image_with_dimensions(image_path, config))
                started = monotonic()
                row["report"] = json.loads(render_json(pipeline.inspect(path)))
                row.update(status="completed", seconds=monotonic() - started)
                print(f"{variant} {path.name}: {len(row['questions'])} questions in {row['seconds']:.2f}s", flush=True)
        record["status"] = "completed"
    except (OSError, RuntimeError, ValueError, MemoryError, KeyError, StopIteration) as exc:
        record.update(status="stopped" if isinstance(exc, (MemoryError, TimeoutError)) else "error",
                      error=f"{type(exc).__name__}: {exc}")
        print(f"{variant}: {record['error']}", flush=True)
    finally:
        with (output / f"{variant}.json").open("x", encoding="utf-8") as file:
            json.dump(record, file, indent=2, ensure_ascii=False)
    return record["status"] == "completed"


def run(images, variant, *, mmap):
    photos = [(image, hash_file(image)) for image in images]
    if len(photos) != 2 or photos[0][1] == photos[1][1]:
        raise ValueError("Provide two distinct image contents.")
    config = json.loads(CONFIG.read_bytes())
    timestamp = datetime.now(timezone.utc).strftime("validation-%Y%m%d-%H%M%S-%f")
    output = RESULTS / timestamp
    output.mkdir(parents=True)
    print(output, flush=True)
    for selected in (("trained", "base") if variant == "both" else (variant,)):
        if not inspect_variant(output, selected, photos, config, mmap=mmap):
            return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("trained", "base", "both"), default="both")
    parser.add_argument("--no-mmap", action="store_true", help="Load language weights without demand paging the GGUF.")
    parser.add_argument("images", type=Path, nargs=2)
    args = parser.parse_args()
    raise SystemExit(run(args.images, args.variant, mmap=not args.no_mmap))
