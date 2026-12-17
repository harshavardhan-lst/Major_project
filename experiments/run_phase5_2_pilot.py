"""Supervise the offline Phase 5.2 and Phase 5.3 pilot workers."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile
import time

import psutil

from src.bridge_inspection.vision.models import MODEL_SPECS

IMAGE_ID = "dacl10k_v2_train_2594"
GIB = 2**30
START_FLOOR = 5 * GIB
RUNTIME_FLOOR = GIB
TREE_LIMIT = 8 * GIB
RESULT_PREFIX = "PHASE52_PILOT="
WORKER = r"""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter
import warnings
import psutil

path, variant = Path(sys.argv[1]), sys.argv[2]
result = {"status": "worker_error"}
stage = "image"
with warnings.catch_warnings(record=True) as captured:
    warnings.simplefilter("always")
    try:
        from src.bridge_inspection.vision.images import load_image
        image, original = load_image(path)
        image.info.clear()
        result.update(original_dimensions=original, processed_dimensions=image.size)
        stage = "model loading"
        from src.bridge_inspection.vision.inference import (
            describe_image, identify_damage, identify_damage_decomposed, load_model, torch,
        )
        start = perf_counter()
        processor, model = load_model("256m", local_files_only=True)
        result["loading_seconds"] = perf_counter() - start
        if model.device.type != "cpu" or model.dtype != torch.float32 or model.training:
            raise RuntimeError("Expected CPU float32 evaluation mode.")
        stage = "inference"
        start = perf_counter()
        if variant == "decomposed":
            parsed = asdict(identify_damage_decomposed(processor, model, image))
            result["raw_model_responses"] = {
                answer["damage_type"]: answer["raw_model_response"] for answer in parsed["questions"]
            }
        elif variant == "narrative":
            result["raw_model_response"] = describe_image(processor, model, image)
            parsed = None
        else:
            parsed = asdict(identify_damage(processor, model, image))
            result["raw_model_response"] = parsed["raw_model_response"]
        result.update(status="completed", inference_seconds=perf_counter() - start,
                      structured_result=parsed)
    except Exception as exc:
        result["error"] = f"{stage}: {type(exc).__name__}: {exc}"
    result["warnings"] = list(dict.fromkeys(f"{x.category.__name__}: {x.message}" for x in captured))
result["peak_process_working_set_bytes"] = psutil.Process().memory_info().peak_wset
print("PHASE52_PILOT=" + json.dumps(result), flush=True)
"""


def select_image(manifest: Path) -> Path:
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        paths = [
            row["image_path"] for row in csv.DictReader(file)
            if row["image_id"] == IMAGE_ID
            and row["verification_status"].strip() == "verified"
            and row["evaluation_split"].strip() == "development"
        ]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one verified development row for {IMAGE_ID}.")
    root = Path("data").resolve()
    image = (root / paths[0]).resolve()
    if not image.is_relative_to(root) or not image.is_file():
        raise ValueError("Pilot image is missing or outside data/.")
    return image


def log_row(file, row: dict) -> None:
    file.write(json.dumps(row, ensure_ascii=False) + "\n")
    file.flush()


def stop_workers(processes) -> None:
    for member in reversed(processes):
        try:
            member.terminate()
        except psutil.NoSuchProcess:
            pass
    _, remaining = psutil.wait_procs(processes, timeout=5)
    for member in remaining:
        try:
            member.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(remaining, timeout=5)


def run_trial(variant: str, image: Path, samples) -> dict:
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    with TemporaryFile(mode="w+b") as stdout, TemporaryFile(mode="w+b") as stderr:
        available = psutil.virtual_memory().available
        result = dict(type="trial", variant=variant, available_before_bytes=available)
        if available < START_FLOOR:
            return result | {"status": "blocked_before_inference"}
        print(f"Starting {variant} with {available / GIB:.3f} GiB available.", flush=True)
        peak, minimum, stop = 0, available, None
        worker = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", "-c", WORKER, str(image), variant],
            stdout=stdout, stderr=stderr, env=env,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
        )
        tree = []
        start = time.perf_counter()
        try:
            root = psutil.Process(worker.pid)
            while worker.poll() is None:
                try:
                    tree = [root, *root.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                working_set = 0
                for member in tree:
                    try:
                        working_set += member.memory_info().rss
                    except psutil.NoSuchProcess:
                        continue
                physical = psutil.virtual_memory().available
                peak, minimum = max(peak, working_set), min(minimum, physical)
                sample = dict(variant=variant, elapsed_seconds=round(time.perf_counter() - start, 3),
                              available_bytes=physical, worker_tree_working_set_bytes=working_set)
                if physical < RUNTIME_FLOOR or working_set >= TREE_LIMIT:
                    stop = {"status": "stopped_for_memory", "memory_stop": sample}
                log_row(samples, sample)
                if stop:
                    break
                time.sleep(0.2)
        except KeyboardInterrupt:
            stop = {"status": "interrupted_by_operator"}
        except psutil.NoSuchProcess:
            pass
        finally:
            if stop or worker.poll() is None:
                try:
                    current_root = psutil.Process(worker.pid)
                    tree = [current_root, *current_root.children(recursive=True)]
                except psutil.NoSuchProcess:
                    pass
                stop_workers(tree)
            worker.wait()
        stdout.seek(0)
        stderr.seek(0)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
    payload = next((line[len(RESULT_PREFIX):] for line in out.splitlines() if line.startswith(RESULT_PREFIX)), None)
    result.update(json.loads(payload) if payload else {"status": "worker_error"})
    if stop:
        result.update(stop)
    elif worker.returncode:
        result["status"] = "worker_error"
    return result | dict(exit_code=worker.returncode, stderr=err, minimum_sampled_available_bytes=minimum,
                         peak_sampled_tree_working_set_bytes=peak)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--decomposed", action="store_true", help="Run the single Phase 5.3 trial.")
    parser.add_argument("--windows-available", type=int)
    parser.add_argument("--windows-committed", type=int)
    parser.add_argument("--windows-commit-limit", type=int)
    args = parser.parse_args()

    manifest = Path("data/dataset/annotations.csv")
    image = select_image(manifest)
    spec = MODEL_SPECS["256m"]
    cache = (Path(".cache/huggingface/hub") / ("models--" + spec.repo_id.replace("/", "--"))
             / "snapshots" / spec.revision)
    if not (cache / "model.safetensors").is_file():
        parser.error(f"The cached checkpoint is missing: {cache}")
    available = psutil.virtual_memory().available
    print(f"Preflight: {available / GIB:.3f} GiB available; 5 GiB required.")
    if args.windows_committed is not None and args.windows_commit_limit is not None:
        print(f"Windows commit: {args.windows_committed / GIB:.3f}/{args.windows_commit_limit / GIB:.3f} GiB.")
    if args.preflight_only:
        print("Pilot row and cached weights found. No worker started.")
        return 0 if available >= START_FLOOR else 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    phase = "phase5_3" if args.decomposed else "phase5_2"
    variants = ("decomposed",) if args.decomposed else ("narrative", "structured")
    base = Path("experiments") / f"{phase}_pilot_{stamp}"
    raw_path = base.with_name(base.name + "_raw.jsonl")
    memory_path = base.with_name(base.name + "_memory.jsonl")
    print(f"Raw results: {raw_path}\nMemory samples: {memory_path}", flush=True)
    with raw_path.open("x", encoding="utf-8") as raw, memory_path.open("x", encoding="utf-8") as samples:
        log_row(raw, dict(type="run", image_id=IMAGE_ID, model=spec.repo_id, revision=spec.revision,
                          manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                          recorded_at=datetime.now().astimezone().isoformat(),
                          windows_available_bytes=args.windows_available, windows_committed_bytes=args.windows_committed,
                          windows_commit_limit_bytes=args.windows_commit_limit,
                          start_minimum_bytes=START_FLOOR, system_floor_bytes=RUNTIME_FLOOR,
                          tree_limit_bytes=TREE_LIMIT, sampling_interval_seconds=0.2))
        completed = 0
        for variant in variants:
            result = run_trial(variant, image, samples)
            log_row(raw, result)
            os.fsync(raw.fileno())
            print(f"{variant}: {result['status']}", flush=True)
            if result["status"] != "completed":
                break
            completed += 1
            if variant == "narrative":
                time.sleep(1)
        log_row(raw, dict(type="summary", completed_trials=completed, planned_trials=len(variants)))
    return 0 if completed == len(variants) else 2


if __name__ == "__main__":
    raise SystemExit(main())
