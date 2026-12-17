"""Stage and run one private Phase 13C retest using the official Kaggle CLI."""

from argparse import ArgumentParser
from base64 import b64encode
from csv import DictReader
import json
from pathlib import Path
import re
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

from PIL import Image

from experiments.cloud.phase12a.prepare import digest, read_json
from experiments.cloud.phase13c.build_package import SOURCES, build
from experiments.cloud.phase13c.retest import match_photos
from gpu_service.lora import verify_adapter
from src.bridge_inspection.vision.remote_contract import LORA_OBSERVATION, QWEN_SPEC

CLI = Path.home() / ".bridgeinspect-tools/kaggle/Scripts/kaggle.exe"
ACCELERATOR = "NvidiaTeslaT4"
TIMEOUT_SECONDS = 1800
REPORT = "phase13c_kaggle_reports.json"
ARTIFACT_ROOT = Path.home() / ".bridgeinspect-private/phase13c-kaggle"
PREFLIGHT_SOURCE = Path(__file__).with_name("kaggle_gpu_preflight.py")
GPU_IMAGE = re.compile(r"gcr\.io/kaggle-gpu-images/python@sha256:[0-9a-f]{64}")
DATASET_PENDING = {"not_yet_persisted", "blobs_received", "blobs_decompressed", "blobs_copied_to_sds",
                   "individual_blobs_compressed", "reprocessing"}

NOTEBOOK_RUN = '''from base64 import b64decode
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import shutil
import subprocess
import sys

if sys.version_info < (3, 11):
    raise RuntimeError("Phase 13C needs Python 3.11 or later.")
owner, slug = DATASET.split("/")
base = Path("/kaggle/input")
matches = {p.resolve() for p in (base / "datasets" / owner / slug, base / owner / slug, base / slug) if p.is_dir()}
if len(matches) != 1:
    raise RuntimeError("The selected private dataset is missing or has an ambiguous mount.")
inputs = matches.pop()
for name, expected in FILES.items():
    if sha256((inputs / name).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Input checksum mismatch for {name}.")

with TemporaryDirectory(prefix="bridge-phase13c-") as temp:
    work = Path(temp)
    source = work / "source"
    with ZipFile(BytesIO(b64decode((inputs / "source.b64").read_bytes(), validate=True))) as archive:
        if tuple(archive.namelist()) != SOURCES:
            raise ValueError("Unexpected source archive members.")
        archive.extractall(source)
    # Keep the provider's CUDA wheels, and let the dependency resolver fail if incompatible.
    constraints = work / "cuda-constraints.txt"
    constraints.write_text("".join(f"{name}=={version(name)}\\n" for name in ("torch", "torchvision")))
    verify_t4 = ("import torch\\n"
                 "if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):\\n"
                 "    raise RuntimeError('The requested Kaggle T4 GPU was not assigned.')")
    subprocess.run([sys.executable, "-c", verify_t4], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "-c", str(constraints),
                    "-r", str(source / "experiments/cloud/phase12a/requirements_colab.txt"), "pydantic==2.14.4"],
                   check=True)
    training = work / "training"
    adapter = training / ADAPTER_DIRECTORY
    adapter.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(inputs / name, adapter / name)
    shutil.copyfile(inputs / "training_results.json", training / "training_results.json")
    subprocess.run([sys.executable, "-u", "-m", "experiments.cloud.phase13c.retest",
                    "--training-dir", str(training), "--cache", str(work / "model-cache"),
                    "--output", "/kaggle/working/" + REPORT, "--original-export", str(inputs / "baseline.json"),
                    "--original-export-sha256", BASELINE_SHA256, *(str(inputs / name) for name in PHOTOS)],
                   cwd=source, check=True)
'''


def write_json(path, document):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")


def stage(owner, training_dir, baseline, photos):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", owner):
        raise ValueError("Use your Kaggle account slug in lowercase.")
    _, adapter, checksum = verify_adapter(training_dir)
    ordered, baseline_sha256 = match_photos(baseline, photos, checksum)
    reports = read_json(baseline)["reports"]
    keys = ("run_kind", "model", "adapter_sha256", "image_sha256")
    manifest = {"reports": [{key: report[key] for key in keys} for report in reports]}
    training = read_json(training_dir / "training_results.json")
    proof = {key: training[key] for key in ("status", "mode", "config", "best_adapter")}
    proof["epochs"] = [{key: row[key] for key in ("epoch", "validation_loss", "adapter", "adapter_sha256")}
                       for row in training["epochs"]]

    slug = f"bridgeinspect-phase13c-{uuid4().hex[:10]}"
    path = ARTIFACT_ROOT / slug
    data, kernel = path / "dataset", path / "notebook"
    data.mkdir(parents=True)
    kernel.mkdir()
    with TemporaryDirectory() as temp:
        archive, _ = build(Path(temp))
        (data / "source.b64").write_bytes(b64encode(archive.read_bytes()))
    write_json(data / "baseline.json", manifest)
    write_json(data / "training_results.json", proof)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        copyfile(adapter / name, data / name)
    photo_names = []
    for i, source in enumerate(ordered, 1):
        with Image.open(source) as photo:
            extension = ".png" if photo.format == "PNG" else ".jpg"
        name = f"retest-photo-{i}{extension}"
        copyfile(source, data / name)
        photo_names.append(name)
    files = {entry.name: digest(entry.read_bytes()) for entry in data.iterdir()}
    if [files[name] for name in photo_names] != [report["image_sha256"] for report in reports] or files["adapter_model.safetensors"] != checksum:
        raise ValueError("An input changed during staging. Prepare a fresh run.")

    dataset, handle = f"{owner}/{slug}-inputs", f"{owner}/{slug}"
    write_json(data / "dataset-metadata.json", {
        "title": f"{slug}-inputs", "id": dataset, "licenses": [{"name": "other"}],
        "description": "Private, permission-cleared academic retest inputs. Existing source terms apply.",
    })
    write_json(kernel / "kernel-metadata.json", {
        "id": handle, "title": slug, "code_file": "phase13c_kaggle.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": ACCELERATOR, "dataset_sources": [dataset],
        "model_sources": [], "competition_sources": [], "kernel_sources": [],
    })
    settings = {"DATASET": dataset, "FILES": files, "SOURCES": SOURCES, "PHOTOS": photo_names,
                "ADAPTER_DIRECTORY": adapter.name, "BASELINE_SHA256": baseline_sha256, "REPORT": REPORT}
    script = "\n".join(f"{key} = {value!r}" for key, value in settings.items()) + "\n" + NOTEBOOK_RUN
    compile(script, "phase13c_kaggle.ipynb", "exec")
    write_json(kernel / "phase13c_kaggle.ipynb", {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"cell_type": "code", "id": "phase13c", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": script.splitlines(keepends=True)}],
    })
    inventory = {f"{folder.name}/{entry.name}": digest(entry.read_bytes())
                 for folder in (data, kernel) for entry in folder.iterdir()}
    write_json(path / "run.json", {"kernel": handle, "dataset": dataset, "inventory": inventory,
                                 "adapter_sha256": checksum, "baseline_export_sha256": baseline_sha256,
                                 "image_sha256": [article["image_sha256"] for article in reports]})
    print(f"Staged {len(inventory)} files ({sum((path / name).stat().st_size for name in inventory):,} bytes) at {path}")
    return path


def prepare_retry(path, record, gpu_image):
    if not GPU_IMAGE.fullmatch(gpu_image):
        raise ValueError("Use a verified digest from Kaggle's official GPU Python image registry.")
    version = read_json(path / "submission.json")["version"]
    if type(version) is not int or version < 1:
        raise ValueError("The existing Kaggle submission receipt is invalid.")
    notebook = path / "notebook"
    for name in ("kernel-metadata.json", "phase13c_kaggle.ipynb"):
        if digest((notebook / name).read_bytes()) != record["inventory"][f"notebook/{name}"]:
            raise ValueError("The original staged notebook files changed.")
    metadata = read_json(notebook / "kernel-metadata.json")
    if (metadata["id"] != record["kernel"] or metadata["dataset_sources"] != [record["dataset"]]
            or metadata["is_private"] is not True or metadata["enable_gpu"] is not True
            or metadata["machine_shape"] != ACCELERATOR or metadata["code_file"] != "phase13c_kaggle.ipynb"):
        raise ValueError("The original notebook must use the existing private dataset and the approved T4 accelerator.")

    document = read_json(notebook / metadata["code_file"])
    preflight = PREFLIGHT_SOURCE.read_text(encoding="utf-8")
    compile(preflight, PREFLIGHT_SOURCE.name, "exec")
    document["cells"].insert(0, {
        "cell_type": "code", "id": "kaggle-t4-preflight", "metadata": {}, "execution_count": None,
        "outputs": [], "source": preflight.splitlines(keepends=True),
    })
    destination = path / f"gpu-recovery-after-v{version}"
    destination.mkdir()
    write_json(destination / "kernel-metadata.json", metadata | {"docker_image": gpu_image})
    write_json(destination / metadata["code_file"], document)
    print(f"Prepared a local notebook update in {destination}. The existing dataset will be reused.")
    return destination


def kaggle(*args, timeout=60):
    process = subprocess.run([str(CLI), *map(str, args)], capture_output=True, text=True, timeout=timeout, cwd=CLI.parent)
    if process.returncode:
        error = process.stderr + process.stdout
        if "Authentication required" in error:
            raise RuntimeError("Kaggle needs browser sign-in. Run the official CLI auth login command.")
        cause = next((code for code in ("401", "403", "404", "429") if re.search(rf"\b{code}\b", error)), None)
        raise RuntimeError(f"Kaggle {' '.join(args[:2])} failed" + (f" (HTTP {cause})." if cause else ". Check the CLI locally."))
    return process.stdout.strip()


def quota():
    rows = list(DictReader(kaggle("quota", "--csv").splitlines()))
    gpu = next((row for row in rows if row.get("resource") == "GPU"), None)
    if not gpu or not re.fullmatch(r"\d+(?:\.\d+)?h", gpu.get("remaining", "")):
        raise RuntimeError("Kaggle did not report authenticated GPU quota. Check browser sign-in and account settings.")
    refresh = gpu.get("refreshAt") or gpu.get("refresh_at") or "not reported"
    print(f"GPU remaining: {gpu['remaining']}; quota refresh (UTC): {refresh}.")
    return float(gpu["remaining"][:-1])


def wait_for_status(kind, handle, completed, pending, seconds):
    deadline, previous = monotonic() + seconds, None
    while monotonic() < deadline:
        raw = kaggle(kind, "status", handle)
        if kind == "kernels":
            match = re.search(r'has status "(?:[\w]+\.)?(\w+)"', raw, re.I)
            state = match[1].lower() if match else "unknown"
        else:
            state = raw.casefold().rsplit(".", 1)[-1].strip()
        if state != previous:
            print(f"Kaggle {kind}: {state}.", flush=True)
            previous = state
        if state == completed:
            return
        if state not in pending:
            raise RuntimeError(f"Kaggle {kind} stopped in state {state}. Inspect the run in Kaggle.")
        sleep(15)
    raise TimeoutError(f"Kaggle {kind} is still pending. Resume monitoring without resubmitting.")


def collect(path, record, *, version=None):
    receipt = path / "submission.json"
    target = record["kernel"]
    output = path / "results"
    if version is not None:
        output = output / f"v{version}"
    elif receipt.is_file():
        version = read_json(receipt)["version"]
    if version is not None:
        if type(version) is not int or version < 1:
            raise ValueError("Invalid Kaggle notebook version.")
        target = f"{target}/{version}"
    wait_for_status("kernels", target, "complete", {"queued", "running"}, TIMEOUT_SECONDS + 900)
    output.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", target, "-p", output, "--file-pattern", f"^{re.escape(REPORT)}$", timeout=180)
    captured = output / REPORT
    document = read_json(captured)
    reports = document.get("reports", [])
    if (document.get("status") != "completed" or document.get("observation_contract") != LORA_OBSERVATION
            or document.get("precision") != "float16" or document.get("baseline_export_sha256") != record["baseline_export_sha256"]
            or [report.get("image_sha256") for report in reports] != record["image_sha256"]
            or any(report.get("run_kind") != "model" or report.get("adapter_sha256") != record["adapter_sha256"]
                   or report.get("model") != {"name": QWEN_SPEC.repo_id, "revision": QWEN_SPEC.revision}
                   for report in reports)):
        raise ValueError("Downloaded output failed the two-photo, model, or adapter provenance checks.")
    print(f"Verified Kaggle result: {captured}")


def submit(path, record, approved):
    if not approved:
        raise ValueError("Confirm the private artifact transfer and free T4 execution before using --approved.")
    if (path / "kernel-requested").exists():
        raise ValueError("A submission was already attempted. Use collect or check the private notebook in Kaggle.")
    present = {f"{folder}/{entry.name}" for folder in ("dataset", "notebook") for entry in (path / folder).iterdir()}
    if present != record["inventory"].keys() or any(
        not (path / name).is_file() or (path / name).is_symlink() or digest((path / name).read_bytes()) != checksum
        for name, checksum in record["inventory"].items()
    ):
        raise ValueError("Staged files changed. Prepare a fresh run.")
    dataset = read_json(path / "dataset/dataset-metadata.json")
    metadata = read_json(path / "notebook/kernel-metadata.json")
    if (dataset.get("id") != record["dataset"] or metadata.get("id") != record["kernel"]
            or metadata.get("is_private") is not True or metadata.get("enable_gpu") is not True
            or metadata.get("machine_shape") != ACCELERATOR or metadata.get("dataset_sources") != [record["dataset"]]):
        raise ValueError("Expected the staged private dataset and T4 notebook settings.")
    if quota() * 3600 < TIMEOUT_SECONDS:
        raise RuntimeError("Remaining free GPU quota is below this notebook's maximum run time.")
    if not (path / "dataset-requested").exists():
        (path / "dataset-requested").touch(exist_ok=False)
        kaggle("datasets", "create", "-p", path / "dataset", "--keep-tabular", timeout=300)
    wait_for_status("datasets", record["dataset"], "ready", DATASET_PENDING, 600)
    (path / "kernel-requested").touch(exist_ok=False)
    result = kaggle("kernels", "push", "-p", path / "notebook", "--accelerator", ACCELERATOR,
                    "--timeout", TIMEOUT_SECONDS, timeout=180)
    confirmation = re.search(r"\bKernel version(?: (\d+))? successfully pushed\b", result)
    if not confirmation:
        raise RuntimeError("Kaggle did not confirm submission. Check the private notebook before attempting another run.")
    if confirmation[1]:
        write_json(path / "submission.json", {"version": int(confirmation[1])})
    collect(path, record)


def main():
    parser = ArgumentParser(description=__doc__)
    parsers = parser.add_subparsers(dest="action", required=True)
    parsers.add_parser("preflight")
    prepare = parsers.add_parser("stage")
    prepare.add_argument("--owner", required=True)
    prepare.add_argument("--training-dir", type=Path, required=True)
    prepare.add_argument("--baseline", type=Path, required=True)
    prepare.add_argument("photos", type=Path, nargs=2)
    for action in ("submit", "collect", "prepare-retry"):
        command = parsers.add_parser(action)
        command.add_argument("stage", type=Path)
        if action == "submit":
            command.add_argument("--approved", action="store_true")
        elif action == "collect":
            command.add_argument("--version", type=int)
        else:
            command.add_argument("--gpu-image", required=True)
    args = parser.parse_args()
    try:
        if args.action == "preflight":
            quota()
        elif args.action == "stage":
            stage(args.owner, args.training_dir, args.baseline, args.photos)
        else:
            path = args.stage.resolve()
            if path.parent != ARTIFACT_ROOT.resolve():
                raise ValueError("Use the run directory created by stage.")
            record = read_json(path / "run.json")
            if args.action == "submit":
                submit(path, record, args.approved)
            elif args.action == "prepare-retry":
                prepare_retry(path, record, args.gpu_image)
            else:
                collect(path, record, version=args.version)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
