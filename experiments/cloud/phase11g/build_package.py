"""Build new service-only and licensed single-image pilot packages."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from experiments.cloud.phase5_5.build_package import IMAGE_MEMBER, MODULES, ROOT, select_pilot
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC

CLOUD = Path(__file__).resolve().parent
SERVICE_FILES = (
    *MODULES,
    *(f"src/bridge_inspection/vision/{name}.py" for name in ("inspection", "refined", "severity", "remote", "remote_contract")),
    "src/bridge_inspection/timing.py",
    "experiments/cloud/phase5_5/colab_pilot.py",
    "experiments/cloud/phase5_7/qwen_adapter.py",
    *(f"gpu_service/{name}" for name in ("main.py", "runtime.py", "requirements.txt", "Dockerfile", "Dockerfile.dockerignore", "modal_app.py")),
)
PILOT_FILES = (
    "src/bridge_inspection/pipeline.py", "src/bridge_inspection/reporting/inspection.py",
    "src/bridge_inspection/reporting/reasoning.py", "src/bridge_inspection/retrieval/references.py",
    "experiments/cloud/phase11g/pilot.py",
)

def write_member(archive: ZipFile, name: str, data: bytes):
    archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)


def build(root: Path, output: Path):
    config, reference, image = select_pilot(root)
    old = root / "experiments/cloud/phase5_7/results/phase5_7_raw_results.json"
    record = json.loads(old.read_text(encoding="utf-8-sig"))
    if (record["model"], record["revision"], record["image_sha256"]) != (QWEN_SPEC.repo_id, QWEN_SPEC.revision, config["image_sha256"]):
        raise ValueError("The pinned model or pilot image differs from Phase 5.7.")
    config.update(adapter="phase11g-private-qwen", model_repo=QWEN_SPEC.repo_id, model_revision=QWEN_SPEC.revision)
    output.mkdir(parents=True, exist_ok=True)
    service, pilot, labels = (output / name for name in ("phase11g_service.zip", "phase11g_colab_pilot.zip", "phase11g_reference.json"))
    if any(path.exists() for path in (service, pilot, labels)):
        raise FileExistsError("Choose a fresh output directory.")
    for path, files in ((service, SERVICE_FILES), (pilot, SERVICE_FILES + PILOT_FILES)):
        with ZipFile(path, "x", ZIP_DEFLATED) as archive:
            for name in files:
                write_member(archive, name, (root / name).read_bytes())
            if path == pilot:
                write_member(archive, "pilot_config.json", json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8"))
                write_member(archive, IMAGE_MEMBER, image)
    with labels.open("x", encoding="utf-8") as stream:
        json.dump(reference, stream, indent=2)
    return service, pilot, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    for package in build(ROOT, parser.parse_args().output):
        print(f"{sha256(package.read_bytes()).hexdigest()}  {package}")
