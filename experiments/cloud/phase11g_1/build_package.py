"""Package the approved development images with attribution and separate references."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase5_5.build_package import ROOT, select_pilot
from experiments.cloud.phase11g.build_package import SERVICE_FILES, PILOT_FILES, write_member
from experiments.cloud.phase11g_1.pilot import IMAGE_IDS, image_members
from src.bridge_inspection.vision.refined import CONTRACT
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC

CLOUD = Path(__file__).resolve().parent
FILES = tuple(name for name in SERVICE_FILES + PILOT_FILES if not name.startswith(("gpu_service/Dockerfile", "gpu_service/modal_app"))) + (
    "experiments/cloud/phase11g_1/pilot.py",
)


def build(root: Path, output: Path):
    images, refs, jpeg_bytes = [], [], []
    for image_id, member in zip(IMAGE_IDS, image_members(), strict=True):
        config, reference, image = select_pilot(root, image_id)
        images.append({key: config[key] for key in ("image_id", "image_sha256", "attribution")} | {"image_path": member})
        refs.append(reference)
        jpeg_bytes.append(image)
    if len({row["image_sha256"] for row in images}) != len(images) or len({row["manifest_sha256"] for row in refs}) != 1:
        raise ValueError("Pilot images must be distinct and references must come from the same manifest.")
    baseline = json.loads((root / "experiments/cloud/phase5_7/results/phase5_7_raw_results.json").read_text(encoding="utf-8-sig"))
    if (baseline["model"], baseline["revision"], baseline["image_sha256"]) != (*QWEN_SPEC, images[0]["image_sha256"]):
        raise ValueError("The original pilot image or pinned model differs from the historical capture.")
    output.mkdir(parents=True, exist_ok=True)
    package, reference, checksums = (output / name for name in (
        "phase11g_1_colab_pilot.zip", "phase11g_1_reference.json", "SHA256SUMS.txt",
    ))
    if any(path.exists() for path in (package, reference, checksums)):
        raise FileExistsError("Use a fresh output directory to preserve existing artifacts.")
    metadata = {"contract": CONTRACT, "model": QWEN_SPEC._asdict(), "precision": "float16", "images": images}
    with ZipFile(package, "x", ZIP_DEFLATED) as archive:
        for name in FILES:
            write_member(archive, name, (root / name).read_bytes())
        write_member(archive, "pilot_config.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
        for row, image in zip(images, jpeg_bytes, strict=True):
            write_member(archive, row["image_path"], image)
    with reference.open("x", encoding="utf-8") as stream:
        json.dump({"contract": CONTRACT, "images": refs}, stream, indent=2)
    with checksums.open("x", encoding="ascii", newline="\n") as stream:
        for path in (package, reference):
            stream.write(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    return package, reference, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    package, reference, checksums = build(ROOT, parser.parse_args().output)
    print(checksums.read_text(encoding="ascii"), end="")
    print(f"Package: {package} ({package.stat().st_size:,} bytes)\nLocal reference: {reference}")
