"""Package pinned manifests, runnable code and the 20 smoke-test JPEGs."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase11g.build_package import write_member
from .model_io import CONFIG
from .prepare import digest, read_json
from .smoke import smoke_rows

ROOT = Path(__file__).resolve().parents[3]
PHASE = Path(__file__).resolve().parent
FILES = (
    *(f"experiments/cloud/phase12a/{name}.py" for name in ("conversion", "prepare", "model_io", "smoke", "evaluate")),
    "experiments/cloud/phase12a/training_config.json", "experiments/cloud/phase12a/requirements_colab.txt",
    "experiments/cloud/phase11g_3/assessment.py", "src/bridge_inspection/dataset/validate.py",
    *(f"src/bridge_inspection/vision/{name}.py" for name in ("decomposed", "refined", "structured", "images")),
)


def build(dataset, output):
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "phase12a_colab_smoke.zip"
    checksums = output / "SHA256SUMS.txt"
    if archive.exists() or checksums.exists():
        raise FileExistsError("Choose a fresh output directory.")
    rows = read_json(dataset / "split_manifest.json")["rows"]
    config = read_json(CONFIG)
    samples = smoke_rows(rows, "train", config["smoke_images"]) + smoke_rows(rows, "validation", config["smoke_validation_images"])
    selected = {row["image_id"] for row in samples}
    images = {}
    for row in rows:
        if row["image_id"] in selected:
            image = (dataset / row["image_path"]).read_bytes()
            if digest(image) != row["sha256"]:
                raise ValueError("Smoke image must match the split manifest.")
            images[f"dataset/{row['image_path']}"] = image
    with ZipFile(archive, "x", ZIP_DEFLATED) as zipped:
        for member in FILES:
            write_member(zipped, member, (ROOT / member).read_bytes())
        for member in ("split_manifest.json", "class_distribution.json"):
            write_member(zipped, f"dataset/{member}", (dataset / member).read_bytes())
        for member, image in images.items():
            write_member(zipped, member, image)
    with checksums.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{digest(archive.read_bytes())}  {archive.name}\n")
    return archive, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/phase12a")
    parser.add_argument("--output", type=Path, default=PHASE / "dist")
    args = parser.parse_args()
    package, sums = build(args.dataset, args.output)
    print(package, package.stat().st_size, "bytes")
    print(sums.read_text(encoding="ascii"), end="")
