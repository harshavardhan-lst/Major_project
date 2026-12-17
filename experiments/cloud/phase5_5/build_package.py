"""Create the one-image Colab payload and a separate reference file."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from src.bridge_inspection.vision.models import MODEL_SPECS

ROOT = Path(__file__).resolve().parents[3]
CLOUD = Path(__file__).resolve().parent
IMAGE_ID = "dacl10k_v2_train_2594"
IMAGE_MEMBER = "pilot/input.jpg"
LICENSE = "CC BY-NC 4.0 (dataset authors)"
SOURCE = "https://github.com/phiyodr/dacl10k-toolkit"
MODULES = (
    "src/bridge_inspection/dataset/validate.py",
    *(f"src/bridge_inspection/vision/{name}.py" for name in
      ("decomposed", "images", "inference", "models", "structured")),
)


def select_pilot(root: Path, image_id: str = IMAGE_ID):
    data = root / "data"
    manifest = data / "dataset" / "annotations.csv"
    raw_manifest = manifest.read_bytes()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["image_id"] == image_id]
    if len(rows) != 1 or (rows[0]["verification_status"], rows[0]["evaluation_split"]) != ("verified", "development"):
        raise ValueError("The pilot must be a single verified development row.")
    row = rows[0]
    if row["license_or_permission"] != LICENSE:
        raise ValueError("Pilot license differs from the verified non-commercial terms.")
    provenance = data / "dataset" / "raw" / "dacl10k" / "phase4_1_provenance.json"
    entries = json.loads(provenance.read_text(encoding="utf-8"))["entries"]
    records = [entry for entry in entries if entry["image_id"] == image_id]
    if len(records) != 1:
        raise ValueError("Missing or duplicate pilot provenance.")
    record = records[0]
    path = (data / row["image_path"]).resolve()
    if (
        not path.is_relative_to((data / "dataset" / "images" / "dacl10k").resolve())
        or row["image_path"] != record["local_path"]
        or row["source_url"] != record["url"]
        or record["license"] != LICENSE
        or record["official_source"] != SOURCE
    ):
        raise ValueError("Pilot path or provenance differs from the verified source.")
    image = path.read_bytes()
    digest = sha256(image).hexdigest()
    if digest != record["sha256"] or sha256(manifest.read_bytes()).digest() != sha256(raw_manifest).digest():
        raise ValueError("Pilot bytes or manifest changed during packaging.")
    model = MODEL_SPECS["256m"]
    config = {
        "image_id": image_id,
        "image_path": IMAGE_MEMBER,
        "image_sha256": digest,
        "adapter": "smolvlm-256m",
        "model_repo": model.repo_id,
        "model_revision": model.revision,
        "attribution": {
            "dataset": "dacl10k v2",
            "creators": ["Johannes Flotzinger", "Philipp J. Rösch", "Thomas Braml"],
            "paper": "https://arxiv.org/abs/2309.00460",
            "official_source": SOURCE,
            "image_source": record["url"],
            "license": LICENSE,
            "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
            "changes_to_image": "None; original JPEG bytes preserved under a neutral filename.",
        },
    }
    reference = {
        "image_id": image_id,
        "image_sha256": digest,
        "manifest_sha256": sha256(raw_manifest).hexdigest(),
        "verification_status": "verified",
        "evaluation_split": "development",
        "damage_types": [label.strip() for label in row["visible_damage_types"].split("|")],
    }
    return config, reference, image


def build(root: Path, output: Path) -> tuple[Path, Path]:
    config, reference, image = select_pilot(root)
    output.mkdir(parents=True, exist_ok=True)
    package_path = output / "phase5_5_pilot.zip"
    reference_path = output / "phase5_5_reference.json"
    if package_path.exists() or reference_path.exists():
        raise FileExistsError("Choose a new output directory to preserve existing packages.")
    with ZipFile(package_path, "x", compression=ZIP_DEFLATED) as archive:
        for name in MODULES:
            archive.write(root / name, arcname=name)
        archive.write(CLOUD / "colab_pilot.py", arcname="colab_pilot.py")
        archive.writestr("pilot_config.json", json.dumps(config, ensure_ascii=False, indent=2))
        archive.writestr(IMAGE_MEMBER, image)
    with reference_path.open("x", encoding="utf-8") as stream:
        json.dump(reference, stream, indent=2)
        stream.write("\n")
    return package_path, reference_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    args = parser.parse_args()
    for path in build(ROOT, args.output):
        print(path)
