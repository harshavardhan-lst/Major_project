"""Verify preserved baselines and package only the reviewed development images."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase5_5.build_package import LICENSE, MODULES, ROOT, SOURCE
from experiments.cloud.phase5_7.review import compare_three
from experiments.cloud.phase5_8.batch import digest, json_bytes, save_new
from src.bridge_inspection.dataset.validate import resolve_image_path, validate_manifest

CLOUD = Path(__file__).resolve().parent
KEEP = {
    "phase5_5": ("raw_results.json", "post_inference_evaluation.json"),
    "phase5_6": ("phase5_6_raw_results.json", "phase5_6_comparison.json"),
    "phase5_7": ("phase5_7_raw_results.json", "phase5_7_comparison.json"),
}
CLOUD_MODULES = (
    "phase5_5/colab_pilot.py", "phase5_7/qwen_adapter.py", "phase5_8/batch.py", "phase5_8/evaluate.py",
)


def validate_previous(cloud: Path) -> dict:
    paths = {f"{phase}/results/{name}": cloud / phase / "results" / name
             for phase, names in KEEP.items() for name in names}
    for phase in KEEP:
        for name in ((f"{phase}_pilot.zip",) if phase != "phase5_7" else ("phase5_7_pilot.zip", "phase5_7_review_inputs.zip")):
            paths[f"{phase}/dist/{name}"] = cloud / phase / "dist" / name
    hashes = {name: digest(path.read_bytes()) for name, path in paths.items()}
    for phase, filenames in KEEP.items():
        raw = json.loads(paths[f"{phase}/results/{filenames[0]}"].read_bytes())
        if raw["runtime"]["package_sha256"] != hashes[f"{phase}/dist/{phase}_pilot.zip"]:
            raise ValueError(f"The {phase} capture does not match its original inference ZIP.")
    review_zip = paths["phase5_7/dist/phase5_7_review_inputs.zip"].read_bytes()
    from experiments.cloud.phase5_7.review import REVIEW_FILES, read_review_bundle
    reviewed = read_review_bundle(review_zip)
    for key, (name, _) in REVIEW_FILES.items():
        location = f"{name.split('/')[0]}/results/{name.split('/')[-1]}" if key != "reference" else None
        if location is not None and hashes[location] != digest(reviewed[key]):
            raise ValueError(f"Preserved result differs from the validated review bundle: {key}.")
    with TemporaryDirectory() as folder:
        copy = Path(folder) / "phase5_7_raw_results.json"
        copy.write_bytes(paths["phase5_7/results/phase5_7_raw_results.json"].read_bytes())
        replay = compare_three(copy, review_zip)
        saved = paths["phase5_7/results/phase5_7_comparison.json"]
        if json.loads(replay.read_bytes()) != json.loads(saved.read_bytes()):
            raise ValueError("Phase 5.7 comparison does not reproduce from the saved raw capture.")
    return hashes


def select_cases(root: Path) -> tuple[dict, dict, dict]:
    data = root / "data"
    manifest = data / "dataset" / "annotations.csv"
    manifest_bytes = manifest.read_bytes()
    report = validate_manifest(manifest, data)
    if report.errors:
        raise ValueError("Dataset validation errors: " + "; ".join(report.errors))
    rows = list(csv.DictReader(manifest_bytes.decode("utf-8-sig").splitlines(keepends=True)))
    verified = [row for row in rows if (row["verification_status"], row["evaluation_split"]) == ("verified", "development")]
    if len(verified) != 9:
        raise ValueError(f"Expected nine verified development rows, found {len(verified)}.")
    provenance_file = data / "dataset/raw/dacl10k/phase4_1_provenance.json"
    provenance = {row["image_id"]: row for row in json.loads(provenance_file.read_bytes())["entries"]}
    cases, images, references = {}, {}, {}
    for index, row in enumerate(sorted(verified, key=lambda item: item["image_id"]), 1):
        case = f"image_{index:03}"
        source = provenance[row["image_id"]]
        if (row["source_url"], row["image_path"], row["license_or_permission"], source["official_source"]) != (
            source["url"], source["local_path"], LICENSE, SOURCE,
        ) or source["license"] != LICENSE:
            raise ValueError(f"Source or permission mismatch for {row['image_id']}.")
        image = resolve_image_path(row["image_path"], data).read_bytes()
        if digest(image) != source["sha256"]:
            raise ValueError(f"Image bytes differ from provenance for {row['image_id']}.")
        cases[case] = source["sha256"]
        images[f"images/{case}.jpg"] = image
        references[case] = {
            key: row[key] for key in (
                "image_id", "bridge_component", "damage_location", "visual_evidence_description",
                "image_quality", "verification_status", "evaluation_split", "source_url",
            )
        } | {"image_sha256": source["sha256"],
             "damage_types": [label.strip() for label in row["visible_damage_types"].split("|")]}
    if manifest.read_bytes() != manifest_bytes:
        raise ValueError("Annotation manifest changed during packaging.")
    config = {"cases": cases, "attribution": {
        "dataset": "dacl10k v2", "creators": ["Johannes Flotzinger", "Philipp J. Rösch", "Thomas Braml"],
        "official_source": SOURCE, "paper": "https://arxiv.org/abs/2309.00460",
        "license": LICENSE, "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
        "image_changes": "Original bytes with neutral filenames.",
    }}
    return config, images, {"references": references, "manifest_sha256": digest(manifest_bytes)}


def build(root: Path, output: Path) -> tuple[Path, Path, Path]:
    cloud = root / "experiments/cloud"
    previous = validate_previous(cloud)
    config, images, references = select_cases(root)
    output.mkdir(parents=True, exist_ok=True)
    package, review, checksums = (output / name for name in (
        "phase5_8_inference.zip", "phase5_8_references.zip", "phase5_8_baseline_checksums.json",
    ))
    if any(path.exists() for path in (package, review, checksums)):
        raise FileExistsError("Choose a fresh output directory.")
    with ZipFile(package, "x", compression=ZIP_DEFLATED) as archive:
        for name in MODULES:
            archive.write(root / name, arcname=name)
        for name in CLOUD_MODULES:
            archive.write(cloud / name, arcname=Path(name).name)
        archive.writestr("batch_config.json", json_bytes(config))
        for name, image in images.items():
            archive.writestr(name, image)
    package_sha = digest(package.read_bytes())
    references_bytes = json_bytes(references | {"inference_package_sha256": package_sha})
    with ZipFile(review, "x", compression=ZIP_DEFLATED) as archive:
        archive.writestr("references.json", references_bytes)
        archive.writestr("checksums.json", json_bytes({"references.json": digest(references_bytes)}))
    save_new(checksums, {"historical_sha256": previous, "inference_zip_sha256": package_sha,
                         "references_zip_sha256": digest(review.read_bytes())})
    return package, review, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    args = parser.parse_args()
    for artifact in build(ROOT, args.output):
        print(artifact)
