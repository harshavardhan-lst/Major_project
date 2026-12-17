"""Build the 500M Colab package and optionally preserve validated 256M exports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase5_5.build_package import CLOUD as BASELINE_CLOUD
from experiments.cloud.phase5_5.build_package import IMAGE_MEMBER, MODULES, ROOT, select_pilot
from experiments.cloud.phase5_6.compare_pilots import validate_baseline
from src.bridge_inspection.vision.models import MODEL_SPECS

CLOUD = Path(__file__).resolve().parent
BASELINE_EXPORTS = ("raw_results.json", "post_inference_evaluation.json")
BASELINE_PACKAGE = BASELINE_CLOUD / "dist" / "phase5_5_pilot.zip"


def preserve_baseline(source: Path, destination: Path, reference: dict, package: Path) -> None:
    raw, evaluation = ((source / name).read_bytes() for name in BASELINE_EXPORTS)
    capture = json.loads(raw)
    validate_baseline(capture, json.loads(evaluation), reference)
    if sha256(package.read_bytes()).hexdigest() != capture["runtime"]["package_sha256"]:
        raise ValueError("The Phase 5.5 ZIP does not match the captured package checksum.")

    destination.mkdir(parents=True, exist_ok=True)
    paths = [destination / name for name in BASELINE_EXPORTS]
    if any(path.exists() and path.read_bytes() != contents for path, contents in zip(paths, (raw, evaluation))):
        raise FileExistsError("Preserved baseline differs from the supplied exports.")
    for path, contents in zip(paths, (raw, evaluation)):
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(contents)


def build(root: Path, output: Path, baseline_package: Path = BASELINE_PACKAGE) -> tuple[Path, Path]:
    config, reference, image = select_pilot(root)
    with ZipFile(baseline_package) as previous:
        if previous.read(IMAGE_MEMBER) != image or any(
            previous.read(name) != (root / name).read_bytes() for name in MODULES
        ):
            raise ValueError("The image or shared inference modules differ from the 256M baseline package.")
    model = MODEL_SPECS["500m"]
    config.update(adapter="smolvlm-500m", model_repo=model.repo_id, model_revision=model.revision)
    output.mkdir(parents=True, exist_ok=True)
    package = output / "phase5_6_pilot.zip"
    reference_file = output / "phase5_6_reference.json"
    if package.exists() or reference_file.exists():
        raise FileExistsError("Choose a new output directory to preserve existing packages.")

    with ZipFile(package, "x", compression=ZIP_DEFLATED) as archive:
        for name in MODULES:
            archive.write(root / name, arcname=name)
        archive.write(BASELINE_CLOUD / "colab_pilot.py", arcname="colab_pilot.py")
        archive.write(CLOUD / "compare_pilots.py", arcname="compare_pilots.py")
        archive.writestr("pilot_config.json", json.dumps(config, indent=2, ensure_ascii=False))
        archive.writestr(IMAGE_MEMBER, image)
    with reference_file.open("x", encoding="utf-8") as stream:
        json.dump(reference, stream, indent=2)
        stream.write("\n")
    return package, reference_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    parser.add_argument("--baseline-exports", type=Path)
    args = parser.parse_args()
    if args.baseline_exports:
        _, reference, _ = select_pilot(ROOT)
        destination = BASELINE_CLOUD / "results"
        preserve_baseline(args.baseline_exports, destination, reference, BASELINE_PACKAGE)
        print(destination)
    for path in build(ROOT, args.output):
        print(path)
