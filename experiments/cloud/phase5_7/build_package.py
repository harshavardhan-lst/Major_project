"""Build separate Phase 5.7 inference and post-inference review ZIP files."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase5_5.build_package import IMAGE_MEMBER, MODULES, ROOT, select_pilot
from experiments.cloud.phase5_7.qwen_adapter import ADAPTER_KEY, MODEL_SPEC
from experiments.cloud.phase5_7.review import REVIEW_FILES, validate_review_inputs

CLOUD = Path(__file__).resolve().parent
BASELINE_EXPORTS = {
    "phase5_5_raw": "phase5_5/results/raw_results.json",
    "phase5_5_evaluation": "phase5_5/results/post_inference_evaluation.json",
    "phase5_6_raw": "phase5_6/results/phase5_6_raw_results.json",
    "phase5_6_comparison": "phase5_6/results/phase5_6_comparison.json",
    "reference": "phase5_6/dist/phase5_6_reference.json",
}


def build(root: Path, output: Path) -> tuple[Path, Path]:
    cloud = root / "experiments" / "cloud"
    config, reference, image = select_pilot(root)
    contents = {key: (cloud / relative).read_bytes() for key, relative in BASELINE_EXPORTS.items()}
    preserved = validate_review_inputs(contents)
    if reference != preserved["reference"]:
        raise ValueError("The verified pilot annotation differs from the saved reference.")
    for phase in ("phase5_5", "phase5_6"):
        package = cloud / phase / "dist" / f"{phase}_pilot.zip"
        if sha256(package.read_bytes()).hexdigest() != preserved[f"{phase}_raw"]["runtime"]["package_sha256"]:
            raise ValueError(f"{phase} package differs from the checksum recorded in its capture.")
        with ZipFile(package) as previous:
            if previous.read(IMAGE_MEMBER) != image or any(
                previous.read(name) != (root / name).read_bytes() for name in MODULES
            ):
                raise ValueError(f"Image or shared vision modules differ from {phase}.")

    config.update(adapter=ADAPTER_KEY, model_repo=MODEL_SPEC.repo_id, model_revision=MODEL_SPEC.revision)
    output.mkdir(parents=True, exist_ok=True)
    pilot = output / "phase5_7_pilot.zip"
    review = output / "phase5_7_review_inputs.zip"
    if pilot.exists() or review.exists():
        raise FileExistsError("Choose a fresh output directory to preserve existing packages.")

    with ZipFile(pilot, "x", compression=ZIP_DEFLATED) as archive:
        for name in MODULES:
            archive.write(root / name, arcname=name)
        for origin in ("phase5_5/colab_pilot.py", "phase5_6/compare_pilots.py", "phase5_7/qwen_adapter.py", "phase5_7/review.py"):
            archive.write(cloud / origin, arcname=Path(origin).name)
        archive.writestr("pilot_config.json", json.dumps(config, ensure_ascii=False, indent=2))
        archive.writestr(IMAGE_MEMBER, image)
    with ZipFile(review, "x", compression=ZIP_DEFLATED) as archive:
        for key, (member, _) in REVIEW_FILES.items():
            archive.writestr(member, contents[key])
    return pilot, review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    args = parser.parse_args()
    for path in build(ROOT, args.output):
        print(path)
