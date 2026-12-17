"""Package full training, evaluation and adapter inference with the verified smoke result."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase11g.build_package import write_member
from experiments.cloud.phase12a.build_package import ROOT, FILES
from experiments.cloud.phase12a.model_io import CONFIG
from experiments.cloud.phase12a.prepare import digest, read_json

CLOUD = Path(__file__).resolve().parent
INTEGRATION = (
    "experiments/cloud/phase12b/hosted.py", "experiments/cloud/phase12b/review.py",
    "src/bridge_inspection/pipeline.py", "src/bridge_inspection/timing.py", "src/bridge_inspection/retrieval/references.py",
    *(f"src/bridge_inspection/vision/{name}.py" for name in ("models", "inspection", "severity", "severity_attributes", "target_assessment")),
    *(f"src/bridge_inspection/reporting/{name}.py" for name in ("inspection", "reasoning", "comparison")),
)


def build(dataset, smoke, out):
    manifest = dataset / "split_manifest.json"
    proof = read_json(smoke)
    if (proof.get("mode") != "smoke" or proof.get("status") != "passed" or not proof.get("adapter_parameter_updated")
            or proof.get("config") != read_json(CONFIG) or proof.get("manifest_sha256") != digest(manifest.read_bytes())):
        raise ValueError("The smoke report must match the unchanged training configuration and split manifest.")
    out.mkdir(parents=True, exist_ok=True)
    package, checksums = out / "phase12b_colab.zip", out / "SHA256SUMS.txt"
    if package.exists() or checksums.exists():
        raise FileExistsError("Choose a fresh output directory.")
    with ZipFile(package, "x", ZIP_DEFLATED) as zipped:
        for name in FILES + INTEGRATION:
            write_member(zipped, name, (ROOT / name).read_bytes())
        for name in ("split_manifest.json", "class_distribution.json"):
            write_member(zipped, f"dataset/{name}", (dataset / name).read_bytes())
        write_member(zipped, "verified_smoke.json", smoke.read_bytes())
    with checksums.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{digest(package.read_bytes())}  {package.name}\n")
    return package, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/phase12a")
    parser.add_argument("--smoke", type=Path, default=ROOT / "experiments/cloud/phase12a/results/colab_smoke_training_results.json")
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    args = parser.parse_args()
    package, checksums = build(args.dataset, args.smoke, args.output)
    print(f"{package} ({package.stat().st_size:,} bytes)")
    print(checksums.read_text(encoding="ascii"), end="")
