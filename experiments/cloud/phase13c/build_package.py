"""Build the source-only Phase 13C Colab retest package."""

from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase11g.build_package import write_member
from experiments.cloud.phase12a.build_package import FILES, ROOT
from experiments.cloud.phase12a.prepare import digest
from experiments.cloud.phase12b.build_package import INTEGRATION

SOURCES = tuple(
    name for name in FILES + INTEGRATION
    if name not in {"experiments/cloud/phase12a/evaluate.py", "experiments/cloud/phase12b/review.py"}
) + (
    "experiments/cloud/phase13c/retest.py",
    "gpu_service/lora.py",
    "src/bridge_inspection/vision/remote_contract.py",
)


def build(output, *, filename="phase13c_colab.zip"):
    output.mkdir(parents=True, exist_ok=True)
    archive = output / filename
    checksum = output / "SHA256SUMS.txt"
    if archive.exists() or checksum.exists():
        raise FileExistsError("Choose a fresh output directory.")
    with ZipFile(archive, "x", ZIP_DEFLATED) as zipped:
        for name in SOURCES:
            write_member(zipped, name, (ROOT / name).read_bytes())
    with checksum.open("x", encoding="ascii", newline="\n") as stream:
        stream.write(f"{digest(archive.read_bytes())}  {archive.name}\n")
    return archive, checksum


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("dist"))
    parser.add_argument("--phase13d", action="store_true", help="Name the current source bundle phase13d_colab.zip.")
    args = parser.parse_args()
    package, checksums = build(args.output, filename="phase13d_colab.zip" if args.phase13d else "phase13c_colab.zip")
    print(f"{package} ({package.stat().st_size:,} bytes)")
    print(checksums.read_text(encoding="ascii"), end="")
