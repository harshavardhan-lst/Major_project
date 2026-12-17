"""Build the attributed four-image pilot and two public-domain sanity photos."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.cloud.phase5_5.build_package import MODULES, ROOT, select_pilot
from experiments.cloud.phase11g.build_package import write_member
from .protocol import CONTRACT, IMAGE_IDS, PHOTO_SOURCE, SANITY_PHOTOS, bridge_paths

CLOUD = Path(__file__).resolve().parent
FILES = MODULES + (
    "src/bridge_inspection/vision/refined.py", "src/bridge_inspection/vision/remote_contract.py",
    "experiments/cloud/phase5_5/colab_pilot.py", "experiments/cloud/phase5_7/qwen_adapter.py",
    "gpu_service/runtime.py", "gpu_service/requirements.txt",
    *(f"experiments/cloud/phase11g_3/{name}.py" for name in ("protocol", "assessment", "pilot")),
)


def read_photo(url, digest):
    with urlopen(url, timeout=20) as response:
        image = response.read(1024 * 1024 + 1)
    if len(image) > 1024 * 1024 or sha256(image).hexdigest() != digest:
        raise ValueError("A public-domain sanity photo differed from its pinned source bytes.")
    return image


def build(root: Path, output: Path):
    config, references, images = {"contract": CONTRACT, "images": [], "sanity": []}, [], {}
    for image_id, name in zip(IMAGE_IDS, bridge_paths(), strict=True):
        row, reference, data = select_pilot(root, image_id)
        config["images"].append({key: row[key] for key in ("image_id", "image_sha256", "attribution")} | {"image_path": name})
        references.append(reference)
        images[name] = data
    if len({row["image_sha256"] for row in references}) != 4 or len({row["manifest_sha256"] for row in references}) != 1:
        raise ValueError("Expected four distinct development images and one reference manifest revision.")
    output.mkdir(parents=True, exist_ok=True)
    package, reference_file, checksums = (output / name for name in (
        "phase11g_3_colab_pilot.zip", "phase11g_3_reference.json", "SHA256SUMS.txt",
    ))
    if any(path.exists() for path in (package, reference_file, checksums)):
        raise FileExistsError("Use a fresh output directory.")
    for i, (name, credit, digest) in enumerate(SANITY_PHOTOS, 1):
        source, member = PHOTO_SOURCE + name, f"sanity/{i}.png"
        images[member] = read_photo(source, digest)
        config["sanity"].append({"image_id": name, "image_path": member, "image_sha256": digest,
                                 "attribution": {"credit": credit, "source": source,
                                                 "license_url": "https://creativecommons.org/publicdomain/zero/1.0/"}})

    with ZipFile(package, "x", ZIP_DEFLATED) as archive:
        for name in FILES:
            write_member(archive, name, (root / name).read_bytes())
        for name, data in images.items():
            write_member(archive, name, data)
        write_member(archive, "pilot_config.json", json.dumps(config, ensure_ascii=False, indent=2).encode("utf-8"))
    with reference_file.open("x", encoding="utf-8") as stream:
        json.dump({"contract": CONTRACT, "images": references}, stream, indent=2)
    with checksums.open("x", encoding="ascii", newline="\n") as stream:
        for path in (package, reference_file):
            stream.write(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
    return package, reference_file, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CLOUD / "dist")
    package, _, checksums = build(ROOT, parser.parse_args().output)
    print(checksums.read_text(encoding="ascii"), end="")
    print(f"Pilot ZIP: {package} ({package.stat().st_size:,} bytes)")
