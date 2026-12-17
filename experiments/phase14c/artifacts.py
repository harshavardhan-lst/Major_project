"""Verify and stage the private Phase 14C export without loading model weights."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.cloud.phase14b.convert_colab import (
    ADAPTER, ADAPTER_SHA256, BASE, BASE_REVISION, BASE_SHA256, LLAMA_COMMIT, LLAMA_TAG, hash_file, verify_training,
)

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "phase14c-trained-qwen3vl-2b"
EXPORT = Path.home() / "Downloads" / "BridgeInspect-Phase14C.zip"
OUTER_FILES = {"merge.json", "conversion.json", "converter-requirements.freeze.txt"}
LANGUAGE = "BridgeInspect-Qwen3VL-2B-Q4_K_M.gguf"
VISION = "mmproj-BridgeInspect-Qwen3VL-2B-Q8_0.gguf"
MODEL_FILES = {LANGUAGE: 1_107_410_048, VISION: 445_053_152}


def training_archive():
    archive, = (ROOT / "outputs" / "phase12b-trained-run").glob("*.zip")
    return archive


def verify_original_adapter(archive):
    with ZipFile(archive) as package, TemporaryDirectory() as temporary:
        root, = [name.removesuffix("training_results.json") for name in package.namelist()
                 if name.endswith("/training_results.json")]
        run = Path(temporary)
        (run / ADAPTER).mkdir()
        for name in ("training_results.json", f"{ADAPTER}/adapter_config.json", f"{ADAPTER}/adapter_model.safetensors"):
            if package.getinfo(root + name).file_size > 16 * 2**20:
                raise ValueError(f"Invalid size for original {name}.")
            (run / name).write_bytes(package.read(root + name))
        verify_training(run)


def verify_manifests(conversion_bytes, merge_bytes):
    manifest, merge = json.loads(conversion_bytes), json.loads(merge_bytes)
    if (manifest["status"] != "converted_runtime_test_pending" or manifest["llama_tag"] != LLAMA_TAG
            or manifest["llama_commit"] != LLAMA_COMMIT
            or manifest["quantization"] != {"language": "Q4_K_M", "vision": "Q8_0"}
            or manifest["merge_manifest_sha256"] != sha256(merge_bytes).hexdigest()
            or set(manifest["files"]) != set(MODEL_FILES)):
        raise ValueError("Conversion recipe or merge-manifest digest does not match the pinned export.")
    if (merge["base"], merge["base_revision"], merge["base_weights_sha256"], merge["adapter"],
            merge["adapter_weights_sha256"], merge["merge_dtype"]) != (
                BASE, BASE_REVISION, BASE_SHA256, ADAPTER, ADAPTER_SHA256, "float16"):
        raise ValueError("Converted checkpoint provenance does not match the verified training adapter.")
    expected_targets = {f"model.language_model.layers.{layer}.self_attn.{projection}.weight"
                        for layer in range(28) for projection in ("q_proj", "v_proj")}
    if (len(merge["changed_language_weights"]) != len(expected_targets)
            or set(merge["changed_language_weights"]) != expected_targets
            or merge["original_vision_tensors_verified"] != 315
            or not {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"}
                <= set(merge["merged_files"])):
        raise ValueError("Merge record lacks the expected language, vision or processor verification.")
    if any(manifest["files"][name]["size"] != size for name, size in MODEL_FILES.items()):
        raise ValueError("The manifest contains unexpected file sizes for this export.")
    return manifest["files"]


def verify_installed(directory):
    files = verify_manifests((directory / "conversion.json").read_bytes(), (directory / "merge.json").read_bytes())
    for name, expected in files.items():
        path = directory / name
        with path.open("rb") as stream:
            if stream.read(8) != b"GGUF\x03\x00\x00\x00":
                raise ValueError(f"Missing GGUF v3 header in {name}.")
        if path.stat().st_size != expected["size"] or hash_file(path) != expected["sha256"]:
            raise ValueError(f"Installed file failed size or SHA-256 verification: {name}.")
    return directory / LANGUAGE, directory / VISION


def stage(archive, destination=MODEL_DIR):
    verify_original_adapter(training_archive())
    with ZipFile(archive) as package:
        names = package.namelist()
        if set(names) != OUTER_FILES | MODEL_FILES.keys() or len(names) != len(set(names)):
            raise ValueError("Expected only the two GGUFs and three conversion records with unique filenames.")
        if any(package.getinfo(name).file_size > 65536 for name in OUTER_FILES):
            raise ValueError("A conversion record is unexpectedly large.")
        records = {name: package.read(name) for name in OUTER_FILES}
        verify_manifests(records["conversion.json"], records["merge.json"])
        if destination.exists():
            if any((destination / name).read_bytes() != data for name, data in records.items()):
                raise FileExistsError("Destination has different conversion records. Choose a fresh directory.")
            return verify_installed(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if disk_usage(destination.parent).free < sum(MODEL_FILES.values()) + 2**30:
            raise OSError("Insufficient disk space to stage both converted artifacts.")
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / "verified"
            staged.mkdir()
            for name in names:
                if name in MODEL_FILES and package.getinfo(name).file_size != MODEL_FILES[name]:
                    raise ValueError(f"Unexpected archive member size: {name}.")
                package.extract(name, staged)
            verify_installed(staged)
            staged.rename(destination)
    return destination / LANGUAGE, destination / VISION


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=EXPORT)
    args = parser.parse_args()
    for path in stage(args.archive):
        print(path)
