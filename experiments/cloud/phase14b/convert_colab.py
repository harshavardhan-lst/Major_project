"""Merge the verified BridgeInspect adapter and export Qwen GGUFs in Colab."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
from shutil import copyfileobj, disk_usage
import struct
import subprocess
import sys
import tarfile
from urllib.request import Request, urlopen

BASE = "Qwen/Qwen3-VL-2B-Instruct"
BASE_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
BASE_SHA256 = "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
ADAPTER = "adapter_epoch_2"
ADAPTER_SHA256 = "c5c6442f08dd579e5f2e69486cc9db9207a16e450a3094d5673251b06a06f5a9"
TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(?:q_proj|v_proj)$"
LLAMA_TAG = "b12977"
LLAMA_COMMIT = "1579b02545274244eb159d204218d8dfab37baf0"
LINUX_SHA256 = "59087e9af2e630a53bc41949c297b69a34d8c2b5aa6b60e1aa1fe11804d0a76b"
GIB = 2**30


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def verify_training(run):
    summary = read_json(run / "training_results.json")
    epochs = summary["epochs"]
    best = min(epochs, key=lambda epoch: epoch["validation_loss"])
    config = summary["config"]
    if (summary["mode"] != "full" or summary["status"] != "passed"
            or [epoch["epoch"] for epoch in epochs] != [1, 2, 3]
            or (config["repo_id"], config["revision"]) != (BASE, BASE_REVISION)
            or summary["best_adapter"] != ADAPTER or best["adapter"] != ADAPTER
            or best["adapter_sha256"] != ADAPTER_SHA256):
        raise ValueError("The training report does not identify the verified full-run adapter.")
    directory = run / ADAPTER
    metadata = read_json(directory / "adapter_config.json")
    model_path = str(metadata.get("base_model_name_or_path", "")).replace("\\", "/")
    if (metadata["target_modules"] != TARGETS or metadata["peft_type"] != "LORA"
            or metadata["task_type"] != "CAUSAL_LM" or metadata["bias"] != "none"
            or metadata["r"] != 8 or metadata["lora_alpha"] != 16 or metadata["lora_dropout"] != 0.05
            or metadata.get("modules_to_save") or metadata.get("revision") not in (None, BASE_REVISION)
            or (model_path != BASE and not model_path.endswith(f"/snapshots/{BASE_REVISION}"))):
        raise ValueError("The adapter configuration differs from the audited language-only recipe.")
    weights = directory / "adapter_model.safetensors"
    if (directory / "adapter_model.bin").exists() or hash_file(weights) != ADAPTER_SHA256:
        raise ValueError("The expected safetensors adapter or its checksum could not be verified.")
    with weights.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        if not 0 < header_size <= 1024 * 1024:
            raise ValueError("Invalid adapter tensor header size.")
        names = set(json.loads(stream.read(header_size))) - {"__metadata__"}
    expected = {
        f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}.lora_{side}.weight"
        for layer in range(28) for projection in ("q_proj", "v_proj") for side in ("A", "B")
    }
    if names != expected:
        raise ValueError("The checkpoint contains unexpected or missing adapter tensors.")
    return directory


def weight_fingerprints(model):
    import torch

    visual, targeted = {}, {}
    for name, weight in model.state_dict().items():
        if name.startswith("visual.") or ".visual." in name:
            scope = visual
        elif re.fullmatch(TARGETS.removesuffix("$") + r"\.weight", name):
            scope = targeted
        else:
            continue
        value = weight.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
        scope[name] = sha256(memoryview(value)).hexdigest()
    if not visual or len(targeted) != 56:
        raise ValueError("Could not identify the vision tower and language adapter targets.")
    return visual, targeted


def merge(run, cache, output):
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    import torch

    adapter = verify_training(run)
    if (version("peft"), version("transformers")) != ("0.22.0", "5.24.1"):
        raise RuntimeError("Use the working Phase 13E PEFT 0.22.0 and Transformers 5.24.1 runtime.")
    torch.set_num_threads(2)
    snapshot = Path(snapshot_download(
        BASE, revision=BASE_REVISION, cache_dir=cache, token=False, max_workers=2,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "merges.txt", "vocab.json", "tokenizer.model"],
    ))
    if snapshot.name != BASE_REVISION:
        raise ValueError("The downloaded base snapshot revision is incorrect.")
    checkpoint_hash = hash_file(snapshot / "model.safetensors")
    if checkpoint_hash != BASE_SHA256:
        raise ValueError("The pinned base checkpoint failed publisher SHA-256 verification.")
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.float16, device_map={"": "cpu"}, attn_implementation="sdpa",
        local_files_only=True, trust_remote_code=False, use_safetensors=True,
    ).eval()
    visual_before, targets_before = weight_fingerprints(base)
    adapted = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True,
                                       strict_adapter_check="error", autocast_adapter_dtype=False)
    with torch.no_grad():
        merged = adapted.merge_and_unload(safe_merge=True).eval()
    visual_after, targets_after = weight_fingerprints(merged)
    changed = [name for name in targets_before if targets_before[name] != targets_after.get(name)]
    if visual_before != visual_after or not changed or set(targets_before) != set(targets_after):
        raise ValueError("Merge verification failed for the original vision tensors or language targets.")
    merged_path = output / "merged-hf"
    merged.save_pretrained(merged_path, safe_serialization=True, max_shard_size="2GB")
    processor.save_pretrained(merged_path)
    reloaded = AutoProcessor.from_pretrained(merged_path, local_files_only=True, trust_remote_code=False)
    if not processor.chat_template or processor.chat_template != reloaded.chat_template:
        raise ValueError("The saved processor did not preserve the original chat template.")
    write_json(output / "merge.json", {
        "base": BASE, "base_revision": BASE_REVISION, "base_weights_sha256": checkpoint_hash,
        "adapter": ADAPTER, "adapter_weights_sha256": ADAPTER_SHA256, "merge_dtype": "float16",
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "accelerate")},
        "changed_language_weights": changed, "original_vision_tensors_verified": len(visual_before),
        "merged_files": {entry.name: hash_file(entry) for entry in merged_path.iterdir() if entry.is_file()},
    })


def execute(*args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def linux_quantizer(output):
    name = f"llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
    archive = output / name
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}"
    with urlopen(Request(url, headers={"User-Agent": "BridgeInspect-Local-Conversion"}), timeout=45) as response:
        with archive.open("xb") as stream:
            copyfileobj(response, stream, 2**20)
    if hash_file(archive) != LINUX_SHA256:
        raise ValueError("The pinned Linux llama.cpp release archive failed SHA-256 verification.")
    with tarfile.open(archive) as package:
        package.extractall(output / "llama-linux", filter="data")
    quantizer, = (output / "llama-linux").rglob("llama-quantize")
    return quantizer


def convert(run, cache, output, vision_precision):
    verify_training(run)
    if disk_usage(output.parent).free < 15 * GIB:
        raise RuntimeError("Allow 15 GiB of scratch storage for snapshots, merged shards and GGUF intermediates.")
    output.mkdir()
    execute(sys.executable, "-u", __file__, run, "--cache", cache, "--out", output, "--merge-only")
    source = output / "llama.cpp"
    execute("git", "clone", "--depth", "1", "--branch", LLAMA_TAG, "https://github.com/ggml-org/llama.cpp.git", source)
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != LLAMA_COMMIT:
        raise ValueError("The converter checkout failed commit verification.")
    env_dir = output / "converter-env"
    execute(sys.executable, "-m", "venv", env_dir)
    python = env_dir / "bin" / "python"
    execute(python, "-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cpu",
            "torch==2.11.0+cpu")
    execute(python, "-m", "pip", "install", "numpy==2.2.6", "sentencepiece==0.2.1", "transformers==4.57.6",
            "protobuf==4.25.8")
    freeze = subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True)
    with (output / "converter-requirements.freeze.txt").open("x", encoding="utf-8") as stream:
        stream.write(freeze)
    converter = source / "convert_hf_to_gguf.py"
    merged = output / "merged-hf"
    intermediate = output / "BridgeInspect-Qwen3VL-2B-F16.gguf"
    language = output / "BridgeInspect-Qwen3VL-2B-Q4_K_M.gguf"
    vision = output / f"mmproj-BridgeInspect-Qwen3VL-2B-{vision_precision.upper()}.gguf"
    environment = os.environ | {"PYTHONPATH": str(source / "gguf-py"), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2"}
    execute(python, converter, merged, "--outtype", "f16", "--outfile", intermediate, env=environment)
    quantizer = linux_quantizer(output)
    execute(quantizer, intermediate, language, "Q4_K_M", "2")
    execute(python, converter, merged, "--mmproj", "--outtype", vision_precision, "--outfile", vision, env=environment)
    check = (
        "import gguf, sys; "
        "text, vision = [gguf.GGUFReader(path) for path in sys.argv[1:3]]; "
        "text_type = {t.tensor_type.name for t in text.tensors}; "
        "vision_type = {t.tensor_type.name for t in vision.tensors}; "
        "assert 'Q4_K' in text_type; assert sys.argv[3].upper() in vision_type; "
        "print('Language tensor types:', sorted(text_type), 'Vision tensor types:', sorted(vision_type))"
    )
    execute(python, "-c", check, language, vision, vision_precision, env=environment)
    write_json(output / "conversion.json", {
        "status": "converted_runtime_test_pending", "llama_tag": LLAMA_TAG, "llama_commit": LLAMA_COMMIT,
        "merge_manifest_sha256": hash_file(output / "merge.json"),
        "quantization": {"language": "Q4_K_M", "vision": vision_precision.upper()},
        "files": {entry.name: {"size": entry.stat().st_size, "sha256": hash_file(entry)}
                  for entry in (language, vision)},
    })
    print(f"Conversion files ready for separate trained-model inference verification: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_run", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/content/phase11g-qwen-cache"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", choices=("q8_0", "f16"), default="q8_0")
    parser.add_argument("--merge-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    paths = (args.training_run.resolve(), args.cache.resolve(), args.out.resolve())
    if args.merge_only:
        merge(*paths)
    else:
        convert(*paths, args.vision)
