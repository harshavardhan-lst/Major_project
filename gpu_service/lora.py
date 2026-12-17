"""Load a completed, verified Phase 12B adapter on the private CUDA host."""

import json
from pathlib import Path

from experiments.cloud.phase12a.model_io import load_base
from experiments.cloud.phase12a.smoke import TARGET_MODULES
from experiments.cloud.phase12b.hosted import completed_adapter
from src.bridge_inspection.vision.remote_contract import QWEN_SPEC


def verify_adapter(run):
    config, directory, checksum = completed_adapter(run)
    metadata = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    pinned = config["repo_id"], config["revision"]
    recorded_base = str(metadata.get("base_model_name_or_path", "")).replace("\\", "/")
    snapshot = f"/models--{QWEN_SPEC.repo_id.replace('/', '--')}/snapshots/{QWEN_SPEC.revision}"
    if (pinned != QWEN_SPEC or not (recorded_base == QWEN_SPEC.repo_id or recorded_base.endswith(snapshot))
            or metadata.get("revision") not in (None, QWEN_SPEC.revision)
            or metadata.get("peft_type") != "LORA" or metadata.get("task_type") != "CAUSAL_LM"
            or metadata.get("r") != config["lora_rank"] or metadata.get("lora_alpha") != config["lora_alpha"]
            or metadata.get("lora_dropout") != config["lora_dropout"] or metadata.get("target_modules") != TARGET_MODULES
            or metadata.get("bias") != "none" or metadata.get("modules_to_save")):
        raise ValueError("The adapter configuration does not match the pinned Phase 12B LoRA recipe.")
    if (directory / "adapter_model.bin").exists():
        raise ValueError("Keep only the verified safetensors weights in the adapter directory.")
    return config, directory, checksum


def load_adapter(run: Path, cache: Path, *, local_files_only: bool):
    from peft import PeftModel
    import torch

    config, directory, checksum = verify_adapter(run)
    processor, base = load_base(config, cache, local_files_only=local_files_only)
    model = PeftModel.from_pretrained(base, directory, is_trainable=False, local_files_only=True,
                                      strict_adapter_check="error", autocast_adapter_dtype=False).half().eval()
    if not any(".lora_" in name for name, _ in model.named_parameters()) or any(
        parameter.dtype != torch.float16 or parameter.requires_grad or parameter.device.type != "cuda"
        for name, parameter in model.named_parameters() if ".lora_" in name
    ):
        raise ValueError("Expected frozen FP16 LoRA parameters resident on CUDA.")
    return processor, model, config, checksum


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_dir", type=Path)
    args = parser.parse_args()
    config, directory, checksum = verify_adapter(args.training_dir)
    print(f"Base: {config['repo_id']} at {config['revision']}\nBest adapter: {directory.name}\nSHA-256: {checksum}")
