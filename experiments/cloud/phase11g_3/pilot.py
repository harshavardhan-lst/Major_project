"""Run the sanity checks and assessment for one checkpoint in a hosted process."""

import argparse
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from shutil import disk_usage
from time import monotonic, perf_counter

from .assessment import SANITY, assess
from .protocol import CONTRACT, IMAGE_IDS, MODEL_SPECS, SANITY_PHOTOS, bridge_paths
from src.bridge_inspection.vision.images import MAX_IMAGE_EDGE, load_image


def checked_config(root):
    config = json.loads((root / "pilot_config.json").read_text(encoding="utf-8"))
    if config["contract"] != CONTRACT:
        raise ValueError("Unexpected pilot contract.")
    for key, expected in (("images", list(zip(IMAGE_IDS, bridge_paths()))),
                          ("sanity", [(name, f"sanity/{i}.png") for i, (name, _, _) in enumerate(SANITY_PHOTOS, 1)])):
        rows = config[key]
        if [(row["image_id"], row["image_path"]) for row in rows] != expected:
            raise ValueError(f"Unexpected {key} IDs or paths.")
        for row in rows:
            digest = sha256((root / row["image_path"]).read_bytes()).hexdigest()
            if digest != row["image_sha256"]:
                raise ValueError(f"Image checksum mismatch: {row['image_id']}")
    if [row["image_sha256"] for row in config["sanity"]] != [photo[2] for photo in SANITY_PHOTOS]:
        raise ValueError("Unexpected sanity photographs.")
    return config


def load_checkpoint(key, cache):
    import torch
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from experiments.cloud.phase5_7.qwen_adapter import MODEL_FILES, Qwen3VLAdapter, require_free_memory

    if key == "qwen2b":
        if Qwen3VLAdapter.spec._asdict() != MODEL_SPECS[key]:
            raise ValueError("The reused adapter must match the pinned 2B checkpoint.")
        return Qwen3VLAdapter.load(cache)

    require_free_memory(23 * 2**29, "4B model load (11.5 GiB free)")
    model_files = tuple(name for name in MODEL_FILES if name != "model.safetensors") + (
        "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    )
    spec = MODEL_SPECS[key]
    options = dict(repo_id=spec["repo_id"], revision=spec["revision"], cache_dir=cache,
                   allow_patterns=model_files, token=False, max_workers=2)
    try:
        local = Path(snapshot_download(**options, local_files_only=True))
    except LocalEntryNotFoundError:
        local = None
    if local is None or not all((local / name).is_file() for name in model_files):
        if disk_usage(cache).free < 10 * 2**30:
            raise RuntimeError("The optional 4B checkpoint needs 10 GiB of free disk for download and cache.")
        local = Path(snapshot_download(**options))
    require_free_memory(23 * 2**29, "4B model materialization")
    processor = AutoProcessor.from_pretrained(local, backend="torchvision", local_files_only=True, trust_remote_code=False)
    if not isinstance(processor, Qwen3VLProcessor) or not processor.chat_template:
        raise RuntimeError("Expected a checkpoint Qwen3-VL processor and chat template.")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        local, dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation="eager",
        local_files_only=True, use_safetensors=True,
    ).eval()
    if model.dtype != torch.float16 or model.device != torch.device("cuda:0"):
        raise RuntimeError("Expected one CUDA FP16 model instance.")
    config = model.generation_config
    config.do_sample, config.num_beams = False, 1
    config.temperature = config.top_p = config.top_k = None
    return processor, model


def generate(processor, model, image, prompt, limit, *, audit_pixels=False):
    import torch
    from experiments.cloud.phase5_5.colab_pilot import timed_cuda
    from experiments.cloud.phase5_7.qwen_adapter import Qwen3VLAdapter
    from gpu_service.runtime import DeadlineModel

    audit = {}
    deadline = monotonic() + 60

    class AuditedModel(DeadlineModel):
        def generate(self, **inputs):
            ids = inputs["input_ids"]
            pixels = inputs["pixel_values"]
            grid = inputs["image_grid_thw"]
            if tuple(grid.shape) != (1, 3) or pixels.ndim != 2 or pixels.dtype != torch.float16 or not pixels.is_cuda:
                raise RuntimeError("Expected one Qwen image grid and CUDA FP16 pixel patches.")
            patches = prod(grid[0].tolist())
            visual_tokens = (ids == model.config.image_token_id).sum().item()
            expected = patches // processor.image_processor.merge_size**2
            if pixels.shape[0] != patches or not expected or visual_tokens != expected:
                raise RuntimeError("Visual token or pixel patch count does not match the image grid.")
            if audit_pixels:
                audit["pixel_tensor_sha256"] = sha256(pixels.detach().cpu().numpy().tobytes()).hexdigest()
            output = super().generate(**inputs)
            width = ids.shape[1]
            if not torch.equal(output[:, :width], ids):
                raise RuntimeError("Generated sequence did not preserve the input prefix before slicing.")
            eos = model.generation_config.eos_token_id
            eos = eos if isinstance(eos, (list, tuple)) else [eos]
            generated = output[0, width:]
            end_token = generated[-1].item() if generated.numel() else None
            audit.update(pixel_shape=list(pixels.shape), visual_token_count=visual_tokens, input_prefix_verified=True,
                         first_token_after_input=generated[0].item() if generated.numel() else None,
                         last_generated_token=end_token, eos_observed=end_token in eos and end_token is not None,
                         token_limit_reached=generated.numel() == limit, generation_input_keys=sorted(inputs))
            return output

    (raw, tokens), timing = timed_cuda(lambda: Qwen3VLAdapter.generate(
        processor, AuditedModel(model, deadline), image, prompt, limit,
    ))
    if monotonic() >= deadline:
        raise TimeoutError("Generation exceeded the hosted experiment deadline.")
    return {"prompt": prompt, "raw_response": raw, "max_new_tokens": limit,
            "timing": timing, "tokens": tokens | audit}


def inspect_one(root, source, processor, model, *, sanity=False):
    started = perf_counter()
    captures = []
    result = {key: source[key] for key in ("image_id", "image_sha256", "attribution")}
    try:
        image, original = load_image(root / source["image_path"])
        with image:
            image.info.clear()
            result.update(original_dimensions=original, processed_dimensions=image.size)

            def capture(prompt, limit):
                response = generate(processor, model, image, prompt, limit, audit_pixels=sanity)
                captures.append(response)
                return response

            if sanity:
                result["sanity"] = capture(SANITY, 24)
            else:
                result["assessment"] = assess(capture)
        result["status"] = "completed"
    except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
        result.update(status="failed", failure={"type": type(exc).__name__, "message": str(exc)}, completed_calls=captures)
    result["total_seconds"] = perf_counter() - started
    result["generation_seconds"] = sum(call["timing"]["seconds"] for call in captures)
    result["peak_allocated_bytes"] = max((call["timing"]["peak_allocated_bytes"] for call in captures), default=None)
    return result


def run(root, output, cache, key):
    from experiments.cloud.phase5_5.colab_pilot import timed_cuda, write_json
    from experiments.cloud.phase5_7.qwen_adapter import check_environment

    config = checked_config(root)
    cache.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8"):
        pass
    result = {"status": "incomplete", "contract": CONTRACT, "model": MODEL_SPECS[key], "sanity": [], "images": [],
              "settings": {"precision": "float16", "attention": "eager", "do_sample": False, "num_beams": 1,
                           "max_image_edge": MAX_IMAGE_EDGE}}
    try:
        result["runtime"] = check_environment()
        (processor, model), result["model_load"] = timed_cuda(lambda: load_checkpoint(key, cache))
        config_gen = model.generation_config
        result["settings"].update(eos_token_id=config_gen.eos_token_id, pad_token_id=config_gen.pad_token_id,
                                  tokenizer_pad_token_id=processor.tokenizer.pad_token_id,
                                  tokenizer_eos_token_id=processor.tokenizer.eos_token_id,
                                  repetition_penalty=config_gen.repetition_penalty)
        write_json(output, result)
        for group in ("sanity", "images"):
            for source in config[group]:
                row = inspect_one(root, source, processor, model, sanity=(group == "sanity"))
                result[group].append(row)
                write_json(output, result)
                if row["status"] == "failed":
                    return False
        result["status"] = "completed"
        return True
    except Exception as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_SPECS, default="qwen2b")
    for option in ("root", "output", "cache"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.root, args.output, args.cache, args.model) else 1)
