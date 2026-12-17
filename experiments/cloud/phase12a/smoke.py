"""Hosted FP16 LoRA smoke test and explicitly gated full training."""

import argparse
from collections import defaultdict
import gc
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path
from random import Random
from time import perf_counter

from .conversion import examples
from .model_io import CONFIG, check_gpu, load_base, predict, prepared_image, training_inputs
from .prepare import digest, materialize, read_json, write_json

TARGET_MODULES = r".*language_model\.layers\.\d+\.self_attn\.(?:q_proj|v_proj)$"


def smoke_rows(rows, split, limit):
    """Pick distinct images with balanced Yes/No examples and label coverage."""
    per_answer = defaultdict(list)
    for example in examples(row for row in rows if row["split"] == split):
        per_answer[(example["label"], example["answer"])].append(example)
    chosen, used = [], set()
    while len(chosen) < limit:
        before = len(chosen)
        for key in sorted(per_answer):
            candidate = next((row for row in per_answer[key] if row["image_id"] not in used), None)
            if candidate is not None:
                chosen.append(candidate)
                used.add(candidate["image_id"])
                if len(chosen) == limit:
                    break
        if len(chosen) == before:
            raise ValueError(f"Need {limit} distinct labeled {split} images for the smoke run.")
    return chosen


def attach_lora(model, config):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    import re
    matched = [name for name, module in model.named_modules() if re.fullmatch(TARGET_MODULES, name)
               and isinstance(module, torch.nn.Linear)]
    if len(matched) != 2 * model.config.text_config.num_hidden_layers:
        raise RuntimeError("Expected exactly q_proj and v_proj in every Qwen language attention layer.")
    model = get_peft_model(model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        task_type=TaskType.CAUSAL_LM, target_modules=TARGET_MODULES, bias="none",
    ))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not parameters or any("language_model.layers." not in name or ".lora_" not in name or p.dtype != torch.float32
                             for name, p in parameters):
        raise RuntimeError("Only FP32 language-attention LoRA parameters may be trainable.")
    return model, parameters


def batches(rows, size):
    remaining = iter(rows)
    while batch := list(islice(remaining, size)):
        yield batch


def train_epoch(model, processor, rows, root, config, optimizer, scaler, params, accumulation):
    import torch

    started = perf_counter()
    model.train()
    total_loss, steps = 0.0, 0
    grad_norms = []
    for group in batches(rows, accumulation):
        optimizer.zero_grad(set_to_none=True)
        for row in group:
            inputs = training_inputs(processor, row, root, config)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**inputs, use_cache=False).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("Training loss is non-finite.")
            total_loss += loss.item()
            scaler.scale(loss / len(group)).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        if not (norm.item() > 0):
            raise RuntimeError("Expected a nonzero adapter gradient.")
        grad_norms.append(norm.item())
        scaler.step(optimizer)
        scaler.update()
        steps += 1
        if steps % 20 == 0:
            print(f"Optimizer step {steps}, training loss so far {total_loss / min(steps * accumulation, len(rows)):.4f}", flush=True)
    torch.cuda.synchronize()
    return {"training_loss": total_loss / len(rows), "optimizer_steps": steps, "seconds": perf_counter() - started,
            "examples": len(rows), "min_gradient_norm": min(grad_norms)}


def validate_loss(model, processor, validation, root, config):
    import torch

    started = perf_counter()
    model.eval()
    losses = []
    with torch.inference_mode():
        for row in validation:
            inputs = training_inputs(processor, row, root, config)
            loss = model(**inputs, use_cache=False).loss.item()
            losses.append(loss)
    torch.cuda.synchronize()
    from math import isfinite

    if not losses or not all(isfinite(loss) for loss in losses):
        raise RuntimeError("Validation must return finite loss on a nonempty split.")
    return sum(losses) / len(losses), perf_counter() - started


def save_training_report(output, report):
    temporary = output / "training_results.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output / "training_results.json")


def run(root, cache, output, config, mode, previous_smoke=None):
    import torch
    from peft import PeftModel

    manifest = root / "split_manifest.json"
    manifest_sha = digest(manifest.read_bytes())
    if mode == "full":
        passed = read_json(previous_smoke) if previous_smoke else {}
        if passed.get("status") != "passed" or passed.get("mode") != "smoke" or passed.get("config") != config or passed.get("manifest_sha256") != manifest_sha:
            raise ValueError("Full training requires a passing smoke result for this exact manifest and training configuration.")
    rows = read_json(manifest)["rows"]
    smoke = mode == "smoke"
    train_pool = list(examples(row for row in rows if row["split"] == "train"))
    val_pool = list(examples(row for row in rows if row["split"] == "validation"))
    train = smoke_rows(rows, "train", config["smoke_images"]) if smoke else train_pool
    validation = smoke_rows(rows, "validation", config["smoke_validation_images"]) if smoke else val_pool
    required = {row["image_id"] for row in train + validation}
    output.mkdir(parents=True, exist_ok=False)
    report = {"mode": mode, "status": "failed", "config": config, "manifest_sha256": manifest_sha, "epochs": []}
    try:
        report["environment"] = check_gpu(config) | {name: version(name) for name in ("torch", "torchvision", "transformers", "peft", "accelerate")}
        materialize([row for row in rows if row["image_id"] in required], root)
        torch.manual_seed(config["seed"])
        torch.cuda.reset_peak_memory_stats()
        processor, model = load_base(config, cache)
        model, named = attach_lora(model, config)
        params = [p for _, p in named]
        report["trainable_parameters"] = sum(p.numel() for p in params)
        report["vision_frozen"] = True  # attach_lora asserted the only trainable names above.
        initial = [p.detach().to("cpu", copy=True) for p in params] if smoke else []
        optimizer = torch.optim.AdamW(params, lr=config["learning_rate"])
        scaler = torch.amp.GradScaler("cuda", init_scale=128.0)
        accumulation = config["smoke_gradient_accumulation"] if smoke else config["gradient_accumulation"]
        epochs = 1 if smoke else config["epochs"]
        best = float("inf")
        for epoch in range(1, epochs + 1):
            torch.cuda.reset_peak_memory_stats()
            schedule = list(train)
            Random(config["seed"] + epoch).shuffle(schedule)
            stats = train_epoch(model, processor, schedule, root, config, optimizer, scaler, params, accumulation)
            validation_loss, validation_seconds = validate_loss(model, processor, validation, root, config)
            adapter = output / f"adapter_epoch_{epoch}"
            staging = adapter.with_suffix(".partial")
            model.save_pretrained(staging, safe_serialization=True)
            staging.rename(adapter)
            stats.update(epoch=epoch, validation_loss=validation_loss, validation_seconds=validation_seconds,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(), adapter=adapter.name,
                         adapter_sha256=digest((adapter / "adapter_model.safetensors").read_bytes()))
            report["epochs"].append(stats)
            write_json(output / f"epoch_{epoch}.json", stats)
            if validation_loss < best:
                best = validation_loss
                report["best_adapter"] = adapter.name
            report["status"] = "in_progress"
            save_training_report(output, report)
            print(f"Saved epoch {epoch} to {adapter}. Validation loss {validation_loss:.4f}", flush=True)
        report["training_peak_allocated_bytes"] = max(item["peak_allocated_bytes"] for item in report["epochs"])
        report["training_peak_reserved_bytes"] = max(item["peak_reserved_bytes"] for item in report["epochs"])
        if smoke:
            if not any(not torch.equal(before, after.detach().cpu()) for before, after in zip(initial, params, strict=True)):
                raise RuntimeError("Optimizer steps did not change an adapter parameter.")
            report["adapter_parameter_updated"] = True
            rate = stats["examples"] / stats["seconds"]
            report["training_examples_per_second"] = rate
            report["estimated_full_seconds"] = config["epochs"] * (
                len(train_pool) / rate + len(val_pool) * validation_seconds / len(validation)
            )
            del model, optimizer, scaler, params, named
            gc.collect()
            torch.cuda.empty_cache()
            processor, base = load_base(config, cache)
            reloaded = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
            example = train[0]
            with prepared_image(root / example["image_path"], config) as image:
                raw = predict(processor, reloaded, image, example["question"], config)
            if not raw.strip():
                raise RuntimeError("The reloaded checkpoint generated an empty answer.")
            report["reload_inference"] = {"image_id": example["image_id"], "raw_response": raw}
        report["overall_peak_allocated_bytes"] = max(report["training_peak_allocated_bytes"], torch.cuda.max_memory_allocated())
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        if torch.cuda.is_available():
            report["overall_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        raise
    finally:
        save_training_report(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--passed-smoke", type=Path)
    parser.add_argument("--image-edge", type=int, choices=(448, 512, 640))
    args = parser.parse_args()
    config = read_json(CONFIG)
    if args.image_edge:
        config["image_edge"] = args.image_edge
    run(args.dataset, args.cache, args.output, config, args.mode, args.passed_smoke)
