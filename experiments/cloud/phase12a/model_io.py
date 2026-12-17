"""Single-image Qwen3-VL IO and assistant-only supervised labels."""

from pathlib import Path

from src.bridge_inspection.vision.images import load_image

CONFIG = Path(__file__).with_name("training_config.json")
WEIGHT_FILES = ("chat_template.json", "config.json", "generation_config.json", "merges.txt", "model.safetensors",
                "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json")


def check_gpu(config):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Select an assigned Colab CUDA GPU before loading the checkpoint.")
    free, total = torch.cuda.mem_get_info()
    if free < config["minimum_free_gpu_gib"] * 2**30:
        raise RuntimeError(f"Only {free / 2**30:.2f} GiB CUDA memory free. Use a fresh compatible GPU runtime.")
    with torch.inference_mode():
        values = torch.ones((2, 2), device="cuda", dtype=torch.float16)
        if not bool((values @ values == 2).all().item()):
            raise RuntimeError("CUDA FP16 check failed.")
    return {"gpu_name": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
            "free_bytes_before_load": free, "total_bytes": total, "cuda": torch.version.cuda}


def load_base(config, cache, *, local_files_only=False):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    check_gpu(config)
    local = snapshot_download(config["repo_id"], revision=config["revision"], cache_dir=cache,
                              allow_patterns=WEIGHT_FILES, token=False, max_workers=2, local_files_only=local_files_only)
    processor = AutoProcessor.from_pretrained(local, backend="torchvision", local_files_only=True, trust_remote_code=False)
    if not isinstance(processor, Qwen3VLProcessor) or not processor.chat_template:
        raise RuntimeError("The pinned Qwen3-VL processor and template are required.")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        local, dtype=torch.float16, device_map={"": "cuda:0"}, attn_implementation=config["attention"],
        use_safetensors=True, local_files_only=True,
    )
    if model.dtype != torch.float16 or model.device != torch.device("cuda:0"):
        raise RuntimeError("Expected one FP16 model on the assigned CUDA device.")
    gen = model.generation_config
    gen.do_sample, gen.num_beams = False, 1
    gen.temperature = gen.top_p = gen.top_k = None
    return processor, model


def encode(processor, messages, config, generation):
    return processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=generation, return_dict=True, return_tensors="pt",
        processor_kwargs={"images_kwargs": {"size": {"shortest_edge": config["minimum_image_pixels"],
                                                     "longest_edge": config["image_edge"] ** 2}}},
    )


def message(image, prompt):
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]


def assistant_labels(inputs, prompt_ids, tokenizer, answer):
    """Check the expanded token boundary, then supervise the answer and its actual EOS."""
    import torch

    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    if ids.ndim != 2 or ids.shape[0] != 1 or prompt_ids.shape[0] != 1:
        raise ValueError("The collator accepts one unpadded image conversation at a time.")
    start = prompt_ids.shape[1]
    if start >= ids.shape[1] or not torch.equal(ids[:, :start], prompt_ids):
        raise ValueError("The full chat does not have the expected assistant prefix.")
    span = ids[0, start:][mask[0, start:].bool()].tolist()
    if tokenizer.eos_token_id not in span:
        raise ValueError("The assistant chat has no active EOS after its target.")
    stop = span.index(tokenizer.eos_token_id)
    content = span[:stop]
    if set(content).intersection(tokenizer.all_special_ids) or tokenizer.decode(content).strip() != answer:
        raise ValueError("The supervised span does not decode to the expected answer alone.")
    labels = torch.full_like(ids, -100)
    target_positions = mask[0, start:].nonzero(as_tuple=False).flatten()[:stop + 1] + start
    if "mm_token_type_ids" in inputs and inputs["mm_token_type_ids"][0, target_positions].any():
        raise ValueError("The supervised span includes a non-text token.")
    labels[0, target_positions] = ids[0, target_positions]
    return labels


def device_inputs(inputs):
    import torch

    return {key: value.to(device="cuda:0", dtype=torch.float16 if key == "pixel_values" else value.dtype)
            for key, value in inputs.items()}


def prepared_image_with_dimensions(path, config):
    from PIL import Image

    image, original = load_image(path)
    image.thumbnail((config["image_edge"], config["image_edge"]), Image.Resampling.LANCZOS)
    image.info.clear()
    return image, original


def prepared_image(path, config):
    return prepared_image_with_dimensions(path, config)[0]


def training_inputs(processor, row, root, config):
    with prepared_image(root / row["image_path"], config) as image:
        conversation = message(image, row["question"])
        prefix = encode(processor, conversation, config, True)["input_ids"]
        full = encode(processor, conversation + [{"role": "assistant", "content": row["answer"]}], config, False)
    if full["input_ids"].shape[-1] > config["max_sequence_length"]:
        raise RuntimeError("Token budget exceeded. Rerun with a smaller image edge.")
    full["labels"] = assistant_labels(full, prefix, processor.tokenizer, row["answer"])
    return device_inputs(full)


def predict(processor, model, image, prompt, config, *, max_new_tokens=12):
    import torch

    inputs = device_inputs(encode(processor, message(image, prompt), config, True))
    prefix = inputs["input_ids"]
    if prefix.shape[-1] > config["max_sequence_length"] - max_new_tokens:
        raise RuntimeError("Inference token budget exceeded.")
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1, use_cache=True)
    if not torch.equal(result[:, :prefix.shape[1]], prefix):
        raise ValueError("Generation did not return the expected input prefix.")
    return processor.decode(result[0, prefix.shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
