"""SmolVLM inference with a CPU default and explicit device selection."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .decomposed import ANSWER_INSTRUCTION, QUESTIONS, DecomposedObservation, parse_answer, summarize_answers
from .images import MAX_IMAGE_EDGE
from .models import DEFAULT_MODEL, MODEL_SPECS
from .structured import STRUCTURED_PROMPT, StructuredObservation, parse_observation

MODEL_CACHE = Path(__file__).resolve().parents[3] / ".cache" / "huggingface" / "hub"
MODEL_FILES = (
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
DEVICE = "cpu"
MAX_NEW_TOKENS = 150
DECOMPOSED_MAX_NEW_TOKENS = 12
INSPECTION_PROMPT = (
    "You are assisting a bridge inspector. Examine the supplied image and describe only "
    "what is visibly supported by the image. Identify the visible structural component if "
    "possible. Look for potential cracks, corrosion, concrete spalling, exposed "
    "reinforcement, or other visible deterioration. Describe the location and appearance "
    "of any suspected damage. If the image is unclear or no damage is visible, state that "
    "explicitly. Do not invent measurements, hidden defects, structural safety conclusions, "
    "or maintenance decisions."
)


def load_model(model_key: str = DEFAULT_MODEL, *, local_files_only: bool = False):
    try:
        spec = MODEL_SPECS[model_key]
    except KeyError:
        raise ValueError(f"Unknown model {model_key!r}. Choose from {', '.join(MODEL_SPECS)}.") from None
    model_path = snapshot_download(
        spec.repo_id,
        revision=spec.revision,
        cache_dir=MODEL_CACHE,
        allow_patterns=MODEL_FILES,
        max_workers=2,
        token=False,
        local_files_only=local_files_only,
    )
    processor = AutoProcessor.from_pretrained(
        model_path, backend="pil", trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        device_map={"": DEVICE},
        attn_implementation="eager",
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=True,
    )
    model.eval()
    return processor, model


def prepare_inputs(
    processor, image: Image.Image, *, prompt: str = INSPECTION_PROMPT, device: str = DEVICE,
    image_dtype: torch.dtype | None = None,
):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    formatted_prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    # Bound the processor's resize too so it does not restore the 2048-pixel default.
    inputs = processor(
        text=formatted_prompt,
        images=[image],
        size={"longest_edge": MAX_IMAGE_EDGE},
        return_tensors="pt",
    )
    if image_dtype is not None:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=image_dtype)
    return inputs.to(device)


@torch.inference_mode()
def _generate_response(
    processor, model, image: Image.Image, prompt: str, *, max_new_tokens: int = MAX_NEW_TOKENS,
    device: str = DEVICE,
) -> str:
    image_dtype = None if device == DEVICE else model.dtype
    inputs = prepare_inputs(processor, image, prompt=prompt, device=device, image_dtype=image_dtype)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1
    )
    generated_tokens = output[0, inputs["input_ids"].shape[-1]:]
    return processor.decode(generated_tokens, skip_special_tokens=True)


def describe_image(processor, model, image: Image.Image) -> str:
    return _generate_response(processor, model, image, INSPECTION_PROMPT).strip()


def identify_damage(processor, model, image: Image.Image) -> StructuredObservation:
    return parse_observation(_generate_response(processor, model, image, STRUCTURED_PROMPT))


def identify_damage_decomposed(
    processor, model, image: Image.Image, *, device: str = DEVICE
) -> DecomposedObservation:
    answers = []
    for damage_type, question in QUESTIONS:
        raw = _generate_response(
            processor, model, image, f"{question} {ANSWER_INSTRUCTION}",
            max_new_tokens=DECOMPOSED_MAX_NEW_TOKENS, device=device,
        )
        answers.append(parse_answer(damage_type, question, raw))
    return summarize_answers(tuple(answers))
