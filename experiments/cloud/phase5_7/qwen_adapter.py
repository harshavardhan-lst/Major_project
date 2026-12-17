"""Run the pinned Qwen3-VL-2B-Instruct pilot in a hosted FP16 CUDA runtime."""

from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

if __package__:
    from experiments.cloud.phase5_5.colab_pilot import DEVICE, SmolVLM256Adapter, environment, run_pilot
else:
    from colab_pilot import DEVICE, SmolVLM256Adapter, environment, run_pilot

from src.bridge_inspection.vision.decomposed import QUESTIONS, parse_answer, summarize_answers
from src.bridge_inspection.vision.models import ModelSpec
from src.bridge_inspection.vision.structured import parse_observation

ADAPTER_KEY = "qwen3-vl-2b"
MODEL_SPEC = ModelSpec("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203")
MODEL_FILES = (
    "chat_template.json", "config.json", "generation_config.json", "merges.txt",
    "model.safetensors", "preprocessor_config.json", "tokenizer.json",
    "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json",
)
GIB = 2**30
LOAD_FREE_BYTES = 7 * GIB
GENERATION_FREE_BYTES = 3 * GIB // 2
IMAGE_SIZE = {"shortest_edge": 65536, "longest_edge": SmolVLM256Adapter.settings["max_image_edge"] ** 2}


def require_free_memory(minimum: int, stage: str) -> int:
    free, _ = torch.cuda.mem_get_info(DEVICE)
    if free < minimum:
        raise RuntimeError(
            f"{stage} requires {minimum / GIB:.2f} GiB of free CUDA memory, with {free / GIB:.2f} GiB available. "
            "Use a fresh GPU runtime."
        )
    return free


def check_environment() -> dict:
    from torchvision.transforms.v2 import functional
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    runtime = environment()
    runtime["libraries"]["torchvision"] = version("torchvision")
    runtime["qwen_api"] = [api.__name__ for api in (AutoProcessor, Qwen3VLProcessor, Qwen3VLForConditionalGeneration)]
    runtime["torchvision_image_backend"] = functional.__name__
    runtime["gpu_free_before_capture_bytes"], _ = torch.cuda.mem_get_info(DEVICE)
    runtime["minimum_free_before_load_bytes"] = LOAD_FREE_BYTES
    runtime["minimum_free_before_generation_bytes"] = GENERATION_FREE_BYTES
    return runtime


class Qwen3VLAdapter:
    spec = MODEL_SPEC
    prompts = SmolVLM256Adapter.prompts
    settings = SmolVLM256Adapter.settings | {
        "model_preprocessing": {
            "processor": "Qwen3VLProcessor", "backend": "torchvision",
            "image_size_bounds_pixels": IMAGE_SIZE, "grid_order": "temporal,height,width",
            "decode_clean_up_tokenization_spaces": False,
            "template": "checkpoint chat_template.json",
        },
    }

    @classmethod
    def load(cls, cache_dir: Path, *, local_files_only: bool = False):
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        require_free_memory(LOAD_FREE_BYTES, "Qwen checkpoint preparation")
        directory = snapshot_download(
            cls.spec.repo_id, revision=cls.spec.revision, cache_dir=cache_dir,
            allow_patterns=MODEL_FILES, token=False, max_workers=2, local_files_only=local_files_only,
        )
        processor = AutoProcessor.from_pretrained(
            directory, backend="torchvision", trust_remote_code=False, local_files_only=True,
        )
        if not isinstance(processor, Qwen3VLProcessor) or not processor.chat_template:
            raise RuntimeError("The pinned checkpoint did not supply the expected Qwen processor and chat template.")
        require_free_memory(LOAD_FREE_BYTES, "Qwen model loading")
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            directory, dtype=torch.float16, device_map={"": DEVICE}, attn_implementation="eager",
            use_safetensors=True, local_files_only=True,
        )
        model.eval()
        if model.device != torch.device(DEVICE) or model.dtype != torch.float16 or model.training:
            raise RuntimeError("The checkpoint did not load as FP16 in CUDA evaluation mode.")
        # The checkpoint defaults to sampling. Keep its stop tokens and remove its sampling settings.
        generation = model.generation_config
        generation.do_sample = False
        generation.num_beams = 1
        generation.temperature = None
        generation.top_p = None
        generation.top_k = None
        return processor, model

    @staticmethod
    @torch.inference_mode()
    def generate(processor, model, image, prompt: str, max_new_tokens: int) -> tuple[str, dict]:
        free = require_free_memory(GENERATION_FREE_BYTES, "Qwen generation")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            processor_kwargs={"images_kwargs": {"size": IMAGE_SIZE}},
        )
        input_length = inputs["input_ids"].shape[-1]
        grid = inputs["image_grid_thw"][0].tolist()
        patch_size = processor.image_processor.patch_size
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.float16)
        inputs = inputs.to(DEVICE)
        output = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
            return_dict_in_generate=False,
        )
        response_tokens = output[0, input_length:]
        text = processor.decode(response_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return text, {
            "input_token_count": input_length, "generated_token_count": response_tokens.numel(),
            "image_grid_thw": grid, "model_image_dimensions": [grid[2] * patch_size, grid[1] * patch_size],
            "free_gpu_before_generation_bytes": free,
        }

    @classmethod
    def observe(cls, variant, processor, model, image) -> dict:
        limits = cls.settings["max_new_tokens"]
        if variant == "decomposed":
            raw, model_inputs = {}, {}
            for label, _ in QUESTIONS:
                raw[label], model_inputs[label] = cls.generate(
                    processor, model, image, cls.prompts[variant][label], limits["decomposed_per_question"],
                )
            answers = tuple(parse_answer(label, question, raw[label]) for label, question in QUESTIONS)
            parsed = asdict(summarize_answers(answers))
        else:
            raw, model_inputs = cls.generate(processor, model, image, cls.prompts[variant], limits[variant])
            parsed = asdict(parse_observation(raw)) if variant == "structured" else None
        return {"raw_model_response": raw, "parsed_result": parsed, "model_inputs": model_inputs}


def run_qwen(package: Path, output_root: Path, cache_dir: Path, runtime: dict) -> Path:
    return run_pilot(
        package, output_root, cache_dir, runtime, adapter_key=ADAPTER_KEY,
        run_prefix="phase5_7_", adapter=Qwen3VLAdapter,
    )
