"""Command-line entry point for single-image inspection."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from .images import load_image
from .models import DEFAULT_MODEL, MODEL_SPECS


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SmolVLM on one local bridge image.")
    parser.add_argument("image", nargs="?", type=Path, help="Path to a local image.")
    parser.add_argument("--check-model", action="store_true", help="Load the model without an image.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--structured", action="store_true",
        help="Return a JSON observation from cached SmolVLM-256M-Instruct.",
    )
    modes.add_argument(
        "--decomposed", action="store_true",
        help="Ask four focused damage questions with one cached SmolVLM-256M-Instruct instance.",
    )
    parser.add_argument(
        "--model", type=str.lower, choices=MODEL_SPECS, default=DEFAULT_MODEL,
        help="SmolVLM checkpoint size (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.check_model == (args.image is not None):
        parser.error("provide either an image path or --check-model")
    if args.structured and (args.check_model or args.model != DEFAULT_MODEL):
        parser.error("--structured requires an image and the 256m model")
    if args.decomposed and (args.check_model or args.model != DEFAULT_MODEL):
        parser.error("--decomposed requires an image and the 256m model")

    if args.image is not None:
        try:
            image_path = args.image.expanduser().resolve()
            image, original_size = load_image(image_path)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Image error: {exc}", file=sys.stderr)
            return 2

    json_output = args.structured or args.decomposed
    diagnostics = sys.stderr if json_output else sys.stdout
    try:
        from .inference import DEVICE, describe_image, identify_damage, identify_damage_decomposed, load_model

        print(f"Model: {MODEL_SPECS[args.model].repo_id}", file=diagnostics, flush=True)
        print(f"Execution device: {DEVICE}", file=diagnostics, flush=True)
        if args.image is not None:
            print(f"Input image: {image_path}", file=diagnostics, flush=True)
            print(f"Image dimensions: {original_size[0]} x {original_size[1]}", file=diagnostics, flush=True)
            print(f"Resized input dimensions: {image.width} x {image.height}", file=diagnostics, flush=True)
        start = perf_counter()
        if json_output:
            processor, model = load_model(args.model, local_files_only=True)
        else:
            processor, model = load_model(args.model)
        print(f"Model loading time: {perf_counter() - start:.2f} s", file=diagnostics, flush=True)
    except Exception as exc:
        print(f"Model loading error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    if args.check_model:
        parameter = next(model.parameters())
        print(
            f"Loaded {type(model).__name__} with {type(processor.image_processor).__name__}; "
            f"device={parameter.device}, dtype={parameter.dtype}, eval={not model.training}."
        )
        return 0

    try:
        start = perf_counter()
        if args.decomposed:
            observation = identify_damage_decomposed(processor, model, image)
        elif args.structured:
            observation = identify_damage(processor, model, image)
        else:
            response = describe_image(processor, model, image)
            if not response:
                raise RuntimeError("The model returned no readable text.")
        elapsed = perf_counter() - start
    except Exception as exc:
        print(f"Inference error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    print(f"Inference time: {elapsed:.2f} s", file=diagnostics)
    if json_output:
        print(json.dumps(asdict(observation), indent=2))
    else:
        print(f"Generated model response:\n{response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
