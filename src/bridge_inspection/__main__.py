"""Run a single-image inspection or a clearly labeled synthetic demonstration."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .pipeline import InspectionPipeline
from .reporting.inspection import InspectionReport, render_json, render_markdown
from .vision.inspection import VisionBackendError


def _write_report(report: InspectionReport, output: Path) -> tuple[Path, Path]:
    output.mkdir(parents=True, exist_ok=True)
    prefix = "synthetic_" if report.run_kind == "synthetic" else "inspection_"
    json_path = output / f"{prefix}{report.inspection_id}.json"
    markdown_path = json_path.with_suffix(".md")
    for path, content in ((json_path, render_json(report)), (markdown_path, render_markdown(report))):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    return json_path, markdown_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Inspect one image on a CUDA runtime with the pinned checkpoint cached.")
    inspect.add_argument("image", type=Path)
    inspect.add_argument("--cache-dir", required=True, type=Path)
    demo = commands.add_parser("synthetic-demo", help="Generate a test image and scripted demonstration report.")
    for command in (inspect, demo):
        command.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            from .vision.qwen import CachedQwenBackend

            if not args.image.is_file():
                raise FileNotFoundError(f"No image file at {args.image}")
            with CachedQwenBackend(args.cache_dir) as backend:
                report = InspectionPipeline(backend).inspect(args.image)
        else:
            from .synthetic_demo import SyntheticDemoBackend, create_synthetic_image

            with TemporaryDirectory() as directory:
                image_path = Path(directory) / "synthetic_concrete_panel.png"
                create_synthetic_image(image_path)
                report = InspectionPipeline(SyntheticDemoBackend()).inspect(image_path)
        for path in _write_report(report, args.output_dir):
            print(path)
        if report.vision.observation.response_status == "backend_error":
            print("Vision backend unavailable. The saved draft records an uncertain observation.", file=sys.stderr)
            return 1
    except (OSError, ValueError, VisionBackendError) as exc:
        print(f"Inspection failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
