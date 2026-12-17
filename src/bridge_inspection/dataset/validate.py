"""Check a local bridge annotation manifest without loading any model."""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path, PureWindowsPath
import sys

from PIL import Image

FIELDS = (
    "image_id", "image_path", "dataset_source", "source_url", "license_or_permission",
    "bridge_component", "visible_damage_types", "damage_location",
    "visual_evidence_description", "image_quality", "verification_status",
    "reviewer_notes", "evaluation_split",
)
INTAKE_FIELDS = ("image_id", "image_path", "dataset_source", "verification_status", "evaluation_split")
CONDITION_LABELS = {"no_visible_damage", "uncertain"}
LABELS = {"crack", "corrosion", "spalling", "exposed_reinforcement"} | CONDITION_LABELS
QUALITY = {"good", "fair", "poor"}
STATUSES = {"verified", "unverified"}
SPLITS = {"unassigned", "development", "test"}
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")


@dataclass
class ValidationReport:
    counts: Counter = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_fields(row, context, report):
    status = row["verification_status"]
    split = row["evaluation_split"]
    missing = [name for name in INTAKE_FIELDS if not row[name]]
    if missing:
        report.errors.append(f"{context}: missing required fields: {', '.join(missing)}")
    pending = [name for name in FIELDS if name not in INTAKE_FIELDS and not row[name]]
    if pending:
        issues = report.errors if status == "verified" else report.warnings
        issues.append(f"{context}: missing annotation fields: {', '.join(pending)}")
    for name, allowed in (("verification_status", STATUSES), ("evaluation_split", SPLITS),
                          ("image_quality", QUALITY)):
        if row[name] and row[name] not in allowed:
            report.errors.append(f"{context}: invalid {name}: {row[name]!r}")
    if split in {"development", "test"} and status != "verified":
        report.errors.append(f"{context}: only verified rows can enter an evaluation split")

    if row["visible_damage_types"]:
        labels = [label.strip() for label in row["visible_damage_types"].split("|")]
        invalid = set(labels) - LABELS
        if invalid:
            report.errors.append(f"{context}: invalid damage labels: {', '.join(map(repr, sorted(invalid)))}")
        if len(labels) != len(set(labels)):
            report.errors.append(f"{context}: repeated damage labels")
        if len(labels) > 1 and CONDITION_LABELS.intersection(labels):
            report.errors.append(f"{context}: no_visible_damage and uncertain must each stand alone")


def resolve_image_path(relative_path: str, data_root: Path) -> Path:
    path = Path(relative_path)
    if PureWindowsPath(relative_path).anchor or "\\" in relative_path:
        raise ValueError("image path must be relative to data/ and use forward slashes")
    image_path = (data_root / path).resolve()
    if not image_path.is_relative_to(data_root):
        raise ValueError("image path resolves outside data/")
    return image_path


def inspect_image(relative_path, data_root):
    path = Path(relative_path)
    image_path = resolve_image_path(relative_path, data_root)
    try:
        with image_path.open("rb") as file:
            digest = file_digest(file, "sha256").hexdigest()
            file.seek(0)
            try:
                with Image.open(file, formats=IMAGE_FORMATS) as image:
                    expected_format = Image.registered_extensions().get(path.suffix.lower())
                    if image.format != expected_format:
                        raise ValueError("extension does not match the decoded image format")
                    if image.width * image.height > 40_000_000 or getattr(image, "n_frames", 1) != 1:
                        raise ValueError("expected one frame within the 40-megapixel input limit")
                    image.verify()
                file.seek(0)
                with Image.open(file, formats=IMAGE_FORMATS) as image:
                    image.load()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
                raise ValueError(f"invalid image format or content ({relative_path}): {exc}") from exc
    except FileNotFoundError as exc:
        raise ValueError(f"missing image file: {relative_path}") from exc
    return digest


def validate_manifest(manifest: Path, data_root: Path) -> ValidationReport:
    report = ValidationReport()
    data_root = data_root.resolve()
    seen_ids = {}
    seen_content = {}
    try:
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file, strict=True)
            headers = next(reader, [])
            if len(headers) != len(FIELDS) or set(headers) != set(FIELDS):
                report.errors.append("Invalid manifest header. Expected these columns: " + ", ".join(FIELDS))
                return report

            for values in reader:
                if not values:
                    continue
                context = f"Line {reader.line_num}"
                if len(values) != len(headers):
                    report.errors.append(f"{context}: expected {len(headers)} CSV fields, found {len(values)}")
                    continue
                row = dict(zip(headers, (value.strip() for value in values)))
                context += f" ({row['image_id'] or 'missing ID'})"
                status = row["verification_status"]
                report.counts[status if status in STATUSES else "invalid_status"] += 1
                validate_fields(row, context, report)

                if row["image_id"]:
                    first = seen_ids.setdefault(row["image_id"].casefold(), context)
                    if first != context:
                        report.errors.append(f"{context}: duplicate image ID, first seen at {first}")
                if row["image_path"]:
                    try:
                        digest = inspect_image(row["image_path"], data_root)
                    except (OSError, ValueError, RuntimeError) as exc:
                        report.errors.append(f"{context}: {exc}")
                    else:
                        first = seen_content.setdefault(digest, context)
                        if first != context:
                            report.errors.append(f"{context}: duplicate image content, first seen at {first}")
    except (OSError, UnicodeError, csv.Error) as exc:
        report.errors.append(f"Cannot read {manifest}: {exc}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/dataset/annotations.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    report = validate_manifest(args.manifest, args.data_root)
    for error in report.errors:
        print(f"ERROR: {error}", file=sys.stderr)
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    print(
        f"Rows: {sum(report.counts.values())} | Verified: {report.counts['verified']} | "
        f"Unverified: {report.counts['unverified']} | Invalid status: {report.counts['invalid_status']} | "
        f"Errors: {len(report.errors)} | Warnings: {len(report.warnings)}"
    )
    return int(bool(report.errors))


if __name__ == "__main__":
    raise SystemExit(main())
