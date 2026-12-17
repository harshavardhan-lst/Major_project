"""Read provenance and safely save human annotations in the existing CSV format."""

import csv
import io
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .validate import FIELDS, ValidationReport, validate_fields

EDITABLE_FIELDS = (
    "bridge_component", "visible_damage_types", "damage_location",
    "visual_evidence_description", "image_quality", "reviewer_notes",
    "license_or_permission", "source_url", "verification_status", "evaluation_split",
)


def apply_review(row, edits, *, permission_confirmed):
    unexpected = edits.keys() - set(EDITABLE_FIELDS)
    if unexpected:
        raise ValueError(f"Read-only manifest fields: {', '.join(sorted(unexpected))}")
    updated = row | {key: value.strip() for key, value in edits.items()}
    report = ValidationReport()
    validate_fields({key: value.strip() for key, value in updated.items()}, row["image_id"], report)
    if updated["verification_status"] == "verified" and not permission_confirmed:
        report.errors.append("Confirm the image's usage permission before marking it verified.")
    if report.errors:
        raise ValueError("\n".join(report.errors))
    return updated


def load_provenance(raw_dir: Path) -> dict:
    records = {}
    for path in sorted(raw_dir.glob("*/phase4_1_provenance.json")):
        for record in json.loads(path.read_text(encoding="utf-8"))["entries"]:
            image_id = record["image_id"]
            if image_id in records:
                raise ValueError(f"Duplicate provenance for {image_id}")
            records[image_id] = record
    return records


class ReviewManifest:
    def __init__(self, path: Path):
        self.path = path.resolve()
        self.original = self.path.read_bytes()
        self.encoding = "utf-8-sig" if self.original.startswith(b"\xef\xbb\xbf") else "utf-8"
        reader = csv.DictReader(io.StringIO(self.original.decode(self.encoding), newline=""), strict=True)
        self.headers = reader.fieldnames
        if not self.headers or len(self.headers) != len(FIELDS) or set(self.headers) != set(FIELDS):
            raise ValueError("The manifest header does not match the dataset validator.")
        self.rows = list(reader)
        if any(None in row or None in row.values() for row in self.rows):
            raise ValueError("A manifest row has the wrong number of columns.")
        ids = [row["image_id"].strip().casefold() for row in self.rows]
        if "" in ids or len(ids) != len(set(ids)):
            raise ValueError("The manifest contains a missing or duplicate image ID.")

    def counts(self):
        return Counter(row["verification_status"].strip() for row in self.rows), Counter(
            row["evaluation_split"].strip() for row in self.rows
        )

    def next_unverified(self, after: int = -1) -> int | None:
        for offset in range(1, len(self.rows) + 1):
            index = (after + offset) % len(self.rows)
            if index != after and self.rows[index]["verification_status"].strip() == "unverified":
                return index
        return None

    def save(self, index: int, edits: dict, *, permission_confirmed: bool) -> Path | None:
        updated = apply_review(self.rows[index], edits, permission_confirmed=permission_confirmed)
        if updated == self.rows[index]:
            return None

        rows = self.rows.copy()
        rows[index] = updated
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=self.headers)
        writer.writeheader()
        writer.writerows(rows)
        payload = output.getvalue().encode(self.encoding)

        lock = self.path.with_name(self.path.name + ".lock")
        try:
            lock.touch(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError("Another save is active or a previous save left a lock file.") from exc
        pending = None
        try:
            if self.path.read_bytes() != self.original:
                raise ValueError("The manifest changed on disk. Reopen the tool to use the latest version.")
            backup_dir = self.path.parent / "backups"
            backup_dir.mkdir(exist_ok=True)
            prefix = f"{self.path.stem}-{datetime.now():%Y%m%d-%H%M%S}-"
            with NamedTemporaryFile(dir=backup_dir, prefix=prefix, suffix=".csv", delete=False) as file:
                backup = Path(file.name)
                file.write(self.original)
                file.flush()
                os.fsync(file.fileno())
            with NamedTemporaryFile(dir=self.path.parent, suffix=".tmp", delete=False) as file:
                pending = Path(file.name)
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            if self.path.read_bytes() != self.original:
                raise ValueError("The manifest changed during the save. Reopen the tool.")
            os.replace(pending, self.path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
            lock.unlink(missing_ok=True)
        self.rows = rows
        self.original = payload
        return backup
