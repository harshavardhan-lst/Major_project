"""Build or materialize the private, reproducible dacl10k image splits."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from PIL import Image, ImageOps

from .conversion import annotation_targets, examples, QUESTIONS

INDEX_SHA = "329e842ee83c700c3717b629ea199faa7a9d3451b2d5fff5923b5f44e8abc588"
REVISION = "7aa4a3e6fd8818d94bdf51b9d02ea0443808f68b"
SOURCE = f"https://huggingface.co/datasets/Voxel51/dacl10k/resolve/{REVISION}/"
README = "https://github.com/phiyodr/dacl10k-toolkit#-data"
SIZES = {"test": 64, "validation": 64, "train": 512}
SEED = "bridgeinspect-12a-v1"
IMAGE_ID = re.compile(r"dacl10k_v2_(train|validation)_\d{4}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def digest(data):
    return sha256(data).hexdigest()


def fetch(path, limit):
    for attempt in range(3):
        try:
            with urlopen(SOURCE + path, timeout=35) as response:
                value = response.read(limit + 1)
            if len(value) > limit:
                raise ValueError(f"Download exceeded the expected size cap: {path}")
            return value
        except (HTTPError, URLError, TimeoutError) as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                raise
            sleep(2**attempt)


def fingerprint(data):
    with Image.open(BytesIO(data)) as photo:
        photo = ImageOps.exif_transpose(photo).convert("L")
        pixels = list(photo.resize((9, 8), Image.Resampling.LANCZOS).getdata())
    code = 0
    for y in range(0, 72, 9):
        for x in range(8):
            code = (code << 1) | (pixels[y + x] > pixels[y + x + 1])
    return digest(data), code


def project_exclusions(data_root):
    with (data_root / "dataset/annotations.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    signatures = [fingerprint((data_root / row["image_path"]).read_bytes()) for row in rows]
    return {row["image_id"] for row in rows}, signatures


def checked_relative(record):
    name = record["name"]
    matched = IMAGE_ID.fullmatch(name)
    source = PurePosixPath(record["filepath"])
    if not matched or record["tags"] != [matched[1]] or not re.fullmatch(r"data/data_\d+/" + name + r"\.jpg", str(source)):
        raise ValueError("Unexpected dacl10k record path or split.")
    return str(source)


def ranking(image_id):
    return digest(f"{SEED}:{image_id}".encode())


def candidates(records, excluded):
    available = Counter()
    eligible = Counter()
    pools = defaultdict(list)
    seen = set()
    for record in records:
        original = "/".join(record.get("tags", []))
        available[original] += 1
        labels = annotation_targets(record)
        if labels is None:
            continue
        eligible[original] += 1
        path = checked_relative(record)
        image_id = record["name"]
        if image_id in seen:
            raise ValueError(f"Repeated dacl10k image ID: {image_id}")
        seen.add(image_id)
        if image_id in excluded:
            continue
        split = "test" if original == "validation" else ("validation" if int(ranking(image_id)[:8], 16) % 5 == 0 else "train")
        pools[split].append({"image_id": image_id, "source_path": path, "source_split": original, "split": split,
                             "image_path": f"images/{image_id}.jpg", "bridge_group": record.get("bridge_id"), **labels})
    return pools, available, eligible


def stratified(rows):
    def strata(row):
        if row["no_visible_target_damage"]:
            return ["no_visible_target_damage"]
        return [name for name, answer in row["targets"].items() if answer == "Yes"] or ["ambiguous_only"]

    counts = Counter(key for row in rows for key in strata(row))
    buckets = defaultdict(deque)
    for row in sorted(rows, key=lambda x: ranking(x["image_id"])):
        bucket = min(strata(row), key=lambda key: (counts[key], key))
        buckets[bucket].append(row)
    while any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key]:
                yield buckets[key].popleft()


def load_cached(row, root):
    path = root / row["image_path"]
    if not path.is_file():
        data = fetch(row["source_path"], 24 * 2**20)
        if row.get("sha256") and digest(data) != row["sha256"]:
            raise ValueError(f"Downloaded image checksum mismatch: {row['image_id']}")
        path.write_bytes(data)
    return path.read_bytes()


def materialize(rows, root, workers=10):
    (root / "images").mkdir(parents=True, exist_ok=True)

    def verify(row):
        data = load_cached(row, root)
        if digest(data) != row["sha256"]:
            raise ValueError(f"Cached image checksum mismatch: {row['image_id']}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(verify, rows):
            pass


def summary(rows):
    return {"images": len(rows), "sft_examples": sum(1 for _ in examples(rows)),
            "multilabel_positives": sum(list(row["targets"].values()).count("Yes") > 1 for row in rows),
            "no_visible_target_damage": sum(row["no_visible_target_damage"] for row in rows),
            "no_target_with_other_damage": sum(row["no_visible_target_damage"] and bool(row["other_damage"]) for row in rows),
            "targets": {name: {kind: sum(row["targets"][name] == value for row in rows)
                               for kind, value in (("yes", "Yes"), ("no", "No"), ("unknown", None))} for name in QUESTIONS}}


def build(data_root, output, workers, sizes=SIZES):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("split_manifest.json", "class_distribution.json")):
        raise FileExistsError("Choose a fresh manifest directory to preserve the existing split.")
    index = output / "dacl10k_samples.json"
    if not index.exists():
        index.write_bytes(fetch("samples.json", 80 * 2**20))
    raw = index.read_bytes()
    if digest(raw) != INDEX_SHA:
        raise ValueError("Pinned dacl10k annotation index checksum mismatch.")
    excluded, fingerprints = project_exclusions(data_root)
    pools, available, eligible = candidates(json.loads(raw)["samples"], excluded)
    del raw
    (output / "images").mkdir(exist_ok=True)
    chosen, exact = [], {fingerprint[0] for fingerprint in fingerprints}
    known_groups, rejected = {}, Counter()

    def inspect(row):
        try:
            return fingerprint(load_cached(row, output))
        except (OSError, ValueError) as error:
            print(f"Skipped {row['image_id']}: {error}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for split, size in sizes.items():
            ordered = iter(stratified(pools[split]))
            count = 0
            while count < size:
                batch = [row for _, row in zip(range(min(3 * workers, size - count)), ordered)]
                if not batch:
                    raise RuntimeError(f"Only {count} usable images were found for {split}.")
                for row, result in zip(batch, pool.map(inspect, batch), strict=True):
                    if result is None:
                        rejected["unavailable_or_invalid"] += 1
                        continue
                    sha, code = result
                    group = row["bridge_group"]
                    if sha in exact or any((code ^ existing).bit_count() <= 4 for _, existing in fingerprints):
                        rejected["duplicate_or_near_duplicate"] += 1
                        continue
                    if group and known_groups.setdefault(group, split) != split:
                        rejected["overlapping_bridge_group"] += 1
                        continue
                    fingerprints.append(result)
                    exact.add(sha)
                    chosen.append(row | {"sha256": sha, "dhash": f"{code:016x}"})
                    count += 1
                print(f"{split}: {count}/{size}", flush=True)
    manifest = {"source_revision": REVISION, "index_sha256": INDEX_SHA, "seed": SEED, "source": README,
                "license": "CC BY-NC 4.0", "license_url": "https://creativecommons.org/licenses/by-nc/4.0/",
                "reviewed_project_manifest_sha256": digest((data_root / "dataset/annotations.csv").read_bytes()),
                "rows": chosen}
    write_json(output / "split_manifest.json", manifest)
    write_json(output / "class_distribution.json", {"source_image_counts": available, "usable_annotated_records": eligible,
               "excluded_local_ids": len(excluded), "rejections": rejected, "known_bridge_groups": len(known_groups),
               "splits": {split: summary([row for row in chosen if row["split"] == split]) for split in sizes}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/phase12a"))
    parser.add_argument("--workers", type=int, default=10, choices=range(1, 17))
    args = parser.parse_args()
    build(args.data_root, args.output, args.workers)
