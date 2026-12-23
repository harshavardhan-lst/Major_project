"""Evaluate image-only regions against dacl10k polygons, without supplying labels to extraction."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from experiments.cloud.phase12a.conversion import MAPPING, annotation_targets
from experiments.cloud.phase12a.prepare import INDEX_SHA
from src.bridge_inspection.vision.pixel_cues import CUES, masks, summarize


def reference(record, label, size):
    result = Image.new("1", size)
    paint = ImageDraw.Draw(result)
    for shape in record["semseg_ground_truth_filled"]["polylines"]:
        if MAPPING.get(shape["label"]) == label:
            for points in shape["points"]:
                paint.polygon([(x * size[0], y * size[1]) for x, y in points], fill=1)
    return np.asarray(result)


def evaluate(root, records):
    counts = {label: Counter() for label in CUES}
    seconds = []
    cases = []
    for file in sorted((root / "checkpoints").glob("*.json")):
        row, = json.loads(file.read_bytes())["images"]
        path = root / "independent/images" / row["image"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Unexpected photograph")
        with Image.open(path) as image:
            start = perf_counter()
            predicted = masks(image)
            regions = {name: summarize(mask) for name, mask in predicted.items()}
            seconds.append(perf_counter()-start)
        targets = annotation_targets(records[path.stem])["targets"]
        for name, mask in predicted.items():
            if row["evidence_fusion"][name]["decision"] != "yes":
                continue
            truth = reference(records[path.stem], name, mask.shape[::-1])
            tally = counts[name]
            tally["findings"] += 1
            if targets[name] is None:
                tally["unknown_reference"] += 1
                continue
            tally["annotated"] += int(truth.any())
            if regions[name]:
                x, y = regions[name]["peak_xy"]
                hit = bool(truth[y,x])
                overlap = int((mask & truth).sum()) / int((mask | truth).sum())
                tally["proposed"] += 1
                tally["inside_polygon"] += int(hit)
                tally["iou_at_least_half"] += int(overlap >= .5)
                cases.append(dict(sha256=row["sha256"], label=name, region=regions[name], hit=hit, iou=overlap))
    return dict(counts=counts, cases=cases, images=len(seconds), median_seconds=median(seconds))


if __name__ == "__main__":
    raw = Path("data/phase12a/dacl10k_samples.json").read_bytes()
    if sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("Wrong annotation revision")
    records = {r["name"]: r for r in json.loads(raw)["samples"] if "name" in r}
    for name in ("assessment-v1", "delivery"):
        result = evaluate(Path("outputs") / name, records)
        print(name, result["counts"], result["median_seconds"])
        destination = Path("outputs/pixel-validation")
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / (name + "-known.json")).open("x") as out:
            json.dump(result, out, indent=2)

