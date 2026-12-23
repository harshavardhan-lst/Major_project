"""Pack only development pixels. Reuse the frozen 640-edge reference rasterizer."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image

from experiments.cpu_segments import (ROOT, CLASSES, GATE, MAPPING,
    annotation_targets, data, digest, frame, guard, reference)

OUT = Path("outputs/segformer")
MANIFEST = "39af171395d66d3a36ba557eb720fbf7d20ebfed14abcd175d825714dd643614"


def verify_split(rows):
    groups, fingerprints = {}, []
    for row in rows:
        group, code = row["bridge_group"], int(row["dhash"], 16)
        if group and groups.setdefault(group, row["split"]) != row["split"]:
            raise ValueError("Related bridges span splits")
        if any((code ^ prev).bit_count() <= 4 for prev in fingerprints):
            raise ValueError("Duplicate or near duplicate")
        fingerprints.append(code)


def raster(row, rec):
    path = ROOT / row["image_path"]
    src = annotation_targets(rec)
    if (not src or src["targets"] != row["targets"] or digest(path) != row["sha256"]
            or rec["filepath"] != row["source_path"]):
        raise ValueError(row["image_id"])
    with Image.open(path) as im:
        if im.size != (rec["metadata"]["width"], rec["metadata"]["height"]) or im.getexif().get(274,1) != 1:
            raise ValueError("Unexpected orientation or dimensions")
        photo = frame(im)
    for shape in rec["semseg_ground_truth_filled"]["polylines"]:
        if shape["label"] not in MAPPING:
            continue
        for points in shape["points"]:
            xy = np.asarray(points)
            # Annotation edges occasionally cross the image border. PIL clips to the frame.
            if xy.shape != (len(points),2) or not np.isfinite(xy).all() or xy.min() < -.003 or xy.max() > 1.003:
                raise ValueError("Invalid polygon")
    masks = np.stack([reference(rec, label, photo.size) for label in CLASSES])
    for mask, label in zip(masks, CLASSES):
        if mask.any() != (row["targets"][label] == "Yes"):
            raise ValueError("Raster mismatch " + row["image_id"])
    return photo, masks


def prepare():
    if digest(ROOT/"split_manifest.json") != MANIFEST:
        raise ValueError("Frozen manifest changed")
    rows, records = data()
    verify_split(rows)
    meta = json.loads((ROOT/"split_manifest.json").read_bytes())
    info = {k:meta[k] for k in ("license","source","license_url","source_revision","index_sha256")}
    info.update(manifest=MANIFEST, mapping=MAPPING, classes=CLASSES, gate=GATE, rows=[])
    stats = {key:Counter() for key in ("train","validation")}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT/"development.tmp"
    with ZipFile(tmp,"w") as z:
        for row in rows:
            split = row["split"]
            if split == "test":
                continue
            guard()
            photo, masks = raster(row, records[row["image_id"]])
            valid = [row["targets"][k] is not None for k in CLASSES]
            bits = np.zeros(masks.shape[1:], dtype="uint8")
            counts = stats[split]
            overlap = int((masks.sum(axis=0)>1).sum())
            counts.update(images=1, overlap_images=int(overlap>0), overlap_pixels=overlap)
            for i, k in enumerate(CLASSES):
                bits[masks[i]] |= 1 << i
                counts[k+"_unknown"] += int(not valid[i])
                counts[k+"_known_pixels"] += int(valid[i])*bits.size
                counts[k+"_positive"] += int(masks[i].any())
                counts[k+"_pixels"] += int(masks[i].sum())
            key = row["image_id"]
            buf = BytesIO()
            Image.fromarray(bits).save(buf,format="PNG")
            z.writestr(key+".png",buf.getvalue())
            z.write(ROOT/row["image_path"],key+".jpg")
            info["rows"].append(dict(key=key, split=split, valid=valid, sha256=row["sha256"]))
        info["stats"] = stats
        z.writestr("manifest.json", json.dumps(info))
    archive = OUT/"development.zip"
    tmp.replace(archive)
    audit = dict(stats=stats, sha256=digest(archive), size=archive.stat().st_size, mapping=MAPPING,
                 held_out_excluded=64, unknown_groups=sum(not r["bridge_group"] for r in rows))
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))
    print(audit)


if __name__ == "__main__":
    prepare()
    from .notebook import build
    build()
