"""Stage a deterministic noncommercial validation cohort with no model access."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.cloud.phase12a.prepare import INDEX_SHA, README, REVISION, candidates, fetch, fingerprint, project_exclusions, write_json
from experiments.phase14d.evidence import LABELS

CRITERIA = Path(__file__).with_name("criteria.json")


def stage(output, originals, *, criteria_path=CRITERIA, prior_cohorts=()):
    criteria = json.loads(criteria_path.read_bytes())["cohort"]
    data = Path("data")
    previous = json.loads((data / "phase12a/split_manifest.json").read_bytes())["rows"]
    previous.extend(row for manifest in prior_cohorts for row in json.loads(manifest.read_bytes())["images"])
    excluded, fingerprints = project_exclusions(data)
    excluded.update(row["image_id"] for row in previous)
    excluded.update(path.stem for path in (data / "phase12a/images").glob("*.jpg"))
    fingerprints.extend((row["sha256"], int(row["dhash"], 16)) for row in previous)
    fingerprints.extend(fingerprint(path.read_bytes()) for path in originals)
    raw = (data / "phase12a/dacl10k_samples.json").read_bytes()
    if sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("Pinned dacl10k source annotation index changed.")
    pools, _, _ = candidates(json.loads(raw)["samples"], excluded)
    del raw
    rows = sorted(pools["test"], key=lambda row: sha256(f"{criteria['seed']}:{row['image_id']}".encode()).digest())
    output.mkdir(parents=True)
    (output / "images").mkdir()
    groups = {row["bridge_group"] for row in previous if row["bridge_group"]}
    chosen = []
    strata = [(label, criteria["positives_per_selection_class"]) for label in LABELS]
    strata += [("negative", criteria["negative_images"]), ("ambiguous", criteria["ambiguous_images"])]

    def eligible(row, stratum):
        values = list(row["targets"].values())
        if stratum == "negative":
            return all(value == "No" for value in values)
        if stratum == "ambiguous":
            return "Yes" not in values and None in values
        return row["targets"][stratum] == "Yes" and None not in values

    for stratum, quota in strata:
        count = 0
        for row in rows:
            group = row["bridge_group"]
            if row["image_id"] in excluded or (group and group in groups) or not eligible(row, stratum):
                continue
            image = fetch(row["source_path"], 12 * 2**20)
            digest, perceptual = fingerprint(image)
            excluded.add(row["image_id"])
            if any(other == digest or (code ^ perceptual).bit_count() <= 4 for other, code in fingerprints):
                continue
            fingerprints.append((digest, perceptual))
            if group:
                groups.add(group)
            (output / row["image_path"]).write_bytes(image)
            chosen.append(row | {"sha256": digest, "dhash": f"{perceptual:016x}", "selection_group": stratum})
            count += 1
            if count == quota:
                break
        if count != quota:
            raise ValueError(f"Insufficient independent source images for the {stratum} quota.")
    write_json(output / "references.json", {"source": README, "revision": REVISION, "license": "CC BY-NC 4.0",
                                         "seed": criteria["seed"], "images": chosen})
    write_json(output / "cohort.json", {"images": [{key: item[key] for key in ("image_path", "sha256")} for item in chosen]})
    print(f"Staged {len(chosen)} separate labeled source photos, {sum((output / r['image_path']).stat().st_size for r in chosen):,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("originals", type=Path, nargs=2)
    args = parser.parse_args()
    stage(args.output, args.originals)
