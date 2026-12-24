"""Build one fixed, non-overlapping dacl10k extension. Only fetch referenced JPEGs."""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from PIL import Image
from experiments.cloud.phase12a.prepare import (candidates,fetch,fingerprint,project_exclusions,
    ranking,read_json,INDEX_SHA)
from .prepare import ROOT,MANIFEST,guard,digest,verify_split,GATE

DIR = Path("outputs/segformer-refined")
PLAN = {"test": [16,16,16,16,16], "train":[240,240,80,80,128]}


def group(row):
    for i,key in enumerate(("exposed_reinforcement","crack","spalling","corrosion")):
        if row["targets"][key]=="Yes":
            return i
    return 4


def get(row, root=DIR):
    path = root/row["image_path"]
    try:
        if not path.exists():
            for attempt in range(3):
                try:
                    raw = fetch(row["source_path"], 12*2**20)
                    break
                except HTTPError as exc:
                    if exc.code != 429 or attempt == 2:
                        raise
                    sleep(max(60, int(exc.headers.get("Retry-After","60"))))
            with path.with_suffix(".tmp").open("wb") as f:
                f.write(raw)
            path.with_suffix(".tmp").replace(path)
        with Image.open(path) as im:
            if im.getexif().get(274,1)!=1 or im.format!="JPEG":
                raise ValueError("Bad image")
            im.verify()
        return fingerprint(path.read_bytes())
    except (OSError,ValueError,TimeoutError) as exc:
        print(row['image_id'],type(exc).__name__,getattr(exc,'code',''),flush=True)
        return None


def build(root=DIR, plan=PLAN):
    guard()
    (root/"images").mkdir(exist_ok=True,parents=True)
    dest = root/"extension.json"
    if dest.exists():
        raise FileExistsError(dest)
    if digest(ROOT/"split_manifest.json")!=MANIFEST or digest(ROOT/"dacl10k_samples.json")!=INDEX_SHA:
        raise ValueError("Source changed")
    old = read_json(ROOT/"split_manifest.json")["rows"]
    if root != DIR:
        old += read_json(DIR/"extension.json")["rows"]
    excluded,signatures = project_exclusions(Path("data"))
    for r in old:
        excluded.add(r["image_id"])
        signatures.append((r["sha256"],int(r["dhash"],16)))
    for folder in ("assessment-v1","delivery"):
        for r in read_json(Path("outputs")/folder/"independent/references.json")["images"]:
            excluded.add(r["image_id"])
            signatures.append((r["sha256"],int(r["dhash"],16)))
    for img in Path("..","Major_projects","images").glob("*.jpg"):
        signatures.append(fingerprint(img.read_bytes()))
    for folder in (Path("experiments"), Path("outputs"), ROOT):
        excluded.update(p.stem for p in folder.rglob("dacl10k*.jpg") if root not in p.parents)
    samples = read_json(ROOT/"dacl10k_samples.json")["samples"]
    pools,_,_ = candidates(samples,excluded)
    records = {r["name"]:r for r in samples if r.get("name")}
    chosen = []
    skipped = Counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for split,counts in plan.items():
            for g,n in enumerate(counts):
                ordered = sorted([r for r in pools[split] if group(r)==g],
                                 key=lambda r:ranking("refined:"+r["image_id"]))
                added=0
                while added<n:
                    guard()
                    batch=ordered[:min(n-added,32)]
                    if not batch:
                        raise RuntimeError((split,g,added,skipped))
                    ordered=ordered[len(batch):]
                    missing = 0
                    for row,result in zip(batch,pool.map(lambda r: get(r,root),batch)):
                        if result is None:
                            missing+=1
                            skipped["download_or_format"]+=1
                            continue
                        raw_hash,code=result
                        if any(raw_hash==prev or (code^p).bit_count()<=4 for prev,p in signatures):
                            skipped["duplicate"]+=1
                            continue
                        with Image.open(root/row["image_path"]) as photo:
                            meta = records[row["image_id"]]["metadata"]
                            if photo.size!=(meta["width"],meta["height"]):
                                skipped["metadata"]+=1
                                continue
                        signatures.append(result)
                        chosen.append(row|dict(sha256=raw_hash,dhash=f"{code:016x}"))
                        added+=1
                    print(split,g,added,n,skipped,flush=True)
                    if missing>=8:
                        raise RuntimeError("Source unavailable. Resume with cached files.")
    verify_split(old+chosen)
    dest.write_text(json.dumps(dict(plan=plan,rows=chosen,excluded=len(excluded),
                                    skipped=skipped,original=MANIFEST,gate=GATE),indent=2))


def extension():
    path = DIR/"extension.json"
    doc = read_json(path)
    old = read_json(ROOT/"split_manifest.json")["rows"]
    extra = doc["rows"]
    if (doc["original"]!=MANIFEST or digest(ROOT/"split_manifest.json")!=MANIFEST
            or digest(ROOT/"dacl10k_samples.json")!=INDEX_SHA or doc["gate"]!=GATE
            or Counter(r["split"] for r in extra)!={"train":768,"test":80}):
        raise ValueError("Invalid extension")
    verify_split(old+extra)
    rows = [r for r in old if r["split"]!="test"] + extra
    keys = {r["image_id"] for r in rows}
    records = {r["name"]:r for r in read_json(ROOT/"dacl10k_samples.json")["samples"] if r.get("name") in keys}
    if len(records)!=len(rows):
        raise ValueError("Missing or duplicate image")
    return rows,records,{r["image_id"] for r in extra},digest(path)


if __name__=="__main__":
    build()
