"""Single final Windows evaluation of a frozen Colab candidate. No pickle loading."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
import psutil
from PIL import Image

from .segment import LABELS, BASE, REV, pixels, restore, sha
from .prepare import OUT, MANIFEST, verify_split, raster
from experiments.cpu_segments import data, guard, metrics, GATE, ROOT, OUT as OLD
from src.bridge_inspection.vision.pixel_cues import summarize


def session(raw):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(raw,options,providers=["CPUExecutionProvider"])


def predict(runtime, photo, thresholds):
    edge = runtime.get_inputs()[0].shape[-1]
    if edge not in (512,640):
        raise ValueError("Unexpected input resolution")
    x,fit,size = pixels(photo,edge)
    z = runtime.run(["logits"],{"pixels":x[None]})[0]
    if z.shape!=(1,4,edge//4,edge//4) or not np.isfinite(z).all():
        raise ValueError("Invalid logits")
    return {k:p>=t for k,p,t in zip(LABELS,restore(z[0],fit,size,edge),thresholds,strict=True)}


def passed(m):
    return (m["positives"]>=GATE["min_positive_images"] and
            (m["iou"] or 0)>=GATE["min_pooled_iou"] and
            (m["pixel_recall"] or 0)>=GATE["min_pixel_recall"] and
            (m["localized_precision"] or 0)>=GATE["min_localized_precision"] and
            (m["localized_recall"] or 0)>=GATE["min_localized_recall"])


def counts(mask, truth):
    peak = summarize(mask)
    present = bool(truth.any())
    tp = int((mask & truth).sum())
    return dict(tp=tp,fp=int(mask.sum())-tp,fn=int(truth.sum())-tp,
        positives=int(present),negatives=int(not present),proposed=int(bool(peak)),
        hits=int(bool(peak) and truth[tuple(reversed(peak["peak_xy"]))]),
        false_alarms=int(bool(peak) and not present),unknown=0)


def check(doc,raw,output=OUT):
    manifest = MANIFEST if output==OUT else sha(output/"extension.json")
    t = doc["selected"]["thresholds"]
    if (doc["classes"]!=LABELS or doc["model"]!=BASE or doc["revision"]!=REV or
            doc["manifest"]!=manifest or doc["gate"]!=GATE or
            doc.get("edge",512)!=(512 if output==OUT else 640) or
            doc["development"]!=sha(output/"development.zip") or
            doc["sha256"]!=sha256(raw).hexdigest() or
            doc["selected"]!=max(doc["history"],key=lambda i:i["macro_iou"]) or
            len(t)!=4 or any(v not in [i/20 for i in range(1,20)] for v in t)):
        raise ValueError("Unverified candidate")
    return t


def evaluate(path, refined=False):
    from .expand import DIR, extension
    output = DIR if refined else OUT
    result_file = output/"final.json"
    if result_file.exists():
        raise FileExistsError("Final evaluation already completed")
    guard()
    with ZipFile(path) as z:
        doc = json.loads(z.read("selection.json"))
        raw = z.read("damage.onnx")
    thresholds = check(doc,raw,output)
    if sha(ROOT/"split_manifest.json")!=MANIFEST:
        raise ValueError("Changed splits")
    frozen = output/"locked.json"
    lock = json.dumps(doc,sort_keys=True)
    if not frozen.exists():
        frozen.write_text(lock)
    if frozen.read_text()!=lock:
        raise ValueError("Selection already locked")
    start = perf_counter()
    runtime = session(raw)
    startup = perf_counter()-start
    if runtime.get_inputs()[0].shape[-1]!=doc.get("edge",512):
        raise ValueError("Wrong model geometry")
    if refined:
        rows,records,_,_ = extension()
        root = output
    else:
        rows,records = data()
        root = ROOT
    verify_split(rows)
    prior = json.loads((OLD/"forest.json").read_bytes())
    if not refined and {c["id"] for c in prior["cases"]}!={r["image_id"] for r in rows if r["split"]=="test"}:
        raise ValueError("Baseline mismatch")
    cases = []
    for r in rows:
        if r["split"]!="test":
            continue
        guard()
        key = r["image_id"]
        checkpoint = output/(key+".json")
        if not checkpoint.exists():
            with Image.open(root/r["image_path"]) as img:
                img.load()
                start = perf_counter()
                masks = predict(runtime,img,thresholds)
                elapsed = perf_counter()-start
            _,truth = raster(r,records[key],root)
            c = {k:counts(masks[k],m) if r["targets"][k] is not None else {"unknown":1}
                 for k,m in zip(LABELS,truth)}
            row = dict(id=key,seconds=elapsed,counts=c,model=doc["sha256"],
                       peak=psutil.Process().memory_info().peak_wset)
            tmp = checkpoint.with_suffix(".tmp")
            tmp.write_text(json.dumps(row))
            tmp.replace(checkpoint)
        case = json.loads(checkpoint.read_bytes())
        if case["model"]!=doc["sha256"] or case["id"]!=key:
            raise ValueError("Invalid checkpoint")
        cases.append(case)
    def aggregate(keys):
        totals = Counter()
        for c in cases:
            for k in keys:
                totals.update(c["counts"][k])
        return metrics(totals)
    per = {k:aggregate([k]) for k in LABELS}
    times = [r["seconds"] for r in cases]
    report = dict(per_class=per,micro=aggregate(LABELS),gate_passed=all(map(passed,per.values())),
                  model=doc["sha256"], startup_seconds=startup,median_seconds=float(np.median(times)),
                  p95_seconds=float(np.percentile(times,95)),peak_bytes=max(r["peak"] for r in cases),
                  photos=len(cases),manifest=doc["manifest"])
    if not refined:
        report["extra_trees"]={k:prior[k] for k in ("micro","per_class","median_seconds","peak_bytes")}
    result_file.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(result_file, report["micro"],"Localization gate passed:",report["gate_passed"])


if __name__=="__main__":
    import sys
    evaluate(Path(sys.argv[1]),"--refined" in sys.argv[2:])
