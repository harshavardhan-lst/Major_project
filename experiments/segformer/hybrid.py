"""Private paired analysis. No production configuration changes or model updates."""
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import sys

import numpy as np
from PIL import Image
import psutil
from scipy import ndimage
from .hybrid_detector import OUT, read, save, DIR, sha, LABELS, ADAPTER_GGUF_SHA256
from .evaluate import counts, check, metrics, passed, session, guard, summarize
from .segment import pixels, restore
from .prepare import ROOT, raster, GATE
from .expand import extension, INDEX_SHA

METHODS = ("raw","filtered","qwen_gate","hybrid")


def runtime():
    with ZipFile(Path.home()/"Downloads/BridgeInspect-refined.zip") as z:
        import json
        doc=json.loads(z.read("selection.json"))
        raw=z.read("damage.onnx")
    if doc!=read(DIR/"locked.json"):
        raise ValueError("Changed checkpoint")
    thresholds=check(doc,raw,DIR)
    return session(raw),thresholds


def probabilities(net,im):
    x,fit,size=pixels(im,640)
    z=net.run(["logits"],{"pixels":x[None]})[0]
    if z.shape!=(1,4,160,160) or not np.isfinite(z).all():
        raise ValueError("Invalid segmentation")
    return list(restore(z[0],fit,size,640))


def bins(p):
    return np.minimum(19,(20*p).astype(np.uint8))


def monotone(hist):
    """Pool adjacent bins whose empirical positive frequencies are reversed."""
    blocks=[]
    for i,(negative,positive) in enumerate(hist):
        if negative+positive==0:
            continue
        blocks.append((i,float(positive),float(positive+negative)))
        while len(blocks)>1:
            _,a,b=blocks[-2]
            j,c,d=blocks[-1]
            if a/b<=c/d:
                break
            blocks[-2:]=[(j,a+c,b+d)]
    if not blocks:
        raise ValueError("Missing calibration samples")
    result=np.zeros(20)
    start=0
    for j,hits,total in blocks:
        result[start:j+1]=hits/total
        start=j+1
    result[start:]=result[start-1]
    return result


def components(raw,idx,lut):
    labels,n=ndimage.label(raw,structure=np.ones((3,3)))
    size=np.bincount(labels.ravel(),minlength=n+1)
    score=np.bincount(labels.ravel(),weights=lut[idx].ravel(),minlength=n+1)/np.maximum(1,size)
    score[size<24]=-1
    score[0]=-1
    return labels,score,size


def calibrate():
    policy=read(OUT/"protocol.json")
    rows,recs,_,_=extension()
    rows=[r for r in rows if r["split"]=="validation"]
    if len(rows)!=64 or any(r["sha256"] in policy["photos"] for r in rows):
        raise ValueError("Invalid calibration split")
    net,thresholds=runtime()
    h=np.zeros((4,20,2),np.int64)
    cache=OUT/"development"
    cache.mkdir(exist_ok=True)
    for row in rows:
        guard()
        key=row["image_id"]
        f=cache/(key+".npz")
        im,truth=raster(row,recs[key])
        if not f.exists():
            probs=probabilities(net,im)
            np.savez_compressed(f,idx=np.stack([bins(p) for p in probs]),
                                raw=np.stack([p>=t for p,t in zip(probs,thresholds)]),truth=truth)
        with np.load(f) as data:
            ix=data["idx"]
            for i,k in enumerate(LABELS):
                if row["targets"][k] is not None:
                    h[i]+=np.bincount((2*ix[i]+truth[i]).ravel(),minlength=40).reshape(20,2)
    luts=[monotone(c) for c in h]
    stats=[[] for _ in LABELS]
    for row in rows:
        with np.load(cache/(row["image_id"]+".npz")) as data:
            raw,ix,truth=data["raw"],data["idx"],data["truth"]
        for i,k in enumerate(LABELS):
            if row["targets"][k] is None:
                continue
            labels,score,size=components(raw[i],ix[i],luts[i])
            hits=np.bincount(labels[truth[i]],minlength=len(size))
            stats[i].extend(zip(score[1:],size[1:],hits[1:]))
    filters={}
    for i,k in enumerate(LABELS):
        score,size,hits=np.array(stats[i]).T
        positives=h[i,:,1].sum()
        def assess(keep):
            tp=hits[keep].sum()
            return tp/(positives+size[keep].sum()-tp),tp
        best,base=assess(score>=-1)
        raw_iou=best
        cutoff=None
        for t in np.arange(0,1,.01):
            iou,tp=assess(score>=t)
            if tp>=base*policy["minimum_retained_pixel_tp"] and iou>best:
                best,cutoff=iou,float(t)
        filters[k]=dict(lut=luts[i].tolist(),cutoff=cutoff,raw_iou=raw_iou,filtered_iou=best)
        print(k,cutoff,raw_iou,best)
    save(OUT/"calibration.json",dict(filters=filters,development=[r["sha256"] for r in rows],
         protocol=sha(OUT/"protocol.json"),code=sha(Path(__file__)),thresholds=thresholds))


def fusion(prob, threshold, config, answer):
    raw=prob>=threshold
    filtered=raw
    if config["cutoff"] is not None:
        idx,scores,_=components(raw,bins(prob),np.array(config["lut"]))
        filtered=(scores>=config["cutoff"])[idx]
    def gate(mask):
        if answer=="yes" and summarize(mask):
            return mask
        return np.zeros_like(mask)
    return dict(raw=raw,filtered=filtered,qwen_gate=gate(raw),hybrid=gate(filtered))


def predict():
    config=read(OUT/"calibration.json")
    policy=read(OUT/"protocol.json")
    if (config["protocol"]!=sha(OUT/"protocol.json") or config["code"]!=sha(Path(__file__))
            or policy["adapter"]!=ADAPTER_GGUF_SHA256 or policy["segformer"]!=read(DIR/"locked.json")["sha256"]):
        raise ValueError("Frozen inputs changed")
    net,ts=runtime()
    directory=OUT/"predictions"
    directory.mkdir(exist_ok=True)
    for key,name in sorted(policy["photos"].items()):
        guard()
        dest=directory/(key+".json")
        if dest.exists():
            continue
        q=read(OUT/"qwen"/(key+".json"))
        path=OUT/"images"/(name+".jpg")
        if sha(path)!=key or q["image"]!=key or q["adapter"]!=policy["adapter"]:
            raise ValueError("Prediction binding mismatch")
        start=perf_counter()
        with Image.open(path) as photo:
            probs=probabilities(net,photo)
        elapsed=perf_counter()-start
        masks={m:[] for m in METHODS}
        for i,k in enumerate(LABELS):
            for m,mask in fusion(probs[i],ts[i],config["filters"][k],q["predictions"][k]).items():
                masks[m].append(mask)
        duration=perf_counter()-start
        np.savez_compressed(dest.with_suffix(".npz"),**masks)
        save(dest,dict(image=key,answers=q["predictions"],qwen=q["seconds"],segmentation=elapsed,
                       combined=duration+q["seconds"],peak=psutil.Process().memory_info().peak_wset,
                       calibration=sha(OUT/"calibration.json")))


if __name__=="__main__":
    {"calibrate":calibrate,"predict":predict}[sys.argv[1]]()
