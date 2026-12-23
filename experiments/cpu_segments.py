"""Reproducible CPU-only segmentation experiment. No application imports or model changes."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
from PIL import Image
import psutil
from scipy import ndimage as ndi
from experiments.cloud.phase12a.conversion import MAPPING, annotation_targets
from experiments.cloud.phase12a.prepare import INDEX_SHA
from experiments.validate_pixel_cues import reference

ROOT = Path("data/phase12a")
OUT = Path("outputs/segmentation")
CLASSES = ("crack", "corrosion", "spalling", "exposed_reinforcement")
GATE = dict(min_pooled_iou=.5, min_pixel_recall=.5, min_localized_precision=.8,
            min_localized_recall=.5, min_positive_images=5)
SEED = 42


def save(name, value):
    with (OUT / name).open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def guard():
    free = psutil.virtual_memory().available
    if free < 2**30:
        raise MemoryError("Below 1 GiB available RAM")
    return free


def data():
    guard()
    rows = json.loads((ROOT / "split_manifest.json").read_bytes())["rows"]
    if Counter(i["split"] for i in rows) != {"train":512, "validation":64, "test":64}:
        raise ValueError("Wrong split")
    if any(len({i[key] for i in rows}) != len(rows) for key in ("image_id","sha256")):
        raise ValueError("Repeated photograph")
    raw = (ROOT / "dacl10k_samples.json").read_bytes()
    if sha256(raw).hexdigest() != INDEX_SHA:
        raise ValueError("Changed source annotations")
    ids = {r["image_id"] for r in rows}
    records = {i["name"]:i for i in json.loads(raw)["samples"] if i.get("name") in ids}
    del raw
    return rows, records


def audit():
    rows, records = data()
    counts = {s:Counter() for s in ("train","validation","test")}
    bounds = []
    for r in rows:
        rec = records[r["image_id"]]
        path = ROOT / r["image_path"]
        src = annotation_targets(rec)
        if digest(path)!=r["sha256"] or not src or src["targets"]!=r["targets"] or rec["filepath"]!=r["source_path"]:
            raise ValueError(r["image_id"])
        with Image.open(path) as image:
            if image.size != (rec["metadata"]["width"],rec["metadata"]["height"]) or image.getexif().get(274,1)!=1:
                raise ValueError("Check image orientation " + path.name)
            image.verify()
        for p in rec["semseg_ground_truth_filled"]["polylines"]:
            if p["label"] in MAPPING:
                counts[r["split"]][p["label"]]+=1
                for polygon in p["points"]:
                    coords=np.asarray(polygon)
                    if not np.isfinite(coords).all():
                        raise ValueError("Invalid polygon")
                    bounds.extend([float(coords.min()),float(coords.max())])
    print("Verified",len(rows),counts,min(bounds),max(bounds))
    save("audit.json",dict(mapping=MAPPING,split_polygons=counts,coordinate_range=[min(bounds),max(bounds)],
                           manifest=digest(ROOT/"split_manifest.json"),annotation_index=INDEX_SHA,gate=GATE))


def features(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((384,384), Image.Resampling.LANCZOS)
    r,g,b = np.asarray(rgb, dtype=np.float32).transpose(2,0,1)
    y = .299*r + .587*g + .114*b
    red, yellow = r-g, g-b
    channels = [y,red,yellow,(r-b)/(y+20), y-y.mean(),red-red.mean(),yellow-yellow.mean()]
    for scale in (1,3,9):
        blurred = ndi.gaussian_filter(y,scale)
        gy,gx = np.gradient(blurred)
        gy *= scale
        gx *= scale
        gyy,gyx = np.gradient(gy)
        gxy,gxx = np.gradient(gx)
        trace = (gxx+gyy)*scale
        spread = np.hypot(gxx-gyy,gxy+gyx)*scale
        channels.extend([y-blurred,np.hypot(gx,gy),trace+spread, trace-spread])
        size = 6*scale+1
        def mean(a):
            return ndi.uniform_filter(a,size)
        xx,yy,xy = mean(gx*gx),mean(gy*gy),mean(gx*gy)
        channels.extend([np.sqrt(np.maximum(0,mean(y*y)-mean(y)**2)),
                         np.hypot(xx-yy,2*xy)/(xx+yy+1),xx+yy,
                         mean(red),mean(yellow), red-mean(red),
                         mean(np.abs(y-blurred))])
    return np.stack(channels,axis=-1)


def collect():
    rows,records = data()
    rng = np.random.default_rng(SEED)
    samples = []
    for row in rows:
        if row["split"] != "train":
            continue
        guard()
        with Image.open(ROOT/row["image_path"]) as im:
            x=features(im)
        h,w,n=x.shape
        rec=records[row["image_id"]]
        y=np.stack([reference(rec,k,(w,h)).ravel().astype(np.int8) if row["targets"][k] is not None
                    else np.full(h*w,-1,np.int8) for k in CLASSES],axis=1)
        # Uniform background and rare-class pixels. Retain overlapping labels.
        selected=[rng.choice(h*w,260,replace=False)]
        for i in range(len(CLASSES)):
            pos=np.flatnonzero(y[:,i]==1)
            if pos.size:
                selected.append(rng.choice(pos,min(220,pos.size),replace=False))
        indices=np.unique(np.concatenate(selected))
        samples.append((x.reshape(-1,n)[indices], y[indices]))
        if len(samples)%128==0:
            print("Sampled images",len(samples),flush=True)
    return tuple(np.concatenate(arr) for arr in zip(*samples))


def train():
    import joblib
    import sklearn
    from sklearn.ensemble import ExtraTreesClassifier
    start=perf_counter()
    audit_record=json.loads((OUT/"audit.json").read_bytes())
    if audit_record["manifest"]!=digest(ROOT/"split_manifest.json"):
        raise ValueError("Split changed")
    x,y=collect()
    results={}
    for i,label in enumerate(CLASSES):
        guard()
        known=y[:,i]>=0
        classifier=ExtraTreesClassifier(n_estimators=48, max_depth=16, min_samples_leaf=6,
                                        max_features="sqrt",random_state=SEED,n_jobs=2)
        classifier.fit(x[known],y[known,i])
        dest=OUT/(label+".joblib")
        with dest.open("xb") as out:
            joblib.dump(classifier,out,compress=1)
        results[label]=dict(known_pixels=int(known.sum()),positive_pixels=int((y[:,i]==1).sum()),
                            sha256=digest(dest),bytes=dest.stat().st_size)
        print(label,results[label],flush=True)
    save("training.json",dict(models=results,seconds=perf_counter()-start,seed=SEED,sklearn=sklearn.__version__,
                              peak_bytes=psutil.Process().memory_info().peak_wset))


def load_models():
    import joblib
    metadata=json.loads((OUT/"training.json").read_bytes())
    models={}
    for label in CLASSES:
        path=OUT/(label+".joblib")
        if digest(path)!=metadata["models"][label]["sha256"]:
            raise ValueError("Model changed")
        models[label]=joblib.load(path)
    return models


def frame(image):
    image=image.convert("RGB")
    image.thumbnail((640,640),Image.Resampling.LANCZOS)
    return image


def probabilities(photo, models):
    x=features(photo)
    h,w,n=x.shape
    response={}
    for label,model in models.items():
        prob=model.predict_proba(x.reshape(-1,n))[:,1].reshape(h,w).astype("f")
        # Interpolate probability, never the annotation or a final binary mask.
        response[label]=np.asarray(Image.fromarray(prob).resize(photo.size,Image.Resampling.BILINEAR))
    return response


def validation():
    rows,records=data()
    models=load_models()
    thresholds=np.arange(1,20)/20
    counts={k:np.zeros((len(thresholds),3),np.int64) for k in CLASSES}
    for row in rows:
        if row["split"]!="validation":
            continue
        guard()
        with Image.open(ROOT/row["image_path"]) as im:
            photo=frame(im)
        pred=probabilities(photo,models)
        for k,p in pred.items():
            if row["targets"][k] is None:
                continue
            truth=reference(records[row["image_id"]],k,photo.size)
            for idx,t in enumerate(thresholds):
                mask=p>=t
                hits=np.count_nonzero(mask & truth)
                counts[k][idx]+=(hits,np.count_nonzero(mask)-hits,np.count_nonzero(truth)-hits)
    chosen={}
    for k,totals in counts.items():
        iou=totals[:,0]/np.maximum(1,totals.sum(axis=1))
        idx=int(np.argmax(iou))
        chosen[k]=dict(threshold=float(thresholds[idx]),validation_iou=float(iou[idx]),grid_counts=totals.tolist())
        print(k,thresholds[idx],iou[idx],flush=True)
    save("frozen.json",dict(classes=chosen,gate=GATE,training=digest(OUT/"training.json"),
                            manifest=digest(ROOT/"split_manifest.json"),code=digest(Path(__file__)),
                            baseline=digest(Path("src/bridge_inspection/vision/pixel_cues.py"))))


def ratio(a,b):
    return a/b if b else None


def metrics(c):
    n=c["tp"]
    return dict(c) | dict(iou=ratio(n,n+c["fp"]+c["fn"]),dice=ratio(2*n,2*n+c["fp"]+c["fn"]),
        pixel_recall=ratio(n,n+c["fn"]),pixel_precision=ratio(n,n+c["fp"]),
        localized_precision=ratio(c["hits"],c["proposed"]),localized_recall=ratio(c["hits"],c["positives"]),
        false_detection_rate=ratio(c["false_alarms"],c["negatives"]))


def frozen():
    policy=json.loads((OUT/"frozen.json").read_bytes())
    for key,path in (("training",OUT/"training.json"),("code",Path(__file__)),
                     ("manifest",ROOT/"split_manifest.json"),("baseline",Path("src/bridge_inspection/vision/pixel_cues.py"))):
        if policy[key]!=digest(path):
            raise ValueError("Changed protocol: "+key)
    return {k:policy["classes"][k]["threshold"] for k in CLASSES}


def segment(photo,models,thresholds):
    return {k:p>=thresholds[k] for k,p in probabilities(photo,models).items()}


def test_split(method):
    from src.bridge_inspection.vision.pixel_cues import masks,summarize
    from statistics import median
    thresholds=frozen()
    if method not in ("baseline","forest"):
        raise ValueError(method)
    models=load_models() if method=="forest" else None
    rows,records=data()
    totals={k:Counter(dict.fromkeys("tp fp fn hits proposed positives negatives false_alarms unknown".split(),0))
            for k in CLASSES}
    timings=[]
    cases=[]
    for row in rows:
        if row["split"]!="test":
            continue
        guard()
        with Image.open(ROOT/row["image_path"]) as im:
            im.load()
            start=perf_counter()
            photo=frame(im)
            predicted=masks(photo) if models is None else segment(photo,models,thresholds)
            regions={k:summarize(p) for k,p in predicted.items()}
            timings.append(perf_counter()-start)
        case={"id":row["image_id"],"seconds":timings[-1],"regions":regions,"counts":{}}
        for k,p in predicted.items():
            if row["targets"][k] is None:
                totals[k]["unknown"]+=1
                continue
            truth=reference(records[row["image_id"]],k,photo.size)
            present=bool(truth.any())
            if present!=(row["targets"][k]=="Yes"):
                raise ValueError("Raster mismatch")
            tp=int((truth & p).sum())
            peak=regions[k]
            hit=False
            if peak:
                x,y=peak["peak_xy"]
                hit=bool(truth[y,x])
            count=dict(tp=tp,fp=int(p.sum())-tp,fn=int(truth.sum())-tp,positives=int(present),
                       negatives=int(not present),proposed=int(bool(peak)),hits=int(hit),
                       false_alarms=int(bool(peak) and not present))
            totals[k].update(count)
            case["counts"][k]=count
        cases.append(case)
    by_class={k:metrics(c) for k,c in totals.items()}
    result=dict(method=method,per_class=by_class,micro=metrics(sum(totals.values(),Counter())),
                median_seconds=median(timings),p95_seconds=float(np.percentile(timings,95)),
                peak_bytes=psutil.Process().memory_info().peak_wset,
                gate_passed=all(c["positives"]>=GATE["min_positive_images"] and
                    (c["iou"] or 0)>=GATE["min_pooled_iou"] and
                    (c["pixel_recall"] or 0)>=GATE["min_pixel_recall"] and
                    (c["localized_precision"] or 0)>=GATE["min_localized_precision"] and
                    (c["localized_recall"] or 0)>=GATE["min_localized_recall"] for c in by_class.values()))
    print(json.dumps(result),flush=True)
    save(method+".json",result | {"cases":cases,"freeze_sha256":digest(OUT/"frozen.json")})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("audit","train","validation","baseline","forest"))
    stage=parser.parse_args().stage
    if stage in ("baseline","forest"):
        test_split(stage)
    else:
        {"audit":audit,"train":train,"validation":validation}[stage]()
