"""Score immutable predictions separately from development calibration and inference."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import numpy as np
from .hybrid import METHODS, OUT, read, save, sha, LABELS, ROOT, INDEX_SHA, guard, raster, counts, metrics, passed
from src.bridge_inspection.retrieval.retriever import FaissKnowledgeRetriever
from src.bridge_inspection.retrieval.vector import open_index, MiniLMEmbedder
from src.bridge_inspection.vision.structured import StructuredObservation
from src.bridge_inspection.vision.severity import assess_severity
from src.bridge_inspection.vision.pixel_cues import summarize


def fraction(a,b):
    return a/b if b else None


def detection(c):
    # Image/class presence, distinct from overlap and correct peak placement.
    tp=c["proposed"]-c["false_alarms"]
    return dict(tp=tp,fp=c["false_alarms"],fn=c["positives"]-tp,
                precision=fraction(tp,c["proposed"]),recall=fraction(tp,c["positives"]),
                f1=fraction(2*tp,c["proposed"]+c["positives"]))


def aggregate(totals):
    result={}
    for label,c in list(totals.items())+[("micro",sum(totals.values(),Counter()))]:
        result[label]=dict(metrics(c),detection=detection(c))
    return result


def time_stats(ts):
    return dict(median=float(np.median(ts)),p95=float(np.percentile(ts,95)),sum=sum(ts))


def score():
    protocol=read(OUT/"protocol.json")
    directory=OUT/"predictions"
    if sha(OUT/"extension.json")!=protocol["manifest"] or sha(ROOT/"dacl10k_samples.json")!=INDEX_SHA:
        raise ValueError("Changed test set")
    calibration=sha(OUT/"calibration.json")
    saved=[read(directory/(key+".json")) for key in protocol["photos"]]
    if any(r["calibration"]!=calibration for r in saved):
        raise ValueError("Mixed calibration")
    catalog=open_index(Path("outputs/knowledge_index"))
    retriever=FaissKnowledgeRetriever(catalog,MiniLMEmbedder(Path("outputs/embedding_cache")))
    retriever.tag_only=True
    details=[]
    rag_time=[]
    # Do not turn a region proposal into material evidence or a measured surface.
    for rec in saved:
        start=perf_counter()
        with np.load(directory/(rec["image"]+".npz")) as z:
            peaks={k:summarize(m) for k,m in zip(LABELS,z["hybrid"])}
        candidates=tuple(k for k,p in peaks.items() if p)
        obs=StructuredObservation(None,candidates or ("uncertain",),None,None,
            "Unverified location, component surface and material effect.","","model_uncertain")
        severity=assess_severity(obs)
        retrieval=retriever.retrieve(obs,severity) if candidates else None
        rag_time.append(perf_counter()-start)
        yes=[k for k in LABELS if rec["answers"][k]=="yes"]
        details.append(dict(image=rec["image"],peaks=peaks,candidates=candidates,yes=yes,
            unlocated=[k for k in yes if k not in candidates],
            severity=severity.level,reason=severity.justification,
            references=[(c.source_id,c.locator) for c in retrieval.references] if retrieval else []))
    rows=read(OUT/"extension.json")["rows"]
    ids=set(protocol["photos"].values())
    records={r["name"]:r for r in read(ROOT/"dacl10k_samples.json")["samples"] if r.get("name") in ids}
    totals={m:{k:Counter() for k in LABELS} for m in METHODS}
    detector={k:Counter() for k in LABELS}
    withheld=Counter()
    for r in rows:
        guard()
        key=r["sha256"]
        if protocol["photos"][key]!=r["image_id"]:
            raise ValueError("Wrong row")
        _,truth=raster(r,records[r["image_id"]],OUT)
        predictions=read(directory/(key+".json"))["answers"]
        with np.load(directory/(key+".npz")) as z:
            arrays={m:z[m] for m in METHODS}
        for i,k in enumerate(LABELS):
            if r["targets"][k] is None:
                for m in METHODS:
                    totals[m][k]["unknown"]+=1
                continue
            positive=bool(truth[i].any())
            yes=predictions[k]=="yes"
            detector[k].update(positives=int(positive),proposed=int(yes),false_alarms=int(yes and not positive),
                               unclear=int(predictions[k] not in ("yes","no")))
            for m in METHODS:
                c=counts(arrays[m][i],truth[i])
                totals[m][k].update(c)
                if m=="filtered" and c["proposed"] and not yes:
                    withheld["true_proposals" if positive else "false_proposals"]+=1
                    withheld["correct_peaks"]+=c["hits"]
    results={m:aggregate(v) for m,v in totals.items()}
    hybrid=results["hybrid"]
    raw=results["raw"]
    memory=[s for f in (OUT/"qwen").glob("session-*/worker.json") for s in
            read(f)["workers"]["switchable"]["memory_samples"]]
    summary=dict(photos=len(saved),methods=results,detector={k:detection(c) for k,c in detector.items()},
        positive_answers=sum(len(r["yes"]) for r in details),
        located_answers=sum(len(r["candidates"]) for r in details),
        positive_photos=sum(bool(r["yes"]) for r in details),
        all_positives_located=sum(bool(r["yes"]) and not r["unlocated"] for r in details),
        invalid_or_uncertain_answers=sum(v["unclear"] for v in detector.values()),
        detector_micro=detection(sum(detector.values(),Counter())),withheld_after_filter=withheld,
        minimum_available=min(s["available_physical_bytes"] for s in memory),
        peak_worker=max(s.get("process_peak_working_set_bytes",0) for s in memory),
        peak_segmentation=max(r["peak"] for r in saved),
        latency={k:time_stats([r[k] for r in saved]) for k in ("qwen","segmentation","combined")},
        retrieval_and_rules=time_stats(rag_time),candidate_photos=sum(bool(r["candidates"]) for r in details),
        guided_photos=sum(bool(r["references"]) for r in details),
        grades=Counter(r["severity"] for r in details),
        localization_gate=all(passed(hybrid[k]) for k in LABELS),
        recall_retained=hybrid["micro"]["pixel_recall"]>=raw["micro"]["pixel_recall"]-protocol["maximum_absolute_pixel_recall_loss"])
    save(OUT/"evidence.json",details)
    save(OUT/"summary.json",summary)
    print(summary["detector_micro"],summary["grades"],summary["localization_gate"])


if __name__=="__main__":
    score()
