"""Blind, resumable detector-only pass. Keep reference labels out of the worker."""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import json
import sys
from .segment import LABELS, sha
from .expand import DIR, GATE
from experiments.phase14d.validate import Job, ADAPTER_GGUF_SHA256

OUT = Path("outputs/hybrid")


def read(path):
    return json.loads(path.read_bytes())


def save(path,obj):
    if path.exists():
        raise FileExistsError(path)
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)


def freeze():
    manifest=OUT/"extension.json"
    photos={r["sha256"]:r["image_id"] for r in read(manifest)["rows"]}
    if len(photos)!=40:
        raise ValueError("Expected 40 distinct photos")
    save(OUT/"protocol.json",dict(photos=photos,manifest=sha(manifest),
        adapter=ADAPTER_GGUF_SHA256,segformer=read(DIR/"locked.json")["sha256"],
        gates=GATE,maximum_detection_seconds_median=35,minimum_final_precision=.8,
        minimum_final_recall=.5,minimum_retained_pixel_tp=.95,
        maximum_absolute_pixel_recall_loss=.05,minimum_ram_gib=1,
        method="64 development images only. Per class monotone pixel calibration (20 bins). "
        "Remove disconnected islands below 24 pixels, then choose minimum component mean "
        "confidence maximizing dev IoU retaining 95% of raw TP pixels, else keep raw. "
        "Require a local density peak and Qwen Yes. Missing support means abstain. "
        "Report raw, filtered, Qwen-only gate and hybrid. No grading without approved evidence."))


def detect():
    protocol=read(OUT/"protocol.json")
    folder=OUT/"qwen"
    folder.mkdir(exist_ok=True)
    todo=[key for key in sorted(protocol["photos"]) if not (folder/(key+".json")).exists()]
    if not todo:
        return
    run=folder/("session-"+str(len(list(folder.glob("session-*")))))
    run.mkdir()
    job=Job(run,SimpleNamespace(strategy="switchable",job_timeout=1100,request_timeout=45,
                                compact_cpu=True,cold_detector=False))
    try:
        with job.server("switchable") as server:
            job.attest_switch(server,Path("../Major_projects/images/crack_1.jpg"))
            for key in todo:
                p=OUT/"images"/(protocol["photos"][key]+".jpg")
                if sha(p)!=key:
                    raise ValueError("Photo changed")
                row=dict(image=key,requests=[],adapter=ADAPTER_GGUF_SHA256)
                started=perf_counter()
                job.detect(server,p,row)
                row["seconds"]=perf_counter()-started
                if set(row["predictions"])!=set(LABELS):
                    raise ValueError("Unexpected output")
                save(folder/(key+".json"),row)
    finally:
        save(run/"worker.json",job.data)


if __name__=="__main__":
    {"freeze":freeze,"detect":detect}[sys.argv[1]]()
