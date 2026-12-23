"""Guarded, diagnostic-only spatial dependence test of the installed detector.

No crops, reference labels or free-text severity prompts. A changing answer is
a sensitivity result, not proof of damage or a physical extent measurement.
"""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageFilter
from experiments.cloud.phase12a.conversion import question
from experiments.phase14d.evidence import encoded_image
from src.bridge_inspection.vision.decomposed import parse_answer


def partitions(image):
    w,h=image.size
    # Keep the complete frame, orientation and scale. Soften boundaries so the
    # region edge itself does not create a sharp discontinuity.
    smooth=image.filter(ImageFilter.GaussianBlur(max(4,min(w,h)/24)))
    yield "control",smooth
    for axis,size in (("x",w),("y",h)):
        for k in range(3):
            lo,hi=k*size//3,(k+1)*size//3
            box=(lo,0,hi,h) if axis=="x" else (0,lo,w,hi)
            mask=Image.new("L",image.size)
            mask.paste(255,box)
            mask=mask.filter(ImageFilter.GaussianBlur(3))
            yield f"{axis}{k}_without", Image.composite(smooth,image,mask)
            yield f"{axis}{k}_only", Image.composite(image,smooth,mask)


def interpret(answers):
    if answers.get("control")!="no":
        return {"status":"blur_control_inconclusive"}
    zones={}
    for axis in "xy":
        pairs=[(answers.get(f"{axis}{k}_without"),answers.get(f"{axis}{k}_only")) for k in range(3)]
        if pairs.count(("no","yes"))!=1 or pairs.count(("yes","no"))!=2:
            return {"status":"not_uniquely_localized"}
        zones[axis]=pairs.index(("no","yes"))
    return {"status":"candidate_only","column":zones["x"],"row":zones["y"]}


def probe(job,server,row,image):
    start=perf_counter()
    labels=[k for k,v in row["evidence_fusion"].items() if v["decision"]=="yes"]
    answers={label:{} for label in labels}
    trace={"image_digest":sha256(image.tobytes()).hexdigest(),"answers":answers,"requests":[]}
    for name,view in partitions(image):
        active=[k for k in labels if name=="control" or answers[k]["control"]=="no"]
        if not active:
            break
        photo=encoded_image(view)
        for i,label in enumerate(active):
            prompt=question(label)
            reply=job.request(server,row,photo,f"spatial_{name}_{label}",prompt,12,adapter_on=True,cache=i>0)
            answers[label][name]=parse_answer(label,prompt,reply["raw"]).answer
            trace["requests"].append(dict(region=name,label=label,raw=reply["raw"],seconds=reply["seconds"]))
    trace["results"]={k:interpret(v) for k,v in answers.items()}
    trace["seconds"]=perf_counter()-start
    with (job.directory/"spatial.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(trace),file=f)
    return trace
