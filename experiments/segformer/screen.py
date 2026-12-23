"""Offline only. Limits are fractions of the reviewed component surface in view.
Each class needs [localized_upper_bound, widespread_lower_bound] and a
separately supported material effect. No default engineering thresholds.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
from backend.visual_review import EFFECTS
from src.bridge_inspection.vision.severity import VisualAttributes, assess_severity
from src.bridge_inspection.vision.structured import StructuredObservation
from src.bridge_inspection.vision.pixel_cues import summarize
from .segment import LABELS

ORDER = ("Low","Moderate","High")
NAMES = dict(crack="cracking",corrosion="rust",spalling="concrete loss",
             exposed_reinforcement="exposed steel")


def assess_photo(photo_path, report, reviewed_surface, observations, policy, candidate, *, refined=False):
    """Local, offline adapter. Do not run a failed or untested candidate on user photos.

    reviewed_surface is a boolean ROI in the 640-edge evaluation frame, not a
    damage mask. The reviewer must identify the same surface as the findings.
    """
    from zipfile import ZipFile
    from PIL import Image
    from .evaluate import OUT, check, guard, predict, session
    from .expand import DIR
    from .segment import sha

    digest = sha(photo_path)
    if (report.get("run_kind") != "model" or report.get("image_sha256") != digest
            or observations.get("image_sha256") != digest):
        raise ValueError("Photo, model report and review must match")
    obs = report["vision"]["observation"]
    if obs.get("response_status") != "parsed" or not obs.get("visible_evidence"):
        return Screening(digest,(),reason="the visible findings need confirmation")
    labels = tuple(k for k in LABELS if k in obs["damage_types"])
    output = DIR if refined else OUT
    evaluation = output/"final.json"
    if not evaluation.exists() or not json.loads(evaluation.read_bytes()).get("gate_passed"):
        return Screening(digest,labels,reason="damage localization has not passed validation")
    final = json.loads(evaluation.read_bytes())
    guard()
    with ZipFile(candidate) as archive:
        doc = json.loads(archive.read("selection.json"))
        if doc != json.loads((output/"locked.json").read_bytes()) or doc["sha256"] != final["model"]:
            raise ValueError("Candidate differs from the tested model")
        raw = archive.read("damage.onnx")
    thresholds = check(doc,raw,output)
    with Image.open(photo_path) as image:
        masks = predict(session(raw),image,thresholds)
    extra = any(summarize(mask) for k,mask in masks.items() if k not in labels)
    return screen(digest,obs["damage_types"],masks,reviewed_surface,observations.get("effects",{}),
                  policy,model_sha=doc["sha256"],evaluation=final,
                  clear=observations.get("clear") is True,
                  surface_verified=observations.get("surface_verified") is True,
                  complete=not extra and observations.get("complete") is True)


@dataclass(frozen=True)
class Screening:
    image: str
    labels: tuple
    level: str = "Uncertain"
    reason: str = "verified observations are missing"
    measurements: tuple = ()
    policy: str = ""


def screen(image, supported, masks, surface, effects, policy, *, model_sha, evaluation,
           clear=False, surface_verified=False, complete=False):
    """Use authenticated, independently validated inputs only, in one common pixel frame."""
    labels = tuple(k for k in LABELS if k in supported)
    def stop(reason):
        return Screening(image,labels,reason=reason)

    if not labels or set(supported)!=set(labels) or not complete or not clear:
        return stop("a clear view and all findings need confirmation")
    if (not model_sha or evaluation.get("model")!=model_sha or evaluation.get("gate_passed") is not True):
        return stop("damage localization has not passed validation")
    if (not surface_verified or not isinstance(surface,np.ndarray) or surface.dtype!=bool
            or surface.ndim!=2 or not surface.any()):
        return stop("the visible component boundary needs review")
    if (not policy.get("approved_by") or not policy.get("engineering_reference")
            or policy.get("version") in (None,"","draft")):
        return stop("the measurement criteria need engineering approval")
    rows = []
    for label in labels:
        mask = masks.get(label)
        if (not isinstance(mask,np.ndarray) or mask.dtype!=bool or mask.shape!=surface.shape
                or (mask & ~surface).any()):
            return stop("the damage and component boundaries disagree")
        peak = summarize(mask)
        if not peak:
            return stop("damage location needs confirmation")
        effect = effects.get(label)
        appearance = EFFECTS[label].get(effect)
        if not appearance:
            return stop("the material effect needs confirmation")
        limits = policy["coverage_limits"].get(label)
        if (not isinstance(limits,list) or len(limits)!=2
                or not all(type(x) in (int,float) for x in limits) or not 0<limits[0]<limits[1]<1):
            return stop("the coverage limits need review")
        fraction = int(mask.sum())/int(surface.sum())
        extent = "localized" if fraction<=limits[0] else "widespread" if fraction>=limits[1] else "distributed"
        location = peak["region"]
        obs = StructuredObservation(None,(label,),location,effect,None,"","parsed")
        grade = assess_severity(obs,attributes=VisualAttributes(extent,appearance,location,effect))
        if grade.level not in ORDER:
            return stop("the visual grade needs review")
        rows.append(dict(label=label,level=grade.level,extent=extent,effect=effect,
                         fraction=fraction,location=location,rule=grade.rules_fired))
    primary = max(rows,key=lambda r:ORDER.index(r["level"]))
    policy_id = sha256(json.dumps(policy,sort_keys=True).encode()).hexdigest()
    return Screening(image,labels,primary["level"],primary["extent"]+" "+NAMES[primary["label"]]+
                     " with "+primary["effect"],tuple(rows),policy_id)


def compare(a,b):
    """Return exactly three lines. The priority concerns earlier professional inspection."""
    def line(i,r):
        names = ", ".join(NAMES[k] for k in r.labels)
        return f"Bridge {i} shows {names}." if names else f"Bridge {i} needs a clearer damage assessment."
    first,second = line(1,a),line(2,b)
    if a.image==b.image or not a.image or not b.image:
        return "insufficient",[first,second,"Two distinct photographs are needed."]
    for r in (a,b):
        if r.level not in ORDER or not r.measurements:
            return "insufficient",[first,second,"Priority is unclear because "+r.reason+"."]
    if a.policy!=b.policy or not a.policy:
        return "insufficient",[first,second,"Both bridges need the same approved assessment criteria."]
    if a.level==b.level:
        return "equal",[first,second,f"Both have the same {a.level.lower()} visual grade under the reviewed criteria."]
    if ORDER.index(b.level)>ORDER.index(a.level):
        return "B",[second,first,"Bridge 2 warrants earlier inspection because it shows "+b.reason+"."]
    return "A",[first,second,"Bridge 1 warrants earlier inspection because it shows "+a.reason+"."]


def compare_measured(left, right, a, b, retriever):
    """Compare authorized snapshots in memory only. Retain retrieval and conflict checks."""
    from backend.comparison import compare_saved
    from copy import deepcopy
    same_policy = a.policy and a.policy==b.policy
    def attach(snapshot, result):
        if snapshot["run_kind"]!="model" or snapshot["image_sha256"]!=result.image:
            raise ValueError("Review and photograph differ")
        row = deepcopy(snapshot)
        grade = row["visual_severity"]
        usable = same_policy and result.measurements and result.level in ORDER
        grade.update(level="Uncertain", justification="Measurement review incomplete.",
                     rules_fired=["measurement_incomplete"], supporting_visible_evidence=None)
        if usable:
            main = max(result.measurements,key=lambda m:ORDER.index(m["level"]))
            if (main["level"]!=result.level or {m["label"] for m in result.measurements}
                    !=set(row["vision"]["observation"]["damage_types"])):
                raise ValueError("Inconsistent measured findings")
            grade.update(level=result.level,justification=result.reason,rules_fired=list(main["rule"]),
                         supporting_visible_evidence=result.reason)
            row["visual_extent"] = main["extent"].capitalize() if len(result.measurements)==1 else "Uncertain"
        return row
    compared = compare_saved(attach(left,a),attach(right,b),retriever)
    compared["basis"] = "reviewed_measurements"
    if compared["status"]=="suggested":
        compared["explanation"] = compare(a,b)[1]
    return compared
