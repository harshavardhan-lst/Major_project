"""Replay genuine portal detector responses. Recompute only absent dense confidence maps."""
from pathlib import Path
import argparse
from PIL import Image, ImageOps, ImageDraw, ImageFont
import numpy as np
from .hybrid import DIR, OUT, read, save, sha, guard, runtime, probabilities, LABELS, fusion, summarize
from src.bridge_inspection.reporting.comparison import compare_inspections


def examples(portal=None):
    destination = portal or OUT
    method = "qwen_gate" if portal else "hybrid"
    if (destination/"examples.json").exists():
        raise FileExistsError("Keep previous evaluations separate")
    guard()
    net,ts=runtime()
    config=read(OUT/"calibration.json")
    reports=read((portal or DIR/"portal-check")/"results.json")["reports"]
    summary=[]
    sheet=Image.new("RGB",(1392,562),"#f5f6f8")
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf",16)
    for i,report in enumerate(reports):
        guard()
        path=Path("../Major_projects/images")/Path(report["image"]["filename"]).name
        if (sha(path)!=report["image_sha256"] or report["run_kind"]!="model"
                or not report["inference_provenance"].endswith(read(OUT/"protocol.json")["adapter"])):
            raise ValueError("Unmatched report")
        with Image.open(path) as src:
            im=ImageOps.exif_transpose(src).convert("RGB")
            probs=probabilities(net,im)
            im.thumbnail((640,640),Image.Resampling.LANCZOS)
        rec={}
        for j,k in enumerate(LABELS):
            answer=report["target_review"]["predictions"][k]
            masks=fusion(probs[j],ts[j],config["filters"][k],answer)
            with Image.open(DIR/"masks"/f"{path.stem}-{k}.png") as prev:
                if not np.array_equal(np.asarray(prev,dtype=bool),masks["raw"]):
                    raise ValueError("Original mask changed")
            rec[k]={"detector":answer,"regions":{m:summarize(mask) for m,mask in masks.items()}}
            x,y=j*348,i*281
            tint=Image.blend(im,Image.new("RGB",im.size,"#e21768"),.68)
            tile=Image.composite(tint,im,Image.fromarray(masks[method]))
            tile.thumbnail((340,215))
            sheet.paste(tile,(x+(348-tile.width)//2,y+30+(215-tile.height)//2))
            draw.text((x+8,y+3),f"Bridge {i+1} · {k.replace('_',' ')}",font=font,fill="#183b56")
            note="Candidate only" if masks[method].any() else "Withheld"
            draw.text((x+8,y+248),f"Qwen {answer} · {note}",font=font,fill="#183b56")
        summary.append(rec)
    sheet.save(destination/"examples.png")
    audit=[]
    for report, regions in zip(reports, summary, strict=True):
        review=report["target_review"]
        for finding in review["findings"]:
            label=finding["damage_type"]
            attrs=finding.get("visual_attributes") or {}
            assessment=finding["visual_severity"]
            audit.append(dict(image=report["image_sha256"],label=label,
                candidate_region=regions[label]["regions"][method],view=review["view_quality"],
                location=finding["damage_location"],extent=finding["visual_extent"],
                appearance=attrs.get("appearance","uncertain"),
                observation=assessment["supporting_visible_evidence"],
                grade=assessment["level"],rules=assessment["rules_fired"]))
    save(destination/"examples.json",dict(method=method,screening=summary,qualitative=audit,
         original_comparison=compare_inspections(*reports)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--portal",type=Path,help="Local browser run directory for raw-mask cross-check")
    examples(parser.parse_args().portal)
