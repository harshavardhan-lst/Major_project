"""Session-scoped visual review. No model calls on review edits."""
from uuid import UUID

from fastapi import APIRouter, Request

from src.bridge_inspection.bvdi import LABELS, Review, compare
from src.bridge_inspection.priority import preliminary
from .schemas import Report
from . import bvdi_store
from .auth_routes import Engineer
from .database import inspection_from
from .service import ApiError

router = APIRouter(prefix="/api")


def source(request, user, key):
    service = request.app.state.service
    if not service.bvdi_enabled:
        raise ApiError(404, "review_unavailable", "BVDI is unavailable in this workspace.")
    row = service.store.get(str(key), user.id)
    if row is None:
        raise ApiError(404, "inspection_not_found", "The requested inspection does not exist.")
    report = inspection_from(row)["report"]
    if report["run_kind"] != "model" or not report.get("image_sha256"):
        raise ApiError(404, "review_unavailable", "Review requires a model report with an image digest.")
    return report


def observations(report):
    target = report.get("target_review") or {}
    predictions = target.get("predictions", {})
    obs = report["vision"]["observation"]
    return {
        "suggested": [k for k in LABELS if predictions.get(k) in ("yes", "uncertain")
                      or k in target.get("unresolved_damage_types", [])],
        "supported": [k for k in LABELS if k in obs["damage_types"]],
        "component": obs.get("bridge_component"), "location": obs.get("damage_location"),
        "predictions": predictions, "view_quality": target.get("view_quality"),
        "provenance": "SUGGESTED",
    }


@router.get("/inspections/{key}/diagnostics")
def diagnostics(key: UUID, request: Request, user: Engineer):
    report = source(request, user, key)
    payload = bvdi_store.diagnostic(request.app.state.service.store, key, user.id)
    return observations(report) | {"diagnostic": payload, "status": "Diagnostic only" if payload else
                                   "Segmentation unavailable for this inspection. Review the photograph directly."}


def pair(request, user, first, second):
    reports = [source(request, user, key) for key in (first, second)]
    if first == second or reports[0]["image_sha256"] == reports[1]["image_sha256"]:
        raise ApiError(422, "duplicate_image", "Select two different photographs.")
    return reports


@router.get("/bvdi")
def load(first_id: UUID, second_id: UUID, request: Request, user: Engineer):
    pair(request, user, first_id, second_id)
    return bvdi_store.latest(request.app.state.service.store, user, first_id, second_id)


@router.post("/bvdi")
def review(inputs: Review, request: Request, user: Engineer):
    reports = pair(request, user, *(p.inspection_id for p in inputs.photos))
    evidence = [observations(report) for report in reports]
    result = compare(inputs, [set(e["suggested"] + e["supported"]) for e in evidence])
    service = request.app.state.service
    snapshots = [Report.model_validate(r) for r in reports]
    references = [service.retrieve(r.vision.observation, r.visual_severity) for r in snapshots]
    masks = [bvdi_store.diagnostic(service.store, p.inspection_id, user.id) for p in inputs.photos]
    result["preliminary"] = preliminary(snapshots, references, masks, inputs, result)
    from .photo_estimate import comparison
    photo_check = comparison(snapshots, result["preliminary"]["cards"])
    if photo_check:
        result["preliminary"]["photo_check"] = photo_check
    # Surface only schema-checked adapter responses, never use zones as grade inputs.
    from .evidence_adapter import parse
    for card, snapshot in zip(result["preliminary"]["cards"], snapshots, strict=True):
        for attempt in snapshot.vision.attempts:
            if attempt.prompt_variant == "structured_evidence":
                answers = parse(attempt.raw_response)
                for row in card["rows"]:
                    row["adapter_check"] = answers.get(row["damage"])
    for photo, report, model in zip(result["photos"], reports, evidence, strict=True):
        photo.update(photo_id=report["image_sha256"], model_observations=model,
                     reference_status=report.get("reference_status"),
                     references=report.get("retrieved_engineering_references", []))
    if inputs.save:
        return bvdi_store.save(request.app.state.service.store, user, result)
    return result
