"""Private FastAPI endpoints for inspection, review, and knowledge status."""

import asyncio
from contextlib import asynccontextmanager
import sqlite3
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException
from starlette.concurrency import run_in_threadpool
from src.bridge_inspection.reporting.inspection import render_review_markdown
from src.bridge_inspection.reporting.presentation import render_presentation_export

from src.bridge_inspection.vision.inspection import RunKind
from src.bridge_inspection.vision.severity import SeverityLevel

from .auth import AuthService
from .auth_routes import CurrentUser, Engineer, admin_router, auth_router, current_user
from .comparison import compare_saved
from .visual_screening import compare_photos
from src.bridge_inspection.retrieval.screening_references import add_screening_references
from .bvdi_routes import router as bvdi_router
from .visual_review import PhotoReview, reviewed_snapshot, review_result
from .config import InferenceMode, Settings
from .database import HistoryFilters, InactiveEngineer, InspectionRequest, inspection_from, review_from
from .http_security import HttpSecurity, apply_headers
from .google_auth import google_router
from .inspection_requests import InspectionRequests, validate_request_key
from .schemas import (
    DashboardStatistics, ErrorResponse, Health, Inspection, InspectionComparison, InspectionPage, KnowledgeStatus,
    Readiness, RemoteGpuStatus, Report, Review, ReviewHistoryEntry, ReviewStatus, ReviewUpdate, SystemInfo,
)
from .service import ApiError, InspectionService
from .telemetry import InspectionTelemetry, Telemetry


def error(status: int, code: str, message: str, retry: int | None = None) -> JSONResponse:
    headers = {}
    if retry is not None:
        headers["Retry-After"] = str(retry)
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}}, headers=headers)


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        current = await asyncio.to_thread(InspectionService, config)
        app.state.service = current
        auth = await asyncio.to_thread(AuthService, config)
        app.state.auth = auth
        current.limit_inference = lambda submission: auth.limit(
            "inference", submission.owner_id, config.inference_limit, submission.request_id, submission.owner_id,
        )
        app.state.inspections = InspectionRequests(current)
        warmup = asyncio.create_task(asyncio.to_thread(current.warmup))
        stop_poll = asyncio.Event()

        async def poll_remote(remote):
            while not stop_poll.is_set():
                await asyncio.to_thread(remote.refresh)
                try:
                    await asyncio.wait_for(stop_poll.wait(), timeout=config.gpu_poll_seconds)
                except TimeoutError:
                    pass

        polling = asyncio.create_task(poll_remote(current.remote_gpu)) if current.remote_gpu else None
        try:
            yield
        finally:
            await app.state.inspections.close()
            stop_poll.set()
            if polling is not None:
                await polling
            await warmup
            await asyncio.to_thread(current.close)

    private_docs = {} if config.security_mode == "local" else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="Bridge Inspection API", version="3.0.0", lifespan=lifespan, **private_docs)

    @app.exception_handler(ApiError)
    async def api_error(request, exc):
        request.state.inspection_outcome = exc.code
        if exc.code in {"role_required", "session_required", "csrf_invalid", "inspection_not_found"}:
            await run_in_threadpool(
                request.app.state.auth.audit_denial, exc.code, request.state.request_id,
                getattr(request.state, "actor_id", None),
            )
        return error(exc.status, exc.code, exc.message, exc.retry)

    @app.exception_handler(InactiveEngineer)
    async def inactive_engineer(request, exc):
        return await api_error(request, ApiError(403, "role_required", "An active engineer account is required."))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return error(422, "invalid_request", "Request fields do not match the API schema.")

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        if exc.status_code == 413:
            return error(413, "body_too_large", "The request body exceeds the allowed size.")
        return error(exc.status_code, "http_error", "The request could not be processed.")

    @app.exception_handler(sqlite3.Error)
    async def database_error(request, exc):
        path = request.url.path
        if path.startswith("/api/auth/") or (path.startswith("/api/admin/") and not path.startswith("/api/admin/legacy-inspections")):
            return error(503, "account_storage_unavailable", "Account storage is unavailable. Check the configured database and retry.")
        return error(503, "database_unavailable", "Inspection history is temporarily unavailable.")

    @app.exception_handler(Exception)
    async def internal_error(request, exc):
        response = error(500, "internal_error", "An unexpected service error occurred.")
        if request_id := getattr(request.state, "request_id", None):
            response.headers["X-Request-ID"] = request_id
        apply_headers(response.headers, production=config.security_mode == "production")
        return response

    app.add_middleware(
        CORSMiddleware, allow_origins=list(config.browser_origins) if config.security_mode == "local" else [],
        allow_credentials=True, allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "Idempotency-Key", "X-CSRF-Token"],
        expose_headers=["Content-Disposition", "X-Request-ID", "Retry-After", "Idempotency-Replayed"],
    )
    app.add_middleware(HttpSecurity, settings=config)
    app.add_middleware(InspectionTelemetry, telemetry=Telemetry(config.log_level))

    async def service(request: Request) -> InspectionService:
        return request.app.state.service

    @app.get("/api/health", response_model=Health)
    async def health():
        return {"status": "ok"}

    @app.get("/api/ready", response_model=Readiness, responses={503: {"model": Readiness}})
    def readiness(response: Response, _user: CurrentUser, current: Annotated[InspectionService, Depends(service)]):
        current.check_database()
        state = current.readiness
        if not state.accepts_inspections:
            response.status_code = 503
        return state

    router = APIRouter(
        prefix="/api", dependencies=[Depends(current_user)],
        responses={status: {"model": ErrorResponse} for status in (401, 403, 404, 411, 413, 415, 422, 429, 503)},
    )

    @router.get("/system/info", response_model=SystemInfo)
    def system_info(current: Annotated[InspectionService, Depends(service)]):
        current.check_database()
        if current.backend is not None:
            spec = current.backend.model_spec
        else:
            from src.bridge_inspection.vision.remote_contract import QWEN_SPEC as spec
        remote = current.remote_status
        local_memory = None
        if config.inference_mode == "local_cpu_validation":
            from .local_cpu import memory_advisory
            local_memory = memory_advisory()
        return {
            "inference_mode": config.inference_mode, "inference_status": current.active_inference_status,
            "synthetic": config.inference_mode == "synthetic",
            "model": {"name": spec.repo_id, "revision": spec.revision}, "knowledge": current.knowledge,
            "readiness": current.readiness, "inspection_timeout_seconds": config.inspection_timeout_seconds,
            "local_memory": local_memory,
            "remote_gpu": RemoteGpuStatus.model_validate(remote, from_attributes=True) if remote else None,
            "upload_limits": {
                "max_bytes": config.upload_max_bytes, "max_edge": config.max_image_edge,
                "max_pixels": config.max_image_pixels,
            },
        }

    @router.get("/knowledge/status", response_model=KnowledgeStatus)
    def knowledge(current: Annotated[InspectionService, Depends(service)]):
        return current.knowledge

    @router.post(
        "/inspections", response_model=Inspection, status_code=201,
        responses={200: {"model": Inspection}, 409: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
        openapi_extra={"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
            "type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}},
        }}}}},
    )
    async def inspect_image(
        request: Request, response: Response, user: Engineer,
        key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ):
        validate_request_key(request, key)
        await run_in_threadpool(
            request.app.state.auth.limit, "inspection", user.id, config.inspection_limit, request.state.request_id, user.id,
        )
        saved, replayed = await request.app.state.inspections.submit(request, key, user)
        request.state.inspection_outcome = "replayed" if replayed else "created"
        if replayed:
            response.headers["Idempotency-Replayed"] = "true"
            response.status_code = 200
        return saved

    @router.get("/inspection-progress")
    async def progress(request: Request, user: Engineer, key: Annotated[str, Header(alias="Idempotency-Key")]):
        validate_request_key(request, key)
        state = request.app.state.inspections.progress.get((user.id, key))
        return {"stage": state.get("stage") if state else None}

    @router.get("/inspections", response_model=InspectionPage)
    def list_inspections(
        current: Annotated[InspectionService, Depends(service)], user: Engineer,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
        search: Annotated[str, Query(max_length=160)] = "",
        run_kind: RunKind | None = None,
        severity: SeverityLevel | None = None,
        inference_mode: InferenceMode | None = None,
        review_status: ReviewStatus | None = None,
    ):
        return current.store.list(user.id, limit, offset, HistoryFilters(search, run_kind, severity, inference_mode, review_status))

    @router.get("/inspections/statistics", response_model=DashboardStatistics)
    def statistics(current: Annotated[InspectionService, Depends(service)], user: Engineer, run_kind: RunKind | None = None):
        return current.store.statistics(user.id, run_kind)

    def get_saved(current: InspectionService, inspection_id: UUID, owner_id: str):
        row = current.store.get(str(inspection_id), owner_id)
        if row is None:
            raise ApiError(404, "inspection_not_found", "The requested inspection does not exist.")
        return row

    def saved_pair(first_id, second_id, current, user):
        if first_id == second_id:
            raise ApiError(422, "duplicate_inspection", "Select two distinct inspection reports.")
        first = inspection_from(get_saved(current, first_id, user.id))["report"]
        second = inspection_from(get_saved(current, second_id, user.id))["report"]
        if first.get("image_sha256") and first["image_sha256"] == second.get("image_sha256"):
            raise ApiError(422, "duplicate_image", "Select reports from two distinct images.")
        return first, second, current.retriever if current.knowledge.embedding_state == "ready" or current.knowledge.status == "ready" else None

    @router.get("/inspections/compare", response_model=InspectionComparison)
    def comparison(first_id: UUID, second_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer):
        first, second, retriever = saved_pair(first_id, second_id, current, user)
        result = compare_saved(first, second, retriever)
        if first.get("run_kind") == second.get("run_kind") == "model":
            try:
                screening = compare_photos(first, second)
            except ValueError:
                # Legacy reports can still be opened for engineering review.
                result["screening_error"] = "Photo screening requires two complete damage reports."
            else:
                result["visual_screening"] = add_screening_references(screening, first, second)
        return result

    @router.post("/inspections/compare/review", response_model=InspectionComparison)
    def reviewed_comparison(reviews: tuple[PhotoReview, PhotoReview],
                            current: Annotated[InspectionService, Depends(service)], user: Engineer):
        a, b = reviews
        first, second, retriever = saved_pair(a.inspection_id, b.inspection_id, current, user)
        try:
            left, right = reviewed_snapshot(first, a), reviewed_snapshot(second, b)
        except ValueError as exc:
            raise ApiError(422, "invalid_review", "Check all findings and material effects for each photograph.") from exc
        return review_result(compare_saved(left, right, retriever), (left, right))

    @router.get("/inspections/{inspection_id}", response_model=Inspection)
    def inspection(inspection_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer):
        return inspection_from(get_saved(current, inspection_id, user.id))

    @router.get("/inspections/{inspection_id}/preview", response_class=Response,
                responses={200: {"content": {"image/jpeg": {}}}})
    def preview(inspection_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer):
        jpeg = current.store.preview(str(inspection_id), user.id)
        if jpeg is None:
            raise ApiError(404, "inspection_not_found", "Inspection preview unavailable.")
        return Response(jpeg, media_type="image/jpeg", headers={"Cross-Origin-Resource-Policy": "same-origin"})

    def download_limit(request: Request, user: Engineer):
        request.app.state.auth.limit("download", user.id, config.download_limit, request.state.request_id, user.id)

    @router.get("/inspections/{inspection_id}/report/json", response_class=JSONResponse,
                responses={200: {"content": {"application/json": {}}}})
    def download_json(inspection_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer,
                      _limit: Annotated[None, Depends(download_limit)]):
        row = get_saved(current, inspection_id, user.id)
        snapshot = inspection_from(row)
        return JSONResponse(snapshot["report"] | {"engineer_review": snapshot["review"]},
                            headers={"Content-Disposition": f'attachment; filename="inspection_{inspection_id}.json"'})

    @router.get("/inspections/{inspection_id}/report/markdown", response_class=Response,
                responses={200: {"content": {"text/markdown": {}}}})
    def download_markdown(inspection_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer,
                          _limit: Annotated[None, Depends(download_limit)]):
        row = get_saved(current, inspection_id, user.id)
        snapshot = inspection_from(row)
        if snapshot["report"].get("schema_version") == 2:
            canonical = Report.model_validate(snapshot["report"]).model_dump(mode="json")
            markdown = render_presentation_export(canonical, snapshot["review"])
        else:
            markdown = row["report_markdown"] + render_review_markdown(
                row["review_status"], row["review_notes"], row["reviewed_at_utc"],
            )
        return Response(markdown, media_type="text/markdown",
                        headers={"Content-Disposition": f'attachment; filename="inspection_{inspection_id}.md"'})

    @router.patch("/inspections/{inspection_id}/review", response_model=Review)
    def update_review(inspection_id: UUID, review: ReviewUpdate, current: Annotated[InspectionService, Depends(service)], user: Engineer):
        row = current.store.update_review(str(inspection_id), InspectionRequest(user.id, user.auth_version), review.status, review.notes)
        if row is None:
            raise ApiError(404, "inspection_not_found", "The requested inspection does not exist.")
        return review_from(row)

    @router.get("/inspections/{inspection_id}/review/history", response_model=list[ReviewHistoryEntry])
    def review_history(
        inspection_id: UUID, current: Annotated[InspectionService, Depends(service)], user: Engineer,
        limit: Annotated[int, Query(ge=1, le=51)] = 20, offset: Annotated[int, Query(ge=0)] = 0,
    ):
        get_saved(current, inspection_id, user.id)
        return current.store.review_history(str(inspection_id), user.id, limit, offset)

    app.include_router(router)
    app.include_router(bvdi_router)
    app.include_router(auth_router)
    app.include_router(google_router)
    app.include_router(admin_router)
    return app


app = create_app()
