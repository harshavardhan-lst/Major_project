"""Validate uploads and integrate the existing inspection pipeline with API services."""

from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
import logging
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
import warnings

from PIL import Image, ImageOps

from src.bridge_inspection.pipeline import InspectionPipeline
from src.bridge_inspection.retrieval.references import RetrievalResult
from src.bridge_inspection.retrieval.retriever import FaissKnowledgeRetriever
from src.bridge_inspection.retrieval.vector import EmbeddingMemoryError, MiniLMEmbedder, open_index
from src.bridge_inspection.synthetic_demo import SyntheticDemoBackend, create_synthetic_image
from src.bridge_inspection.timing import measure, stages
from src.bridge_inspection.vision.inspection import VisionBackendError

from .config import REMOTE_MODES, Settings
from .database import InspectionRequest, InspectionStore
from .schemas import KnowledgeStatus, Readiness
from .telemetry import Telemetry, rounded
from .progress import stage

IMAGE_EXTENSIONS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
IMAGE_VALIDATION_LOCK = Lock()


def local_failure_message(exc):
    if not isinstance(exc, MemoryError):
        return "Local analysis stopped. Check the model files and available memory before retrying."
    if "hard-page I/O" in str(exc) or "quiet samples" in str(exc):
        return ("Windows paging stayed high. Analysis stopped to protect memory. "
                "Let other workloads finish, then retry the same photos.")
    return "Memory protection stopped local analysis. Close unused applications and retry."


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, *, retry: int | None = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.retry = retry


def validate_upload(settings: Settings, filename: str, data: bytes) -> tuple[str, str]:
    if len(data) > settings.upload_max_bytes:
        raise ApiError(413, "upload_too_large", "The image exceeds the upload byte limit.")
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(basename).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ApiError(415, "unsupported_image_format", "Upload a JPG, JPEG or PNG image.")
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(basename).stem).strip("._")[:100] or "bridge_image"
    try:
        # The warnings filter is process-wide on Python 3.11.
        with IMAGE_VALIDATION_LOCK, warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format != IMAGE_EXTENSIONS[suffix]:
                    raise ApiError(415, "image_format_mismatch", "The file extension does not match the image format.")
                if max(image.size) > settings.max_image_edge or image.width * image.height > settings.max_image_pixels:
                    raise ApiError(413, "image_dimensions_exceeded", "The image exceeds the configured dimension limits.")
                if getattr(image, "n_frames", 1) != 1:
                    raise ApiError(415, "animated_image", "Upload a single-frame image.")
                if image.format == "PNG":
                    # Pixel decoding skips IDAT checksums. verify() consumes the stream.
                    image.verify()
                    with Image.open(BytesIO(data), formats=["PNG"]) as decoded:
                        decoded.load()
                else:
                    image.load()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ApiError(413, "image_dimensions_exceeded", "The image exceeds the configured dimension limits.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise ApiError(422, "invalid_image", "The uploaded file could not be decoded as an image.") from exc
    return safe_stem + suffix, suffix


def make_preview(data: bytes) -> bytes:
    """Re-encode validated pixels without retaining EXIF, GPS or original upload bytes."""
    with Image.open(BytesIO(data)) as image, BytesIO() as output:
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        with ImageOps.exif_transpose(image) as upright, upright.convert("RGB") as rgb:
            rgb.info.clear()
            rgb.save(output, "JPEG", quality=90)
        return output.getvalue()


class InspectionService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.telemetry = Telemetry(settings.log_level)
        self._store = None
        self.bvdi_enabled = False
        existing = settings.database.is_file()
        started = perf_counter()
        failure = None
        try:
            self._store = InspectionStore(settings.database)
            self.database_state = "ready"
        except (OSError, sqlite3.Error) as exc:
            self.database_state = "failed"
            failure = type(exc).__name__
        self.telemetry.emit("database_initialization", status=self.database_state, error=failure,
                            level=logging.WARNING if failure else logging.INFO,
                            duration_ms=round((perf_counter() - started) * 1000, 3))
        if self._store and settings.bvdi_enabled and settings.inference_mode == "local_cpu_validation":
            from .bvdi_store import install
            try:
                install(self._store, existing=existing)
                self.bvdi_enabled = True
            except (OSError, sqlite3.Error) as exc:
                self.telemetry.emit("bvdi_unavailable", level=logging.WARNING, error=type(exc).__name__)
        self._warmup_lock = Lock()
        self._warmed = False
        self.backend = self._configure_backend() if settings.inference_mode in (REMOTE_MODES | {"synthetic"}) else None
        self.inference_status = "unavailable"
        if self.backend is not None:
            self.inference_status = "ready"
        elif settings.inference_mode in ("hosted_cuda", "local_cpu_validation"):
            self.inference_status = "initializing"
        embedder = MiniLMEmbedder(settings.embedding_cache)
        self.knowledge, index = self._configure_index(embedder)
        self.retriever = FaissKnowledgeRetriever(index, embedder, top_k=settings.top_k, min_score=settings.min_similarity)

    @property
    def store(self) -> InspectionStore:
        if self._store is None:
            raise ApiError(503, "database_unavailable", "Inspection storage is unavailable.")
        return self._store

    def check_database(self):
        if self._store is not None:
            try:
                self._store.probe()
            except sqlite3.Error:
                self.database_state = "unavailable"
            else:
                self.database_state = "ready"

    def _configure_index(self, embedder):
        index = None
        started = perf_counter()
        failure = None
        try:
            if self.settings.inference_mode == "local_cpu_validation":
                index = open_index(self.settings.knowledge_index, tags_only=True)
            else:
                index = open_index(self.settings.knowledge_index)
            if index.metadata["embedding_model"] != embedder.identity:
                raise ValueError("Mismatched embedding identity.")
            knowledge = KnowledgeStatus(
                status="initializing", explanation="The engineering knowledge service is preparing for inspections.",
                embedding_model=embedder.identity, source_count=index.metadata["source_count"],
                record_count=index.metadata["record_count"], categories=index.metadata["categories"],
                embedding_dimensions=index.metadata["dimension"], index_state="ready", embedding_state="not_initialized",
            )
        except FileNotFoundError:
            index = None
            knowledge = KnowledgeStatus(
                status="missing", explanation="No complete verified vector index is available.", embedding_model=embedder.identity,
                index_state="unavailable", embedding_state="not_initialized",
            )
        except Exception as exc:
            index = None
            failure = type(exc).__name__
            knowledge = KnowledgeStatus(
                status="invalid", explanation="The vector index could not be validated.", embedding_model=embedder.identity,
                index_state="failed", embedding_state="not_initialized",
            )
        self.telemetry.emit("index_initialization", status=knowledge.index_state, error=failure,
                            level=logging.WARNING if failure else logging.INFO,
                            duration_ms=round((perf_counter() - started) * 1000, 3))
        return knowledge, index

    def warmup(self):
        with self._warmup_lock:
            if self._warmed:
                return
            self._warmed = True
            if self.retriever.index is not None and self.settings.inference_mode == "local_cpu_validation":
                self.retriever.tag_only = True
                self.knowledge = self.knowledge.model_copy(update={
                    "status": "ready", "explanation": "Local CPU mode retrieves verified guidelines by exact damage tags. MiniLM is unloaded.",
                })
            elif self.retriever.index is not None:
                self._warm_knowledge()
            if self.inference_status == "initializing":
                self._warm_vision()

    def _warm_vision(self):
        started = perf_counter()
        failure = None
        try:
            self.backend = self._configure_backend()
            self.backend.warmup()
        except Exception as exc:
            failure = type(exc).__name__
            self.inference_status = "failed"
        else:
            self.inference_status = "ready"
        self.telemetry.emit("vision_initialization", status=self.inference_status, error=failure,
                            level=logging.WARNING if failure else logging.INFO,
                            duration_ms=round((perf_counter() - started) * 1000, 3))

    def _warm_knowledge(self):
        self.knowledge = self.knowledge.model_copy(update={"embedding_state": "initializing"})
        timings = {} if self.telemetry.timings_enabled else None
        token = stages.set(timings)
        started = perf_counter()
        failure = None
        try:
            self.retriever.index.warmup(self.retriever.embedder)
        except Exception as exc:
            failure = type(exc).__name__
            self.retriever.embedder.model = None
            explanation = "MiniLM initialization failed. Inspections can continue without engineering references."
            if isinstance(exc, EmbeddingMemoryError):
                explanation = "MiniLM warm-up requires 2 GiB of available system memory. Restart the backend after freeing memory."
            self.knowledge = self.knowledge.model_copy(update={
                "status": "failed", "embedding_state": "failed", "explanation": explanation,
            })
        else:
            self.knowledge = self.knowledge.model_copy(update={
                "status": "ready", "embedding_state": "ready",
                "explanation": "Verified vector index and local MiniLM query embeddings are ready.",
            })
        finally:
            stages.reset(token)
        self.telemetry.emit("retrieval_initialization", status=self.knowledge.status, error=failure,
                            level=logging.WARNING if failure else logging.INFO,
                            duration_ms=round((perf_counter() - started) * 1000, 3), stages_ms=rounded(timings))

    def _configure_backend(self):
        if self.settings.inference_mode == "local_cpu_validation":
            from .local_cpu import LocalCPU
            return LocalCPU(self.settings.inspection_timeout_seconds, self.settings.cpu_load_mode)
        if self.settings.inference_mode == "synthetic":
            return SyntheticDemoBackend()
        if self.settings.inference_mode == "hosted_cuda":
            from src.bridge_inspection.vision.qwen import CachedQwenBackend

            return CachedQwenBackend(self.settings.qwen_cache)
        if self.settings.inference_mode in REMOTE_MODES and self.settings.gpu_origin:
            from src.bridge_inspection.vision.remote import RemoteFineTunedBackend, RemoteQwenBackend

            settings = self.settings
            headers = {}
            if settings.gpu_modal_key:
                headers = {"Modal-Key": settings.gpu_modal_key.get_secret_value(),
                           "Modal-Secret": settings.gpu_modal_secret.get_secret_value()}
            backend_type = RemoteFineTunedBackend if settings.inference_mode == "remote_finetuned" else RemoteQwenBackend
            adapter = {"adapter_sha256": settings.adapter_sha256} if settings.inference_mode == "remote_finetuned" else {}
            return backend_type(
                settings.gpu_origin, settings.gpu_token.get_secret_value(), connect_seconds=settings.gpu_connect_seconds,
                deadline_seconds=settings.gpu_generation_seconds, response_seconds=settings.gpu_response_seconds,
                provider_headers=headers, **adapter,
            )
        return None

    @property
    def remote_gpu(self):
        return self.backend if self.settings.inference_mode in REMOTE_MODES else None

    @property
    def remote_status(self):
        if self.remote_gpu:
            return self.remote_gpu.status()
        if self.settings.inference_mode in REMOTE_MODES:
            from src.bridge_inspection.vision.remote import RemoteReadiness

            return RemoteReadiness("unknown", "unavailable", "not_configured")
        return None

    @property
    def active_inference_status(self):
        remote = self.remote_status
        return remote.model if remote is not None else self.inference_status

    @property
    def readiness(self) -> Readiness:
        knowledge = self.knowledge.status
        knowledge_state = {"missing": "unavailable", "invalid": "failed"}.get(knowledge, knowledge)
        database, inference = self.database_state, self.active_inference_status
        available = database == "ready" and inference in ("ready", "degraded") and knowledge != "initializing"
        if available:
            status = "ready" if knowledge == inference == "ready" else "degraded"
        elif "failed" in (database, inference):
            status = "failed"
        elif "unavailable" in (database, inference):
            status = "unavailable"
        else:
            status = "initializing"
        return Readiness(status=status, database=database, inference=inference,
                         knowledge=knowledge_state, accepts_inspections=available)

    def retrieve(self, observation, severity):
        stage("Retrieving engineering references")
        knowledge = self.knowledge
        # Only a query can set "degraded". Never bypass missing/failed index or warm-up checks.
        if knowledge.status not in ("ready", "degraded"):
            return RetrievalResult("unavailable", knowledge.explanation)
        try:
            result = self.retriever.retrieve(observation, severity)
        except (ImportError, OSError, RuntimeError, ValueError):
            result = RetrievalResult("unavailable", "Guidance could not be retrieved for this observation.")
        if result.status == "unavailable":
            self.knowledge = knowledge.model_copy(update={
                "status": "degraded", "explanation": result.explanation,
            })
            self.telemetry.emit("retrieval_degraded", level=logging.WARNING)
        elif knowledge.status == "degraded":
            self.knowledge = knowledge.model_copy(update={
                "status": "ready", "explanation": "The verified guidance service is available again.",
            })
        return result

    def pipeline(self):
        if self.settings.inference_mode != "remote_finetuned":
            return InspectionPipeline(self.backend, retriever=self)

        from experiments.cloud.phase12a.model_io import CONFIG, prepared_image_with_dimensions
        from experiments.cloud.phase12a.prepare import read_json
        from src.bridge_inspection.vision.target_assessment import assess_target_severity

        config = read_json(CONFIG)
        return InspectionPipeline(self.backend, retriever=self, severity_assessor=assess_target_severity,
                                  observer=lambda backend, image: backend.observe(image),
                                  image_loader=lambda path: prepared_image_with_dimensions(path, config))

    def inspect(self, filename: str, data: bytes, request: InspectionRequest) -> tuple[dict, bool]:
        if self.database_state != "ready":
            raise ApiError(503, "database_unavailable", "Inspection storage is unavailable.")
        with measure("inspection_principal_check"):
            self.store.check_engineer(request)
        if request.key is not None:
            with measure("idempotency_lookup"):
                if previous := self.store.find_request(request):
                    return previous, True
        if self.knowledge.status == "initializing" or self.active_inference_status == "initializing":
            raise ApiError(503, "services_initializing", "Inspection services are warming up. Check readiness and retry.", retry=2)
        if self.active_inference_status not in ("ready", "degraded"):
            if self.settings.inference_mode == "remote_finetuned":
                raise ApiError(503, "remote_gpu_unavailable", "The configured fine-tuned adapter is unavailable. Check GPU and adapter status.")
            if self.settings.inference_mode == "remote_gpu" and self.remote_gpu is not None:
                raise ApiError(503, "remote_gpu_unavailable", "The private GPU is unavailable or still recovering. Check system status and retry.", retry=5)
            raise ApiError(503, "inference_unavailable", "The configured inference service is unavailable.")
        with measure("request_validation"):
            safe_name, suffix = validate_upload(self.settings, filename, data)
        if request.key is not None:
            with measure("idempotency_claim"):
                if previous := self.store.claim_request(request):
                    return previous, True
        self.limit_inference(request)
        with TemporaryDirectory(prefix="bridge-upload-") as folder:
            if self.settings.inference_mode == "synthetic":
                image_path = Path(folder) / "synthetic_concrete_panel.png"
                create_synthetic_image(image_path)
            else:
                image_path = Path(folder) / f"bridge_upload{suffix}"
                image_path.write_bytes(data)
            if self.settings.inference_mode == "local_cpu_validation":
                try:
                    report = self.backend.inspect(image_path, self)
                except (MemoryError, TimeoutError, OSError, RuntimeError, ValueError) as exc:
                    self.inference_status = "degraded"
                    self.telemetry.emit("local_cpu_failed", level=logging.WARNING, error=type(exc).__name__)
                    raise ApiError(503, "inference_unavailable", local_failure_message(exc)) from exc
            else:
                report = self.pipeline().inspect(image_path)
            if report.vision.observation.response_status == "backend_error":
                if remote := self.remote_gpu:
                    failure = remote.last_failure
                    self.telemetry.emit("remote_gpu_failure", level=logging.WARNING, code=failure, request_id=request.request_id)
                    if failure in ("remote_timeout", "gpu_timeout"):
                        raise ApiError(504, "remote_gpu_timeout", "Private GPU generation exceeded its deadline. Wait for GPU readiness before retrying.")
                    if failure == "gpu_out_of_memory":
                        raise ApiError(503, "remote_gpu_memory", "The private GPU had insufficient memory. No inspection was saved.")
                    if failure == "gpu_busy":
                        raise ApiError(503, "remote_gpu_busy", "The private GPU is busy. Try again shortly.", retry=5)
                    message = ("Fine-tuned inference failed or adapter provenance could not be verified. No inspection was saved."
                               if self.settings.inference_mode == "remote_finetuned" else
                               "Private GPU generation failed. No inspection was saved.")
                    raise ApiError(503, "remote_gpu_unavailable", message, retry=5)
                self.inference_status = "degraded"
                raise ApiError(503, "inference_unavailable", "The configured vision backend could not complete inference.")
            self.inference_status = "ready"
            if self.settings.inference_mode == "synthetic":
                report = replace(report, limitations=report.limitations + (
                    "The submitted upload was validated only. This report describes a generated fixture.",
                ))
            else:
                report = replace(report, image=replace(report.image, filename=safe_name),
                                 image_sha256=report.image_sha256 or sha256(data).hexdigest())
                if self.settings.inference_mode == "remote_finetuned":
                    report = replace(report, adapter_sha256=self.settings.adapter_sha256,
                                     limitations=report.limitations + (
                                         "Damage recognition comes from the verified fine-tuned LoRA adapter. "
                                         "Component, location and evidence text use pretrained Qwen. "
                                         "Visual severity comes from the provisional rubric.",
                                     ))
        if report.run_kind == "model":
            if self.bvdi_enabled:
                try:
                    with measure("segmentation"):
                        stage("Locating candidate regions")
                        from .segmentation import diagnose
                        answers = report.target_review.predictions if report.target_review else {}
                        gated = [label for label, value in answers.items() if value == "yes"]
                        diagnostic = json.dumps(diagnose(data, gated), allow_nan=False)
                except Exception as exc:
                    self.telemetry.emit("segmentation_unavailable", level=logging.WARNING, error=type(exc).__name__)
                else:
                    return self.store.save(report, request, preview=make_preview(data), diagnostics=diagnostic)
            return self.store.save(report, request, preview=make_preview(data))
        return self.store.save(report, request)

    def close(self):
        try:
            if self.settings.inference_mode in (REMOTE_MODES | {"hosted_cuda"}) and self.backend is not None:
                self.backend.close()
        finally:
            self.backend = None
            self.retriever.index = None
            self.retriever.embedder.model = None
