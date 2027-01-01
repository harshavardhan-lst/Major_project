"""Bound upload admission and own blocking inspection work past HTTP cancellation."""

import asyncio
from dataclasses import replace
from hashlib import sha256
import logging
import re
import sqlite3
from threading import Event
from time import perf_counter

from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect, Request

from src.bridge_inspection.timing import measure, stages

from .database import IdempotencyConflict, InactiveEngineer, InspectionRequest
from .service import ApiError, InspectionService
from .telemetry import rounded
from . import progress

KEY_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,128}")


def validate_request_key(http: Request, key: str | None):
    if len(http.headers.getlist("idempotency-key")) > 1:
        raise ApiError(422, "invalid_idempotency_key", "Send at most one Idempotency-Key header.")
    if key is not None and not KEY_PATTERN.fullmatch(key):
        raise ApiError(422, "invalid_idempotency_key", "Use 1–128 letters, digits, hyphens or underscores for the request key.")


def conflict() -> ApiError:
    return ApiError(409, "idempotency_conflict", "This request key already belongs to a different upload.")


async def read_upload(request: Request, max_bytes: int):
    cap = max_bytes + 65536
    length = request.headers.get("content-length", "")
    if not length.isascii() or not length.isdecimal():
        raise ApiError(411, "length_required", "Send an upload with a valid Content-Length header.")
    if len(length) > 12 or int(length) > cap:
        raise ApiError(413, "upload_too_large", "The upload exceeds the configured size limit.")
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "multipart/form-data":
        raise ApiError(422, "invalid_request", "Send one multipart image in the file field.")

    async def limited_stream():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > cap:
                raise ApiError(413, "upload_too_large", "The upload exceeds the configured size limit.")
            yield chunk

    try:
        form = await MultiPartParser(request.headers, limited_stream(), max_files=1, max_fields=0).parse()
    except MultiPartException as exc:
        raise ApiError(422, "invalid_request", "Send one valid multipart image in the file field.") from exc
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise ApiError(422, "invalid_request", "Send one multipart image in the file field.")
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ApiError(413, "upload_too_large", "The image exceeds the upload byte limit.")
        return file.filename or "", data
    finally:
        await form.close()


class InspectionRequests:
    """The event loop owns admission, active keys, and worker accounting."""

    def __init__(self, service: InspectionService):
        self.service, self.settings = service, service.settings
        self.workers = self.settings.inspection_workers if self.settings.inference_mode == "synthetic" else 1
        self.capacity = self.workers + self.settings.inspection_queue
        self.slots = asyncio.Semaphore(self.workers)
        self.admitted = 0
        self.active_keys: dict[tuple[str, str], str] = {}
        self.progress = {}
        self.tasks: set[asyncio.Task] = set()
        self.closing = False
        self.stopping = Event()

    async def submit(self, http: Request, key: str | None, principal):
        if self.closing or self.admitted >= self.capacity:
            raise ApiError(503, "inspection_overloaded", "Inspection capacity is full. Wait and retry the same upload.", retry=2)
        self.admitted += 1
        identity = None
        worker = watcher = None
        disconnected = False
        slot_acquired = False
        parent = asyncio.current_task()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.settings.inspection_timeout_seconds

        async def watch_disconnect():
            nonlocal disconnected
            while (await http.receive())["type"] != "http.disconnect":
                pass
            disconnected = True
            parent.cancel()

        try:
            async with asyncio.timeout_at(deadline):
                with measure("multipart_validation"):
                    filename, data = await read_upload(http, self.settings.upload_max_bytes)
                watcher = asyncio.create_task(watch_disconnect())
                submission = InspectionRequest(principal.id, principal.auth_version, request_id=http.state.request_id)
                if key is not None:
                    fingerprint = sha256(sha256(data).digest() + filename.encode("utf-8")).hexdigest()
                    submission = replace(submission, key=key, fingerprint=fingerprint)
                    candidate = (submission.owner_id, key)
                    if (active := self.active_keys.get(candidate)) is not None:
                        if active != submission.fingerprint:
                            raise conflict()
                        raise ApiError(409, "inspection_in_progress",
                                       "This inspection is still processing. Retry with the same upload and request to recover it.", retry=2)
                    identity = candidate
                    self.active_keys[identity] = submission.fingerprint
                queue_deadline = loop.time() + self.settings.queue_timeout_seconds
                with measure("queue_wait"):
                    try:
                        async with asyncio.timeout_at(min(queue_deadline, deadline)):
                            await self.slots.acquire()
                            slot_acquired = True
                    except TimeoutError as exc:
                        if queue_deadline >= deadline:
                            raise
                        raise ApiError(503, "inspection_queue_timeout",
                                       "The inspection could not start within the queue limit. Wait and retry the same upload.", retry=2) from exc
                if self.closing:
                    raise ApiError(503, "inspection_overloaded", "The backend is shutting down. Retry after it restarts.", retry=2)
                if loop.time() >= deadline:
                    raise TimeoutError()
                worker = asyncio.create_task(self._work(http.state.request_id, filename, data, submission, identity))
                self.tasks.add(worker)
                worker.add_done_callback(self._finished)
                return await asyncio.shield(worker)
        except TimeoutError as exc:
            message = ("The response deadline expired. Processing may finish in the background. Retry the same request to recover its result."
                       if worker else "The request expired before inspection started. Retry the same upload.")
            raise ApiError(504, "inspection_timeout", message, retry=2) from exc
        except ClientDisconnect as exc:
            raise ApiError(499, "client_disconnected", "The client disconnected.") from exc
        except asyncio.CancelledError as exc:
            if not disconnected:
                raise
            raise ApiError(499, "client_disconnected", "The client disconnected.") from exc
        finally:
            if watcher is not None:
                watcher.cancel()
            if worker is None:
                if slot_acquired:
                    self.slots.release()
                self._release(identity)

    async def _work(self, request_id, filename, data, submission, identity):
        started = perf_counter()
        timings = {} if self.service.telemetry.timings_enabled else None
        token = stages.set(timings)
        outcome = "failed"
        state = {"stage": "Preparing image"}
        if identity is not None:
            self.progress[identity] = state
        progress_token = progress.current.set(state)
        try:
            saved, replayed = await asyncio.to_thread(self.service.inspect, filename, data, submission)
            outcome = "replayed" if replayed else "created"
            return saved, replayed
        except IdempotencyConflict as exc:
            raise conflict() from exc
        except InactiveEngineer as exc:
            raise ApiError(403, "role_required", "An active engineer account is required.") from exc
        except sqlite3.Error as exc:
            self.service.telemetry.emit("inspection_storage_error", level=logging.WARNING,
                                        request_id=request_id, error=type(exc).__name__)
            raise ApiError(503, "database_unavailable", "Inspection storage is temporarily unavailable.") from exc
        except ApiError as exc:
            outcome = exc.code
            raise
        except Exception as exc:
            self.service.telemetry.emit("inspection_worker_error", level=logging.ERROR,
                                        request_id=request_id, error=type(exc).__name__)
            raise ApiError(500, "internal_error", "An unexpected inspection error occurred.") from exc
        finally:
            stages.reset(token)
            progress.current.reset(progress_token)
            self.progress.pop(identity, None)
            try:
                if remote := self.service.remote_gpu:
                    await asyncio.to_thread(remote.wait_for_drain, self.stopping)
            except Exception as exc:
                # Leave remote quarantine intact. Readiness still gates new inference.
                self.service.telemetry.emit("inspection_drain_error", level=logging.ERROR,
                                            request_id=request_id, error=type(exc).__name__)
            finally:
                self.slots.release()
                self._release(identity)
            self.service.telemetry.emit(
                "inspection_work", request_id=request_id, outcome=outcome, stages_ms=rounded(timings),
                duration_ms=round((perf_counter() - started) * 1000, 3),
            )

    def _release(self, identity):
        if identity is not None:
            self.active_keys.pop(identity)
        self.admitted -= 1

    def _finished(self, task):
        self.tasks.discard(task)
        if not task.cancelled():
            task.exception()

    async def close(self):
        self.closing = True
        self.stopping.set()
        await asyncio.gather(*self.tasks, return_exceptions=True)
