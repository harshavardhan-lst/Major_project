"""Emit redacted structured events through the application logger."""

import json
import logging
from time import perf_counter
from uuid import uuid4

from src.bridge_inspection.timing import stages


class Telemetry:
    def __init__(self, level: str):
        self.logger = logging.getLogger("uvicorn.error").getChild("bridge")
        self.level = getattr(logging, level)

    @property
    def timings_enabled(self) -> bool:
        return self.level <= logging.INFO and self.logger.isEnabledFor(logging.INFO)

    def emit(self, event: str, *, level: int = logging.INFO, **fields):
        if level >= self.level and self.logger.isEnabledFor(level):
            self.logger.log(level, json.dumps({"event": event, **fields}, separators=(",", ":")))


def rounded(timings):
    return {name: round(value, 3) for name, value in (timings or {}).items()}


class InspectionTelemetry:
    """Put a server-generated ID on responses without logging raw paths or headers."""

    def __init__(self, app, telemetry: Telemetry):
        self.app, self.telemetry = app, telemetry

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        inspection = scope["method"] == "POST" and scope["path"] in ("/api/inspections", "/api/inspections/")
        started = perf_counter()
        timings = {} if inspection and self.telemetry.timings_enabled else None
        token = stages.set(timings)
        status = 500

        async def send_with_id(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message.setdefault("headers", []).append((b"x-request-id", request_id.encode("ascii")))
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        finally:
            stages.reset(token)
            if inspection:
                self.telemetry.emit(
                    "inspection_request", request_id=request_id, status=status,
                    total_ms=round((perf_counter() - started) * 1000, 3), stages_ms=rounded(timings),
                    outcome=scope["state"].get("inspection_outcome"),
                )
