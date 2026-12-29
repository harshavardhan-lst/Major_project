"""Ephemeral progress for one authenticated request, propagated by asyncio.to_thread."""
from contextvars import ContextVar

current: ContextVar[dict | None] = ContextVar("inspection_progress", default=None)


def stage(label: str):
    progress = current.get()
    if progress is not None:
        progress["stage"] = label
