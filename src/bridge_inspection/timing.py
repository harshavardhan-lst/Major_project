"""Collect stage timings only when a caller has enabled diagnostics."""

from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

stages: ContextVar[dict[str, float] | None] = ContextVar("inspection_stages", default=None)


@contextmanager
def measure(stage: str):
    timings = stages.get()
    if timings is None:
        yield
        return
    started = perf_counter()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0) + (perf_counter() - started) * 1000
