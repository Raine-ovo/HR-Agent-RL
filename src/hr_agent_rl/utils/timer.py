from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter


@contextmanager
def timed() -> float:
    start = perf_counter()
    try:
        yield
    finally:
        _ = perf_counter() - start


def measure(callable_obj, *args, **kwargs) -> tuple[object, float]:
    start = perf_counter()
    result = callable_obj(*args, **kwargs)
    return result, perf_counter() - start


def benchmark_series(callable_obj, runs: int = 3, *args, **kwargs) -> list[float]:
    timings: list[float] = []
    for _ in range(runs):
        _, elapsed = measure(callable_obj, *args, **kwargs)
        timings.append(elapsed)
    return timings


def timing_summary(timings: list[float]) -> dict[str, float]:
    if not timings:
        return {"min": 0.0, "max": 0.0, "avg": 0.0}
    return {
        "min": min(timings),
        "max": max(timings),
        "avg": sum(timings) / len(timings),
    }
