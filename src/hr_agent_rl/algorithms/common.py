from __future__ import annotations

from statistics import mean, pstdev
from typing import Iterable


def safe_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def safe_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 1.0
    std = pstdev(values)
    return std if std > 0 else 1.0


def mean_center(values: list[float]) -> list[float]:
    baseline = safe_mean(values)
    return [round(value - baseline, 4) for value in values]


def zscore(values: list[float], epsilon: float = 1e-6) -> list[float]:
    baseline = safe_mean(values)
    std = safe_std(values)
    return [round((value - baseline) / (std + epsilon), 4) for value in values]


def min_max_scale(values: list[float]) -> list[float]:
    if not values:
        return []
    lower = min(values)
    upper = max(values)
    if lower == upper:
        return [1.0 for _ in values]
    return [round((value - lower) / (upper - lower), 4) for value in values]


def flatten(groups: Iterable[list[float]]) -> list[float]:
    flat: list[float] = []
    for group in groups:
        flat.extend(group)
    return flat


def summarize_distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": float(len(values)),
        "mean": round(safe_mean(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }
