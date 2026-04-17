from __future__ import annotations

from typing import Any


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {"best_run": None, "best_success_rate": 0.0, "average_success_rate": 0.0}

    success_rates = [run["metrics"]["success_rate"] for run in runs]
    best_run = max(runs, key=lambda item: item["metrics"]["success_rate"])
    return {
        "best_run": best_run["name"],
        "best_success_rate": max(success_rates),
        "average_success_rate": round(sum(success_rates) / len(success_rates), 4),
    }


def average_metric(runs: list[dict[str, Any]], metric_name: str) -> float:
    values = [run["metrics"][metric_name] for run in runs if metric_name in run["metrics"]]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def collect_metric_series(runs: list[dict[str, Any]], metric_name: str) -> list[float]:
    return [run["metrics"][metric_name] for run in runs if metric_name in run["metrics"]]


def metric_extrema(runs: list[dict[str, Any]], metric_name: str) -> dict[str, float]:
    values = collect_metric_series(runs, metric_name)
    if not values:
        return {"min": 0.0, "max": 0.0}
    return {"min": round(min(values), 4), "max": round(max(values), 4)}


def best_run_by_metric(runs: list[dict[str, Any]], metric_name: str) -> str | None:
    if not runs:
        return None
    return max(runs, key=lambda run: run["metrics"].get(metric_name, float("-inf")))["name"]
