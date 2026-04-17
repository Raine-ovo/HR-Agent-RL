from __future__ import annotations

from hr_agent_rl.core.dataset import BenchmarkDataset


def load_split_stats(root: str) -> dict[str, int]:
    return BenchmarkDataset(root).describe()


def split_ratio(root: str) -> dict[str, float]:
    stats = load_split_stats(root)
    total = max(1, stats.get("tasks", 0))
    return {
        "train_ratio": round(stats.get("train", 0) / total, 4),
        "val_ratio": round(stats.get("val", 0) / total, 4),
        "test_ratio": round(stats.get("test", 0) / total, 4),
    }


def split_report(root: str) -> dict[str, object]:
    stats = load_split_stats(root)
    ratios = split_ratio(root)
    return {
        "stats": stats,
        "ratios": ratios,
        "is_balanced": stats.get("train", 0) >= stats.get("val", 0) >= 0 and stats.get("train", 0) >= stats.get("test", 0),
    }


def split_markdown(root: str) -> str:
    report = split_report(root)
    stats = report["stats"]
    ratios = report["ratios"]
    return (
        f"tasks={stats['tasks']} train={stats['train']} val={stats['val']} test={stats['test']}\n"
        f"ratios train={ratios['train_ratio']} val={ratios['val_ratio']} test={ratios['test_ratio']}"
    )
