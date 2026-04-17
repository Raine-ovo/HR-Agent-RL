from __future__ import annotations

from hr_agent_rl.core.dataset import BenchmarkDataset


def benchmark_stats(root: str) -> dict[str, int]:
    return BenchmarkDataset(root).describe()


def benchmark_card(root: str, name: str) -> dict[str, object]:
    stats = benchmark_stats(root)
    return {
        "name": name,
        "num_tasks": stats.get("tasks", 0),
        "train_size": stats.get("train", 0),
        "val_size": stats.get("val", 0),
        "test_size": stats.get("test", 0),
    }


def compare_benchmarks(cards: list[dict[str, object]]) -> dict[str, object]:
    if not cards:
        return {"num_benchmarks": 0, "largest": None}
    largest = max(cards, key=lambda item: item.get("num_tasks", 0))
    return {
        "num_benchmarks": len(cards),
        "largest": largest["name"],
        "largest_num_tasks": largest["num_tasks"],
    }


def benchmark_markdown(cards: list[dict[str, object]]) -> str:
    lines = ["| Name | Tasks | Train | Val | Test |", "| --- | ---: | ---: | ---: | ---: |"]
    for card in cards:
        lines.append(
            f"| {card['name']} | {card['num_tasks']} | {card['train_size']} | "
            f"{card['val_size']} | {card['test_size']} |"
        )
    return "\n".join(lines)
