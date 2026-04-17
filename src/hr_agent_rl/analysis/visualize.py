from __future__ import annotations

from hr_agent_rl.core.schema import ExperimentRecord


def ascii_bar(label: str, value: float, scale: int = 20, fill: str = "#") -> str:
    width = max(0, min(scale, int(round(value * scale))))
    return f"{label:20} " + fill * width


def metric_bars(metrics: dict[str, float]) -> list[str]:
    return [ascii_bar(name, value) for name, value in metrics.items() if isinstance(value, (int, float))]


def leaderboard_table(records: list[ExperimentRecord]) -> str:
    lines = [
        "| Name | Env | Success | Reward | Steps |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for record in records:
        lines.append(
            f"| {record.name} | {record.environment} | {record.success_rate} | "
            f"{record.average_reward} | {record.average_steps} |"
        )
    return "\n".join(lines)


def compare_bar(label: str, left: float, right: float, scale: int = 20) -> str:
    left_bar = ascii_bar("left", left, scale=scale, fill="=")
    right_bar = ascii_bar("right", right, scale=scale, fill="#")
    return f"{label}\n{left_bar}\n{right_bar}"
