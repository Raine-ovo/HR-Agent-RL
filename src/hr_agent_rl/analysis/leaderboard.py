from __future__ import annotations

from hr_agent_rl.core.schema import ExperimentRecord


def to_leaderboard(records: list[ExperimentRecord]) -> list[ExperimentRecord]:
    return sorted(records, key=lambda item: (item.success_rate, item.average_reward), reverse=True)


def top_k(records: list[ExperimentRecord], k: int = 3) -> list[ExperimentRecord]:
    return to_leaderboard(records)[:k]


def leaderboard_summary(records: list[ExperimentRecord]) -> dict[str, object]:
    ranked = to_leaderboard(records)
    leader = ranked[0] if ranked else None
    return {
        "num_records": len(ranked),
        "leader": leader.name if leader else None,
        "leader_env": leader.environment if leader else None,
    }


def leaderboard_markdown(records: list[ExperimentRecord]) -> str:
    lines = ["| Name | Env | Success | Reward | Steps |", "| --- | --- | ---: | ---: | ---: |"]
    for record in to_leaderboard(records):
        lines.append(
            f"| {record.name} | {record.environment} | {record.success_rate} | "
            f"{record.average_reward} | {record.average_steps} |"
        )
    return "\n".join(lines)
