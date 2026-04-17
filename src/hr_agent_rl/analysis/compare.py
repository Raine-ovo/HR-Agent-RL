from __future__ import annotations

from hr_agent_rl.core.schema import ExperimentRecord


def best_record(records: list[ExperimentRecord]) -> ExperimentRecord | None:
    if not records:
        return None
    return max(records, key=lambda item: item.success_rate)


def compare_record_pair(baseline: ExperimentRecord, improved: ExperimentRecord) -> dict[str, float]:
    return {
        "success_rate_gain": round(improved.success_rate - baseline.success_rate, 4),
        "average_reward_gain": round(improved.average_reward - baseline.average_reward, 4),
        "average_steps_delta": round(improved.average_steps - baseline.average_steps, 4),
    }


def group_records_by_environment(records: list[ExperimentRecord]) -> dict[str, list[ExperimentRecord]]:
    grouped: dict[str, list[ExperimentRecord]] = {}
    for record in records:
        grouped.setdefault(record.environment, []).append(record)
    return grouped


def environment_winners(records: list[ExperimentRecord]) -> dict[str, str]:
    grouped = group_records_by_environment(records)
    winners: dict[str, str] = {}
    for environment, group in grouped.items():
        winner = best_record(group)
        winners[environment] = winner.name if winner else ""
    return winners
