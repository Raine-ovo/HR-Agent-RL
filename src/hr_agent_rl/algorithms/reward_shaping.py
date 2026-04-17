from __future__ import annotations

from hr_agent_rl.core.schema import Trajectory


def summarize_reward_terms(trajectories: list[Trajectory]) -> dict[str, float]:
    summary = {
        "outcome_reward": 0.0,
        "action_validity_reward": 0.0,
        "tool_selection_reward": 0.0,
        "plan_alignment_reward": 0.0,
        "efficiency_penalty": 0.0,
        "reflection_recovery_reward": 0.0,
    }
    for trajectory in trajectories:
        for step in trajectory.steps:
            summary["outcome_reward"] += step.reward.outcome_reward
            summary["action_validity_reward"] += step.reward.action_validity_reward
            summary["tool_selection_reward"] += step.reward.tool_selection_reward
            summary["plan_alignment_reward"] += step.reward.plan_alignment_reward
            summary["efficiency_penalty"] += step.reward.efficiency_penalty
            summary["reflection_recovery_reward"] += step.reward.reflection_recovery_reward
    return {key: round(value, 4) for key, value in summary.items()}


def reward_balance_score(summary: dict[str, float]) -> float:
    positive = (
        summary.get("outcome_reward", 0.0)
        + summary.get("action_validity_reward", 0.0)
        + summary.get("tool_selection_reward", 0.0)
        + summary.get("plan_alignment_reward", 0.0)
        + summary.get("reflection_recovery_reward", 0.0)
    )
    negative = summary.get("efficiency_penalty", 0.0)
    return round(positive - negative, 4)


def summarize_trajectory_rewards(trajectory: Trajectory) -> dict[str, float]:
    return {
        "episode_reward": round(trajectory.episode_reward(), 4),
        "invalid_action_rate": round(trajectory.invalid_action_rate(), 4),
        "num_steps": float(len(trajectory.steps)),
    }
