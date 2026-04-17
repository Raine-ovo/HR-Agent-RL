from __future__ import annotations

from hr_agent_rl.core.schema import Trajectory


def environment_success_summary(trajectories: list[Trajectory]) -> dict[str, float]:
    if not trajectories:
        return {"success_rate": 0.0}
    success_rate = sum(1 for trajectory in trajectories if trajectory.success) / len(trajectories)
    average_steps = sum(len(trajectory.steps) for trajectory in trajectories) / len(trajectories)
    average_reward = sum(trajectory.episode_reward() for trajectory in trajectories) / len(trajectories)
    return {
        "success_rate": round(success_rate, 4),
        "average_steps": round(average_steps, 4),
        "average_reward": round(average_reward, 4),
    }


def invalid_action_summary(trajectories: list[Trajectory]) -> dict[str, float]:
    if not trajectories:
        return {"invalid_action_rate": 0.0}
    invalid_action_rate = sum(trajectory.invalid_action_rate() for trajectory in trajectories) / len(trajectories)
    return {"invalid_action_rate": round(invalid_action_rate, 4)}


def verifier_search_summary(trajectories: list[Trajectory]) -> dict[str, float]:
    if not trajectories:
        return {"verifier_trigger_rate": 0.0}
    total_steps = sum(len(trajectory.steps) for trajectory in trajectories)
    total_triggers = sum(
        1
        for trajectory in trajectories
        for step in trajectory.steps
        if step.verifier.trigger_search
    )
    rate = total_triggers / total_steps if total_steps else 0.0
    return {"verifier_trigger_rate": round(rate, 4)}


def full_environment_summary(trajectories: list[Trajectory]) -> dict[str, float]:
    summary = environment_success_summary(trajectories)
    summary.update(invalid_action_summary(trajectories))
    summary.update(verifier_search_summary(trajectories))
    return summary
