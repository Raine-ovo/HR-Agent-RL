from __future__ import annotations

from hr_agent_rl.core.schema import Trajectory


def filter_short_trajectories(trajectories: list[Trajectory], min_steps: int = 1) -> list[Trajectory]:
    return [trajectory for trajectory in trajectories if len(trajectory.steps) >= min_steps]


def filter_successful_trajectories(trajectories: list[Trajectory]) -> list[Trajectory]:
    return [trajectory for trajectory in trajectories if trajectory.success]


def split_success_failure(trajectories: list[Trajectory]) -> dict[str, list[Trajectory]]:
    return {
        "successful": filter_successful_trajectories(trajectories),
        "failed": [trajectory for trajectory in trajectories if not trajectory.success],
    }


def filter_by_reward_threshold(trajectories: list[Trajectory], threshold: float) -> list[Trajectory]:
    return [trajectory for trajectory in trajectories if trajectory.episode_reward() >= threshold]


def top_k_trajectories(trajectories: list[Trajectory], k: int = 5) -> list[Trajectory]:
    return sorted(trajectories, key=lambda trajectory: trajectory.episode_reward(), reverse=True)[:k]


def deduplicate_task_ids(trajectories: list[Trajectory]) -> list[Trajectory]:
    seen: set[str] = set()
    kept: list[Trajectory] = []
    for trajectory in trajectories:
        if trajectory.task_id in seen:
            continue
        seen.add(trajectory.task_id)
        kept.append(trajectory)
    return kept
