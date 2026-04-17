from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from hr_agent_rl.core.schema import Trajectory


def to_hashable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, dict):
        return tuple(sorted((key, to_hashable(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(to_hashable(item) for item in value)
    return repr(value)


def group_episode_rewards(trajectories: list[Trajectory]) -> dict[str, list[float]]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for trajectory in trajectories:
        grouped[trajectory.environment].append(trajectory.episode_reward())
    return dict(grouped)


def group_step_rewards(trajectories: list[Trajectory]) -> dict[str, list[float]]:
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for trajectory in trajectories:
        for step in trajectory.steps:
            anchor = {
                "environment": trajectory.environment,
                "task_id": step.observation.task_id,
                "step_index": step.index,
                "observation": step.observation.metadata,
            }
            grouped[str(to_hashable(anchor))].append(step.reward.total)
    return dict(grouped)


def summarize_group_sizes(groups: dict[str, list[float]]) -> dict[int, int]:
    counts = Counter(len(values) for values in groups.values())
    return dict(sorted(counts.items()))
