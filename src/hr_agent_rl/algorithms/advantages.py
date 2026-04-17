from __future__ import annotations

from hr_agent_rl.algorithms.common import mean_center, zscore


def episode_advantages(grouped_episode_rewards: dict[str, list[float]], normalize_by_std: bool = False) -> dict[str, list[float]]:
    advantages: dict[str, list[float]] = {}
    for key, rewards in grouped_episode_rewards.items():
        advantages[key] = zscore(rewards) if normalize_by_std else mean_center(rewards)
    return advantages


def step_advantages(grouped_step_rewards: dict[str, list[float]], normalize_by_std: bool = False) -> dict[str, list[float]]:
    advantages: dict[str, list[float]] = {}
    for key, rewards in grouped_step_rewards.items():
        advantages[key] = zscore(rewards) if normalize_by_std else mean_center(rewards)
    return advantages


def flatten_advantages(grouped: dict[str, list[float]]) -> list[float]:
    return [value for values in grouped.values() for value in values]


def combine_advantages(
    episode_grouped: dict[str, list[float]],
    step_grouped: dict[str, list[float]],
) -> dict[str, list[float] | float]:
    episode_flat = flatten_advantages(episode_grouped)
    step_flat = flatten_advantages(step_grouped)
    overlap = min(len(episode_flat), len(step_flat))
    combined = [round(episode_flat[index] + step_flat[index], 4) for index in range(overlap)]
    if len(episode_flat) > overlap:
        combined.extend(episode_flat[overlap:])
    if len(step_flat) > overlap:
        combined.extend(step_flat[overlap:])
    return {
        "episode_advantages": episode_flat,
        "step_advantages": step_flat,
        "combined_advantages": combined,
    }
