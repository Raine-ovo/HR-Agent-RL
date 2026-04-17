from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Dict, List

from hr_agent_rl.algorithms.advantages import combine_advantages, episode_advantages, step_advantages
from hr_agent_rl.algorithms.grouping import (
    group_episode_rewards,
    group_step_rewards,
    summarize_group_sizes,
    to_hashable,
)
from hr_agent_rl.core.schema import Trajectory


@dataclass(slots=True)
class GiGPOPlusConfig:
    normalize_by_std: bool = False
    include_group_summary: bool = True


class GiGPOPlusAdvantageEstimator:
    def __init__(self, config: GiGPOPlusConfig | None = None):
        self.config = config or GiGPOPlusConfig()

    def estimate(self, trajectories: Iterable[Trajectory]) -> Dict[str, List[float]]:
        materialized = list(trajectories)
        grouped_episode = group_episode_rewards(materialized)
        grouped_step = group_step_rewards(materialized)

        episode_grouped_adv = episode_advantages(
            grouped_episode,
            normalize_by_std=self.config.normalize_by_std,
        )
        step_grouped_adv = step_advantages(
            grouped_step,
            normalize_by_std=self.config.normalize_by_std,
        )
        output = combine_advantages(episode_grouped_adv, step_grouped_adv)
        trajectory_records = self._trajectory_advantage_records(materialized, grouped_episode, episode_grouped_adv)
        step_records = self._step_advantage_records(materialized, grouped_step, step_grouped_adv, trajectory_records)
        output["trajectory_advantages"] = trajectory_records
        output["step_advantages_by_key"] = step_records
        output["policy_targets"] = self._policy_targets(step_records)
        output["advantage_summary"] = self._advantage_summary(trajectory_records, step_records)
        if self.config.include_group_summary:
            output["step_group_summary"] = summarize_group_sizes(grouped_step)
            output["episode_group_summary"] = {key: len(values) for key, values in grouped_episode.items()}
        return output

    def _trajectory_advantage_records(
        self,
        trajectories: list[Trajectory],
        grouped_episode: dict[str, list[float]],
        episode_grouped_adv: dict[str, list[float]],
    ) -> dict[str, dict[str, float | str]]:
        offsets = {key: 0 for key in grouped_episode}
        records: dict[str, dict[str, float | str]] = {}
        for trajectory in trajectories:
            environment = trajectory.environment
            position = offsets[environment]
            episode_reward = grouped_episode[environment][position]
            episode_advantage = episode_grouped_adv[environment][position]
            offsets[environment] += 1
            records[trajectory.task_id] = {
                "environment": environment,
                "episode_reward": round(episode_reward, 4),
                "episode_advantage": round(episode_advantage, 4),
                "num_steps": float(len(trajectory.steps)),
                "success": "true" if trajectory.success else "false",
            }
        return records

    def _step_advantage_records(
        self,
        trajectories: list[Trajectory],
        grouped_step: dict[str, list[float]],
        step_grouped_adv: dict[str, list[float]],
        trajectory_records: dict[str, dict[str, float | str]],
    ) -> dict[str, dict[str, float | str]]:
        offsets = {key: 0 for key in grouped_step}
        records: dict[str, dict[str, float | str]] = {}
        for trajectory in trajectories:
            trajectory_advantage = float(trajectory_records[trajectory.task_id]["episode_advantage"])
            for step in trajectory.steps:
                group_key = self._step_group_key(trajectory, step.index, step.observation.metadata)
                position = offsets[group_key]
                step_reward = grouped_step[group_key][position]
                step_advantage = step_grouped_adv[group_key][position]
                offsets[group_key] += 1
                combined = round(trajectory_advantage + step_advantage, 4)
                state_key = f"{trajectory.environment}::{step.observation.task_id}::{step.index}"
                records[state_key] = {
                    "task_id": step.observation.task_id,
                    "environment": trajectory.environment,
                    "step_index": float(step.index),
                    "action": step.stages.action,
                    "step_reward": round(step_reward, 4),
                    "step_advantage": round(step_advantage, 4),
                    "episode_advantage": round(trajectory_advantage, 4),
                    "combined_advantage": combined,
                    "success": "true" if trajectory.success else "false",
                }
        return records

    def _policy_targets(
        self,
        step_records: dict[str, dict[str, float | str]],
    ) -> list[dict[str, float | str]]:
        targets: list[dict[str, float | str]] = []
        for state_key, record in step_records.items():
            targets.append(
                {
                    "state_key": state_key,
                    "task_id": record["task_id"],
                    "environment": record["environment"],
                    "step_index": record["step_index"],
                    "action": record["action"],
                    "combined_advantage": record["combined_advantage"],
                    "success": record["success"],
                }
            )
        return targets

    def _advantage_summary(
        self,
        trajectory_records: dict[str, dict[str, float | str]],
        step_records: dict[str, dict[str, float | str]],
    ) -> dict[str, float]:
        episode_values = [float(item["episode_advantage"]) for item in trajectory_records.values()]
        step_values = [float(item["step_advantage"]) for item in step_records.values()]
        combined_values = [float(item["combined_advantage"]) for item in step_records.values()]
        return {
            "mean_episode_advantage": round(sum(episode_values) / len(episode_values), 4) if episode_values else 0.0,
            "mean_step_advantage": round(sum(step_values) / len(step_values), 4) if step_values else 0.0,
            "mean_combined_advantage": round(sum(combined_values) / len(combined_values), 4) if combined_values else 0.0,
        }

    @staticmethod
    def _step_group_key(trajectory: Trajectory, step_index: int, metadata: dict[str, object]) -> str:
        anchor = {
            "environment": trajectory.environment,
            "task_id": trajectory.task_id,
            "step_index": step_index,
            "observation": metadata,
        }
        return str(to_hashable(anchor))
