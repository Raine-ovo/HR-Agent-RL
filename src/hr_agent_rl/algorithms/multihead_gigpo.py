from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from hr_agent_rl.algorithms.advantages import episode_advantages, step_advantages
from hr_agent_rl.algorithms.grouping import summarize_group_sizes, to_hashable
from hr_agent_rl.core.schema import HEAD_NAMES, HeadAdvantageRecord, Trajectory


class MultiHeadGiGPOAdvantageEstimator:
    def __init__(
        self,
        episode_weight: float = 0.35,
        step_weight: float = 0.45,
        local_weight: float = 0.20,
    ) -> None:
        self.episode_weight = episode_weight
        self.step_weight = step_weight
        self.local_weight = local_weight

    def estimate(self, trajectories: Iterable[Trajectory]) -> dict[str, object]:
        materialized = list(trajectories)
        head_outputs: dict[str, dict[str, object]] = {}
        flat_targets: list[dict[str, float | str]] = []
        summary: dict[str, dict[str, float]] = {}

        for head in HEAD_NAMES:
            grouped_episode = self._group_episode_rewards(materialized, head)
            grouped_step = self._group_step_rewards(materialized, head)
            episode_grouped_adv = episode_advantages(grouped_episode)
            step_grouped_adv = step_advantages(grouped_step)
            head_output = self._head_output(
                materialized,
                head,
                grouped_episode,
                grouped_step,
                episode_grouped_adv,
                step_grouped_adv,
            )
            head_outputs[head] = head_output
            flat_targets.extend(head_output["policy_targets"])
            summary[head] = head_output["advantage_summary"]
        return {
            "heads": head_outputs,
            "policy_targets": flat_targets,
            "advantage_summary": summary,
        }

    def _group_episode_rewards(self, trajectories: list[Trajectory], head: str) -> dict[str, list[float]]:
        grouped: defaultdict[str, list[float]] = defaultdict(list)
        for trajectory in trajectories:
            grouped[trajectory.environment].append(trajectory.head_episode_reward(head))
        return dict(grouped)

    def _group_step_rewards(self, trajectories: list[Trajectory], head: str) -> dict[str, list[float]]:
        grouped: defaultdict[str, list[float]] = defaultdict(list)
        for trajectory in trajectories:
            for step in trajectory.steps:
                anchor = {
                    "environment": trajectory.environment,
                    "task_id": step.observation.task_id,
                    "step_index": step.index,
                    "head": head,
                    "observation": step.observation.metadata,
                }
                grouped[str(to_hashable(anchor))].append(getattr(step.head_rewards, head))
        return dict(grouped)

    def _head_output(
        self,
        trajectories: list[Trajectory],
        head: str,
        grouped_episode: dict[str, list[float]],
        grouped_step: dict[str, list[float]],
        episode_grouped_adv: dict[str, list[float]],
        step_grouped_adv: dict[str, list[float]],
    ) -> dict[str, object]:
        episode_offsets = {key: 0 for key in grouped_episode}
        step_offsets = {key: 0 for key in grouped_step}
        trajectory_records: dict[str, dict[str, float | str]] = {}
        step_records: dict[str, dict[str, float | str]] = {}
        targets: list[dict[str, float | str]] = []

        for trajectory in trajectories:
            position = episode_offsets[trajectory.environment]
            episode_adv = float(episode_grouped_adv[trajectory.environment][position])
            episode_reward = float(grouped_episode[trajectory.environment][position])
            episode_offsets[trajectory.environment] += 1
            trajectory_records[trajectory.task_id] = {
                "environment": trajectory.environment,
                "episode_reward": round(episode_reward, 4),
                "episode_advantage": round(episode_adv, 4),
                "success": "true" if trajectory.success else "false",
            }
            for step in trajectory.steps:
                group_key = self._step_group_key(trajectory.environment, step.observation.task_id, step.index, head, step.observation.metadata)
                step_position = step_offsets[group_key]
                step_adv = float(step_grouped_adv[group_key][step_position])
                step_offsets[group_key] += 1
                local_reward = float(getattr(step.head_rewards, head))
                combined = round(
                    self.episode_weight * episode_adv
                    + self.step_weight * step_adv
                    + self.local_weight * local_reward,
                    4,
                )
                record = HeadAdvantageRecord(
                    episode=round(episode_adv, 4),
                    step=round(step_adv, 4),
                    local=round(local_reward, 4),
                    combined=combined,
                )
                step.head_advantages[head] = record
                state_key = f"{trajectory.environment}::{step.observation.task_id}::{step.index}::{head}"
                candidate = step.stages.value_for_head(head)
                candidates = step.stages.candidates_for_head(head)
                step_records[state_key] = {
                    "task_id": step.observation.task_id,
                    "environment": trajectory.environment,
                    "step_index": float(step.index),
                    "head": head,
                    "candidate": candidate,
                    "local_reward": round(local_reward, 4),
                    "episode_advantage": round(episode_adv, 4),
                    "step_advantage": round(step_adv, 4),
                    "combined_advantage": combined,
                    "success": "true" if trajectory.success else "false",
                }
                targets.append(
                    {
                        "state_key": state_key,
                        "task_id": step.observation.task_id,
                        "environment": trajectory.environment,
                        "step_index": float(step.index),
                        "head": head,
                        "candidate": candidate,
                        "candidates": candidates,
                        "combined_advantage": combined,
                        "success": "true" if trajectory.success else "false",
                    }
                )
        combined_values = [float(item["combined_advantage"]) for item in step_records.values()]
        local_values = [float(item["local_reward"]) for item in step_records.values()]
        step_values = [float(item["step_advantage"]) for item in step_records.values()]
        return {
            "trajectory_advantages": trajectory_records,
            "step_advantages_by_key": step_records,
            "policy_targets": targets,
            "advantage_summary": {
                "mean_local_reward": round(sum(local_values) / len(local_values), 4) if local_values else 0.0,
                "mean_step_advantage": round(sum(step_values) / len(step_values), 4) if step_values else 0.0,
                "mean_combined_advantage": round(sum(combined_values) / len(combined_values), 4) if combined_values else 0.0,
            },
            "episode_group_summary": {key: len(values) for key, values in grouped_episode.items()},
            "step_group_summary": summarize_group_sizes(grouped_step),
        }

    @staticmethod
    def _step_group_key(
        environment: str,
        task_id: str,
        step_index: int,
        head: str,
        metadata: dict[str, object],
    ) -> str:
        anchor = {
            "environment": environment,
            "task_id": task_id,
            "step_index": step_index,
            "head": head,
            "observation": metadata,
        }
        return str(to_hashable(anchor))
