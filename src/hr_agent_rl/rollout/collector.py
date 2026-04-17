from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Any

from hr_agent_rl.algorithms.pipeline import AlgorithmPipeline
from hr_agent_rl.core.config import RolloutConfig
from hr_agent_rl.core.schema import StepRecord, Trajectory
from hr_agent_rl.environments.adapters import adapt_observation
from hr_agent_rl.environments.evaluation import environment_success_summary, invalid_action_summary
from hr_agent_rl.environments.factory import build_environments
from hr_agent_rl.memory.base import MemoryRecord
from hr_agent_rl.memory.file_memory import FileMemory
from hr_agent_rl.memory.simple_memory import SimpleMemory
from hr_agent_rl.rewards.composer import ProcessRewardComposer
from hr_agent_rl.rewards.multihead import compute_head_rewards
from hr_agent_rl.rollout.logger import RolloutLogger
from hr_agent_rl.rollout.modular_stages import ModularStageProcessor
from hr_agent_rl.rollout.protocol import HierarchicalActor
from hr_agent_rl.rollout.retry import choose_retry_action, should_retry
from hr_agent_rl.rollout.search import AdaptiveBeamSearcher
from hr_agent_rl.rollout.store import TrajectoryStore
from hr_agent_rl.utils.paths import outputs_root
from hr_agent_rl.verifiers.rule_based import RuleBasedVerifier


class HierarchicalRolloutEngine:
    def __init__(self, config: RolloutConfig):
        self.config = config
        self.actor = HierarchicalActor(config)
        self.searcher = AdaptiveBeamSearcher()
        self.verifier = RuleBasedVerifier()
        self.reward_composer = ProcessRewardComposer(config.reward_weights)
        self.algorithm_pipeline = AlgorithmPipeline()
        self.store = TrajectoryStore()
        self.stage_processor = ModularStageProcessor()
        self.logger = RolloutLogger(outputs_root() / "logs" / f"{config.name}.log")
        self.file_memory = FileMemory(outputs_root() / "memory" / f"{config.name}.tsv")

    def run(self) -> Dict[str, Any]:
        environments = build_environments(self.config.environment, self.config.dataset_path)
        trajectories: List[Trajectory] = []

        for environment in environments:
            trajectories.append(self._run_single_environment(environment))

        metrics = self._summarize(trajectories)
        algorithm_outputs = self.algorithm_pipeline.run(trajectories)
        output = {
            "config": asdict(self.config),
            "metrics": metrics,
            "advantages": algorithm_outputs["advantages"],
            "algorithm_outputs": {
                "counts": algorithm_outputs["counts"],
                "policy_targets": algorithm_outputs["policy_targets"],
                "advantage_summary": algorithm_outputs["advantage_summary"],
                "multihead": algorithm_outputs["multihead"],
                "multihead_policy_targets": algorithm_outputs["multihead"]["policy_targets"],
                "discounted_returns": algorithm_outputs["discounted_returns"],
                "reward_summary": algorithm_outputs["reward_summary"],
            },
            "trajectories": self._serialize_trajectories(trajectories),
        }
        self.store.save(self.config.name, output)
        return output

    def _run_single_environment(self, environment) -> Trajectory:
        observation = environment.reset()
        previous_actions: list[str] = []
        working_memory = SimpleMemory()
        trajectory = Trajectory(task_id=observation.task_id, environment=environment.name)
        self.logger.log_payload(
            {
                "event": "episode_start",
                "task_id": observation.task_id,
                "environment": environment.name,
                "action_space": len(observation.available_actions),
            }
        )

        for step_index in range(1, self.config.max_steps + 1):
            step_context = self._prepare_step_context(observation, previous_actions, working_memory)
            stages = self.actor.propose(observation, previous_actions, self.config.mode, step_index)
            processed_stage = self.stage_processor.process(
                stages.plan,
                stages.action,
                stages.verify,
                stages.reflection,
            )
            stages.plan = processed_stage.plan
            stages.action = processed_stage.action
            stages.verify = processed_stage.verify
            stages.reflection = processed_stage.reflection

            decision = self.verifier.evaluate(observation, stages, previous_actions)
            selected_action = self._select_action(observation, stages, decision)
            result, final_action, recovery_used = self._execute_action(
                environment=environment,
                observation=observation,
                action=selected_action,
            )

            reward = self._compose_reward(
                observation=observation,
                stages=stages,
                feedback=result.info,
                step_index=step_index,
                recovery_used=recovery_used,
                environment_reward=result.reward,
            )
            head_rewards = compute_head_rewards(
                stages=stages,
                reward=reward,
                decision=decision,
                feedback=result.info,
                environment_reward=result.reward,
                recovery_used=recovery_used,
            )

            self._append_step_record(
                trajectory=trajectory,
                step_index=step_index,
                observation=observation,
                stages=stages,
                action=final_action,
                decision=decision,
                reward=reward,
                head_rewards=head_rewards,
                result=result,
            )
            self._update_memory(working_memory, observation, final_action, stages.reflection, step_index)

            previous_actions.append(final_action)
            observation = result.observation
            self.logger.log_step(step_index=step_index, action=final_action, score=decision.score)
            self.logger.log_payload({"event": "step_context", **step_context})
            if result.done:
                trajectory.success = bool(result.info.get("won", False))
                self.logger.log_payload(
                    {
                        "event": "episode_end",
                        "task_id": trajectory.task_id,
                        "success": trajectory.success,
                        "steps": len(trajectory.steps),
                    }
                )
                break

        return trajectory

    def _prepare_step_context(
        self,
        observation,
        previous_actions: list[str],
        working_memory: SimpleMemory,
    ) -> dict[str, object]:
        adapted_prompt = adapt_observation(self.config.environment, observation)
        memory_summary = working_memory.summary()
        return {
            "task_id": observation.task_id,
            "prompt_preview": adapted_prompt[:160],
            "memory_summary": memory_summary,
            "previous_actions": previous_actions[-3:],
        }

    def _select_action(self, observation, stages, decision) -> str:
        action = stages.action
        if self.config.mode != "baseline" and decision.trigger_search:
            ranked = self.searcher.select(
                observation,
                stages.raw_candidates,
                budget=self.config.search_budget,
            )
            if ranked:
                action = ranked[0].action
        return action

    def _execute_action(self, environment, observation, action: str):
        result = environment.step(action)
        final_action = action
        recovery_used = False
        if should_retry(
            action_valid=bool(result.info.get("action_valid", True)),
            retries_left=self.config.retry_budget,
        ) and self.config.mode != "baseline":
            retry_action = choose_retry_action(observation.available_actions, action)
            if retry_action:
                recovery_used = True
                final_action = retry_action
                result = environment.step(retry_action)
        return result, final_action, recovery_used

    def _compose_reward(
        self,
        observation,
        stages,
        feedback: dict[str, object],
        step_index: int,
        recovery_used: bool,
        environment_reward: float,
    ):
        reward = self.reward_composer.compose(
            observation=observation,
            stages=stages,
            feedback=feedback,
            step_index=step_index,
            recovery_used=recovery_used,
        )
        reward.outcome_reward += environment_reward
        return reward

    def _append_step_record(
        self,
        trajectory: Trajectory,
        step_index: int,
        observation,
        stages,
        action: str,
        decision,
        reward,
        head_rewards,
        result,
    ) -> None:
        stages.action = action
        trajectory.steps.append(
            StepRecord(
                index=step_index,
                observation=observation,
                stages=stages,
                verifier=decision,
                reward=reward,
                environment_feedback=result.info,
                done=result.done,
                head_rewards=head_rewards,
            )
        )

    def _update_memory(
        self,
        working_memory: SimpleMemory,
        observation,
        action: str,
        reflection: str,
        step_index: int,
    ) -> None:
        record = MemoryRecord(
            step=step_index,
            observation=observation.text,
            action=action,
            reflection=reflection,
            metadata=observation.metadata,
        )
        working_memory.append(record)
        self.file_memory.store(record)

    def _summarize(self, trajectories: List[Trajectory]) -> Dict[str, float]:
        summary = environment_success_summary(trajectories)
        invalid_summary = invalid_action_summary(trajectories)
        verifier_trigger_count = sum(
            1
            for trajectory in trajectories
            for step in trajectory.steps
            if step.verifier.trigger_search
        )
        return {
            "success_rate": summary["success_rate"],
            "average_reward": summary["average_reward"],
            "average_steps": summary["average_steps"],
            "invalid_action_rate": invalid_summary["invalid_action_rate"],
            "verifier_trigger_count": verifier_trigger_count,
        }

    def _serialize_trajectories(self, trajectories: List[Trajectory]) -> List[Dict[str, Any]]:
        payload = []
        for trajectory in trajectories:
            payload.append(
                {
                    "task_id": trajectory.task_id,
                    "environment": trajectory.environment,
                    "success": trajectory.success,
                    "episode_reward": trajectory.episode_reward(),
                    "steps": [
                        {
                            "index": step.index,
                            "observation": {
                                "task_id": step.observation.task_id,
                                "text": step.observation.text,
                                "available_actions": step.observation.available_actions,
                                "metadata": step.observation.metadata,
                            },
                            "stages": {
                                "plan": step.stages.plan,
                                "action": step.stages.action,
                                "verify": step.stages.verify,
                                "reflection": step.stages.reflection,
                                "raw_candidates": step.stages.raw_candidates,
                                "plan_candidates": step.stages.plan_candidates,
                                "verify_candidates": step.stages.verify_candidates,
                                "reflection_candidates": step.stages.reflection_candidates,
                                "state_keys": step.stages.state_keys,
                            },
                            "verifier": {
                                "risk_level": step.verifier.risk_level,
                                "score": step.verifier.score,
                                "trigger_search": step.verifier.trigger_search,
                                "should_retry": step.verifier.should_retry,
                                "rationale": step.verifier.rationale,
                            },
                            "reward": step.reward.to_dict(),
                            "head_rewards": step.head_rewards.to_dict(),
                            "head_advantages": {
                                head: record.to_dict() for head, record in step.head_advantages.items()
                            },
                            "environment_feedback": step.environment_feedback,
                            "done": step.done,
                        }
                        for step in trajectory.steps
                    ],
                }
            )
        return payload
