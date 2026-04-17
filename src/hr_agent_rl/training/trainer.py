from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, Any

from hr_agent_rl.core.config import RolloutConfig
from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine
from hr_agent_rl.training.buffer import ReplayBuffer
from hr_agent_rl.training.evaluator import summarize_training_result, training_health
from hr_agent_rl.training.hf_trainer import HFStructuredTrainer, HFTrainerConfig, transformers_available
from hr_agent_rl.training.objective import preference_margin_report, update_objective_breakdown
from hr_agent_rl.training.policy import AdvantageWeightedPolicy, MultiHeadPreferencePolicy
from hr_agent_rl.training.preference import build_preference_pairs
from hr_agent_rl.training.torch_trainer import TorchMultiHeadTrainer, TorchTrainerConfig, torch_available
from hr_agent_rl.utils.io import ensure_output_dir, write_json


class PolicyTrainer:
    def __init__(self, config: RolloutConfig):
        self.config = config
        self.engine = HierarchicalRolloutEngine(self.config)
        self.replay_buffer = ReplayBuffer()
        self.policy = AdvantageWeightedPolicy()
        self.multihead_policy = MultiHeadPreferencePolicy()

    def train(self) -> Dict[str, Any]:
        rollout = self._collect_rollout()
        policy_targets = self._policy_targets(rollout)
        multihead_targets = self._multihead_targets(rollout)
        action_scores = self._score_actions(rollout, policy_targets)
        preference_pairs = self._build_preferences(rollout)
        policy_update = self._fit_policy(policy_targets)
        multihead_update = self._fit_multihead_policy(multihead_targets)
        successful, failed = self._success_breakdown(rollout)

        result = self._build_training_result(
            rollout=rollout,
            action_scores=action_scores,
            policy_targets=policy_targets,
            policy_update=policy_update,
            multihead_targets=multihead_targets,
            multihead_update=multihead_update,
            preference_pairs=preference_pairs,
            successful=successful,
            failed=failed,
        )
        policy_artifact_path = self._write_outputs(result, preference_pairs)
        result["policy_artifact_path"] = str(policy_artifact_path)
        result["improved_rollout_metrics"] = self._evaluate_policy_feedback(policy_artifact_path)
        result["neural_training"] = self._fit_torch_trainer(rollout, policy_artifact_path)
        result["hf_training"] = self._fit_hf_trainer(rollout, policy_artifact_path)
        self._write_outputs(result, preference_pairs)
        return result

    def _collect_rollout(self) -> Dict[str, Any]:
        return self.engine.run()

    def _policy_targets(self, rollout: Dict[str, Any]) -> list[dict[str, float | str]]:
        return list(rollout["algorithm_outputs"].get("policy_targets", []))

    def _multihead_targets(self, rollout: Dict[str, Any]) -> list[dict[str, float | str | list[str]]]:
        return list(rollout["algorithm_outputs"].get("multihead_policy_targets", []))

    def _score_actions(
        self,
        rollout: Dict[str, Any],
        policy_targets: list[dict[str, float | str]],
    ) -> dict[str, float]:
        target_lookup = {
            f"{target['task_id']}::{int(float(target['step_index']))}::{target['action']}": float(target["combined_advantage"])
            for target in policy_targets
        }
        action_scores: defaultdict[str, float] = defaultdict(float)
        for trajectory in rollout["trajectories"]:
            for step in trajectory["steps"]:
                fingerprint = step["observation"]["task_id"]
                step_index = int(step["index"])
                action = step["stages"]["action"]
                reward = step["reward"]["total"]
                advantage_key = f"{fingerprint}::{step_index}::{action}"
                combined_advantage = target_lookup.get(advantage_key, reward)
                weighted_score = round(reward + combined_advantage, 4)
                action_scores[f"{fingerprint}::{action}"] += weighted_score
                self.replay_buffer.add(
                    {
                        "task_id": fingerprint,
                        "step_index": step_index,
                        "action": action,
                        "reward": reward,
                        "combined_advantage": combined_advantage,
                        "weighted_score": weighted_score,
                        "success": trajectory["success"],
                    }
                )
        return dict(sorted(action_scores.items(), key=lambda item: item[1], reverse=True))

    def _build_preferences(self, rollout: Dict[str, Any]) -> list[dict[str, object]]:
        return build_preference_pairs(rollout["trajectories"])

    def _success_breakdown(self, rollout: Dict[str, Any]) -> tuple[int, int]:
        successful = sum(1 for trajectory in rollout["trajectories"] if trajectory["success"])
        failed = len(rollout["trajectories"]) - successful
        return successful, failed

    def _fit_policy(self, policy_targets: list[dict[str, float | str]]) -> dict[str, object]:
        return self.policy.fit(policy_targets)

    def _fit_multihead_policy(
        self,
        multihead_targets: list[dict[str, float | str | list[str]]],
    ) -> dict[str, object]:
        return self.multihead_policy.fit(multihead_targets)

    def _build_training_result(
        self,
        rollout: Dict[str, Any],
        action_scores: dict[str, float],
        policy_targets: list[dict[str, float | str]],
        policy_update: dict[str, object],
        multihead_targets: list[dict[str, float | str | list[str]]],
        multihead_update: dict[str, object],
        preference_pairs: list[dict[str, object]],
        successful: int,
        failed: int,
    ) -> Dict[str, Any]:
        objective_breakdown = update_objective_breakdown(
            policy_targets=policy_targets,
            preference_table=self.policy.preference_table,
            clip_range=self.policy.config.clip_range,
            penalty_coefficient=self.policy.config.kl_regularization,
        )
        result = {
            "config": asdict(self.config),
            "learned_action_preferences": action_scores,
            "rollout_metrics": rollout["metrics"],
            "buffer_size": len(self.replay_buffer.items),
            "successful_trajectories": successful,
            "failed_trajectories": failed,
            "preference_pairs": len(preference_pairs),
            "buffer_summary": self.replay_buffer.summary(),
            "policy_summary": self.policy.summary(),
            "policy_update": policy_update,
            "multihead_policy_summary": self.multihead_policy.summary(),
            "multihead_policy_update": multihead_update,
            "multihead_policy_targets": len(multihead_targets),
            "objective_breakdown": objective_breakdown,
            "preference_margin": preference_margin_report(preference_pairs),
            "advantage_summary": rollout["algorithm_outputs"].get("advantage_summary", {}),
            "multihead_advantage_summary": rollout["algorithm_outputs"].get("multihead", {}).get("advantage_summary", {}),
            "training_summary": summarize_training_result(
                {
                    "learned_action_preferences": action_scores,
                    "buffer_size": len(self.replay_buffer.items),
                    "successful_trajectories": successful,
                    "failed_trajectories": failed,
                }
            ),
        }
        result["training_health"] = training_health(result)
        result["top_actions"] = self._top_actions(action_scores)
        result["top_policy_actions"] = self.policy.top_actions()
        result["algorithm_outputs"] = rollout.get("algorithm_outputs", {})
        return result

    def _top_actions(self, action_scores: dict[str, float], limit: int = 10) -> list[dict[str, object]]:
        ranked = list(action_scores.items())[:limit]
        return [{"action_key": key, "score": score} for key, score in ranked]

    def _write_outputs(self, result: Dict[str, Any], preference_pairs: list[dict[str, object]]) -> Path:
        output_dir = ensure_output_dir("training")
        write_json(output_dir / f"{self.config.name}_training.json", result)
        write_json(
            output_dir / f"{self.config.name}_preferences.json",
            {
                "config": asdict(self.config),
                "num_pairs": len(preference_pairs),
                "pairs": preference_pairs[:20],
            },
        )
        policy_path = output_dir / f"{self.config.name}_multihead_policy.json"
        write_json(
            policy_path,
            {
                "config": asdict(self.config),
                "policy_summary": self.policy.summary(),
                "multihead_policy_summary": self.multihead_policy.summary(),
                "top_policy_actions": self.policy.top_actions(limit=20),
                "preference_table": self.policy.preference_table,
                "preference_tables": self.multihead_policy.preference_tables,
                "neural_checkpoint_path": result.get("neural_training", {}).get("checkpoint_path", ""),
                "hf_checkpoint_dir": result.get("hf_training", {}).get("checkpoint_dir", ""),
            },
        )
        return policy_path

    def _evaluate_policy_feedback(self, policy_artifact_path: Path) -> dict[str, float]:
        improved_config = replace(self.config, policy_artifact_path=str(policy_artifact_path))
        improved_rollout = HierarchicalRolloutEngine(improved_config).run()
        return improved_rollout["metrics"]

    def _fit_torch_trainer(self, rollout: Dict[str, Any], policy_artifact_path: Path) -> dict[str, object]:
        if self.config.training_backend not in {"torch", "hybrid"}:
            return {"status": "disabled", "checkpoint_path": ""}
        if not torch_available():
            return {"status": "unavailable", "checkpoint_path": ""}
        trainer = TorchMultiHeadTrainer(
            TorchTrainerConfig(
                hidden_size=self.config.neural_hidden_size,
                learning_rate=self.config.neural_learning_rate,
                epochs=self.config.neural_epochs,
                batch_size=self.config.neural_batch_size,
            )
        )
        checkpoint_path = policy_artifact_path.with_suffix(".pt")
        return trainer.train(rollout, checkpoint_path)

    def _fit_hf_trainer(self, rollout: Dict[str, Any], policy_artifact_path: Path) -> dict[str, object]:
        if self.config.training_backend not in {"torch", "hybrid"}:
            return {"status": "disabled", "checkpoint_dir": ""}
        if not self.config.neural_model_name:
            return {"status": "disabled", "checkpoint_dir": ""}
        if not transformers_available():
            return {"status": "unavailable", "checkpoint_dir": ""}
        trainer = HFStructuredTrainer(
            HFTrainerConfig(
                model_name=self.config.neural_model_name,
                reference_model_name=self.config.hf_reference_model_name,
                learning_rate=self.config.hf_learning_rate,
                epochs=self.config.hf_epochs,
                batch_size=self.config.neural_batch_size,
                max_length=self.config.hf_max_length,
                ppo_clip_range=self.config.hf_ppo_clip_range,
                kl_coefficient=self.config.hf_kl_coefficient,
                value_coefficient=self.config.hf_value_coefficient,
                entropy_coefficient=self.config.hf_entropy_coefficient,
                grad_clip_norm=self.config.hf_grad_clip_norm,
                bc_coefficient=self.config.hf_bc_coefficient,
                use_lora=self.config.hf_use_lora,
                lora_r=self.config.hf_lora_r,
                lora_alpha=self.config.hf_lora_alpha,
                lora_dropout=self.config.hf_lora_dropout,
                lora_target_modules=self.config.hf_lora_target_modules,
                gradient_accumulation_steps=self.config.hf_gradient_accumulation_steps,
                mixed_precision=self.config.hf_mixed_precision,
                resume_from_checkpoint=self.config.hf_resume_from_checkpoint,
            )
        )
        checkpoint_dir = policy_artifact_path.with_suffix("")
        checkpoint_dir = checkpoint_dir.parent / f"{checkpoint_dir.name}_hf"
        return trainer.train(rollout, checkpoint_dir)
