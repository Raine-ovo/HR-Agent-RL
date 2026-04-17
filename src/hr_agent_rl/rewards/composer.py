from __future__ import annotations

from typing import Dict

from hr_agent_rl.core.schema import RewardBreakdown, StepObservation, StageOutput
from hr_agent_rl.rewards.models import RewardWeights
from hr_agent_rl.rewards.scoring import compute_alignment, compute_efficiency_penalty
from hr_agent_rl.rewards.schedule import RewardSchedule


class ProcessRewardComposer:
    def __init__(self, weights: Dict[str, float]):
        self.weights = RewardWeights(**weights)
        self.schedule = RewardSchedule(warmup_steps=3)

    def compose(
        self,
        observation: StepObservation,
        stages: StageOutput,
        feedback: Dict[str, object],
        step_index: int,
        recovery_used: bool,
    ) -> RewardBreakdown:
        action_valid = bool(feedback.get("action_valid", True))
        won = bool(feedback.get("won", False))
        action = stages.action.lower()
        plan = stages.plan.lower()
        reflection = stages.reflection.lower()

        tool_bonus = 0.0
        if action.startswith("tool:"):
            tool_bonus = 1.0 if action_valid else -1.0

        reward_scale = self.schedule.scale(step_index)
        alignment = compute_alignment(plan, action)
        efficiency_penalty = compute_efficiency_penalty(step_index, self.weights.efficiency_penalty)
        recovery_reward = 1.0 if recovery_used and "retry" in reflection else 0.0

        return RewardBreakdown(
            outcome_reward=self.weights.outcome_reward * reward_scale * (1.0 if won else 0.0),
            action_validity_reward=self.weights.action_validity_reward * reward_scale * (1.0 if action_valid else -1.0),
            tool_selection_reward=self.weights.tool_selection_reward * reward_scale * tool_bonus,
            plan_alignment_reward=self.weights.plan_alignment_reward * reward_scale * alignment,
            efficiency_penalty=efficiency_penalty,
            reflection_recovery_reward=self.weights.reflection_recovery_reward * reward_scale * recovery_reward,
        )
