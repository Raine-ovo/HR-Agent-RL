from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class RewardWeights:
    outcome_reward: float
    action_validity_reward: float
    tool_selection_reward: float
    plan_alignment_reward: float
    efficiency_penalty: float
    reflection_recovery_reward: float

    def to_dict(self) -> dict[str, float]:
        return {
            "outcome_reward": self.outcome_reward,
            "action_validity_reward": self.action_validity_reward,
            "tool_selection_reward": self.tool_selection_reward,
            "plan_alignment_reward": self.plan_alignment_reward,
            "efficiency_penalty": self.efficiency_penalty,
            "reflection_recovery_reward": self.reflection_recovery_reward,
        }

    def positive_terms(self) -> float:
        return (
            self.outcome_reward
            + self.action_validity_reward
            + self.tool_selection_reward
            + self.plan_alignment_reward
            + self.reflection_recovery_reward
        )
