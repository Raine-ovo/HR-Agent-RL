from __future__ import annotations

from hr_agent_rl.algorithms.filtering import filter_short_trajectories, split_success_failure
from hr_agent_rl.algorithms.gigpo_plus import GiGPOPlusAdvantageEstimator
from hr_agent_rl.algorithms.multihead_gigpo import MultiHeadGiGPOAdvantageEstimator
from hr_agent_rl.algorithms.reward_shaping import summarize_reward_terms
from hr_agent_rl.algorithms.returns import discounted_returns_from_trajectories
from hr_agent_rl.core.schema import Trajectory


class AlgorithmPipeline:
    def __init__(self) -> None:
        self.estimator = GiGPOPlusAdvantageEstimator()
        self.multihead_estimator = MultiHeadGiGPOAdvantageEstimator()

    def run(self, trajectories: list[Trajectory]) -> dict[str, object]:
        filtered = filter_short_trajectories(trajectories, min_steps=1)
        groups = split_success_failure(filtered)
        advantages = self.estimator.estimate(filtered)
        multihead = self.multihead_estimator.estimate(filtered)
        returns = discounted_returns_from_trajectories(filtered)
        reward_summary = summarize_reward_terms(filtered)
        return {
            "counts": {
                "total_trajectories": len(filtered),
                "successful_trajectories": len(groups["successful"]),
                "failed_trajectories": len(groups["failed"]),
            },
            "advantages": advantages,
            "policy_targets": advantages["policy_targets"],
            "advantage_summary": advantages["advantage_summary"],
            "multihead": multihead,
            "discounted_returns": returns,
            "reward_summary": reward_summary,
        }

    def describe(self) -> dict[str, object]:
        return {
            "name": "algorithm_pipeline",
            "components": ["filtering", "gigpo_plus", "multihead_gigpo", "returns", "reward_summary"],
        }
