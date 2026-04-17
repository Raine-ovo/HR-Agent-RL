from __future__ import annotations

from hr_agent_rl.core.schema import StepObservation, StageOutput, VerifierDecision
from hr_agent_rl.verifiers.heuristics import (
    out_of_action_space_penalty,
    repeated_action_penalty,
    uncertainty_penalty,
)


class RuleBasedVerifier:
    def evaluate(
        self,
        observation: StepObservation,
        stages: StageOutput,
        previous_actions: list[str],
    ) -> VerifierDecision:
        action = stages.action
        risk = 0.1
        reasons: list[str] = []

        invalid_penalty = out_of_action_space_penalty(action, observation.available_actions)
        repeated_penalty = repeated_action_penalty(action, previous_actions)
        uncertain_penalty = uncertainty_penalty(stages.verify, stages.reflection)

        if invalid_penalty:
            risk += invalid_penalty
            reasons.append("action_outside_available_set")
        if repeated_penalty:
            risk += repeated_penalty
            reasons.append("repeated_action")
        if uncertain_penalty:
            risk += uncertain_penalty
            reasons.append("self_reported_uncertainty")

        risk_level = "low"
        if risk >= 0.7:
            risk_level = "high"
        elif risk >= 0.4:
            risk_level = "medium"

        return VerifierDecision(
            risk_level=risk_level,
            score=max(0.0, min(1.0, 1.0 - risk)),
            trigger_search=risk_level in {"medium", "high"},
            should_retry=risk_level == "high",
            rationale=",".join(reasons) if reasons else "healthy_step",
        )
