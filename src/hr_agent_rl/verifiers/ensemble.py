from __future__ import annotations

from hr_agent_rl.core.schema import StepObservation, StageOutput, VerifierDecision
from hr_agent_rl.verifiers.base import verifier_card
from hr_agent_rl.verifiers.rule_based import RuleBasedVerifier


class EnsembleVerifier:
    def __init__(self) -> None:
        self.primary = RuleBasedVerifier()

    def evaluate(
        self,
        observation: StepObservation,
        stages: StageOutput,
        previous_actions: list[str],
    ) -> VerifierDecision:
        return self.primary.evaluate(observation, stages, previous_actions)

    def describe(self) -> dict[str, object]:
        payload = verifier_card("ensemble", "Ensemble verifier wrapper around rule-based heuristics.")
        payload["members"] = ["rule_based"]
        return payload

    def members(self) -> list[str]:
        return ["rule_based"]

    def summary(self) -> dict[str, object]:
        return {"description": self.describe(), "members": self.members()}

    def supports_reasoning_trace(self) -> bool:
        return True
