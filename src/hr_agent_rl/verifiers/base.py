from __future__ import annotations

from typing import Protocol

from hr_agent_rl.core.schema import StepObservation, StageOutput, VerifierDecision


class Verifier(Protocol):
    def evaluate(
        self,
        observation: StepObservation,
        stages: StageOutput,
        previous_actions: list[str],
    ) -> VerifierDecision:
        ...

    def describe(self) -> dict[str, object]:
        ...


def verifier_card(name: str, description: str) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "supports_step_level_risk": True,
    }


def verifier_summary(cards: list[dict[str, object]]) -> dict[str, object]:
    return {
        "num_verifiers": len(cards),
        "names": [card["name"] for card in cards],
    }
