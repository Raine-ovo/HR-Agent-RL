from __future__ import annotations

from dataclasses import dataclass
from typing import List

from hr_agent_rl.core.schema import StepObservation
from hr_agent_rl.rollout.protocol import CandidateAction


@dataclass(slots=True)
class SearchBudget:
    max_candidates: int
    tool_bias: float = 0.2
    action_space_bonus: float = 0.4
    target_match_bonus: float = 0.5


class AdaptiveBeamSearcher:
    def __init__(self) -> None:
        self.default_budget = SearchBudget(max_candidates=3)

    def select(
        self,
        observation: StepObservation,
        candidates: List[str],
        budget: int,
    ) -> List[CandidateAction]:
        search_budget = SearchBudget(max_candidates=max(1, budget + 1))
        scored: list[CandidateAction] = []
        for action in self._trim_candidates(candidates, search_budget):
            score = self.score_candidate(observation, action, search_budget)
            reason = self.explain_score(observation, action)
            scored.append(CandidateAction(action=action, score=score, reason=reason))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def score_candidate(
        self,
        observation: StepObservation,
        action: str,
        budget: SearchBudget,
    ) -> float:
        score = 0.0
        if action in observation.available_actions:
            score += budget.action_space_bonus
        if self._matches_target_hint(observation, action):
            score += budget.target_match_bonus
        if action.startswith("tool:"):
            score += budget.tool_bias
        if self._is_terminal_action(action):
            score -= 0.05
        return round(score, 4)

    def explain_score(self, observation: StepObservation, action: str) -> str:
        reasons: list[str] = []
        if action in observation.available_actions:
            reasons.append("in_action_space")
        if self._matches_target_hint(observation, action):
            reasons.append("matches_target_hint")
        if action.startswith("tool:"):
            reasons.append("tool_bias")
        if self._is_terminal_action(action):
            reasons.append("terminal_penalty")
        return ",".join(reasons) if reasons else "heuristic_rank"

    def _trim_candidates(self, candidates: List[str], budget: SearchBudget) -> List[str]:
        ordered: list[str] = []
        for candidate in candidates:
            if candidate not in ordered:
                ordered.append(candidate)
        return ordered[: budget.max_candidates]

    def _matches_target_hint(self, observation: StepObservation, action: str) -> bool:
        target_hint = str(observation.metadata).lower()
        tokens = [token for token in target_hint.replace("{", " ").replace("}", " ").split() if len(token) > 3]
        return any(token in action.lower() for token in tokens)

    @staticmethod
    def _is_terminal_action(action: str) -> bool:
        return action.startswith("answer[")
