from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


HEAD_NAMES = ("plan", "action", "verify", "reflect")


@dataclass(slots=True)
class StepObservation:
    task_id: str
    text: str
    available_actions: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StageOutput:
    plan: str
    action: str
    verify: str
    reflection: str
    raw_candidates: List[str] = field(default_factory=list)
    plan_candidates: List[str] = field(default_factory=list)
    verify_candidates: List[str] = field(default_factory=list)
    reflection_candidates: List[str] = field(default_factory=list)
    state_keys: Dict[str, str] = field(default_factory=dict)

    def candidates_for_head(self, head: str) -> List[str]:
        if head == "plan":
            return self.plan_candidates
        if head == "action":
            return self.raw_candidates
        if head == "verify":
            return self.verify_candidates
        if head in {"reflect", "reflection"}:
            return self.reflection_candidates
        raise KeyError(f"Unsupported head: {head}")

    def value_for_head(self, head: str) -> str:
        if head == "plan":
            return self.plan
        if head == "action":
            return self.action
        if head == "verify":
            return self.verify
        if head in {"reflect", "reflection"}:
            return self.reflection
        raise KeyError(f"Unsupported head: {head}")


@dataclass(slots=True)
class VerifierDecision:
    risk_level: str
    score: float
    trigger_search: bool
    should_retry: bool
    rationale: str


@dataclass(slots=True)
class RewardBreakdown:
    outcome_reward: float = 0.0
    action_validity_reward: float = 0.0
    tool_selection_reward: float = 0.0
    plan_alignment_reward: float = 0.0
    efficiency_penalty: float = 0.0
    reflection_recovery_reward: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.outcome_reward
            + self.action_validity_reward
            + self.tool_selection_reward
            + self.plan_alignment_reward
            - self.efficiency_penalty
            + self.reflection_recovery_reward
        )

    def to_dict(self) -> Dict[str, float]:
        data = asdict(self)
        data["total"] = self.total
        return data


@dataclass(slots=True)
class HeadRewardBreakdown:
    plan: float = 0.0
    action: float = 0.0
    verify: float = 0.0
    reflect: float = 0.0

    @property
    def total(self) -> float:
        return self.plan + self.action + self.verify + self.reflect

    def to_dict(self) -> Dict[str, float]:
        data = asdict(self)
        data["total"] = self.total
        return {key: round(value, 4) for key, value in data.items()}


@dataclass(slots=True)
class HeadAdvantageRecord:
    episode: float = 0.0
    step: float = 0.0
    local: float = 0.0
    combined: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {key: round(value, 4) for key, value in asdict(self).items()}


@dataclass(slots=True)
class StepRecord:
    index: int
    observation: StepObservation
    stages: StageOutput
    verifier: VerifierDecision
    reward: RewardBreakdown
    environment_feedback: Dict[str, Any]
    done: bool
    head_rewards: HeadRewardBreakdown = field(default_factory=HeadRewardBreakdown)
    head_advantages: Dict[str, HeadAdvantageRecord] = field(default_factory=dict)


@dataclass(slots=True)
class Trajectory:
    task_id: str
    environment: str
    steps: List[StepRecord] = field(default_factory=list)
    success: bool = False

    def episode_reward(self) -> float:
        return sum(step.reward.total for step in self.steps)

    def head_episode_reward(self, head: str) -> float:
        return sum(getattr(step.head_rewards, head) for step in self.steps)

    def invalid_action_rate(self) -> float:
        if not self.steps:
            return 0.0
        invalid = sum(1 for step in self.steps if not step.environment_feedback.get("action_valid", True))
        return invalid / len(self.steps)


@dataclass(slots=True)
class ExperimentRecord:
    name: str
    environment: str
    success_rate: float
    average_reward: float
    average_steps: float
