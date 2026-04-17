from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Any, Dict, List

from hr_agent_rl.core.schema import StepObservation


@dataclass(slots=True)
class StepResult:
    observation: StepObservation
    reward: float
    done: bool
    info: Dict[str, Any]

    def is_success(self) -> bool:
        return bool(self.info.get("won", False))

    def is_invalid(self) -> bool:
        return not bool(self.info.get("action_valid", True))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.observation.task_id,
            "reward": self.reward,
            "done": self.done,
            "info": self.info,
        }


class Environment(Protocol):
    name: str

    def reset(self) -> StepObservation:
        ...

    def step(self, action: str) -> StepResult:
        ...

    def available_actions(self) -> List[str]:
        ...

    def describe(self) -> Dict[str, Any]:
        ...


def environment_card(name: str, supports_tools: bool, supports_catalog: bool) -> Dict[str, Any]:
    return {
        "name": name,
        "supports_tools": supports_tools,
        "supports_catalog": supports_catalog,
    }
