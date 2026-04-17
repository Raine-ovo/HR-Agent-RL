from __future__ import annotations

from hr_agent_rl.algorithms.gigpo_plus import GiGPOPlusAdvantageEstimator


class AlgorithmRegistry:
    def __init__(self) -> None:
        self._registry = {
            "gigpo_plus": GiGPOPlusAdvantageEstimator,
        }

    def names(self) -> list[str]:
        return sorted(self._registry.keys())

    def build(self, name: str):
        if name not in self._registry:
            raise KeyError(f"Unknown algorithm: {name}")
        return self._registry[name]()

    def describe(self) -> dict[str, dict[str, object]]:
        return {
            "gigpo_plus": {
                "type": "grouped_advantage",
                "supports_step_advantages": True,
                "supports_episode_advantages": True,
            }
        }

    def has(self, name: str) -> bool:
        return name in self._registry
