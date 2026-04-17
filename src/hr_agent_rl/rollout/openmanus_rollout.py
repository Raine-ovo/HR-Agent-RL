from __future__ import annotations

from hr_agent_rl.rollout.collector import HierarchicalRolloutEngine


class OpenmanusCompatibleRollout(HierarchicalRolloutEngine):
    """Compatibility facade that mirrors the naming style from OpenManus-RL."""

    def run_eval(self):
        return self.run()

    def run_train_loop(self):
        return self.run()

    def describe(self) -> dict[str, object]:
        return {
            "name": "openmanus_compatible_rollout",
            "environment": self.config.environment,
            "mode": self.config.mode,
            "max_steps": self.config.max_steps,
        }

    def compatibility_flags(self) -> dict[str, bool]:
        return {
            "supports_eval": True,
            "supports_train_loop": True,
            "supports_rollout_export": True,
        }

    def describe_runtime(self) -> dict[str, object]:
        return {"description": self.describe(), "flags": self.compatibility_flags()}
