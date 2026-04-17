from __future__ import annotations


class RewardSchedule:
    def __init__(self, warmup_steps: int = 0):
        self.warmup_steps = warmup_steps

    def scale(self, step_index: int) -> float:
        if self.warmup_steps <= 0:
            return 1.0
        return min(1.0, step_index / self.warmup_steps)

    def describe(self) -> dict[str, float]:
        return {"warmup_steps": float(self.warmup_steps)}

    def scale_many(self, step_indices: list[int]) -> list[float]:
        return [round(self.scale(step_index), 4) for step_index in step_indices]

    def scale_dict(self, max_step: int) -> dict[int, float]:
        return {step: round(self.scale(step), 4) for step in range(1, max_step + 1)}

    def is_active(self) -> bool:
        return self.warmup_steps > 0

    def final_scale(self, max_step: int) -> float:
        return round(self.scale(max_step), 4)

    def warmup_progress(self, step_index: int) -> dict[str, float]:
        return {
            "step_index": float(step_index),
            "scale": round(self.scale(step_index), 4),
            "warmup_steps": float(self.warmup_steps),
        }
