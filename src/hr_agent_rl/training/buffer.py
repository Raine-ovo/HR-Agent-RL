from __future__ import annotations


class ReplayBuffer:
    def __init__(self) -> None:
        self.items: list[dict[str, object]] = []

    def add(self, item: dict[str, object]) -> None:
        self.items.append(item)

    def sample(self, limit: int = 16) -> list[dict[str, object]]:
        return self.items[:limit]

    def successful(self) -> list[dict[str, object]]:
        return [item for item in self.items if item.get("success", False)]

    def failed(self) -> list[dict[str, object]]:
        return [item for item in self.items if not item.get("success", False)]

    def summary(self) -> dict[str, int]:
        return {
            "size": len(self.items),
            "successful": len(self.successful()),
            "failed": len(self.failed()),
        }

    def clear(self) -> None:
        self.items.clear()

    def reward_sum(self) -> float:
        return round(sum(float(item.get("reward", 0.0)) for item in self.items), 4)

    def average_reward(self) -> float:
        return round(self.reward_sum() / len(self.items), 4) if self.items else 0.0
