from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class MemoryRecord:
    step: int
    observation: str
    action: str
    reflection: str = ""
    metadata: dict[str, Any] | None = None

    def short(self) -> str:
        return f"step={self.step} action={self.action}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "observation": self.observation,
            "action": self.action,
            "reflection": self.reflection,
            "metadata": self.metadata or {},
        }


def merge_metadata(*records: MemoryRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for record in records:
        payload.update(record.metadata or {})
    return payload
