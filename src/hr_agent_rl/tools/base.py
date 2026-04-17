from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(slots=True)
class ToolMetadata:
    name: str
    description: str
    category: str = "general"
    deterministic: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category,
            "deterministic": self.deterministic,
        }


class Tool(Protocol):
    metadata: ToolMetadata

    def execute(self, **kwargs) -> str:
        ...

    def describe(self) -> dict[str, Any]:
        ...
