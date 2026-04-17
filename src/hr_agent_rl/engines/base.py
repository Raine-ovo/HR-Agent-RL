from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(slots=True)
class EngineResponse:
    text: str
    tokens: int
    metadata: dict[str, object]

    def preview(self, limit: int = 120) -> str:
        return self.text[:limit]

    def usage(self) -> dict[str, object]:
        return {"tokens": self.tokens, **self.metadata}


@dataclass(slots=True)
class EngineConfig:
    name: str = "mock"
    temperature: float = 0.0
    max_output_tokens: int = 256

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
        }


class InferenceEngine(Protocol):
    def generate(self, prompt: str, temperature: float = 0.0) -> EngineResponse:
        ...

    def describe(self) -> dict[str, object]:
        ...
