from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class PolicyServerConfig:
    model_name: str = "mock-policy"
    base_url: str = "http://127.0.0.1:8000/v1"
    timeout_s: float = 30.0
    api_style: str = "openai-compatible"

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
            "api_style": self.api_style,
        }


class PolicyServerClient:
    def __init__(self, config: PolicyServerConfig):
        self.config = config

    def describe(self) -> dict[str, object]:
        return self.config.to_dict()

    def build_request(self, prompt: str, temperature: float = 0.0) -> dict[str, object]:
        return {
            "model": self.config.model_name,
            "prompt": prompt,
            "temperature": temperature,
        }

    def healthcheck(self) -> dict[str, object]:
        return {"status": "mock", "base_url": self.config.base_url}
