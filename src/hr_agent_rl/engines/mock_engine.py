from __future__ import annotations

from hr_agent_rl.engines.base import EngineConfig, EngineResponse


class MockInferenceEngine:
    def __init__(self, config: EngineConfig | None = None):
        self.config = config or EngineConfig()

    def generate(self, prompt: str, temperature: float = 0.0) -> EngineResponse:
        resolved_temperature = temperature if temperature else self.config.temperature
        first_line = prompt.splitlines()[0][:160] if prompt else ""
        return EngineResponse(
            text=first_line,
            tokens=max(1, len(prompt.split())),
            metadata={
                "engine": "mock",
                "temperature": resolved_temperature,
                "max_output_tokens": self.config.max_output_tokens,
            },
        )

    def batch_generate(self, prompts: list[str], temperature: float = 0.0) -> list[EngineResponse]:
        return [self.generate(prompt, temperature=temperature) for prompt in prompts]

    def describe(self) -> dict[str, object]:
        return self.config.to_dict()

    def supports_batch(self) -> bool:
        return True

    def preview_batch(self, prompts: list[str]) -> list[str]:
        return [response.preview(60) for response in self.batch_generate(prompts)]
