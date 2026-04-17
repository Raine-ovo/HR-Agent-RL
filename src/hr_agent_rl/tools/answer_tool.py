from __future__ import annotations

from hr_agent_rl.tools.base import ToolMetadata


class AnswerTool:
    metadata = ToolMetadata(name="answer_formatter", description="Normalize an answer string for comparison.", category="postprocess")

    def execute(self, answer: str = "") -> str:
        return self.normalize(answer)

    def normalize(self, answer: str) -> str:
        return answer.strip().lower()

    def matches(self, predicted: str, expected: str) -> bool:
        return self.normalize(predicted) == self.normalize(expected)

    def describe(self) -> dict[str, object]:
        return self.metadata.to_dict()

    def score(self, predicted: str, expected: str) -> float:
        return 1.0 if self.matches(predicted, expected) else 0.0

    def compare_batch(self, predictions: list[str], expected: str) -> list[bool]:
        return [self.matches(prediction, expected) for prediction in predictions]

    def result_payload(self, predicted: str, expected: str) -> dict[str, object]:
        return {
            "predicted": predicted,
            "expected": expected,
            "score": self.score(predicted, expected),
        }
