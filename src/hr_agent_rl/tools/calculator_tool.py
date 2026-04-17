from __future__ import annotations

from hr_agent_rl.tools.base import ToolMetadata


class CalculatorTool:
    metadata = ToolMetadata(name="calculator", description="Safely evaluate a small arithmetic expression.", category="math")

    def execute(self, expression: str = "", context: dict[str, str] | None = None) -> str:
        context = context or {}
        if expression in context:
            return context[expression]
        return "Error: unsupported expression"

    def supported(self, expression: str, context: dict[str, str] | None = None) -> bool:
        context = context or {}
        return expression in context

    def describe(self) -> dict[str, object]:
        return self.metadata.to_dict()

    def result_payload(self, expression: str, context: dict[str, str] | None = None) -> dict[str, object]:
        context = context or {}
        return {
            "expression": expression,
            "supported": self.supported(expression, context),
            "result": self.execute(expression, context),
        }

    def explain_failure(self, expression: str, context: dict[str, str] | None = None) -> str:
        if self.supported(expression, context):
            return "supported"
        return "expression not found in offline calculator context"
