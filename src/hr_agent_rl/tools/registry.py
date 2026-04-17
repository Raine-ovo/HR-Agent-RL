from __future__ import annotations

from hr_agent_rl.tools.answer_tool import AnswerTool
from hr_agent_rl.tools.calculator_tool import CalculatorTool
from hr_agent_rl.tools.catalog_tool import CatalogTool
from hr_agent_rl.tools.search_tool import SearchTool


class ToolRegistry:
    def __init__(self) -> None:
        self._tools = {
            "search": SearchTool(),
            "calculator": CalculatorTool(),
            "catalog_lookup": CatalogTool(),
            "answer_formatter": AnswerTool(),
        }

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def execute(self, name: str, **kwargs) -> str:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name].execute(**kwargs)

    def describe(self) -> dict[str, dict[str, object]]:
        return {name: tool.describe() for name, tool in self._tools.items()}

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str):
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name]

    def execute_sequence(self, calls: list[dict[str, object]]) -> list[str]:
        outputs: list[str] = []
        for call in calls:
            name = str(call["name"])
            kwargs = dict(call.get("kwargs", {}))
            outputs.append(self.execute(name, **kwargs))
        return outputs

    def categories(self) -> dict[str, list[str]]:
        buckets: dict[str, list[str]] = {}
        for name, tool in self._tools.items():
            category = tool.metadata.category
            buckets.setdefault(category, []).append(name)
        return buckets
