from __future__ import annotations

from hr_agent_rl.tools.registry import ToolRegistry


GLOBAL_TOOL_REGISTRY = ToolRegistry()


def tool_names() -> list[str]:
    return GLOBAL_TOOL_REGISTRY.names()


def tool_descriptions() -> dict[str, dict[str, object]]:
    return GLOBAL_TOOL_REGISTRY.describe()


def execute_tool(name: str, **kwargs) -> str:
    return GLOBAL_TOOL_REGISTRY.execute(name, **kwargs)


def execute_tool_sequence(calls: list[dict[str, object]]) -> list[str]:
    return GLOBAL_TOOL_REGISTRY.execute_sequence(calls)


def tool_categories() -> dict[str, list[str]]:
    return GLOBAL_TOOL_REGISTRY.categories()


def tool_summary() -> dict[str, object]:
    return {
        "names": tool_names(),
        "categories": tool_categories(),
        "descriptions": tool_descriptions(),
    }
