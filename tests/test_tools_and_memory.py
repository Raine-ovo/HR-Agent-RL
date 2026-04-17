from pathlib import Path

from hr_agent_rl.memory.base import MemoryRecord
from hr_agent_rl.memory.file_memory import FileMemory
from hr_agent_rl.tools.registry import ToolRegistry


def test_tool_registry_exposes_expected_tools():
    registry = ToolRegistry()
    assert "search" in registry.names()
    assert "calculator" in registry.names()


def test_file_memory_can_store_records(tmp_path: Path):
    memory = FileMemory(tmp_path / "memory.tsv")
    memory.store(MemoryRecord(step=1, observation="obs", action="search[item]", reflection="retry"))
    assert "search[item]" in memory.read_all()
