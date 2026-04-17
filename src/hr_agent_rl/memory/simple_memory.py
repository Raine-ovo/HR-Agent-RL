from __future__ import annotations

from hr_agent_rl.memory.base import MemoryRecord


class SimpleMemory:
    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    def append(self, record: MemoryRecord) -> None:
        self.records.append(record)

    def recent(self, limit: int = 3) -> list[MemoryRecord]:
        return self.records[-limit:]

    def summary(self) -> str:
        return " | ".join(record.short() for record in self.records[-5:])

    def search(self, keyword: str) -> list[MemoryRecord]:
        keyword = keyword.lower()
        return [
            record
            for record in self.records
            if keyword in record.observation.lower()
            or keyword in record.action.lower()
            or keyword in record.reflection.lower()
        ]

    def clear(self) -> None:
        self.records.clear()
