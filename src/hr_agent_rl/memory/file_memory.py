from __future__ import annotations

from pathlib import Path

from hr_agent_rl.memory.base import MemoryRecord


class FileMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def store(self, record: MemoryRecord) -> None:
        line = f"{record.step}\t{record.action}\t{record.reflection}\n"
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(line)

    def read_all(self) -> str:
        if not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8")

    def store_many(self, records: list[MemoryRecord]) -> None:
        for record in records:
            self.store(record)

    def line_count(self) -> int:
        return len([line for line in self.read_all().splitlines() if line.strip()])

    def reset(self) -> None:
        self.path.write_text("", encoding="utf-8")
