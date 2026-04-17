from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json


@dataclass(slots=True)
class DatasetSplit:
    name: str
    items: list[dict[str, Any]]

    @property
    def size(self) -> int:
        return len(self.items)


class BenchmarkDataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def load(self, split: str = "tasks") -> DatasetSplit:
        path = self.root / f"{split}.json"
        with open(path, "r", encoding="utf-8") as handle:
            items = json.load(handle)
        return DatasetSplit(name=split, items=items)

    def describe(self) -> dict[str, int]:
        stats: dict[str, int] = {}
        for split in ("train", "val", "test", "tasks"):
            path = self.root / f"{split}.json"
            if path.exists():
                stats[split] = len(json.loads(path.read_text(encoding="utf-8")))
        return stats
