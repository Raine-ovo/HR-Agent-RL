from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class EnvironmentBundle:
    train: list[Any]
    val: list[Any]
    test: list[Any]

    def sizes(self) -> dict[str, int]:
        return {"train": len(self.train), "val": len(self.val), "test": len(self.test)}

    def total_size(self) -> int:
        return len(self.train) + len(self.val) + len(self.test)

    def split_names(self) -> list[str]:
        return ["train", "val", "test"]

    def get_split(self, name: str) -> list[Any]:
        if name == "train":
            return self.train
        if name == "val":
            return self.val
        if name == "test":
            return self.test
        raise KeyError(f"Unknown split: {name}")

    def describe(self) -> dict[str, int]:
        sizes = self.sizes()
        sizes["total"] = self.total_size()
        return sizes
