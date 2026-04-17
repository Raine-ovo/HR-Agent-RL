from __future__ import annotations

from pathlib import Path
from typing import Any
import json

from hr_agent_rl.utils.io import ensure_output_dir, write_json


class TrajectoryStore:
    def __init__(self, namespace: str = "rollouts"):
        self.output_dir = ensure_output_dir(namespace)

    def save(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.output_dir / f"{name}.json"
        write_json(path, payload)
        return path

    def load(self, name: str) -> dict[str, Any]:
        path = self.output_dir / f"{name}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def list_files(self) -> list[str]:
        return sorted(path.name for path in self.output_dir.glob("*.json"))

    def exists(self, name: str) -> bool:
        return (self.output_dir / f"{name}.json").exists()

    def delete(self, name: str) -> None:
        path = self.output_dir / f"{name}.json"
        if path.exists():
            path.unlink()
