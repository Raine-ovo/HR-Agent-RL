from __future__ import annotations

from pathlib import Path
from typing import Any


class RolloutLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    def log_step(self, step_index: int, action: str, score: float | None = None) -> None:
        suffix = f" score={score}" if score is not None else ""
        self.log(f"step={step_index} action={action}{suffix}")

    def log_payload(self, payload: dict[str, Any]) -> None:
        rendered = ", ".join(f"{key}={value}" for key, value in payload.items())
        self.log(rendered)

    def read(self) -> str:
        if not self.path.exists():
            return ""
        return self.path.read_text(encoding="utf-8")

    def tail(self, limit: int = 10) -> list[str]:
        lines = self.read().splitlines()
        return lines[-limit:]

    def reset(self) -> None:
        self.path.write_text("", encoding="utf-8")
