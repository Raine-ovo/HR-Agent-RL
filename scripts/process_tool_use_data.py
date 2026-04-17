#!/usr/bin/env python3
from pathlib import Path
import json


def main() -> None:
    path = Path("data/gaia/tasks.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    summary = {"num_tasks": len(data), "tool_types": sorted({next(iter(item["tool_context"].keys())) for item in data})}
    print(summary)


if __name__ == "__main__":
    main()
