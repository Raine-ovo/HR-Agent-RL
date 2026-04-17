#!/usr/bin/env python3
from pathlib import Path
import json


def main() -> None:
    path = Path("outputs/rollouts/full_gaia.json")
    if not path.exists():
        print({"success_rate": None, "reason": "run full_gaia rollout first"})
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(payload["metrics"])


if __name__ == "__main__":
    main()
