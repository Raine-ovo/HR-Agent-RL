#!/usr/bin/env python3
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    checks = {
        "configs": (root / "configs").exists(),
        "data": (root / "data").exists(),
        "docs": (root / "docs").exists(),
        "src": (root / "src").exists(),
        "tests": (root / "tests").exists(),
    }
    print(checks)


if __name__ == "__main__":
    main()
