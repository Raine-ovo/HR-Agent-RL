#!/usr/bin/env python3
from hr_agent_rl.core.dataset import BenchmarkDataset


def main() -> None:
    print(
        {
            "webshop": BenchmarkDataset("data/webshop").describe(),
            "gaia": BenchmarkDataset("data/gaia").describe(),
        }
    )


if __name__ == "__main__":
    main()
