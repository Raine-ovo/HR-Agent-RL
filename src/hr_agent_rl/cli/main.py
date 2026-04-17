from __future__ import annotations

import argparse
import sys
from typing import Sequence

from hr_agent_rl.cli.commands import (
    run_experiment_command,
    run_rollout_command,
    run_train_command,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HR-Agent-RL command line interface")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("rollout", "train"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", required=True)

    experiment = subparsers.add_parser("experiment")
    experiment.add_argument("--config", required=True)
    return parser

def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) + sys.argv[1:] if argv else None)
    if args.command == "rollout":
        print(run_rollout_command(args.config))
    elif args.command == "train":
        print(run_train_command(args.config))
    elif args.command == "experiment":
        print(run_experiment_command(args.config))
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
