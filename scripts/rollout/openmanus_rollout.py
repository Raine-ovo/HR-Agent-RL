#!/usr/bin/env python3
from hr_agent_rl.cli.main import main


if __name__ == "__main__":
    main(["experiment", "--config", "configs/experiment_suite.json"])
