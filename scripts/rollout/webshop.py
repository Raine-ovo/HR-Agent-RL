#!/usr/bin/env python3
from hr_agent_rl.cli.main import main


if __name__ == "__main__":
    main(["rollout", "--config", "configs/full_webshop.json"])
