# Development Guide

## Main Code Path

Read the repository in this order:

1. `src/hr_agent_rl/rollout/collector.py`
2. `src/hr_agent_rl/rollout/protocol.py`
3. `src/hr_agent_rl/rewards/composer.py`
4. `src/hr_agent_rl/verifiers/rule_based.py`
5. `src/hr_agent_rl/training/trainer.py`

## Adding a New Benchmark

1. add dataset files under `data/<benchmark>/`
2. create an environment wrapper in `src/hr_agent_rl/environments/`
3. register actions and prompts
4. add config files and tests
