# Rollout Guide

## Modes

- `baseline`: single-path action selection
- `full`: hierarchical plan-action-verify-reflection rollout

## Commands

```bash
python scripts/rollout/webshop.py
python scripts/rollout/gaia.py
python scripts/rollout/openmanus_rollout.py
```

## Outputs

- trajectory JSON in `outputs/rollouts/`
- experiment summaries in `outputs/experiments/`
