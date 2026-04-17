# Algorithm Guide

## Algorithm Package Layout

The `algorithms/` directory is now split into multiple layers:

- `common.py`: normalization helpers
- `grouping.py`: episode and step grouping
- `returns.py`: discounted return estimation
- `advantages.py`: episode and step advantage construction
- `filtering.py`: rollout filtering helpers
- `reward_shaping.py`: reward term aggregation
- `registry.py`: algorithm builder registry
- `pipeline.py`: end-to-end algorithm post-processing pipeline
- `gigpo_plus.py`: GiGPO-style grouped advantage estimator facade

## Main Idea

Instead of treating every trajectory as an isolated sequence, GiGPO-style estimation groups:

1. episode rewards by environment
2. step rewards by anchored observation metadata

This creates more informative relative rewards for long-horizon agent training.
