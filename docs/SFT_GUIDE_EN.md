# SFT Guide

This repository currently focuses on lightweight offline preference and rollout-based training.

## Recommended Next Step

To move toward SFT or DPO style training:

1. export trajectories from `outputs/rollouts/`
2. build chosen-rejected pairs with `training/preference.py`
3. replace the mock trainer with a real supervised or preference optimization backend
