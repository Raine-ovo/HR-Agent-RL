# Datasets

## Overview

The repository now contains larger benchmark-shaped task collections for two environments:

- `WebShop`: 720 shopping tasks
- `GAIA`: 720 tool-use reasoning tasks

Each environment provides:

- `tasks.json`: full bundled set with 720 tasks
- `train.json`: 360 tasks
- `val.json`: 60 tasks
- `test.json`: 300 tasks

For fast local testing, the repository also provides smoke datasets:

- `data/smoke/webshop`: 10 tasks with `6/2/2` split
- `data/smoke/gaia`: 10 tasks with `6/2/2` split

## WebShop Schema

- `task_id`
- `goal`
- `query`
- `target_item`
- `catalog`

## GAIA Schema

- `task_id`
- `question`
- `answer`
- `tool_context`

## Why Two Data Scales Exist

The bundled data is intentionally synthetic and offline-friendly so the project can be run during interviews, demos, and local development without any external dependencies.

- The full benchmark splits are large enough to support more realistic experiment summaries.
- The smoke benchmark splits keep `pytest` and quick debugging fast.

These files are still designed to be replaceable with:

- real benchmark slices
- model-generated hard cases
- failure replay data collected from rollouts
