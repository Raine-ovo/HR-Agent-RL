# Troubleshooting

## Common Issues

### `pip install -e '.[dev]'` fails

Use quotes around `.[dev]` in `zsh` to avoid glob expansion.

### Rollout files are missing

Run:

```bash
python scripts/run_experiment.py --config configs/experiment_suite.json
```

### Metrics look too good

The current repository uses lightweight synthetic benchmarks for offline demos. Replace the bundled data and mock inference engine for a more realistic evaluation.
