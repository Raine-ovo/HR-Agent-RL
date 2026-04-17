#!/usr/bin/env bash
set -euo pipefail

source .venv/bin/activate
python scripts/train_policy.py --config configs/full_webshop.json
