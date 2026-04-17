#!/usr/bin/env bash
set -euo pipefail

"$(cd "$(dirname "$0")" && pwd)/run_hf_long_job.sh" "configs/smoke_webshop_distilgpt2_hf.json"
