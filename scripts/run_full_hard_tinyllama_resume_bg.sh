#!/usr/bin/env bash
set -euo pipefail

bash "$(cd "$(dirname "$0")" && pwd)/run_hf_long_job.sh" "configs/full_hard_webshop_tinyllama_hf_resume.json"
