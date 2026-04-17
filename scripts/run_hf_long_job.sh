#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG_PATH="${1:-}"

if [[ -z "${CONFIG_PATH}" ]]; then
  echo "Usage: $0 <config-path>"
  exit 1
fi

if [[ ! -f "${ROOT_DIR}/${CONFIG_PATH}" && ! -f "${CONFIG_PATH}" ]]; then
  echo "Config not found: ${CONFIG_PATH}"
  exit 1
fi

if [[ -f "${ROOT_DIR}/${CONFIG_PATH}" ]]; then
  CONFIG_PATH="${ROOT_DIR}/${CONFIG_PATH}"
fi

RUN_NAME="$(basename "${CONFIG_PATH}" .json)"
LOG_DIR="${ROOT_DIR}/outputs/long_jobs"
mkdir -p "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/${RUN_NAME}.log"
PID_PATH="${LOG_DIR}/${RUN_NAME}.pid"
META_PATH="${LOG_DIR}/${RUN_NAME}.meta"

nohup "${ROOT_DIR}/.venv/bin/python" "${ROOT_DIR}/scripts/train_hf_policy.py" --config "${CONFIG_PATH}" > "${LOG_PATH}" 2>&1 &
JOB_PID=$!

cat > "${META_PATH}" <<EOF
run_name=${RUN_NAME}
config_path=${CONFIG_PATH}
log_path=${LOG_PATH}
pid_path=${PID_PATH}
pid=${JOB_PID}
started_at=$(date '+%Y-%m-%d %H:%M:%S')
EOF

echo "${JOB_PID}" > "${PID_PATH}"

echo "Started ${RUN_NAME}"
echo "PID: ${JOB_PID}"
echo "Log: ${LOG_PATH}"
echo "Meta: ${META_PATH}"
