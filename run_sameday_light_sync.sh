#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python runtime: ${PY_BIN}" >&2
  exit 1
fi

LOG_PATH="${ROOT_DIR}/logs/sameday_sync_$(date +%Y%m%d).log"
mkdir -p "${ROOT_DIR}/logs"

{
  echo "==============================================="
  echo "SAME-DAY 15M LIGHT SYNC"
  echo "Started: $(date)"
  echo "Root: ${ROOT_DIR}"
  echo "Log: ${LOG_PATH}"
  echo "==============================================="
} | tee -a "${LOG_PATH}"

"${PY_BIN}" "${ROOT_DIR}/sync_sameday_15m_light.py" --run-light-sync 2>&1 | tee -a "${LOG_PATH}"
