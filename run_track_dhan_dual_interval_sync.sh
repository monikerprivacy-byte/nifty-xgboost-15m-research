#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Python not found: ${PY_BIN}" >&2
  exit 1
fi

exec "${PY_BIN}" "${ROOT_DIR}/track_dhan_dual_interval_sync.py" "$@"
