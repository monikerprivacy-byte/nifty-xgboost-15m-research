#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Python not found: ${PY_BIN}" >&2
  exit 1
fi

have_intervals=0
for arg in "$@"; do
  if [[ "${arg}" == "--intervals" ]]; then
    have_intervals=1
    break
  fi
done

ARGS=("$@")
if [[ "${have_intervals}" -eq 0 ]]; then
  ARGS+=("--intervals" "1,15")
fi

exec "${PY_BIN}" "${ROOT_DIR}/dhan_dual_interval_sync.py" --mode fast "${ARGS[@]}"
