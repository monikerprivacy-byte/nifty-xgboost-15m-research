#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${ROOT_DIR}/run_training_cadence.py"

resolve_python() {
  local candidates=(
    "${ROOT_DIR}/venv/bin/python"
  )
  local py
  for py in "${candidates[@]}"; do
    [[ -n "${py}" && -x "${py}" ]] || continue
    if "${py}" - <<'PY' >/dev/null 2>&1
import importlib.util
import sys
mods = ("duckdb", "xgboost", "numpy", "polars", "sklearn")
sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)
PY
    then
      printf "%s" "${py}"
      return 0
    fi
  done
  return 1
}

if ! PY_BIN="$(resolve_python)"; then
  echo "Could not find usable Python for training cadence." >&2
  echo "Tried: ${ROOT_DIR}/venv/bin/python" >&2
  exit 1
fi

exec "${PY_BIN}" "${RUNNER}" \
  --mode "${TRAIN_MODE:-auto}" \
  --weekly-day "${WEEKLY_DAY:-SUN}" \
  --daily-profile "${DAILY_PROFILE:-LAST_120D}" \
  --weekly-profile "${WEEKLY_PROFILE:-LAST_180D_DEEP_SCAN (Best)}" \
  --data-source "${DATA_SOURCE:-AUTO}" \
  "$@"
