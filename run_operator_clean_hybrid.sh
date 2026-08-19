#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

resolve_python() {
  local candidates=(
    "${ROOT_DIR}/venv/bin/python"
    "/opt/homebrew/bin/python3"
    "python3"
  )
  local py
  for py in "${candidates[@]}"; do
    [[ -n "${py}" ]] || continue
    if [[ -x "${py}" ]]; then
      :
    elif command -v "${py}" >/dev/null 2>&1; then
      py="$(command -v "${py}")"
    else
      continue
    fi

    if "${py}" - <<'PY' >/dev/null 2>&1
import importlib.util
mods = ("duckdb", "pandas", "numpy", "xgboost", "sklearn")
raise SystemExit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)
PY
    then
      printf "%s" "${py}"
      return 0
    fi
  done
  return 1
}

if ! PY_BIN="$(resolve_python)"; then
  echo "Could not find a Python environment with duckdb/pandas/numpy/xgboost/sklearn."
  exit 1
fi

DB_PATH="${DB_PATH:-${ROOT_DIR}/data/nifty_options_master.duckdb}"
START_DATE="${START_DATE:-}"
END_DATE="${END_DATE:-}"
SYMBOLS="${SYMBOLS:-}"
HORIZON_BARS="${HORIZON_BARS:-4}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/models/operator_clean_hybrid_v1}"
EMBARGO_BARS="${EMBARGO_BARS:-${HORIZON_BARS}}"
TRAIN_2P0_HEADS="${TRAIN_2P0_HEADS:-1}"
USE_SAMPLE_WEIGHTS="${USE_SAMPLE_WEIGHTS:-1}"

LEARNING_RATE="${LEARNING_RATE:-0.025}"
N_ESTIMATORS="${N_ESTIMATORS:-1200}"
MAX_DEPTH="${MAX_DEPTH:-3}"
MIN_CHILD_WEIGHT="${MIN_CHILD_WEIGHT:-12}"
GAMMA="${GAMMA:-0.35}"
SUBSAMPLE="${SUBSAMPLE:-0.75}"
COLSAMPLE_BYTREE="${COLSAMPLE_BYTREE:-0.70}"
COLSAMPLE_BYLEVEL="${COLSAMPLE_BYLEVEL:-0.90}"
COLSAMPLE_BYNODE="${COLSAMPLE_BYNODE:-0.85}"
REG_ALPHA="${REG_ALPHA:-0.60}"
REG_LAMBDA="${REG_LAMBDA:-10.00}"
MAX_BIN="${MAX_BIN:-1024}"
EARLY_STOPPING_ROUNDS="${EARLY_STOPPING_ROUNDS:-80}"
N_JOBS="${N_JOBS:-8}"

common_args=(--db-path "${DB_PATH}")
[[ -n "${START_DATE}" ]] && common_args+=(--start-date "${START_DATE}")
[[ -n "${END_DATE}" ]] && common_args+=(--end-date "${END_DATE}")
[[ -n "${SYMBOLS}" ]] && common_args+=(--symbols "${SYMBOLS}")

echo "[operator-clean] materialize operator tables"
"${PY_BIN}" materialize_operator_state_tables.py "${common_args[@]}"

echo "[operator-clean] train hybrid model"
train_args=(
  --db-path "${DB_PATH}"
  --horizon-bars "${HORIZON_BARS}"
  --output-dir "${OUTPUT_DIR}"
  --embargo-bars "${EMBARGO_BARS}"
  --learning-rate "${LEARNING_RATE}"
  --n-estimators "${N_ESTIMATORS}"
  --max-depth "${MAX_DEPTH}"
  --min-child-weight "${MIN_CHILD_WEIGHT}"
  --gamma "${GAMMA}"
  --subsample "${SUBSAMPLE}"
  --colsample-bytree "${COLSAMPLE_BYTREE}"
  --colsample-bylevel "${COLSAMPLE_BYLEVEL}"
  --colsample-bynode "${COLSAMPLE_BYNODE}"
  --reg-alpha "${REG_ALPHA}"
  --reg-lambda "${REG_LAMBDA}"
  --max-bin "${MAX_BIN}"
  --early-stopping-rounds "${EARLY_STOPPING_ROUNDS}"
  --n-jobs "${N_JOBS}"
)
[[ -n "${START_DATE}" ]] && train_args+=(--start-date "${START_DATE}")
[[ -n "${END_DATE}" ]] && train_args+=(--end-date "${END_DATE}")
[[ -n "${SYMBOLS}" ]] && train_args+=(--symbols "${SYMBOLS}")
[[ "${TRAIN_2P0_HEADS}" == "1" ]] && train_args+=(--train-2p0-heads)
[[ "${USE_SAMPLE_WEIGHTS}" == "0" ]] && train_args+=(--disable-sample-weights)
"${PY_BIN}" train_operator_clean_hybrid.py "${train_args[@]}"

echo "[operator-clean] score latest snapshot"
score_args=(
  --db-path "${DB_PATH}"
  --model-dir "${OUTPUT_DIR}"
  --lookback-days 7
)
[[ -n "${SYMBOLS}" ]] && score_args+=(--symbols "${SYMBOLS}")
"${PY_BIN}" score_operator_clean_hybrid.py "${score_args[@]}"

echo "[operator-clean] done"
