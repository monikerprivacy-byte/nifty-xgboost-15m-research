#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing python environment: ${PY_BIN}" >&2
  exit 1
fi

WATCH_SEC="${WATCH_SEC:-60}"
INTERVALS="${INTERVALS:-1m,15m}"
INPUT_PATH="${INPUT_PATH:-${ROOT_DIR}/data/live_intraday_snapshots.jsonl}"
INPUTS="${INPUTS:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/data/live_snapshot_parquet}"

echo "==============================================="
echo "LIVE SNAPSHOT ROLLUP"
echo "==============================================="
if [[ -n "${INPUTS}" ]]; then
  echo "Inputs: ${INPUTS}"
else
  echo "Input: ${INPUT_PATH}"
fi
echo "Output: ${OUTPUT_DIR}"
echo "Intervals: ${INTERVALS}"
echo "Watch sec: ${WATCH_SEC}"
echo "==============================================="

if [[ -n "${INPUTS}" ]]; then
  exec "${PY_BIN}" "${ROOT_DIR}/utils/live_snapshot_rollup.py" \
    --inputs "${INPUTS}" \
    --output-dir "${OUTPUT_DIR}" \
    --intervals "${INTERVALS}" \
    --watch-sec "${WATCH_SEC}"
else
  exec "${PY_BIN}" "${ROOT_DIR}/utils/live_snapshot_rollup.py" \
    --input "${INPUT_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --intervals "${INTERVALS}" \
    --watch-sec "${WATCH_SEC}"
fi
