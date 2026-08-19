#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

mkdir -p logs data

# Safety / stability defaults (override via env if needed).
export BLOCK_STREAMLIT_DURING_SYNC="${BLOCK_STREAMLIT_DURING_SYNC:-1}"
export ALLOW_DB_READERS_DURING_SYNC="${ALLOW_DB_READERS_DURING_SYNC:-0}"
export UPSTOX_DUCKDB_THREADS="${UPSTOX_DUCKDB_THREADS:-1}"
export UPSTOX_SYNC_DUCKDB_UPSERT_MODE="${UPSTOX_SYNC_DUCKDB_UPSERT_MODE:-insert_only}"
export UPSTOX_DISABLE_INTRADAY_COMPACTION="${UPSTOX_DISABLE_INTRADAY_COMPACTION:-1}"
export DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK="${DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK:-1}"

# 180-day backfill profile.
export BACKFILL_DAYS="${BACKFILL_DAYS:-180}"
export DAYS_PER_REQUEST="${DAYS_PER_REQUEST:-2}"
export MAX_CONTRACTS_PER_RUN="${MAX_CONTRACTS_PER_RUN:-12}"
export CYCLES="${CYCLES:-8}"
export MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-10800}"   # 3h
export MAX_RETRIES="${MAX_RETRIES:-3}"
export SLEEP_SEC="${SLEEP_SEC:-0.20}"
export EMPTY_CHUNK_RETRY_PASSES="${EMPTY_CHUNK_RETRY_PASSES:-3}"
export EMPTY_CHUNK_WIDEN_DAYS="${EMPTY_CHUNK_WIDEN_DAYS:-2}"
export PAUSE_BETWEEN_CYCLES="${PAUSE_BETWEEN_CYCLES:-1.0}"

ADAPTIVE_MOVE_PCT="${ADAPTIVE_MOVE_PCT:-1.0}"
ADAPTIVE_MOVE_WINDOW_SEC="${ADAPTIVE_MOVE_WINDOW_SEC:-900}"
ADAPTIVE_HOLD_SEC="${ADAPTIVE_HOLD_SEC:-900}"
ADAPTIVE_STOCK_HIGH="${ADAPTIVE_STOCK_HIGH:-8}"
ADAPTIVE_INDEX_HIGH="${ADAPTIVE_INDEX_HIGH:-9}"
REPAIR_TAIL_DAYS="${REPAIR_TAIL_DAYS:-7}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${ROOT_DIR}/logs/upstox_intraday_sync_180d_${STAMP}.out"

echo "Running 180-day intraday sync with safe profile..."
echo "Log: ${LOG_PATH}"
echo "BACKFILL_DAYS=${BACKFILL_DAYS} DAYS_PER_REQUEST=${DAYS_PER_REQUEST} MAX_CONTRACTS_PER_RUN=${MAX_CONTRACTS_PER_RUN} CYCLES=${CYCLES} MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC}"

/bin/bash "${ROOT_DIR}/run_upstox_intraday_sync.sh" \
  --disable-live-contract-filter \
  --adaptive-strike-cap-enabled \
  --adaptive-strike-cap-move-pct "${ADAPTIVE_MOVE_PCT}" \
  --adaptive-strike-cap-move-window-sec "${ADAPTIVE_MOVE_WINDOW_SEC}" \
  --adaptive-strike-cap-hold-sec "${ADAPTIVE_HOLD_SEC}" \
  --adaptive-strike-cap-stock-high "${ADAPTIVE_STOCK_HIGH}" \
  --adaptive-strike-cap-index-high "${ADAPTIVE_INDEX_HIGH}" \
  --repair-tail-days "${REPAIR_TAIL_DAYS}" \
  --no-mirror-main-options \
  "$@" 2>&1 | tee "${LOG_PATH}"

