#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

# Gap-open focused contract repair (safe defaults, non-destructive).
# Usage:
#   ./run_gap_open_strike_backfill.sh
#   BACKFILL_DAYS=14 MAX_CONTRACTS_PER_RUN=220 CYCLES=6 ./run_gap_open_strike_backfill.sh

mkdir -p logs data

# Keep DB-safe behavior by default; script exits if live gateway/streamlit conflicts.
export UPSTOX_SYNC_SAFE_MODE="${UPSTOX_SYNC_SAFE_MODE:-1}"
export BLOCK_STREAMLIT_DURING_SYNC="${BLOCK_STREAMLIT_DURING_SYNC:-1}"
export ALLOW_DB_READERS_DURING_SYNC="${ALLOW_DB_READERS_DURING_SYNC:-0}"

# Throughput/safety profile for gap days.
export BACKFILL_DAYS="${BACKFILL_DAYS:-10}"
export DAYS_PER_REQUEST="${DAYS_PER_REQUEST:-2}"
export CYCLES="${CYCLES:-5}"
export MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-420}"
export MAX_CONTRACTS_PER_RUN="${MAX_CONTRACTS_PER_RUN:-180}"
export MAX_FUTURE_EXPIRY_DAYS="${MAX_FUTURE_EXPIRY_DAYS:-150}"
export REPAIR_TAIL_DAYS="${REPAIR_TAIL_DAYS:-12}"
export EMPTY_CHUNK_RETRY_PASSES="${EMPTY_CHUNK_RETRY_PASSES:-4}"
export EMPTY_CHUNK_WIDEN_DAYS="${EMPTY_CHUNK_WIDEN_DAYS:-3}"
export MAX_RETRIES="${MAX_RETRIES:-3}"
export SLEEP_SEC="${SLEEP_SEC:-0.12}"
export PAUSE_BETWEEN_CYCLES="${PAUSE_BETWEEN_CYCLES:-0.7}"

# Faster reaction on gap/stretch sessions.
export ADAPTIVE_MOVE_PCT="${ADAPTIVE_MOVE_PCT:-0.55}"
export ADAPTIVE_MOVE_WINDOW_SEC="${ADAPTIVE_MOVE_WINDOW_SEC:-1800}"
export ADAPTIVE_HOLD_SEC="${ADAPTIVE_HOLD_SEC:-3600}"
export ADAPTIVE_INDEX_HIGH="${ADAPTIVE_INDEX_HIGH:-14}"
export ADAPTIVE_STOCK_HIGH="${ADAPTIVE_STOCK_HIGH:-12}"

# Default live basket (override by exporting UPSTOX_SYMBOLS).
export UPSTOX_SYMBOLS="${UPSTOX_SYMBOLS:-NIFTY,BANKNIFTY,RELIANCE,HDFCBANK,BHARTIARTL,ICICIBANK,BAJFINANCE,SBIN,AXISBANK,KOTAKBANK}"

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_PATH="${ROOT_DIR}/logs/gap_open_strike_backfill_${STAMP}.out"

echo "==============================================="
echo "GAP OPEN STRIKE BACKFILL (SAFE)"
echo "==============================================="
echo "Symbols: ${UPSTOX_SYMBOLS}"
echo "Log: ${LOG_PATH}"
echo "BACKFILL_DAYS=${BACKFILL_DAYS} CYCLES=${CYCLES} MAX_CONTRACTS_PER_RUN=${MAX_CONTRACTS_PER_RUN}"
echo "ADAPTIVE_MOVE_PCT=${ADAPTIVE_MOVE_PCT} INDEX_HIGH=${ADAPTIVE_INDEX_HIGH} STOCK_HIGH=${ADAPTIVE_STOCK_HIGH}"
echo "==============================================="

/bin/bash "${ROOT_DIR}/run_upstox_intraday_sync.sh" \
  --disable-live-contract-filter \
  --adaptive-strike-cap-enabled \
  --adaptive-strike-cap-move-pct "${ADAPTIVE_MOVE_PCT}" \
  --adaptive-strike-cap-move-window-sec "${ADAPTIVE_MOVE_WINDOW_SEC}" \
  --adaptive-strike-cap-hold-sec "${ADAPTIVE_HOLD_SEC}" \
  --adaptive-strike-cap-index-high "${ADAPTIVE_INDEX_HIGH}" \
  --adaptive-strike-cap-stock-high "${ADAPTIVE_STOCK_HIGH}" \
  --repair-tail-days "${REPAIR_TAIL_DAYS}" \
  --historical-source-tag "upstox_gap_repair_15m" \
  --symbols "${UPSTOX_SYMBOLS}" \
  "$@" \
  2>&1 | tee "${LOG_PATH}"

python3 - <<'PY'
import json
from pathlib import Path

paths = [
    Path("data/last_sync_status_live.json"),
    Path("data/last_sync_status.json"),
]
status = None
for p in paths:
    if p.exists():
        try:
            status = json.loads(p.read_text(encoding="utf-8"))
            break
        except Exception:
            continue

print("\n=== GAP BACKFILL STATUS ===")
if not isinstance(status, dict):
    print("status: unavailable")
    raise SystemExit(0)

for k in (
    "sync_completion_status",
    "sync_pending_message",
    "contracts_discovered",
    "contracts_processed",
    "pending_contracts",
    "pending_contract_pct",
    "critical_missing_contracts",
    "max_pending_days",
    "pending_p95_days",
    "intraday_max_ts",
    "written_at",
):
    if k in status:
        print(f"{k}: {status.get(k)}")
PY

