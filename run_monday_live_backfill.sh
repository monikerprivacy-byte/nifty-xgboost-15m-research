#!/bin/bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [ -f "venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "venv/bin/activate"
fi

mkdir -p logs

exec env \
  PROVIDER=upstox \
  BACKFILL_DAYS=1 \
  DAYS_PER_REQUEST=1 \
  MAX_CONTRACTS_PER_RUN=400 \
  SLEEP_SEC=0.10 \
  CYCLES=3 \
  /bin/bash ./run_upstox_intraday_sync.sh --repair-tail-days 1 \
  >> "logs/monday_backfill.log" 2>&1
