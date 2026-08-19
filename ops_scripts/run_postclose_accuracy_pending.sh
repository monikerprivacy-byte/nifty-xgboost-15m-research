#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TODAY_DATE="${TODAY_DATE:-$(date +%F)}"
LOG_DIR="$ROOT/logs"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_LOG="$LOG_DIR/postclose_accuracy_pending_${STAMP}.log"

mkdir -p "$LOG_DIR"

{
  echo "POSTCLOSE_ACCURACY_PENDING"
  echo "stamp: $STAMP"
  echo "today_date: $TODAY_DATE"
  echo "input_source: auto_resolve_by_session_date"
  echo

  echo "[1/2] gate-starvation histogram"
  ./venv/bin/python analyze_gate_starvation_session.py \
    --date "$TODAY_DATE" \
    --json-out "$LOG_DIR/gate_starvation_${TODAY_DATE//-/}.json"

  echo
  echo "[2/2] signal stickiness audit"
  ./venv/bin/python analyze_live_signal_stickiness.py \
    --date "$TODAY_DATE" \
    --json-out "$LOG_DIR/signal_stickiness_${TODAY_DATE//-/}.json"
} | tee "$OUT_LOG"
