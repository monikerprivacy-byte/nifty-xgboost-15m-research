#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

STAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_PATH="${LOG_DIR}/monday_accuracy_pack_${STAMP}.log"

PHASE="${PHASE:-morning}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
RUN_RESTART="${RUN_RESTART:-1}"
RUN_DRYRUN_STRESS="${RUN_DRYRUN_STRESS:-1}"
RUN_INITIAL_SANITY="${RUN_INITIAL_SANITY:-1}"

log() {
  printf '%s\n' "$*" | tee -a "${LOG_PATH}"
}

run_and_log() {
  "$@" 2>&1 | tee -a "${LOG_PATH}"
  return "${PIPESTATUS[0]}"
}

calc_market_dates() {
  python3 - <<'PY'
from datetime import date, timedelta

from settings import NSE_HOLIDAYS

today = date.today()
holidays = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}

def prev_market_day(d: date) -> date:
    cur = d - timedelta(days=1)
    while cur.weekday() >= 5 or cur.isoformat() in holidays:
        cur -= timedelta(days=1)
    return cur

print(today.isoformat())
print(prev_market_day(today).isoformat())
PY
}

readarray -t _DATES < <(calc_market_dates)
TODAY_DATE="${TODAY_DATE:-${_DATES[0]}}"
VERIFY_DATE="${VERIFY_DATE:-${_DATES[1]}}"

print_latest_capture_summary() {
  ./venv/bin/python - <<'PY'
import json
from pathlib import Path

targets = [
    ("live_market_dump_latest.json", [
        "records_written",
        "symbols_seen_today",
        "latest_live_health",
        "latest_sync_live",
        "last_record",
    ]),
    ("live_panel_error_capture_latest.json", [
        "event_count",
        "events",
        "latest",
    ]),
]

for name, keys in targets:
    path = Path("logs") / name
    print(f"FILE {path}")
    if not path.exists():
        print("missing")
        continue
    try:
        obj = json.loads(path.read_text())
    except Exception as exc:
        print(f"parse_error={exc}")
        continue
    for key in keys:
        if key in obj:
            print(f"{key}={obj[key]}")
    print()
PY
}

run_postclose_analyzers() {
  local compact_date="${TODAY_DATE//-/}"
  run_and_log ./venv/bin/python analyze_live_side_cure_backtest.py \
    --date "${TODAY_DATE}" \
    --json-out "${LOG_DIR}/live_side_cure_backtest_${compact_date}.json"
  run_and_log ./venv/bin/python analyze_session_normal_shadow_performance.py \
    --date "${TODAY_DATE}" \
    --db data/nifty_options_master.duckdb \
    --shadow-db data/shadow_db_runtime/nifty_options_master.shadow.duckdb \
    --json-out "${LOG_DIR}/session_normal_shadow_perf_${compact_date}.json"
}

log "MONDAY_ACCURACY_PACK"
log "stamp: ${STAMP}"
log "phase: ${PHASE}"
log "today_date: ${TODAY_DATE}"
log "verify_date: ${VERIFY_DATE}"
log "shadow_symbols: ${SHADOW_SYMBOLS}"
log "log_path: ${LOG_PATH}"
log ""

case "${PHASE}" in
  morning)
    run_and_log env \
      VERIFY_DATE="${VERIFY_DATE}" \
      SHADOW_SYMBOLS="${SHADOW_SYMBOLS}" \
      SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE}" \
      RUN_RESTART="${RUN_RESTART}" \
      RUN_DRYRUN_STRESS="${RUN_DRYRUN_STRESS}" \
      RUN_INITIAL_SANITY="${RUN_INITIAL_SANITY}" \
      /bin/bash ./run_morning_live_sop.sh
    log ""
    log "NEXT:"
    log "  PHASE=postopen /bin/bash ${ROOT_DIR}/ops_scripts/run_monday_accuracy_pack.sh"
    log "  PHASE=postclose TODAY_DATE=${TODAY_DATE} /bin/bash ${ROOT_DIR}/ops_scripts/run_monday_accuracy_pack.sh"
    ;;
  postopen)
    run_and_log ./run_live_ops_sanity.sh
    log ""
    log "[capture] latest dump + panel error summary"
    print_latest_capture_summary | tee -a "${LOG_PATH}"
    ;;
  postclose)
    run_postclose_analyzers
    ;;
  *)
    log "Unknown PHASE=${PHASE}"
    log "Use one of: morning | postopen | postclose"
    exit 1
    ;;
esac

log ""
log "MONDAY_ACCURACY_PACK_COMPLETE"
log "log_path: ${LOG_PATH}"
