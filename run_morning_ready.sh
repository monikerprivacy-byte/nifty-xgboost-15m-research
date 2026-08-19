#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

STAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_DIR="${ROOT_DIR}/logs"
LOG_PATH="${LOG_DIR}/morning_ready_${STAMP}.log"
LATEST_LOG_LINK="${LOG_DIR}/morning_ready_latest.log"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
API_BASE="${API_BASE:-http://${HOST}:${PORT}}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
APPLY_STARTUP_BACKFILL_PROFILE="${APPLY_STARTUP_BACKFILL_PROFILE:-1}"
WAIT_API_SEC="${WAIT_API_SEC:-90}"
LATENCY_SAMPLES="${LATENCY_SAMPLES:-1}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_RESTART="${SKIP_RESTART:-0}"
WAIT_FOR_PREOPEN="${WAIT_FOR_PREOPEN:-1}"
PREOPEN_WAIT_POLL_SEC="${PREOPEN_WAIT_POLL_SEC:-60}"
PREOPEN_WAIT_MAX_SEC="${PREOPEN_WAIT_MAX_SEC:-10800}"
WAIT_FOR_FIRST_SNAPSHOT="${WAIT_FOR_FIRST_SNAPSHOT:-1}"
FIRST_SNAPSHOT_POLL_SEC="${FIRST_SNAPSHOT_POLL_SEC:-5}"
FIRST_SNAPSHOT_MAX_WAIT_SEC="${FIRST_SNAPSHOT_MAX_WAIT_SEC:-900}"
WAIT_FOR_OPENING_WINDOW_PROOF="${WAIT_FOR_OPENING_WINDOW_PROOF:-1}"
OPENING_WINDOW_PROOF_MIN_SAMPLES="${OPENING_WINDOW_PROOF_MIN_SAMPLES:-1}"
OPENING_WINDOW_PROOF_POLL_SEC="${OPENING_WINDOW_PROOF_POLL_SEC:-5}"
OPENING_WINDOW_PROOF_WAIT_SEC="${OPENING_WINDOW_PROOF_WAIT_SEC:-180}"

mkdir -p "${LOG_DIR}"

log() {
  printf '%s\n' "$*" | tee -a "${LOG_PATH}"
}

run_and_log() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] $*"
    return 0
  fi
  "$@" 2>&1 | tee -a "${LOG_PATH}"
  return "${PIPESTATUS[0]}"
}

calc_day_meta() {
  ./venv/bin/python - <<'PY'
import json
from datetime import date, datetime, timedelta
from pathlib import Path

from settings import NSE_HOLIDAYS

holidays = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}
today = date.today()
is_trading_day = today.weekday() < 5 and today.isoformat() not in holidays

cfg_path = Path("data/live_gateway_config.json")
cfg = {}
if cfg_path.exists():
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        cfg = {}

def parse_hhmm(value: str, default: str) -> tuple[int, int]:
    raw = str(value or default).strip()
    if ":" not in raw:
        raw = default
    hh_s, mm_s = raw.split(":", 1)
    try:
        return max(0, min(23, int(hh_s))), max(0, min(59, int(mm_s)))
    except Exception:
        dh, dm = default.split(":", 1)
        return int(dh), int(dm)

preopen_h, preopen_m = parse_hhmm(cfg.get("market_preopen_hhmm", "09:00"), "09:00")
open_h, open_m = parse_hhmm(cfg.get("market_open_hhmm", "09:15"), "09:15")
close_h, close_m = parse_hhmm(cfg.get("market_close_hhmm", "15:30"), "15:30")
now = datetime.now().astimezone()
phase = "non_trading"
seconds_until_preopen = 0
seconds_until_open = 0
if is_trading_day:
    current_hhmm = now.hour * 100 + now.minute
    preopen_hhmm = preopen_h * 100 + preopen_m
    open_hhmm = open_h * 100 + open_m
    close_hhmm = close_h * 100 + close_m
    open_dt = now.replace(hour=open_h, minute=open_m, second=0, microsecond=0)
    if current_hhmm < preopen_hhmm:
        phase = "early"
        preopen_dt = now.replace(hour=preopen_h, minute=preopen_m, second=0, microsecond=0)
        seconds_until_preopen = max(0, int((preopen_dt - now).total_seconds()))
        seconds_until_open = max(0, int((open_dt - now).total_seconds()))
    elif current_hhmm < open_hhmm:
        phase = "preopen"
        seconds_until_open = max(0, int((open_dt - now).total_seconds()))
    elif current_hhmm <= close_hhmm:
        phase = "live"
    else:
        phase = "postclose"

prev_day = today - timedelta(days=1)
while prev_day.weekday() >= 5 or prev_day.isoformat() in holidays:
    prev_day -= timedelta(days=1)
next_day = today + timedelta(days=1)
while next_day.weekday() >= 5 or next_day.isoformat() in holidays:
    next_day += timedelta(days=1)
print(f"today={today.isoformat()}")
print(f"is_trading_day={1 if is_trading_day else 0}")
print(f"previous_trading_day={prev_day.isoformat()}")
print(f"next_trading_day={next_day.isoformat()}")
print(f"phase={phase}")
print(f"market_preopen_hhmm={preopen_h:02d}:{preopen_m:02d}")
print(f"market_open_hhmm={open_h:02d}:{open_m:02d}")
print(f"market_close_hhmm={close_h:02d}:{close_m:02d}")
print(f"seconds_until_preopen={seconds_until_preopen}")
print(f"seconds_until_open={seconds_until_open}")
PY
}

extract_day_meta_value() {
  local key="$1"
  local payload="$2"
  printf '%s\n' "${payload}" | awk -F= -v target="${key}" '$1==target{print $2}'
}

refresh_day_meta_vars() {
  local payload="${1:-$(calc_day_meta)}"
  DAY_META="${payload}"
  TODAY_DATE="$(extract_day_meta_value "today" "${payload}")"
  IS_TRADING_DAY="$(extract_day_meta_value "is_trading_day" "${payload}")"
  VERIFY_DATE="${VERIFY_DATE:-$(extract_day_meta_value "previous_trading_day" "${payload}")}"
  CURRENT_PHASE="$(extract_day_meta_value "phase" "${payload}")"
  MARKET_PREOPEN_HHMM="$(extract_day_meta_value "market_preopen_hhmm" "${payload}")"
  MARKET_OPEN_HHMM="$(extract_day_meta_value "market_open_hhmm" "${payload}")"
  MARKET_CLOSE_HHMM="$(extract_day_meta_value "market_close_hhmm" "${payload}")"
  SECONDS_UNTIL_PREOPEN="$(extract_day_meta_value "seconds_until_preopen" "${payload}")"
  SECONDS_UNTIL_OPEN="$(extract_day_meta_value "seconds_until_open" "${payload}")"
}

wait_until_preopen() {
  local remaining="${1:-0}"
  local poll_sec sleep_for
  poll_sec=$(( PREOPEN_WAIT_POLL_SEC > 0 ? PREOPEN_WAIT_POLL_SEC : 60 ))
  if (( remaining <= 0 )); then
    return 0
  fi
  if (( remaining > PREOPEN_WAIT_MAX_SEC )); then
    return 2
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] wait ${remaining}s until configured preopen ${MARKET_PREOPEN_HHMM}"
    return 0
  fi
  while (( remaining > 0 )); do
    log "[wait] preopen starts in ${remaining}s"
    sleep_for=$(( remaining < poll_sec ? remaining : poll_sec ))
    sleep "${sleep_for}"
    remaining=$(( remaining - sleep_for ))
  done
  return 0
}

wait_until_market_open() {
  local remaining="${1:-0}"
  local poll_sec sleep_for
  poll_sec=$(( FIRST_SNAPSHOT_POLL_SEC > 0 ? FIRST_SNAPSHOT_POLL_SEC : 5 ))
  if (( remaining <= 0 )); then
    return 0
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] wait ${remaining}s until configured market open ${MARKET_OPEN_HHMM}"
    return 0
  fi
  while (( remaining > 0 )); do
    log "[wait] market open starts in ${remaining}s"
    sleep_for=$(( remaining < poll_sec ? remaining : poll_sec ))
    sleep "${sleep_for}"
    remaining=$(( remaining - sleep_for ))
  done
  return 0
}

same_day_snapshot_meta() {
  local ref_date="${1:-}"
  TARGET_DATE="${ref_date}" ./venv/bin/python - <<'PY'
import json
import os
from collections import deque
from pathlib import Path

target = str(os.environ.get("TARGET_DATE", "") or "").strip()
path = Path("data/live_intraday_snapshots.jsonl")
rows = 0
last_ts = ""
last_symbol = ""
last_side = ""
if target and path.exists():
    buf = deque(maxlen=6000)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = (line or "").strip()
            if text:
                buf.append(text)
    for text in buf:
        try:
            rec = json.loads(text)
        except Exception:
            continue
        ts_iso = str(rec.get("ts_iso", "") or "").strip()
        if not ts_iso.startswith(target):
            continue
        rows += 1
        last_ts = ts_iso
        last_symbol = str(rec.get("symbol", "") or "").strip().upper()
        last_side = str(rec.get("side", rec.get("option_type", "")) or "").strip().upper()
print(f"rows={rows}")
print(f"last_ts={last_ts}")
print(f"last_symbol={last_symbol}")
print(f"last_side={last_side}")
PY
}

wait_for_first_snapshot() {
  local start_ts now_ts elapsed rows snap_meta last_ts last_symbol last_side
  start_ts="$(date +%s)"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[dry-run] wait for first same-day snapshot rows date=${TODAY_DATE}"
    return 0
  fi
  while true; do
    snap_meta="$(same_day_snapshot_meta "${TODAY_DATE}")"
    rows="$(extract_day_meta_value "rows" "${snap_meta}")"
    if [[ "${rows}" =~ ^[0-9]+$ ]] && (( rows > 0 )); then
      last_ts="$(extract_day_meta_value "last_ts" "${snap_meta}")"
      last_symbol="$(extract_day_meta_value "last_symbol" "${snap_meta}")"
      last_side="$(extract_day_meta_value "last_side" "${snap_meta}")"
      log "[snapshot] rows=${rows} last_ts=${last_ts} symbol=${last_symbol} side=${last_side}"
      return 0
    fi
    now_ts="$(date +%s)"
    elapsed=$(( now_ts - start_ts ))
    if (( elapsed >= FIRST_SNAPSHOT_MAX_WAIT_SEC )); then
      log "[snapshot] rows=0 waited=${elapsed}s date=${TODAY_DATE}"
      return 1
    fi
    sleep "${FIRST_SNAPSHOT_POLL_SEC}"
  done
}

wait_for_api() {
  local start_ts now_ts
  start_ts="$(date +%s)"
  while true; do
    if curl -sS --max-time 2 "${API_BASE}/api/health" >/dev/null 2>&1; then
      return 0
    fi
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= WAIT_API_SEC )); then
      return 1
    fi
    sleep 1
  done
}

STEP_FAILURES=()

run_step() {
  local name="$1"
  shift
  log ""
  log "[step] ${name}"
  if run_and_log "$@"; then
    log "[pass] ${name}"
  else
    local rc=$?
    STEP_FAILURES+=("${name}:rc=${rc}")
    log "[fail] ${name} (rc=${rc})"
  fi
}

log "MORNING_READY"
log "stamp: ${STAMP}"
log "api_base: ${API_BASE}"
log "shadow_symbols: ${SHADOW_SYMBOLS}"
log "dry_run: ${DRY_RUN}"

refresh_day_meta_vars "$(calc_day_meta)"
log "${DAY_META}"

if [[ "${IS_TRADING_DAY}" != "1" ]]; then
  log ""
  log "status: SKIP_NON_TRADING_DAY"
  log "note: Today is not a trading day. No morning ready flow executed."
  ln -sfn "${LOG_PATH}" "${LATEST_LOG_LINK}"
  exit 0
fi

run_step \
  "previous_session_multiframe_verify" \
  ./venv/bin/python check_recent_multiframe_backfill.py \
  --start-date "${VERIFY_DATE}" \
  --end-date "${VERIFY_DATE}" \
  --allow-primary-lock-fallback \
  --allow-current-day-incomplete

if [[ "${SKIP_RESTART}" != "1" ]]; then
  run_step "stop_live_shadow_mode" /bin/bash ./stop_live_shadow_mode.sh
  run_step \
    "start_live_shadow_mode_safe" \
    env \
      FORCE_RESTART=1 \
      SHADOW_SYMBOLS="${SHADOW_SYMBOLS}" \
      SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE}" \
      APPLY_STARTUP_BACKFILL_PROFILE="${APPLY_STARTUP_BACKFILL_PROFILE}" \
      /bin/bash ./run_live_shadow_mode_safe.sh
else
  log ""
  log "[skip] restart skipped because SKIP_RESTART=1"
fi

log ""
log "[step] wait_for_api"
if [[ "${DRY_RUN}" == "1" ]]; then
  log "[dry-run] curl ${API_BASE}/api/health"
  log "[pass] wait_for_api"
else
  if wait_for_api; then
    log "[pass] wait_for_api"
  else
    STEP_FAILURES+=("wait_for_api:timeout")
    log "[fail] wait_for_api (timeout ${WAIT_API_SEC}s)"
  fi
fi

refresh_day_meta_vars "$(calc_day_meta)"

if [[ "${CURRENT_PHASE}" == "early" ]]; then
  if [[ "${WAIT_FOR_PREOPEN}" == "1" ]]; then
    log ""
    log "[step] wait_until_preopen"
    if wait_until_preopen "${SECONDS_UNTIL_PREOPEN:-0}"; then
      log "[pass] wait_until_preopen"
      refresh_day_meta_vars "$(calc_day_meta)"
    else
      log "[fail] wait_until_preopen (remaining=${SECONDS_UNTIL_PREOPEN:-0}s exceeds max ${PREOPEN_WAIT_MAX_SEC}s)"
      log ""
      log "status: STARTED_EARLY"
      log "note: Stack started before configured preopen window (${MARKET_PREOPEN_HHMM}). Wait would exceed limit; rerun after preopen starts."
      log "log_path: ${LOG_PATH}"
      ln -sfn "${LOG_PATH}" "${LATEST_LOG_LINK}"
      exit 0
    fi
  fi
fi

if [[ "${CURRENT_PHASE}" == "early" ]]; then
  log ""
  log "status: STARTED_EARLY"
  log "note: Stack started before configured preopen window (${MARKET_PREOPEN_HHMM}). Preopen readiness checks skipped for now; rerun after preopen starts."
  log "log_path: ${LOG_PATH}"
  ln -sfn "${LOG_PATH}" "${LATEST_LOG_LINK}"
  exit 0
fi

run_step "preopen_readiness" ./venv/bin/python check_preopen_readiness.py --api-base "${API_BASE}"
run_step "runtime_readiness_preopen" ./venv/bin/python check_runtime_readiness.py --api-base "${API_BASE}" --mode preopen --latency-samples "${LATENCY_SAMPLES}"

refresh_day_meta_vars "$(calc_day_meta)"
if [[ "${WAIT_FOR_FIRST_SNAPSHOT}" == "1" ]]; then
  if [[ "${CURRENT_PHASE}" == "preopen" ]]; then
    log ""
    log "[step] wait_until_market_open"
    if wait_until_market_open "${SECONDS_UNTIL_OPEN:-0}"; then
      log "[pass] wait_until_market_open"
      refresh_day_meta_vars "$(calc_day_meta)"
    else
      STEP_FAILURES+=("wait_until_market_open:failed")
      log "[fail] wait_until_market_open"
    fi
  fi

  if [[ "${CURRENT_PHASE}" == "live" ]]; then
    log ""
    log "[step] first_snapshot_sla"
    if wait_for_first_snapshot; then
      log "[pass] first_snapshot_sla"
    else
      STEP_FAILURES+=("first_snapshot_sla:timeout")
      log "[fail] first_snapshot_sla (timeout ${FIRST_SNAPSHOT_MAX_WAIT_SEC}s)"
    fi
  else
    STEP_FAILURES+=("first_snapshot_sla:phase=${CURRENT_PHASE}")
    log ""
    log "[fail] first_snapshot_sla (phase=${CURRENT_PHASE})"
  fi
fi

refresh_day_meta_vars "$(calc_day_meta)"
if [[ "${WAIT_FOR_OPENING_WINDOW_PROOF}" == "1" ]]; then
  if [[ "${CURRENT_PHASE}" == "live" ]]; then
    run_step \
      "opening_window_runtime_proof" \
      ./venv/bin/python check_opening_window_runtime_proof.py \
      --api-base "${API_BASE}" \
      --min-samples "${OPENING_WINDOW_PROOF_MIN_SAMPLES}" \
      --wait-sec "${OPENING_WINDOW_PROOF_WAIT_SEC}" \
      --poll-sec "${OPENING_WINDOW_PROOF_POLL_SEC}"
  else
    STEP_FAILURES+=("opening_window_runtime_proof:phase=${CURRENT_PHASE}")
    log ""
    log "[fail] opening_window_runtime_proof (phase=${CURRENT_PHASE})"
  fi
fi

log ""
if [[ "${#STEP_FAILURES[@]}" -eq 0 ]]; then
  READY_NOTE="One-button morning flow passed. System reached preopen-ready state"
  if [[ "${WAIT_FOR_FIRST_SNAPSHOT}" == "1" ]]; then
    READY_NOTE="${READY_NOTE} with first same-day snapshot proof"
  fi
  if [[ "${WAIT_FOR_OPENING_WINDOW_PROOF}" == "1" ]]; then
    READY_NOTE="${READY_NOTE} plus opening-window runtime proof."
  else
    READY_NOTE="${READY_NOTE}."
  fi
  log "status: READY"
  log "note: ${READY_NOTE}"
else
  log "status: NOT_READY"
  log "failures: ${STEP_FAILURES[*]}"
  log "note: One-button flow completed but readiness blockers remain. See log above."
fi
log "log_path: ${LOG_PATH}"

ln -sfn "${LOG_PATH}" "${LATEST_LOG_LINK}"

if [[ "${#STEP_FAILURES[@]}" -eq 0 ]]; then
  exit 0
fi
exit 1
