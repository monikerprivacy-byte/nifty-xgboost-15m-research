#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

PY_BIN="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python runtime: ${PY_BIN}" >&2
  exit 1
fi

usage() {
  cat <<'EOF'
Usage:
  ./run_full_data_backfill_fresh_desk.sh [fast|balanced|deep] [options]

One guarded command for:
  - 1d EOD bhavcopy/options_data context
  - 1m, 15m, 1h(60m) Dhan intraday option candles
  - fresh desk / observer artifacts
  - post-run DuckDB readiness summary

Examples:
  DAYS=360 ./run_full_data_backfill_fresh_desk.sh deep
  ./run_full_data_backfill_fresh_desk.sh balanced --days 180 --symbols NIFTY,BANKNIFTY,SENSEX
  ./run_full_data_backfill_fresh_desk.sh deep --days 720 --intervals 1,15,60 --skip-fresh-desk

Options:
  --days N                 Backfill lookback days. Default: DAYS env or 360.
  --start-date YYYY-MM-DD  Override EOD start date. Default: today - days.
  --end-date YYYY-MM-DD    EOD end date. Default: today.
  --intervals CSV          Intraday intervals. Default: 1,15,60.
  --symbols CSV            Dhan symbols. Default: live config symbols.
  --mode MODE              fast | balanced | deep. Same as first positional arg.
  --skip-eod               Skip 1d EOD bhavcopy backfill.
  --skip-intraday          Skip Dhan 1m/15m/60m intraday backfill.
  --skip-buyer-flow        Skip buyer-flow daily archive rebuild.
  --skip-fresh-desk        Skip fresh desk artifact refresh.
  --skip-readiness         Skip DuckDB readiness check.
  --continue-on-error      Continue Dhan interval sync if one interval fails.
  --readiness-date DATE    Date to validate. Default: latest completed trading day <= end date.
  --auto-heal              Enable bounded readiness repair retries. Default on.
  --no-auto-heal           Disable readiness repair retries.
  --quarantine-low-bars    Audit-quarantine isolated low-bar residue after retries. Default on.
  --no-quarantine-low-bars Disable low-bar residue quarantine.
  --auto-stop-active       Stop project live/shadow readers before DB backfill. Default on off-market.
  --no-auto-stop-active    Do not auto-stop; fail if active readers/sync workers exist.
  --skip-shadow-refresh    Skip final shadow DB snapshot refresh.
  --dry-run                Print commands without executing them.
  --force-live             Allow run while live gateway/Streamlit/sync is active.

Environment overrides:
  DAYS, MODE, INTERVALS, SYMBOLS, API_BASE_URL, MAX_STRIKES_PER_SIDE,
  MAX_EXPIRIES_PER_SYMBOL, MAX_FUTURE_EXPIRY_DAYS, CONTRACT_HISTORY_LOOKBACK_DAYS,
  MAX_DAYS_PER_CALL, MAX_RETRIES, MIN_GAP_SEC, TIMEOUT_SEC
EOF
}

MODE="${MODE:-balanced}"
if [[ "${1:-}" == "fast" || "${1:-}" == "balanced" || "${1:-}" == "deep" ]]; then
  MODE="$1"
  shift
fi

DAYS="${DAYS:-360}"
START_DATE="${START_DATE:-}"
END_DATE="${END_DATE:-$(date +%F)}"
INTERVALS="${INTERVALS:-1,15,60}"
SYMBOLS="${SYMBOLS:-}"
API_BASE_URL="${API_BASE_URL:-https://api.dhan.co/v2}"
RUN_EOD=1
RUN_INTRADAY=1
RUN_BUYER_FLOW=1
RUN_FRESH_DESK=1
RUN_READINESS=1
CONTINUE_ON_ERROR=0
READINESS_DATE="${READINESS_DATE:-}"
READINESS_SYMBOLS="${READINESS_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
AUTO_HEAL="${AUTO_HEAL:-1}"
QUARANTINE_LOW_BARS="${QUARANTINE_LOW_BARS:-1}"
AUTO_STOP_ACTIVE="${AUTO_STOP_ACTIVE:-1}"
RUN_SHADOW_REFRESH="${RUN_SHADOW_REFRESH:-1}"
MAX_HEAL_ATTEMPTS="${MAX_HEAL_ATTEMPTS:-2}"
DRY_RUN=0
FORCE_LIVE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --days)
      DAYS="${2:?missing value for --days}"
      shift 2
      ;;
    --days=*)
      DAYS="${1#*=}"
      shift
      ;;
    --start-date)
      START_DATE="${2:?missing value for --start-date}"
      shift 2
      ;;
    --start-date=*)
      START_DATE="${1#*=}"
      shift
      ;;
    --end-date)
      END_DATE="${2:?missing value for --end-date}"
      shift 2
      ;;
    --end-date=*)
      END_DATE="${1#*=}"
      shift
      ;;
    --intervals)
      INTERVALS="${2:?missing value for --intervals}"
      shift 2
      ;;
    --intervals=*)
      INTERVALS="${1#*=}"
      shift
      ;;
    --symbols)
      SYMBOLS="${2:?missing value for --symbols}"
      shift 2
      ;;
    --symbols=*)
      SYMBOLS="${1#*=}"
      shift
      ;;
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --skip-eod)
      RUN_EOD=0
      shift
      ;;
    --skip-intraday)
      RUN_INTRADAY=0
      shift
      ;;
    --skip-buyer-flow)
      RUN_BUYER_FLOW=0
      shift
      ;;
    --skip-fresh-desk)
      RUN_FRESH_DESK=0
      shift
      ;;
    --skip-readiness)
      RUN_READINESS=0
      shift
      ;;
    --continue-on-error)
      CONTINUE_ON_ERROR=1
      shift
      ;;
    --readiness-date)
      READINESS_DATE="${2:?missing value for --readiness-date}"
      shift 2
      ;;
    --readiness-date=*)
      READINESS_DATE="${1#*=}"
      shift
      ;;
    --auto-heal)
      AUTO_HEAL=1
      shift
      ;;
    --no-auto-heal)
      AUTO_HEAL=0
      shift
      ;;
    --quarantine-low-bars)
      QUARANTINE_LOW_BARS=1
      shift
      ;;
    --no-quarantine-low-bars)
      QUARANTINE_LOW_BARS=0
      shift
      ;;
    --auto-stop-active)
      AUTO_STOP_ACTIVE=1
      shift
      ;;
    --no-auto-stop-active)
      AUTO_STOP_ACTIVE=0
      shift
      ;;
    --skip-shadow-refresh)
      RUN_SHADOW_REFRESH=0
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --force-live)
      FORCE_LIVE=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 64
      ;;
  esac
done

case "${MODE}" in
  fast|balanced|deep) ;;
  *)
    echo "Invalid mode '${MODE}'. Use: fast | balanced | deep" >&2
    exit 64
    ;;
esac

if ! [[ "${DAYS}" =~ ^[0-9]+$ ]] || [[ "${DAYS}" -lt 1 ]]; then
  echo "Invalid --days '${DAYS}'. Use a positive integer." >&2
  exit 64
fi

if [[ -z "${START_DATE}" ]]; then
  START_DATE="$("${PY_BIN}" -c 'from datetime import date,timedelta; import sys; print((date.today()-timedelta(days=int(sys.argv[1]))).isoformat())' "${DAYS}")"
fi

STAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
MASTER_LOG="${LOG_DIR}/full_data_backfill_fresh_desk_${STAMP}.log"
LATEST_LOG="${LOG_DIR}/full_data_backfill_fresh_desk_latest.log"

run_step() {
  printf '\n>>> %s\n' "$*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %q ' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

market_open_now() {
  "${PY_BIN}" - <<'PY'
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo
from settings import NSE_HOLIDAYS

now = datetime.now(ZoneInfo("Asia/Kolkata"))
is_holiday = now.date().isoformat() in set(NSE_HOLIDAYS)
is_weekday = now.weekday() < 5
is_session = dtime(9, 15) <= now.time().replace(tzinfo=None) <= dtime(15, 30)
raise SystemExit(0 if (is_weekday and not is_holiday and is_session) else 1)
PY
}

project_process_lines() {
  local ps_out
  ps_out="$(ps -ax -o pid=,ppid=,etime=,command= 2>/dev/null || true)"
  printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /uvicorn live_gateway:app|run_live_gateway\.sh|run_market_mode\.sh|run_live_shadow_mode\.sh|shadow_execution_intraday_index_15m\.py|streamlit run app\.py|upstox_intraday_sync\.py|dhan_intraday_backfill\.py|dhan_dual_interval_sync\.py/ {print}
  '
}

force_kill_project_readers() {
  local lines pid
  lines="$(project_process_lines || true)"
  while IFS= read -r line; do
    pid="$(awk '{print $1}' <<< "${line}")"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    kill -15 "${pid}" >/dev/null 2>&1 || true
  done <<< "${lines}"
  sleep 2
  lines="$(project_process_lines || true)"
  while IFS= read -r line; do
    pid="$(awk '{print $1}' <<< "${line}")"
    [[ "${pid}" =~ ^[0-9]+$ ]] || continue
    kill -9 "${pid}" >/dev/null 2>&1 || true
  done <<< "${lines}"
}

attempt_auto_stop_active() {
  [[ "${AUTO_STOP_ACTIVE}" == "1" ]] || return 0
  if market_open_now; then
    echo "Auto-stop skipped: market session is open; heavy backfill must not disturb live runtime." >&2
    return 1
  fi
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "AUTO_STOP_ACTIVE requested; dry-run keeps process stop as no-op."
    return 0
  fi
  echo "Auto-stop: stopping live/shadow mode before writer backfill."
  /bin/bash "${ROOT_DIR}/stop_live_shadow_mode.sh" >/dev/null 2>&1 || true
  sleep 2
  if [[ -n "$(project_process_lines || true)" ]]; then
    echo "Auto-stop fallback: terminating residual project readers/sync workers."
    force_kill_project_readers
  fi
}

run_shadow_refresh() {
  [[ "${RUN_SHADOW_REFRESH}" == "1" ]] || return 0
  echo ""
  echo "=== shadow DB snapshot refresh ==="
  run_step env SRC_DB="${ROOT_DIR}/data/nifty_options_master.duckdb" \
    DST_DB="${ROOT_DIR}/data/shadow_db_runtime/nifty_options_master.shadow.duckdb" \
    ONCE=1 \
    /bin/bash "${ROOT_DIR}/run_shadow_db_snapshot_refresh.sh"
}

run_dhan_intervals() {
  local intervals="$1"
  local symbols="$2"
  shift 2
  local dhan_cmd=(
    "${PY_BIN}" "${ROOT_DIR}/dhan_dual_interval_sync.py"
    "--mode" "${MODE}"
    "--backfill-days" "${DAYS}"
    "--intervals" "${intervals}"
    "--api-base-url" "${API_BASE_URL}"
    "--include-monthly-expiry"
    "--max-monthly-expiries-per-symbol" "${MAX_MONTHLY_EXPIRIES_PER_SYMBOL:-1}"
    "--max-expiries-per-symbol" "${MAX_EXPIRIES_PER_SYMBOL:-}"
    "--max-strikes-per-side" "${MAX_STRIKES_PER_SIDE:-}"
    "--max-future-expiry-days" "${MAX_FUTURE_EXPIRY_DAYS:-}"
    "--contract-history-lookback-days" "${CONTRACT_HISTORY_LOOKBACK_DAYS:-}"
    "--max-days-per-call" "${MAX_DAYS_PER_CALL:-}"
    "--max-retries" "${MAX_RETRIES:-}"
    "--min-gap-sec" "${MIN_GAP_SEC:-}"
    "--timeout-sec" "${TIMEOUT_SEC:-}"
  )
  local compact_cmd=()
  local skip_next=0
  for ((i=0; i<${#dhan_cmd[@]}; i++)); do
    if [[ "${skip_next}" == "1" ]]; then
      skip_next=0
      continue
    fi
    local arg="${dhan_cmd[$i]}"
    local next="${dhan_cmd[$((i+1))]:-}"
    if [[ "${arg}" == --max-expiries-per-symbol || "${arg}" == --max-strikes-per-side || "${arg}" == --max-future-expiry-days || "${arg}" == --contract-history-lookback-days || "${arg}" == --max-days-per-call || "${arg}" == --max-retries || "${arg}" == --min-gap-sec || "${arg}" == --timeout-sec ]]; then
      if [[ -z "${next}" ]]; then
        skip_next=1
        continue
      fi
    fi
    compact_cmd+=("${arg}")
  done
  if [[ -n "${symbols}" ]]; then
    compact_cmd+=("--symbols" "${symbols}")
  fi
  if [[ "${CONTINUE_ON_ERROR}" == "1" ]]; then
    compact_cmd+=("--continue-on-error")
  fi
  run_step "$@" "${compact_cmd[@]}"
}

run_readiness_check() {
  local out_path="$1"
  shift
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] %q ' "${PY_BIN}" "${ROOT_DIR}/check_duckdb_sync_readiness.py" \
      --session-date "${READINESS_DATE}" \
      --symbols "${READINESS_SYMBOLS}" \
      --skip-hybrid-progress-check \
      --json
    printf '\n'
    return 0
  fi
  set +e
  "${PY_BIN}" "${ROOT_DIR}/check_duckdb_sync_readiness.py" \
    --session-date "${READINESS_DATE}" \
    --symbols "${READINESS_SYMBOLS}" \
    --skip-hybrid-progress-check \
    --json 2>&1 | tee "${out_path}"
  local rc=${PIPESTATUS[0]}
  set -e
  return "${rc}"
}

normalize_sync_status_if_safe() {
  echo ""
  echo "=== auto-heal: normalize sync status if DB is already complete ==="
  run_step "${PY_BIN}" "${ROOT_DIR}/auto_backfill_readiness.py" normalize-status \
    --session-date "${READINESS_DATE}" \
    --symbols "${READINESS_SYMBOLS}" \
    --apply \
    --mirror-live
}

quarantine_low_bars_if_safe() {
  [[ "${QUARANTINE_LOW_BARS}" == "1" ]] || return 1
  echo ""
  echo "=== auto-heal: audited low-bar quarantine if session health is otherwise clean ==="
  local quarantine_log="${LOG_DIR}/full_data_backfill_quarantine_${STAMP}.log"
  local quarantine_rc=0
  set +e
  "${PY_BIN}" "${ROOT_DIR}/auto_backfill_readiness.py" quarantine-low-bars \
    --session-date "${READINESS_DATE}" \
    --symbols "${READINESS_SYMBOLS}" \
    --apply 2>&1 | tee "${quarantine_log}"
  quarantine_rc=${PIPESTATUS[0]}
  set -e
  if [[ "${quarantine_rc}" -eq 0 ]]; then
    return 0
  fi

  if grep -F "intraday_60m_not_present_for_session" "${quarantine_log}" >/dev/null 2>&1; then
    echo "Quarantine precondition missing 60m session rows; retrying focused 60m sync before final check."
    retry_dhan_for_readiness "60" "quarantine 60m safety precondition"
    run_shadow_refresh || true
    set +e
    "${PY_BIN}" "${ROOT_DIR}/auto_backfill_readiness.py" quarantine-low-bars \
      --session-date "${READINESS_DATE}" \
      --symbols "${READINESS_SYMBOLS}" \
      --apply 2>&1 | tee -a "${quarantine_log}"
    quarantine_rc=${PIPESTATUS[0]}
    set -e
  fi

  if [[ "${quarantine_rc}" -ne 0 ]]; then
    echo "Quarantine stayed UNSAFE; continuing to final readiness check with explicit failure state."
  fi
  return 0
}

retry_dhan_for_readiness() {
  local intervals="$1"
  local reason="$2"
  echo ""
  echo "=== auto-heal: retry Dhan interval(s) ${intervals} for ${READINESS_SYMBOLS} (${reason}) ==="
  MAX_RETRIES="${AUTO_HEAL_MAX_RETRIES:-6}" \
  MIN_GAP_SEC="${AUTO_HEAL_MIN_GAP_SEC:-0.35}" \
  TIMEOUT_SEC="${AUTO_HEAL_TIMEOUT_SEC:-45}" \
  CONTINUE_ON_ERROR=1 \
    run_dhan_intervals "${intervals}" "${READINESS_SYMBOLS}" env PYTHONUNBUFFERED=1
}

run_final_readiness_with_heal() {
  local readiness_log="${LOG_DIR}/full_data_backfill_readiness_${STAMP}.log"
  local attempt=1
  while [[ "${attempt}" -le "${MAX_HEAL_ATTEMPTS}" ]]; do
    echo ""
    echo "=== readiness check attempt ${attempt}/${MAX_HEAL_ATTEMPTS}: ${READINESS_DATE} ==="
    if run_readiness_check "${readiness_log}"; then
      echo "Readiness PASS for ${READINESS_DATE}."
      return 0
    fi
    if [[ "${AUTO_HEAL}" != "1" ]]; then
      return 1
    fi
    if grep -E "intraday_15m_stale|intraday_15m_incomplete_close|missing_session_rows_symbols|bars_below_expected" "${readiness_log}" >/dev/null 2>&1; then
      retry_dhan_for_readiness "15" "15m freshness/bar health"
    elif grep -E "intraday_60m_empty|missing_session_rows_60m" "${readiness_log}" >/dev/null 2>&1; then
      retry_dhan_for_readiness "60" "60m freshness"
    elif grep -E "missing_status_file|last_sync_not_complete|last_sync_pending_contracts|last_sync_intraday_max_stale|last_sync_intraday_max_incomplete" "${readiness_log}" >/dev/null 2>&1; then
      normalize_sync_status_if_safe
    else
      echo "Auto-heal has no safe rule for this readiness failure. Leaving failure explicit."
      return 1
    fi
    run_shadow_refresh || true
    attempt=$((attempt + 1))
  done
  if [[ "${AUTO_HEAL}" == "1" ]] && grep -E "bars_below_expected" "${readiness_log}" >/dev/null 2>&1; then
    quarantine_low_bars_if_safe || true
    run_shadow_refresh || true
  fi
  echo ""
  echo "=== final readiness check after auto-heal attempts ==="
  run_readiness_check "${readiness_log}"
}

if [[ -z "${READINESS_DATE}" ]]; then
  READINESS_DATE="$("${PY_BIN}" "${ROOT_DIR}/auto_backfill_readiness.py" resolve-date --end-date "${END_DATE}")"
fi

if [[ "${FORCE_LIVE}" != "1" ]] && market_open_now; then
  echo "Blocked: heavy full backfill is post-market/off-session only." >&2
  echo "Use --force-live only if you intentionally accept live-runtime and DuckDB pressure risk." >&2
  exit 2
fi

if [[ "${FORCE_LIVE}" != "1" ]]; then
  conflicts="$(project_process_lines || true)"
  if [[ -n "${conflicts}" ]]; then
    attempt_auto_stop_active || true
    conflicts="$(project_process_lines || true)"
    if [[ -n "${conflicts}" ]]; then
      echo "Blocked: close live gateway/Streamlit/active sync before DB backfill." >&2
      echo "Use --force-live only if you intentionally accept DuckDB writer/read pressure." >&2
      echo "${conflicts}" >&2
      exit 2
    fi
  fi
fi

{
  echo "============================================================"
  echo "FULL DATA BACKFILL + FRESH DESK"
  echo "Started: $(date)"
  echo "Root: ${ROOT_DIR}"
  echo "Mode: ${MODE}"
  echo "Days: ${DAYS}"
  echo "EOD range: ${START_DATE} -> ${END_DATE}"
  echo "Readiness session: ${READINESS_DATE}"
  echo "Readiness symbols: ${READINESS_SYMBOLS}"
  echo "Intraday intervals: ${INTERVALS} (60m = 1h)"
  if [[ -n "${SYMBOLS}" ]]; then
    echo "Symbols: ${SYMBOLS}"
  else
    echo "Symbols: <from data/live_gateway_config.json>"
  fi
  echo "Run EOD: ${RUN_EOD}"
  echo "Run intraday: ${RUN_INTRADAY}"
  echo "Run buyer-flow archive: ${RUN_BUYER_FLOW}"
  echo "Run fresh desk: ${RUN_FRESH_DESK}"
  echo "Run shadow refresh: ${RUN_SHADOW_REFRESH}"
  echo "Run readiness: ${RUN_READINESS}"
  echo "Auto heal: ${AUTO_HEAL}"
  echo "Quarantine low bars: ${QUARANTINE_LOW_BARS}"
  echo "Auto stop active: ${AUTO_STOP_ACTIVE}"
  echo "Dry run: ${DRY_RUN}"
  echo "Master log: ${MASTER_LOG}"
  echo "============================================================"

  if [[ "${RUN_EOD}" == "1" ]]; then
    echo ""
    echo "=== [1/6] 1d EOD bhavcopy/options context ==="
    run_step "${ROOT_DIR}/run_eod_bhavcopy_backfill.sh" "${START_DATE}" "${END_DATE}"
  else
    echo ""
    echo "=== [1/6] skipped EOD ==="
  fi

  if [[ "${RUN_INTRADAY}" == "1" ]]; then
    echo ""
    echo "=== [2/6] Dhan intraday option candles: ${INTERVALS} ==="
    run_dhan_intervals "${INTERVALS}" "${SYMBOLS}" env PYTHONUNBUFFERED=1
  else
    echo ""
    echo "=== [2/6] skipped intraday ==="
  fi

  if [[ "${RUN_BUYER_FLOW}" == "1" ]]; then
    echo ""
    echo "=== [3/6] buyer-flow daily archive parity ==="
    run_step "${PY_BIN}" "${ROOT_DIR}/backfill_buyer_flow_daily_archives.py"
  else
    echo ""
    echo "=== [3/6] skipped buyer-flow archive ==="
  fi

  if [[ "${RUN_FRESH_DESK}" == "1" ]]; then
    echo ""
    echo "=== [4/6] fresh desk artifacts ==="
    run_step "${PY_BIN}" "${ROOT_DIR}/stock_regime_observer_v2.py"
    run_step "${PY_BIN}" "${ROOT_DIR}/analyze_live_desk_model_fusion.py"
    run_step "${PY_BIN}" "${ROOT_DIR}/analyze_live_meta_desk_continuity.py"
  else
    echo ""
    echo "=== [4/6] skipped fresh desk ==="
  fi

  if [[ "${RUN_SHADOW_REFRESH}" == "1" ]]; then
    echo ""
    echo "=== [5/6] shadow DB snapshot refresh ==="
    run_shadow_refresh
  else
    echo ""
    echo "=== [5/6] skipped shadow DB snapshot refresh ==="
  fi

  if [[ "${RUN_READINESS}" == "1" ]]; then
    echo ""
    echo "=== [6/6] DuckDB readiness summary + bounded auto-heal ==="
    run_final_readiness_with_heal
  else
    echo ""
    echo "=== [6/6] skipped readiness ==="
  fi

  echo ""
  echo "DONE: $(date)"
  echo "MASTER_LOG=${MASTER_LOG}"
} 2>&1 | tee "${MASTER_LOG}"

cp "${MASTER_LOG}" "${LATEST_LOG}"
