#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8900}"
RELOAD="${RELOAD:-0}"
FORCE_RESTART="${FORCE_RESTART:-0}"
LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE:-dhan,upstox,db}"
LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE:-ordered}"
LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED:-1}"
LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN:-0}"
LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK:-1}"
LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS:-1}"
LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED:-0}"
LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED:-1}"
LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED:-1}"
SHADOW_RUN_WITH_MARKET="${SHADOW_RUN_WITH_MARKET:-1}"
SHADOW_SAFE_WITH_MARKET_PROFILE="${SHADOW_SAFE_WITH_MARKET_PROFILE:-1}"
SHADOW_POLL_SEC="${SHADOW_POLL_SEC:-20}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
APPLY_STARTUP_BACKFILL_PROFILE="${APPLY_STARTUP_BACKFILL_PROFILE:-0}"
STARTUP_BACKFILL_HOLD_SEC="${STARTUP_BACKFILL_HOLD_SEC:-30}"
STARTUP_BACKFILL_INTERVAL_SEC="${STARTUP_BACKFILL_INTERVAL_SEC:-420}"
STARTUP_BACKFILL_DAYS="${STARTUP_BACKFILL_DAYS:-1}"
STARTUP_BACKFILL_MAX_SYMBOLS="${STARTUP_BACKFILL_MAX_SYMBOLS:-6}"
STARTUP_BACKFILL_MAX_EXPIRIES="${STARTUP_BACKFILL_MAX_EXPIRIES:-2}"
STARTUP_BACKFILL_MAX_STRIKES="${STARTUP_BACKFILL_MAX_STRIKES:-8}"
STARTUP_BACKFILL_SYSTEMATIC_MIN_SCANS="${STARTUP_BACKFILL_SYSTEMATIC_MIN_SCANS:-2}"
STARTUP_BACKFILL_SYSTEMATIC_MIN_SYMBOLS="${STARTUP_BACKFILL_SYSTEMATIC_MIN_SYMBOLS:-2}"
STARTUP_BACKFILL_STRESS_BUSY_THRESHOLD="${STARTUP_BACKFILL_STRESS_BUSY_THRESHOLD:-8}"
STARTUP_BACKFILL_STRESS_TIMEOUT_THRESHOLD="${STARTUP_BACKFILL_STRESS_TIMEOUT_THRESHOLD:-3}"
STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_THRESHOLD="${STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_THRESHOLD:-2}"
STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_RATIO="${STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_RATIO:-0.34}"
STARTUP_BACKFILL_WAIT_API_SEC="${STARTUP_BACKFILL_WAIT_API_SEC:-90}"

CURL_AUTH_ARGS=()
if [[ -n "${LIVE_PANEL_AUTH_USER:-}" && -n "${LIVE_PANEL_AUTH_PASSWORD:-}" ]]; then
  CURL_AUTH_ARGS=(-u "${LIVE_PANEL_AUTH_USER}:${LIVE_PANEL_AUTH_PASSWORD}")
fi

wait_for_api() {
  local start_ts now_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ "${#CURL_AUTH_ARGS[@]}" -gt 0 ]]; then
      if curl "${CURL_AUTH_ARGS[@]}" -sS --max-time 2 "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
        return 0
      fi
    elif curl -sS --max-time 2 "http://${HOST}:${PORT}/api/health" >/dev/null 2>&1; then
      return 0
    fi
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= STARTUP_BACKFILL_WAIT_API_SEC )); then
      return 1
    fi
    sleep 1
  done
}

apply_startup_backfill_profile() {
  local payload response
  payload="$(cat <<JSON
{"issue_auto_backfill_enabled":true,"issue_auto_backfill_market_open_only":true,"issue_auto_backfill_provider":"dhan","issue_auto_backfill_warmup_sec":${STARTUP_BACKFILL_HOLD_SEC},"issue_auto_backfill_interval_sec":${STARTUP_BACKFILL_INTERVAL_SEC},"issue_auto_backfill_backfill_days":${STARTUP_BACKFILL_DAYS},"issue_auto_backfill_max_symbols_per_run":${STARTUP_BACKFILL_MAX_SYMBOLS},"issue_auto_backfill_max_expiries_per_symbol":${STARTUP_BACKFILL_MAX_EXPIRIES},"issue_auto_backfill_max_strikes_per_side":${STARTUP_BACKFILL_MAX_STRIKES},"issue_auto_backfill_systematic_only_enabled":true,"issue_auto_backfill_systematic_min_scans":${STARTUP_BACKFILL_SYSTEMATIC_MIN_SCANS},"issue_auto_backfill_systematic_min_symbols":${STARTUP_BACKFILL_SYSTEMATIC_MIN_SYMBOLS},"issue_auto_backfill_skip_when_serving_stressed":true,"issue_auto_backfill_stress_busy_count_threshold":${STARTUP_BACKFILL_STRESS_BUSY_THRESHOLD},"issue_auto_backfill_stress_timeout_count_threshold":${STARTUP_BACKFILL_STRESS_TIMEOUT_THRESHOLD},"issue_auto_backfill_stress_prediction_timeout_count_threshold":${STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_THRESHOLD},"issue_auto_backfill_stress_prediction_timeout_ratio_threshold":${STARTUP_BACKFILL_STRESS_PRED_TIMEOUT_RATIO},"prediction_call_timeout_sec":10,"prediction_market_timeout_cap_sec":10,"prediction_timeout_cooldown_sec":25}
JSON
)"
  if [[ "${#CURL_AUTH_ARGS[@]}" -gt 0 ]]; then
    response="$(curl "${CURL_AUTH_ARGS[@]}" -sS --max-time 8 -X POST "http://${HOST}:${PORT}/api/config" -H "Content-Type: application/json" -d "${payload}" || true)"
  else
    response="$(curl -sS --max-time 8 -X POST "http://${HOST}:${PORT}/api/config" -H "Content-Type: application/json" -d "${payload}" || true)"
  fi
  if [[ -z "${response}" ]]; then
    echo "WARN: startup backfill profile apply returned empty response."
    return 1
  fi
  if [[ "${response}" == *"\"ok\":true"* || "${response}" == *"\"ok\": true"* ]]; then
    echo "Startup backfill profile applied (hold=${STARTUP_BACKFILL_HOLD_SEC}s, interval=${STARTUP_BACKFILL_INTERVAL_SEC}s, days=${STARTUP_BACKFILL_DAYS})."
    return 0
  fi
  echo "WARN: startup backfill profile apply failed: ${response}"
  return 1
}

env \
  HOST="${HOST}" \
  PORT="${PORT}" \
  RELOAD="${RELOAD}" \
  FORCE_RESTART="${FORCE_RESTART}" \
  LIVE_PROVIDER_PRIORITY_OVERRIDE="${LIVE_PROVIDER_PRIORITY_OVERRIDE}" \
  LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE="${LIVE_PROVIDER_DISTRIBUTION_MODE_OVERRIDE}" \
  LIVE_UPSTOX_WS_ENABLED="${LIVE_UPSTOX_WS_ENABLED}" \
  LIVE_DISABLE_DHAN="${LIVE_DISABLE_DHAN}" \
  LIVE_DISABLE_MSTOCK="${LIVE_DISABLE_MSTOCK}" \
  LIVE_DISABLE_FYERS="${LIVE_DISABLE_FYERS}" \
  LIVE_SNAPSHOT_ROLLUP_ENABLED="${LIVE_SNAPSHOT_ROLLUP_ENABLED}" \
  LIVE_MARKET_DUMP_ENABLED="${LIVE_MARKET_DUMP_ENABLED}" \
  LIVE_PANEL_ERROR_CAPTURE_ENABLED="${LIVE_PANEL_ERROR_CAPTURE_ENABLED}" \
  SHADOW_RUN_WITH_MARKET="${SHADOW_RUN_WITH_MARKET}" \
  SHADOW_SAFE_WITH_MARKET_PROFILE="${SHADOW_SAFE_WITH_MARKET_PROFILE}" \
  SHADOW_POLL_SEC="${SHADOW_POLL_SEC}" \
  SHADOW_SYMBOLS="${SHADOW_SYMBOLS}" \
  SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE}" \
  /bin/bash "${ROOT_DIR}/run_live_shadow_mode.sh"

if [[ "${APPLY_STARTUP_BACKFILL_PROFILE}" == "1" ]]; then
  if wait_for_api; then
    apply_startup_backfill_profile || true
  else
    echo "WARN: API did not become reachable within ${STARTUP_BACKFILL_WAIT_API_SEC}s; startup backfill profile not applied."
  fi
fi
