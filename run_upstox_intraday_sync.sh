#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYNC_SCRIPT="${ROOT_DIR}/upstox_intraday_sync.py"
LOCK_FILE="${ROOT_DIR}/data/upstox_intraday_sync.lock"
PID_FILE="${ROOT_DIR}/logs/upstox_intraday_sync_data_center.pid"

is_pid_alive() {
  local pid="${1:-0}"
  local cmd_hint="${2:-}"
  [[ "${pid}" =~ ^[0-9]+$ ]] || return 1
  [[ "${pid}" -gt 0 ]] || return 1
  # kill -0 can report true for zombies; treat Z-state as dead.
  local stat
  stat="$(ps -p "${pid}" -o stat= 2>/dev/null | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]' || true)"
  if [[ -n "${stat}" && "${stat}" == *Z* ]]; then
    return 1
  fi
  kill -0 "${pid}" >/dev/null 2>&1 || return 1
  if [[ -n "${cmd_hint}" ]]; then
    local cmdline
    cmdline="$(ps -p "${pid}" -o command= 2>/dev/null || true)"
    if [[ -z "${cmdline}" ]]; then
      return 1
    fi
    if ! printf "%s\n" "${cmdline}" | grep -Eiq "${cmd_hint}"; then
      return 1
    fi
  fi
  return 0
}

ensure_reader_isolation() {
  # Allow override only when the caller intentionally accepts contention risk.
  if [[ "${ALLOW_DB_READERS_DURING_SYNC:-0}" == "1" ]]; then
    return 0
  fi
  local ps_out
  if ! ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"; then
    ps_out=""
  fi
  # Live gateway should never run during heavy sync writes.
  local gw_conflicts=""
  gw_conflicts="$(printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /uvicorn live_gateway:app|run_live_gateway\.sh/ {print}
  ')"
  if [[ -n "${gw_conflicts}" ]]; then
    echo "Refusing to start sync while live gateway is active." >&2
    echo "Stop live gateway first, or set ALLOW_DB_READERS_DURING_SYNC=1 to override." >&2
    echo "${gw_conflicts}" >&2
    return 2
  fi

  # Streamlit reads can also increase crash risk; strict block is opt-in for compatibility.
  local streamlit_conflicts=""
  streamlit_conflicts="$(printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /streamlit run app\.py/ {print}
  ')"
  if [[ -n "${streamlit_conflicts}" ]]; then
    if [[ "${BLOCK_STREAMLIT_DURING_SYNC:-0}" == "1" ]]; then
      echo "Refusing to start sync while streamlit is active (strict mode)." >&2
      echo "Stop streamlit, or set ALLOW_DB_READERS_DURING_SYNC=1 to override." >&2
      echo "${streamlit_conflicts}" >&2
      return 2
    fi
    echo "Warning: streamlit is active during sync; this can increase DuckDB crash risk." >&2
    echo "${streamlit_conflicts}" >&2
  fi
  return 0
}

write_status_failure() {
  local rc="${1:-1}"
  local status_path="${STATUS_FILE:-${ROOT_DIR}/data/last_sync_status_live.json}"
  "${PY_BIN}" - <<'PY' "${status_path}" "${ROOT_DIR}/data/last_sync_status.json" "${rc}"
import json
import sys
from datetime import datetime
from pathlib import Path

status_path = Path(str(sys.argv[1])).expanduser()
legacy_path = Path(str(sys.argv[2])).expanduser()
rc = int(sys.argv[3])
payload = {
    "ok": False,
    "sync_completion_status": "ERROR",
    "sync_pending_message": f"sync runner exited with code {rc}",
    "rows_inserted": 0,
    "contracts_processed": 0,
    "contracts_discovered": 0,
    "priority_symbols_count": 0,
    "data_provider_effective": "",
    "intraday_max_ts": None,
    "pending_contracts": 0,
    "lock_skipped": False,
    "lock_owner": "",
    "error_type": "ProcessExit",
    "error": f"run_upstox_intraday_sync.sh rc={rc}",
    "written_at": datetime.now().isoformat(timespec="seconds"),
}
for p in (status_path, legacy_path):
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass
PY
}

write_status_skip() {
  local status_code="${1:-SKIPPED}"
  local message="${2:-sync start skipped}"
  local status_path="${STATUS_FILE:-${ROOT_DIR}/data/last_sync_status_live.json}"
  "${PY_BIN}" - <<'PY' "${status_path}" "${ROOT_DIR}/data/last_sync_status.json" "${status_code}" "${message}"
import json
import sys
from datetime import datetime
from pathlib import Path

status_path = Path(str(sys.argv[1])).expanduser()
legacy_path = Path(str(sys.argv[2])).expanduser()
status_code = str(sys.argv[3] or "SKIPPED")
message = str(sys.argv[4] or "sync start skipped")
payload = {
    "ok": False,
    "sync_completion_status": status_code,
    "sync_pending_message": message,
    "rows_inserted": 0,
    "contracts_processed": 0,
    "contracts_discovered": 0,
    "priority_symbols_count": 0,
    "data_provider_effective": "",
    "intraday_max_ts": None,
    "pending_contracts": 0,
    "lock_skipped": True,
    "lock_owner": "",
    "written_at": datetime.now().isoformat(timespec="seconds"),
}
for p in (status_path, legacy_path):
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except Exception:
        pass
PY
}

cleanup_stale_markers() {
  local sync_cmd_hint="upstox_intraday_sync\\.py|run_upstox_intraday_sync\\.sh"
  # Remove lock file if owner pid is dead.
  if [[ -f "${LOCK_FILE}" ]]; then
    local owner
    owner="$(sed -nE 's/^pid=([0-9]+).*/\1/p' "${LOCK_FILE}" | head -n1 || true)"
    if [[ -n "${owner}" ]] && ! is_pid_alive "${owner}" "${sync_cmd_hint}"; then
      rm -f "${LOCK_FILE}" || true
    fi
  fi

  # Remove pid file if pid is dead.
  if [[ -f "${PID_FILE}" ]]; then
    local runner_pid
    runner_pid="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${runner_pid}" ]] && ! is_pid_alive "${runner_pid}" "${sync_cmd_hint}"; then
      rm -f "${PID_FILE}" || true
    fi
  fi
}

resolve_python() {
  local candidates=(
    "${ROOT_DIR}/venv/bin/python"
  )
  local py
  for py in "${candidates[@]}"; do
    [[ -n "${py}" && -x "${py}" ]] || continue
    if "${py}" - <<'PY' >/dev/null 2>&1
import importlib.util
import sys
mods = ("duckdb", "pandas", "requests", "polars")
sys.exit(0 if all(importlib.util.find_spec(m) for m in mods) else 1)
PY
    then
      printf "%s" "${py}"
      return 0
    fi
  done
  return 1
}

if ! PY_BIN="$(resolve_python)"; then
  echo "Could not find usable Python for intraday sync." >&2
  echo "Tried: ${ROOT_DIR}/venv/bin/python" >&2
  exit 1
fi

# Clear dead/stale lock markers before any guard can short-circuit startup.
cleanup_stale_markers

if ! ensure_reader_isolation; then
  rc=$?
  write_status_skip "SKIPPED_READER_ISOLATION" "Sync start blocked by active DB reader process. Stop live_gateway/streamlit or set ALLOW_DB_READERS_DURING_SYNC=1."
  exit "${rc}"
fi

# Safe-by-default guardrails (can be overridden only when explicitly requested).
SYNC_SAFE_MODE="${UPSTOX_SYNC_SAFE_MODE:-1}"
if [[ "${SYNC_SAFE_MODE}" == "1" ]]; then
  prev=""
  for a in "$@"; do
    case "${a}" in
      --prune-non-priority-intraday|--wipe-options-data|--reset-intraday-state|--confirm-destructive)
        echo "Blocked by safe mode: ${a}" >&2
        echo "Set UPSTOX_SYNC_SAFE_MODE=0 only if you intentionally need destructive operations." >&2
        exit 2
        ;;
      --provider)
        prev="provider"
        ;;
      upstox|openchart|auto)
        if [[ "${prev}" == "provider" && "${a}" != "upstox" ]]; then
          echo "Blocked by safe mode: provider '${a}' is not allowed. Use provider=upstox." >&2
          echo "Set UPSTOX_SYNC_SAFE_MODE=0 to override intentionally." >&2
          exit 2
        fi
        prev=""
        ;;
      *)
        prev=""
        ;;
    esac
  done
fi

# Interactive-safe network timeouts for Upstox historical pulls.
# Override via env when running deep unattended backfills.
export UPSTOX_HISTORICAL_TIMEOUT_SEC="${UPSTOX_HISTORICAL_TIMEOUT_SEC:-6.0}"
export UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC="${UPSTOX_HISTORICAL_HARD_TIMEOUT_SEC:-8.0}"
export UPSTOX_HISTORICAL_MAX_WAIT_SEC="${UPSTOX_HISTORICAL_MAX_WAIT_SEC:-12.0}"
export UPSTOX_HISTORICAL_RETRY_SEC="${UPSTOX_HISTORICAL_RETRY_SEC:-0.6}"
export LIVE_HTTP_TIMEOUT_SEC="${LIVE_HTTP_TIMEOUT_SEC:-6.0}"
# Stability-first defaults for native math/runtime pools.
# These can be overridden per-run when explicit throughput tuning is needed.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
if [[ "${SYNC_SAFE_MODE}" == "1" ]]; then
  export UPSTOX_DUCKDB_THREADS="${UPSTOX_DUCKDB_THREADS:-1}"
  export UPSTOX_SYNC_DUCKDB_UPSERT_MODE="${UPSTOX_SYNC_DUCKDB_UPSERT_MODE:-insert_only}"
  export UPSTOX_DISABLE_INTRADAY_COMPACTION="${UPSTOX_DISABLE_INTRADAY_COMPACTION:-1}"
fi

EXTRA_ARGS=()
# Keep Upstox-only by default.
# Set DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK=0 only when you explicitly want OpenChart fallback.
if [[ "${DISABLE_EMPTY_CHUNK_OPENCHART_FALLBACK:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--disable-empty-chunk-openchart-fallback)
fi

EFFECTIVE_PROVIDER="${PROVIDER:-upstox}"
if [[ "${SYNC_SAFE_MODE}" == "1" ]]; then
  EFFECTIVE_PROVIDER="upstox"
fi

BASE_MAX_CONTRACTS="${MAX_CONTRACTS_PER_RUN:-40}"
AUTO_RETRY_RC="${AUTO_INTRADAY_SYNC_RETRY_RC:-1}"
AUTO_RESTART_RETRIES="${AUTO_INTRADAY_SYNC_RESTART_RETRIES:-1}"
AUTO_COOLDOWN_SEC="${AUTO_INTRADAY_SYNC_COOLDOWN_SEC:-20}"
COOLDOWN_MAX_CONTRACTS="${AUTO_INTRADAY_SYNC_COOLDOWN_MAX_CONTRACTS:-24}"

if ! [[ "${BASE_MAX_CONTRACTS}" =~ ^[0-9]+$ ]]; then
  BASE_MAX_CONTRACTS=40
fi
if ! [[ "${AUTO_RETRY_RC}" =~ ^-?[0-9]+$ ]]; then
  AUTO_RETRY_RC=1
fi
if ! [[ "${AUTO_RESTART_RETRIES}" =~ ^[0-9]+$ ]]; then
  AUTO_RESTART_RETRIES=1
fi
if ! [[ "${AUTO_COOLDOWN_SEC}" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  AUTO_COOLDOWN_SEC=20
fi
if ! [[ "${COOLDOWN_MAX_CONTRACTS}" =~ ^[0-9]+$ ]]; then
  COOLDOWN_MAX_CONTRACTS=24
fi

CMD_BASE=(
  "${PY_BIN}" "${SYNC_SCRIPT}"
  --backfill-days "${BACKFILL_DAYS:-7}"
  --interval "${INTERVAL:-15minute}"
  --days-per-request "${DAYS_PER_REQUEST:-2}"
  --max-future-expiry-days "${MAX_FUTURE_EXPIRY_DAYS:-120}"
  --sleep-sec "${SLEEP_SEC:-0.20}"
  --max-retries "${MAX_RETRIES:-2}"
  --provider "${EFFECTIVE_PROVIDER}"
  --empty-chunk-retry-passes "${EMPTY_CHUNK_RETRY_PASSES:-2}"
  --empty-chunk-widen-days "${EMPTY_CHUNK_WIDEN_DAYS:-1}"
  --stage-cleanup-hours "${STAGE_CLEANUP_HOURS:-8}"
  --compact-recent-days "${COMPACT_RECENT_DAYS:-21}"
  --max-runtime-sec "${MAX_RUNTIME_SEC:-240}"
  --cycles "${CYCLES:-3}"
  --pause-between-cycles "${PAUSE_BETWEEN_CYCLES:-1.0}"
  --status-file "${STATUS_FILE:-${ROOT_DIR}/data/last_sync_status_live.json}"
  --mirror-status-to-legacy
)

if (( ${#EXTRA_ARGS[@]} > 0 )); then
  CMD_BASE+=("${EXTRA_ARGS[@]}")
fi

if (( $# > 0 )); then
  CMD_BASE+=("$@")
fi

run_sync_attempt() {
  local attempt="${1:-1}"
  local max_contracts="${BASE_MAX_CONTRACTS}"
  local mode="normal"
  if (( attempt > 1 )); then
    mode="cooldown"
    if (( COOLDOWN_MAX_CONTRACTS > 0 )) && (( COOLDOWN_MAX_CONTRACTS < max_contracts )); then
      max_contracts="${COOLDOWN_MAX_CONTRACTS}"
    fi
  fi
  if (( max_contracts < 8 )); then
    max_contracts=8
  fi

  local -a cmd=(
    "${CMD_BASE[@]}"
    --max-contracts-per-run "${max_contracts}"
  )
  echo "upstox sync attempt=${attempt} mode=${mode} max_contracts=${max_contracts}" >&2
  set +e
  "${cmd[@]}"
  local rc=$?
  set -e
  return "${rc}"
}

attempt=1
max_attempts=$(( 1 + AUTO_RESTART_RETRIES ))
rc=0
while true; do
  run_sync_attempt "${attempt}"
  rc=$?
  if [[ "${rc}" -eq 0 ]]; then
    break
  fi
  if [[ "${rc}" -eq "${AUTO_RETRY_RC}" ]] && (( attempt < max_attempts )); then
    echo "upstox sync retry scheduled rc=${rc} cooldown_sec=${AUTO_COOLDOWN_SEC} next_attempt=$((attempt + 1))" >&2
    sleep "${AUTO_COOLDOWN_SEC}"
    attempt=$((attempt + 1))
    continue
  fi
  break
done

if [[ "${rc}" -ne 0 ]]; then
  write_status_failure "${rc}"
fi
cleanup_stale_markers
exit "${rc}"
