#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

STAMP="$(date +"%Y%m%d_%H%M%S")"
LOG_DIR="${ROOT_DIR}/logs"
BACKUP_DIR="${ROOT_DIR}/.codex_backup/morning_live_sop_${STAMP}"
LOG_PATH="${LOG_DIR}/morning_live_sop_${STAMP}.log"

mkdir -p "${LOG_DIR}" "${BACKUP_DIR}"

log() {
  printf '%s\n' "$*" | tee -a "${LOG_PATH}"
}

run_and_log() {
  "$@" 2>&1 | tee -a "${LOG_PATH}"
  return "${PIPESTATUS[0]}"
}

calc_previous_trading_day() {
  python3 - <<'PY'
from datetime import date, timedelta

from settings import NSE_HOLIDAYS

holidays = {str(d).strip() for d in (NSE_HOLIDAYS or []) if str(d).strip()}
cursor = date.today() - timedelta(days=1)
while cursor.weekday() >= 5 or cursor.isoformat() in holidays:
    cursor -= timedelta(days=1)
print(cursor.isoformat())
PY
}

VERIFY_DATE="${VERIFY_DATE:-$(calc_previous_trading_day)}"
SHADOW_SYMBOLS="${SHADOW_SYMBOLS:-NIFTY,BANKNIFTY,SENSEX}"
SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE:-1}"
RUN_DRYRUN_STRESS="${RUN_DRYRUN_STRESS:-1}"
RUN_RESTART="${RUN_RESTART:-1}"
RUN_INITIAL_SANITY="${RUN_INITIAL_SANITY:-1}"

log "MORNING_LIVE_SOP"
log "stamp: ${STAMP}"
log "verify_date: ${VERIFY_DATE}"
log "shadow_symbols: ${SHADOW_SYMBOLS}"
log "log_path: ${LOG_PATH}"
log ""

log "[backup] capturing current runtime files"
cp data/live_gateway_config.json "${BACKUP_DIR}/live_gateway_config.json"
if [[ -f data/shadow_runtime_v21.json ]]; then
  cp data/shadow_runtime_v21.json "${BACKUP_DIR}/shadow_runtime_v21.json"
fi
if [[ -f models/ultra_hybrid_shadow/ultra_hybrid_manifest_shadow.json ]]; then
  cp models/ultra_hybrid_shadow/ultra_hybrid_manifest_shadow.json "${BACKUP_DIR}/ultra_hybrid_manifest_shadow.json"
fi

log ""
log "[1/4] verify previous-session multiframe data"
CHECK_ARGS=(./venv/bin/python check_recent_multiframe_backfill.py --start-date "${VERIFY_DATE}" --end-date "${VERIFY_DATE}")
if [[ "${RUN_RESTART}" == "1" ]]; then
  CHECK_ARGS+=(--allow-primary-lock-fallback)
fi
run_and_log "${CHECK_ARGS[@]}"

if [[ "${RUN_DRYRUN_STRESS}" == "1" ]]; then
  log ""
  log "[2/4] dry-run stress"
  run_and_log ./run_trading_pipeline_dryrun_stress.sh
else
  log ""
  log "[2/4] dry-run stress skipped"
fi

if [[ "${RUN_RESTART}" == "1" ]]; then
  log ""
  log "[3/4] clean shadow restart"
  run_and_log /bin/bash ./stop_live_shadow_mode.sh
  run_and_log env \
    FORCE_RESTART=1 \
    SHADOW_SYMBOLS="${SHADOW_SYMBOLS}" \
    SHADOW_PAPER_AUTOTRADE="${SHADOW_PAPER_AUTOTRADE}" \
    /bin/bash ./run_live_shadow_mode_safe.sh
else
  log ""
  log "[3/4] clean shadow restart skipped"
fi

if [[ "${RUN_INITIAL_SANITY}" == "1" ]]; then
  log ""
  log "[4/4] immediate sanity"
  run_and_log ./run_live_ops_sanity.sh
else
  log ""
  log "[4/4] immediate sanity skipped"
fi

log ""
log "MORNING_LIVE_SOP_COMPLETE"
log "backup_dir: ${BACKUP_DIR}"
log "log_path: ${LOG_PATH}"
log "next_live_check: rerun ./run_live_ops_sanity.sh after first 5-10 live minutes"
