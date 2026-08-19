#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"

VENV_PY="${ROOT_DIR}/venv/bin/python"
if [[ ! -x "${VENV_PY}" ]]; then
  echo "venv missing or invalid at: ${ROOT_DIR}/venv"
  exit 1
fi

BOOTSTRAP_PID_FILE="${LOG_DIR}/shadow_startup_bootstrap.pid"
BOOTSTRAP_LOG_FILE="${LOG_DIR}/shadow_startup_bootstrap.out"
BOOTSTRAP_STATE_FILE="${LOG_DIR}/shadow_startup_bootstrap_state.json"
FORCE_RESTART="${FORCE_RESTART:-0}"

if [[ "${FORCE_RESTART}" == "1" ]]; then
  if [[ -f "${BOOTSTRAP_PID_FILE}" ]]; then
    _pid="$(cat "${BOOTSTRAP_PID_FILE}" 2>/dev/null || true)"
    if [[ -n "${_pid}" ]]; then
      kill "${_pid}" >/dev/null 2>&1 || true
      sleep 1
      kill -9 "${_pid}" >/dev/null 2>&1 || true
    fi
    rm -f "${BOOTSTRAP_PID_FILE}"
  fi
fi

"${VENV_PY}" - <<'PY' "${BOOTSTRAP_STATE_FILE}" "${LIVE_PANEL_AUTH_USER:-}" "${LIVE_PANEL_AUTH_PASSWORD:-}"
from pathlib import Path
import json
import sys
from datetime import datetime
path = Path(sys.argv[1])
auth_enabled = bool(str(sys.argv[2]).strip() and str(sys.argv[3]).strip())
payload = {
    "status": "starting",
    "phase": "bootstrap_init",
    "message": "Preparing startup workflow",
    "progress_pct": 1.0,
    "started_at": datetime.now().astimezone().isoformat(),
    "updated_at": datetime.now().astimezone().isoformat(),
    "steps": [
        {"id": "gateway", "label": "Gateway", "status": "pending", "detail": "Waiting for API"},
        {"id": "readiness", "label": "Runtime Checks", "status": "pending", "detail": "Not started"},
        {"id": "data", "label": "Missing Data", "status": "pending", "detail": "Not inspected"},
        {"id": "shadow", "label": "Shadow Launch", "status": "pending", "detail": "Not started"},
    ],
    "auth_enabled": auth_enabled,
}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")
PY

env \
  FORCE_RESTART="${FORCE_RESTART}" \
  SHADOW_DEFER_START_UNTIL_BOOTSTRAP=1 \
  /bin/bash "${ROOT_DIR}/run_live_shadow_mode.sh"

nohup env \
  HOST="${HOST:-127.0.0.1}" \
  PORT="${PORT:-8900}" \
  LIVE_GATEWAY_API_BASE="${LIVE_GATEWAY_API_BASE:-http://${HOST:-127.0.0.1}:${PORT:-8900}}" \
  LIVE_PANEL_AUTH_USER="${LIVE_PANEL_AUTH_USER:-}" \
  LIVE_PANEL_AUTH_PASSWORD="${LIVE_PANEL_AUTH_PASSWORD:-}" \
  BOOTSTRAP_AUTO_DOWNLOAD_MISSING="${BOOTSTRAP_AUTO_DOWNLOAD_MISSING:-1}" \
  BOOTSTRAP_AUTO_REPAIR_EOD="${BOOTSTRAP_AUTO_REPAIR_EOD:-1}" \
  BOOTSTRAP_WAIT_API_SEC="${BOOTSTRAP_WAIT_API_SEC:-90}" \
  FORCE_RESTART=0 \
  "${VENV_PY}" "${ROOT_DIR}/shadow_startup_bootstrap.py" > "${BOOTSTRAP_LOG_FILE}" 2>&1 &

echo "$!" > "${BOOTSTRAP_PID_FILE}"

echo
echo "Shadow bootstrap mode started."
echo "Bootstrap PID: $(cat "${BOOTSTRAP_PID_FILE}")"
echo "Bootstrap state: ${BOOTSTRAP_STATE_FILE}"
echo "Bootstrap log: ${BOOTSTRAP_LOG_FILE}"
echo "Open: http://${HOST:-127.0.0.1}:${PORT:-8900}"
if [[ -n "${LIVE_PANEL_AUTH_USER:-}" && -n "${LIVE_PANEL_AUTH_PASSWORD:-}" ]]; then
  echo "Auth: browser will ask for Basic Auth credentials."
fi
