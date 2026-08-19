#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

SRC_DB="${SRC_DB:-${ROOT_DIR}/data/nifty_options_master.duckdb}"
DST_DIR="${DST_DIR:-${ROOT_DIR}/data/shadow_db_runtime}"
DST_DB="${DST_DB:-${DST_DIR}/nifty_options_master.shadow.duckdb}"
WATCH_SEC="${WATCH_SEC:-180}"
ONCE="${ONCE:-0}"
SHADOW_PID_FILE="${SHADOW_PID_FILE:-${ROOT_DIR}/logs/shadow_intraday_index_15m_daemon.pid}"
STATE_FILE="${STATE_FILE:-${DST_DIR}/_snapshot_state.json}"

src_wal="${SRC_DB}.wal"
dst_wal="${DST_DB}.wal"

shadow_alive() {
  [[ -f "${SHADOW_PID_FILE}" ]] || return 1
  local pid
  pid="$(cat "${SHADOW_PID_FILE}" 2>/dev/null || true)"
  [[ -n "${pid}" ]] || return 1
  kill -0 "${pid}" >/dev/null 2>&1
}

write_state() {
  local status="$1"
  local copied_at="$2"
  local db_size="$3"
  mkdir -p "${DST_DIR}"
  printf '{\n  "status": "%s",\n  "copied_at": "%s",\n  "src_db": "%s",\n  "dst_db": "%s",\n  "db_size_bytes": %s,\n  "watch_sec": %s\n}\n' \
    "${status}" "${copied_at}" "${SRC_DB}" "${DST_DB}" "${db_size}" "${WATCH_SEC}" > "${STATE_FILE}"
}

copy_snapshot() {
  [[ -f "${SRC_DB}" ]] || {
    echo "Missing source DB: ${SRC_DB}" >&2
    return 1
  }
  mkdir -p "${DST_DIR}"
  local tmp_db="${DST_DB}.tmp.$$"
  local copied_at
  copied_at="$(date '+%Y-%m-%dT%H:%M:%S%z')"
  cp -f "${SRC_DB}" "${tmp_db}"
  if [[ -f "${src_wal}" ]]; then
    cp -f "${src_wal}" "${tmp_db}.wal"
  else
    rm -f "${tmp_db}.wal"
  fi
  mv -f "${tmp_db}" "${DST_DB}"
  if [[ -f "${tmp_db}.wal" ]]; then
    mv -f "${tmp_db}.wal" "${dst_wal}"
  else
    rm -f "${dst_wal}"
  fi
  local db_size
  db_size="$(stat -f '%z' "${DST_DB}" 2>/dev/null || echo 0)"
  write_state "ok" "${copied_at}" "${db_size}"
  echo "shadow-db-snapshot refreshed at ${copied_at} -> ${DST_DB}"
}

if [[ "${ONCE}" == "1" ]]; then
  copy_snapshot
  exit 0
fi

while true; do
  if ! shadow_alive; then
    write_state "stopped" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "0"
    exit 0
  fi
  if ! copy_snapshot; then
    write_state "error" "$(date '+%Y-%m-%dT%H:%M:%S%z')" "0"
  fi
  sleep "${WATCH_SEC}" || exit 0
done
