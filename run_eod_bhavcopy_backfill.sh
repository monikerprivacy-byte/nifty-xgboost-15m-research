#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="${ROOT_DIR}/venv/bin/python"

if [[ ! -x "${PY_BIN}" ]]; then
  echo "Missing Python at ${PY_BIN}" >&2
  exit 1
fi

if [[ "${ALLOW_DB_READERS_DURING_EOD:-0}" != "1" ]]; then
  ps_out="$(ps -ax -o pid=,command= 2>/dev/null || true)"
  conflicts="$(printf "%s\n" "${ps_out}" | awk '
    BEGIN {IGNORECASE=1}
    /upstox_intraday_sync\.py|run_upstox_intraday_sync\.sh|uvicorn live_gateway:app|run_live_gateway\.sh|streamlit run app\.py/ {print}
  ')"
  if [[ -n "${conflicts}" ]]; then
    echo "Refusing EOD backfill while other DB readers/writers are active." >&2
    echo "Stop sync/live gateway/streamlit, or set ALLOW_DB_READERS_DURING_EOD=1 to override." >&2
    echo "${conflicts}" >&2
    exit 2
  fi
fi

START_DATE="${1:-2025-10-29}"
END_DATE="${2:-$(date +%F)}"
SANITIZE_PROFILE="${SANITIZE_PROFILE:-relaxed_backfill}"
export DB_SAFE_INSERT_MODE="${DB_SAFE_INSERT_MODE:-1}"
export DUCKDB_RW_THREADS="${DUCKDB_RW_THREADS:-1}"
export DB_SAFE_INSERT_CHUNK_ROWS="${DB_SAFE_INSERT_CHUNK_ROWS:-300}"
export DB_SKIP_SCOPE_PURGE="${DB_SKIP_SCOPE_PURGE:-1}"
export DB_SAFE_APPEND_ONLY="${DB_SAFE_APPEND_ONLY:-1}"

exec "${PY_BIN}" - <<'PY' "${ROOT_DIR}" "${START_DATE}" "${END_DATE}" "${SANITIZE_PROFILE}"
import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

root_dir = Path(sys.argv[1]).resolve()
start_str = str(sys.argv[2]).strip()
end_str = str(sys.argv[3]).strip()
sanitize_profile = str(sys.argv[4]).strip() or "relaxed_backfill"

sys.path.insert(0, str(root_dir))

from auto_bhavcopy_updater import NSEBhavcopyDownloader


def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


start = parse_date(start_str)
end = parse_date(end_str)
if end < start:
    raise SystemExit(f"Invalid range: end_date {end_str} is before start_date {start_str}")

print("=" * 72)
print("NSE BHAVCOPY RANGE BACKFILL")
print("=" * 72)
print(f"Root: {root_dir}")
print(f"Range: {start.date()} -> {end.date()}")
print(f"Sanitize profile: {sanitize_profile}")
print(f"DB_SAFE_INSERT_MODE: {os.getenv('DB_SAFE_INSERT_MODE', '')}")
print(f"DUCKDB_RW_THREADS: {os.getenv('DUCKDB_RW_THREADS', '')}")
print(f"DB_SAFE_INSERT_CHUNK_ROWS: {os.getenv('DB_SAFE_INSERT_CHUNK_ROWS', '')}")
print(f"DB_SKIP_SCOPE_PURGE: {os.getenv('DB_SKIP_SCOPE_PURGE', '')}")
print(f"DB_SAFE_APPEND_ONLY: {os.getenv('DB_SAFE_APPEND_ONLY', '')}")
print()

updater = NSEBhavcopyDownloader(sanitize_profile=sanitize_profile)

total_days = 0
weekend_days = 0
attempted = 0
success = 0
failed = 0
rows_accepted = 0
failures = []

cur = start
while cur <= end:
    total_days += 1
    if cur.weekday() >= 5:
        weekend_days += 1
        cur += timedelta(days=1)
        continue

    attempted += 1
    print(f"\n[{attempted}] {cur.strftime('%Y-%m-%d (%A)')}")
    result = updater.update_date(cur)
    if bool(result.get("success", False)):
        success += 1
        accepted = int(result.get("rows_accepted", 0) or 0)
        rows_accepted += accepted
        print(f"  OK rows_accepted={accepted}")
    else:
        failed += 1
        err = str(result.get("error", "") or result.get("detail", "") or "unknown_error")
        failures.append((cur.strftime("%Y-%m-%d"), err))
        print(f"  FAIL error={err}")

    cur += timedelta(days=1)

print("\n" + "=" * 72)
print("SUMMARY")
print("=" * 72)
print(f"Calendar days scanned: {total_days}")
print(f"Weekend days skipped: {weekend_days}")
print(f"Trading days attempted: {attempted}")
print(f"Successful days: {success}")
print(f"Failed days: {failed}")
print(f"Total rows accepted: {rows_accepted:,}")

if failures:
    print("\nFailed dates (first 20):")
    for d, e in failures[:20]:
        print(f"  - {d}: {e}")

print("\nDone.")
PY
