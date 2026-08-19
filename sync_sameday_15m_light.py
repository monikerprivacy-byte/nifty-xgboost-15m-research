#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date, datetime, time as dtime
from pathlib import Path
from typing import Any, Dict, List

from upstox_intraday_sync import sync_upstox_intraday_15m

ROOT = Path(__file__).resolve().parent
STATUS_PATH = ROOT / "data" / "last_sameday_light_sync_status.json"
DEFAULT_SYMBOLS = ["NIFTY", "BANKNIFTY"]


def _write_status(payload: Dict[str, Any], status_path: Path) -> None:
    try:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    except Exception:
        pass


def _reader_conflicts() -> List[str]:
    try:
        proc = subprocess.run(
            ["ps", "-ax", "-o", "pid=,command="],
            check=False,
            capture_output=True,
            text=True,
        )
        lines = proc.stdout.splitlines()
    except Exception:
        return []
    hits: List[str] = []
    markers = (
        "uvicorn live_gateway:app",
        "run_live_gateway.sh",
        "streamlit run app.py",
    )
    for line in lines:
        text = line.strip()
        if not text:
            continue
        if any(marker in text for marker in markers):
            hits.append(text)
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Manual-only same-day 15m context sync for NIFTY/BANKNIFTY."
    )
    parser.add_argument(
        "--run-light-sync",
        action="store_true",
        help="Required explicit trigger for the same-day light sync.",
    )
    parser.add_argument(
        "--status-file",
        type=str,
        default=str(STATUS_PATH),
        help=f"Dedicated status JSON path (default: {STATUS_PATH}).",
    )
    args = parser.parse_args()

    status_path = Path(str(args.status_file)).expanduser()
    if not bool(args.run_light_sync):
        payload = {
            "ok": False,
            "light_sync": True,
            "sync_completion_status": "SKIPPED_MISSING_TRIGGER",
            "sync_pending_message": "Refused to run without --run-light-sync.",
            "symbols": DEFAULT_SYMBOLS,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }
        _write_status(payload, status_path)
        print(json.dumps(payload, indent=2, default=str))
        return 2

    conflicts = _reader_conflicts()
    if conflicts:
        payload = {
            "ok": False,
            "light_sync": True,
            "sync_completion_status": "SKIPPED_READER_ISOLATION",
            "sync_pending_message": "Live gateway/Streamlit is active. Stop readers before running same-day light sync.",
            "symbols": DEFAULT_SYMBOLS,
            "reader_conflicts": conflicts,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }
        _write_status(payload, status_path)
        print(json.dumps(payload, indent=2, default=str))
        return 2

    today = date.today()
    session_start = datetime.combine(today, dtime(hour=9, minute=15))
    session_end = datetime.combine(today, dtime(hour=15, minute=30))
    now = datetime.now().replace(second=0, microsecond=0)
    effective_end = min(now, session_end)
    if effective_end <= session_start:
        payload = {
            "ok": False,
            "light_sync": True,
            "sync_completion_status": "SKIPPED_NO_SESSION_WINDOW",
            "sync_pending_message": "Current time is before the same-day 15m session window.",
            "symbols": DEFAULT_SYMBOLS,
            "fetch_start_dt": session_start,
            "fetch_end_dt": effective_end,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }
        _write_status(payload, status_path)
        print(json.dumps(payload, indent=2, default=str))
        return 2

    try:
        result = sync_upstox_intraday_15m(
            backfill_days=1,
            interval="15minute",
            days_per_request=1,
            max_contracts_per_run=24,
            max_future_expiry_days=30,
            sleep_sec=0.05,
            max_retries=1,
            symbols=list(DEFAULT_SYMBOLS),
            mirror_to_options_data=False,
            repair_tail_days=0,
            checkpoint_every_contracts=0,
            empty_chunk_retry_passes=1,
            empty_chunk_widen_days=0,
            empty_chunk_fallback_to_openchart=False,
            stage_cleanup_hours=8,
            compact_recent_days=7,
            max_runtime_sec=240,
            data_provider="upstox",
            live_near_expiry_only=True,
            live_max_expiries_per_symbol=1,
            # Internal selector treats 6 as the current index baseline (~ATM +/-3).
            live_max_strikes_per_side=6,
            adaptive_strike_cap_enabled=False,
            apply_live_contract_filter=True,
            status_path=status_path,
            mirror_status_to_legacy=False,
            min_fetch_dt=session_start,
            max_fetch_dt=effective_end,
        )
    except Exception as exc:
        payload = {
            "ok": False,
            "light_sync": True,
            "sync_completion_status": "ERROR",
            "sync_pending_message": f"Same-day light sync failed: {exc}",
            "symbols": DEFAULT_SYMBOLS,
            "provider_policy": "upstox_only",
            "fetch_start_dt": session_start,
            "fetch_end_dt": effective_end,
            "written_at": datetime.now().isoformat(timespec="seconds"),
        }
        _write_status(payload, status_path)
        print(json.dumps(payload, indent=2, default=str))
        return 1

    result = dict(result or {})
    result["light_sync"] = True
    result["manual_only"] = True
    result["provider_policy"] = "upstox_only"
    result["symbols"] = list(DEFAULT_SYMBOLS)
    result["fetch_start_dt"] = session_start
    result["fetch_end_dt"] = effective_end
    result["market_hours_safe"] = False
    result["notes"] = (
        "Phase A same-day context repair only. Manual trigger, index-only, "
        "same-day 15m, near-expiry, small strike scope."
    )
    _write_status(result, status_path)
    print(json.dumps(result, indent=2, default=str))
    return 0 if bool(result.get("ok", False)) else 1


if __name__ == "__main__":
    sys.exit(main())
