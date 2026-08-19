#!/usr/bin/env python3
"""
Track Dhan multi-interval sync status from latest JSON reports.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DUAL_LATEST = LOGS_DIR / "dhan_dual_interval_sync_latest.json"
BACKFILL_LATEST = LOGS_DIR / "dhan_intraday_backfill_latest.json"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists():
            return {}
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _find_running() -> List[str]:
    try:
        ps = subprocess.run(
            ["ps", "aux"],
            check=False,
            capture_output=True,
            text=True,
        )
        out = str(ps.stdout or "")
    except Exception:
        return []

    lines = []
    for ln in out.splitlines():
        low = ln.lower()
        if ("dhan_dual_interval_sync.py" in low) or ("dhan_intraday_backfill.py" in low):
            if "track_dhan_dual_interval_sync.py" in low:
                continue
            lines.append(ln.strip())
    return lines


def _print_snapshot() -> None:
    running = _find_running()
    dual = _safe_json(DUAL_LATEST)
    backfill = _safe_json(BACKFILL_LATEST)

    print("=" * 68)
    print(f"Dhan Sync Tracker @ {_now()}")
    print("=" * 68)

    if running:
        print("Process: RUNNING")
        for ln in running[:4]:
            print(f"  {ln}")
    else:
        print("Process: NOT RUNNING")

    if dual:
        args = dict(dual.get("args") or {})
        res = dict(dual.get("result") or {})
        print("-" * 68)
        print(
            "Dual latest: "
            f"mode={args.get('sync_mode')} "
            f"intervals={args.get('intervals_requested')} "
            f"rows_total={res.get('rows_upserted_total')} "
            f"ok={res.get('overall_ok')}"
        )
        for r in list(dual.get("interval_runs") or []):
            iv = r.get("interval_min")
            ok = bool(r.get("ok"))
            rows = int(r.get("rows_upserted", 0) or 0)
            tag = str(r.get("source_tag") or "")
            print(f"  interval={iv}m ok={ok} rows={rows} tag={tag}")
    else:
        print("Dual latest: not found")

    if backfill:
        bf_res = dict(backfill.get("result") or {})
        bf_args = dict(backfill.get("args") or {})
        print("-" * 68)
        print(
            "Backfill latest: "
            f"interval={bf_args.get('interval')} "
            f"rows={bf_res.get('rows_upserted')} "
            f"calls={bf_res.get('api_calls')} "
            f"errors={bf_res.get('error_calls')} "
            f"rl={bf_res.get('rate_limited_retries')}"
        )
        print(
            "  source_tag="
            f"{bf_args.get('source_tag')} "
            f"client={((backfill.get('profile') or {}).get('dhanClientId'))}"
        )
    else:
        print("Backfill latest: not found")


def main() -> int:
    ap = argparse.ArgumentParser(description="Track Dhan dual-interval sync status.")
    ap.add_argument("--watch", action="store_true", help="Refresh continuously.")
    ap.add_argument("--interval-sec", type=float, default=5.0, help="Watch refresh seconds.")
    args = ap.parse_args()

    if not bool(args.watch):
        _print_snapshot()
        return 0

    sleep_sec = max(1.0, float(args.interval_sec))
    while True:
        _print_snapshot()
        time.sleep(sleep_sec)


if __name__ == "__main__":
    raise SystemExit(main())
