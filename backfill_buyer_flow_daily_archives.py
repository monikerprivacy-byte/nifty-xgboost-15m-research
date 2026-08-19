#!/usr/bin/env python3
"""
Backfill missing buyer-flow daily archive files from snapshot history.

Goal:
- give historical stock observer replays archive-backed buyer-flow parity
- preserve the existing latest file unless explicitly copied for the same session
- stay read-only with respect to live runtime processes
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import live_gateway as live_gateway_module
from live_gateway import LiveGateway

from analyze_stock_gap_hit_density_regimes import ARTIFACTS_DIR, DEFAULT_SNAPSHOT_PATHS, LOGS_DIR, _normalize_paths, _now_ist
from analyze_stock_intent_gap_long_horizon import _wanted_dates


ROOT = Path(__file__).resolve().parent
LATEST_PATH = ROOT / "logs" / "buyer_flow_daily_latest.json"
MARKET_TZ = ZoneInfo("Asia/Kolkata")


class BuyerFlowBackfillGateway(LiveGateway):
    def __init__(self) -> None:
        self.state = {"errors": deque(maxlen=256)}
        self._buyer_flow_daily_state: Dict[str, Any] = {}
        self._buyer_flow_price_history: Dict[str, deque] = {}
        self._buyer_flow_last_signature: Dict[str, str] = {}
        self._buyer_flow_sell_pressure_state: Dict[str, Dict[str, float]] = {}

    def _market_now_local(self, now_dt: Optional[datetime] = None) -> datetime:
        if now_dt is not None:
            if now_dt.tzinfo is None:
                return now_dt.replace(tzinfo=MARKET_TZ)
            return now_dt.astimezone(MARKET_TZ)
        return datetime.now(tz=MARKET_TZ)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill missing buyer-flow daily archives from snapshot history.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument("--dates", default="", help="Optional comma-separated session dates to backfill.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing archive files.")
    return parser.parse_args()


def _read_latest_payload() -> Dict[str, Any]:
    if not LATEST_PATH.exists():
        return {}
    try:
        payload = json.loads(LATEST_PATH.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    if isinstance(payload, dict):
        payload["_resolved_path"] = str(LATEST_PATH.resolve())
        return payload
    return {}


def _collect_records(snapshot_paths: List[Path], session_date: str) -> List[Tuple[datetime, Dict[str, Any]]]:
    records: List[Tuple[datetime, Dict[str, Any]]] = []
    for path in snapshot_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                txt = str(line or "").strip()
                if not txt:
                    continue
                try:
                    rec = json.loads(txt)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                ts_iso = str(rec.get("ts_iso", "") or "").strip()
                if not ts_iso.startswith(session_date):
                    continue
                side = str(rec.get("side") or rec.get("option_type") or "").strip().upper()
                if side not in {"CE", "PE"}:
                    continue
                ts_dt = live_gateway_module.LiveGateway._parse_iso_dt(rec.get("ts_iso"))
                if ts_dt is None:
                    continue
                records.append((ts_dt, rec))
    records.sort(
        key=lambda item: (
            item[0],
            str((item[1] or {}).get("symbol", "") or ""),
            str((item[1] or {}).get("side") or (item[1] or {}).get("option_type") or ""),
            str((item[1] or {}).get("selected_contract_key", "") or ""),
        )
    )
    return records


def _rebuild_state(snapshot_paths: List[Path], session_date: str) -> Tuple[Optional[Dict[str, Any]], int, List[str]]:
    gateway = BuyerFlowBackfillGateway()
    records = _collect_records(snapshot_paths, session_date)
    if not records:
        return None, 0, []

    gateway._buyer_flow_daily_state = gateway._buyer_flow_empty_state(
        session_date=session_date,
        reason="ARCHIVE_BACKFILL_FROM_SNAPSHOTS",
    )
    gateway._buyer_flow_price_history.clear()
    gateway._buyer_flow_last_signature.clear()
    gateway._buyer_flow_sell_pressure_state.clear()

    for ts_dt, rec in records:
        ts_num = gateway._to_float(rec.get("ts"))
        now_ts = float(ts_num) if ts_num is not None else float(ts_dt.timestamp())
        gateway._update_buyer_flow_daily_from_snapshot_record(rec, now_ts=now_ts)

    rebuilt = gateway._normalize_buyer_flow_state(
        gateway._buyer_flow_daily_state,
        session_date=session_date,
        reason="ARCHIVE_BACKFILL_FROM_SNAPSHOTS",
    )
    if not gateway._buyer_flow_state_has_activity(rebuilt):
        return None, len(records), list(gateway.state.get("errors") or [])
    return rebuilt, len(records), list(gateway.state.get("errors") or [])


def _archive_path_for(session_date: str) -> Path:
    return ROOT / "logs" / f"buyer_flow_daily_{str(session_date).replace('-', '')}.json"


def _markdown(summary: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Buyer Flow Daily Archive Backfill")
    lines.append("")
    lines.append(f"- Generated: `{summary.get('generated_at')}`")
    lines.append(f"- Snapshot paths: `{', '.join(summary.get('snapshot_paths') or [])}`")
    latest = summary.get("latest_payload") or {}
    lines.append(
        f"- Latest source: `session={latest.get('session_date')}` `path={latest.get('_resolved_path')}`"
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    for row in summary.get("results") or []:
        lines.append(
            f"- `{row.get('session_date')}`: status=`{row.get('status')}` source=`{row.get('source')}` "
            f"records=`{row.get('records')}` archive=`{row.get('archive_path')}`"
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_backfill(snapshot_paths: List[Path], dates: List[str], overwrite: bool) -> Dict[str, Any]:
    latest_payload = _read_latest_payload()
    results: List[Dict[str, Any]] = []

    for session_date in dates:
        archive_path = _archive_path_for(session_date)
        if archive_path.exists() and not overwrite:
            results.append(
                {
                    "session_date": session_date,
                    "status": "skipped_existing",
                    "source": "archive_present",
                    "records": 0,
                    "archive_path": str(archive_path.resolve()),
                }
            )
            continue

        payload_to_write: Optional[Dict[str, Any]] = None
        source = ""
        records = 0
        errors: List[str] = []

        if str(latest_payload.get("session_date") or "") == session_date:
            payload_to_write = {k: v for k, v in latest_payload.items() if not str(k).startswith("_")}
            source = "latest_copy"
        else:
            payload_to_write, records, errors = _rebuild_state(snapshot_paths, session_date)
            source = "rebuilt_from_snapshots"

        if not isinstance(payload_to_write, dict):
            results.append(
                {
                    "session_date": session_date,
                    "status": "no_activity",
                    "source": source or "missing",
                    "records": records,
                    "archive_path": str(archive_path.resolve()),
                    "errors": errors,
                }
            )
            continue

        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_path.write_text(json.dumps(payload_to_write, indent=2, ensure_ascii=True), encoding="utf-8")
        results.append(
            {
                "session_date": session_date,
                "status": "created" if not archive_path.exists() or overwrite else "created",
                "source": source,
                "records": records,
                "archive_path": str(archive_path.resolve()),
                "errors": errors,
            }
        )

    return {
        "generated_at": _now_ist().isoformat(),
        "snapshot_paths": [str(path.resolve()) for path in snapshot_paths if path.exists()],
        "dates": dates,
        "latest_payload": latest_payload,
        "results": results,
    }


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    include_dates = [str(x).strip() for x in str(args.dates or "").split(",") if str(x).strip()]
    dates = include_dates or _wanted_dates(snapshot_paths, [], "", "")
    summary = run_backfill(snapshot_paths, dates, bool(args.overwrite))

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"buyer_flow_daily_backfill_{stamp}.json"
    md_path = LOGS_DIR / f"buyer_flow_daily_backfill_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "buyer_flow_daily_backfill_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    md_path.write_text(_markdown(summary), encoding="utf-8")
    latest_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
