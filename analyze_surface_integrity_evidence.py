#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List
from zoneinfo import ZoneInfo

from utils.live_dump_reader import load_session_rows


ROOT = Path(__file__).resolve().parent
IST = ZoneInfo("Asia/Kolkata")
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_PANEL_CAPTURE = ROOT / "logs" / "live_panel_error_capture_latest.json"
DEFAULT_LIVE_HEALTH = ROOT / "logs" / "live_health.json"
DEFAULT_ROLLUP_STATE = ROOT / "data" / "live_snapshot_parquet" / "_rollup_state.json"
DEFAULT_DATA_FEED_DIR = ROOT / "data" / "data feed"

CRITICAL_EXPORT_FIELDS = (
    "current_price",
    "contract_current_price",
    "selected_side",
    "trade",
    "block_reason",
    "switch_reason",
    "same_contract_refresh_count",
)


def _safe_float(raw: Any) -> float | None:
    try:
        if raw is None:
            return None
        return float(raw)
    except Exception:
        return None


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _epoch_to_ist_iso(raw: Any) -> str:
    value = _safe_float(raw)
    if value is None:
        return ""
    return datetime.fromtimestamp(value, tz=IST).isoformat()


def _ist_date_from_epoch(raw: Any) -> str:
    iso = _epoch_to_ist_iso(raw)
    return iso[:10] if iso else ""


def _summarize_missing(counter: Counter[str], total_rows: int) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for field in CRITICAL_EXPORT_FIELDS:
        missing = int(counter.get(field, 0))
        out[field] = {
            "missing_rows": missing,
            "missing_pct": round((float(missing) / float(max(1, total_rows))) * 100.0, 2),
        }
    return out


def _iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def analyze_live_snapshot_export(path: Path, target_date: str) -> Dict[str, Any]:
    total_rows = 0
    missing = Counter()
    latest_ts_iso = ""
    latest_symbols: set[str] = set()
    for row in _iter_jsonl(path):
        ts_iso = str(row.get("ts_iso") or "").strip()
        if not ts_iso.startswith(f"{target_date}T"):
            continue
        total_rows += 1
        latest_ts_iso = ts_iso
        symbol = str(row.get("symbol") or "").strip().upper()
        if symbol:
            latest_symbols.add(symbol)
        for field in CRITICAL_EXPORT_FIELDS:
            if row.get(field) is None:
                missing[field] += 1
    return {
        "path": str(path),
        "target_date": target_date,
        "row_count": total_rows,
        "latest_ts_iso": latest_ts_iso,
        "latest_symbol_count": len(latest_symbols),
        "critical_field_missing": _summarize_missing(missing, total_rows),
    }


def analyze_live_dump_export(target_date: str, explicit_input: Path | None = None) -> Dict[str, Any]:
    source, rows = load_session_rows(target_date, explicit_input=explicit_input, root=ROOT)
    total_rows = 0
    missing = Counter()
    latest_ts_ist = ""
    latest_symbols: set[str] = set()
    for row in rows:
        if _ist_date_from_epoch(row.get("ts")) != target_date and str(row.get("ts_iso") or "")[:10] != target_date:
            continue
        total_rows += 1
        latest_ts_ist = _epoch_to_ist_iso(row.get("ts"))
        symbol = str(row.get("symbol") or "").strip().upper()
        if symbol:
            latest_symbols.add(symbol)
        for field in CRITICAL_EXPORT_FIELDS:
            if row.get(field) is None:
                missing[field] += 1
    return {
        "path": source.path,
        "source_kind": source.kind,
        "auto_resolved": bool(source.auto_resolved),
        "target_date": target_date,
        "row_count": total_rows,
        "latest_ts_ist": latest_ts_ist,
        "latest_symbol_count": len(latest_symbols),
        "critical_field_missing": _summarize_missing(missing, total_rows),
    }


def analyze_live_health(path: Path, panel_capture_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return out
    raw = _load_json(path)
    top_level_probe_fields = [
        "generated_at",
        "quote_capture_live",
        "stale_symbols_count",
        "errors_count",
        "live_underlying_fresh_rows",
        "live_contract_fresh_rows",
        "quote_max_age_sec",
        "signal_max_age_sec",
    ]
    out["top_level_null_fields"] = [field for field in top_level_probe_fields if raw.get(field) is None]
    out["intraday_max_ts"] = raw.get("intraday_max_ts")
    out["market_open_now"] = raw.get("market_open_now")

    if panel_capture_path.exists():
        capture = _load_json(panel_capture_path)
        latest = capture.get("latest") or {}
        live_health = latest.get("live_health") or {}
        api_state = latest.get("api_state_compact") or {}
        market = api_state.get("market") or {}
        market_samples: Dict[str, Dict[str, Any]] = {}
        for symbol in ("NIFTY", "BANKNIFTY", "RELIANCE", "KOTAKBANK"):
            row = market.get(symbol)
            if isinstance(row, dict):
                market_samples[symbol] = {
                    "current_price": row.get("current_price"),
                    "switch_reason": row.get("switch_reason"),
                    "same_contract_refresh_count": row.get("same_contract_refresh_count"),
                    "signal_age_sec": row.get("signal_age_sec"),
                    "signal_origin_age_sec": row.get("signal_origin_age_sec"),
                }
        out["panel_capture_latest_live_health"] = {
            "checked_at": live_health.get("checked_at"),
            "intraday_max_ts": live_health.get("intraday_max_ts"),
            "intraday_data_age_sec": live_health.get("intraday_data_age_sec"),
            "lag_detected": live_health.get("lag_detected"),
            "lagging_symbol_count": live_health.get("lagging_symbol_count"),
            "feed_quality_poor_count": live_health.get("feed_quality_poor_count"),
            "feed_quality_avg_penalty_pct": live_health.get("feed_quality_avg_penalty_pct"),
        }
        out["panel_capture_market_samples"] = market_samples
        events = capture.get("events") or []
        timeout_count = 0
        last_timeout_ts = ""
        for event in events:
            message = str((event or {}).get("message") or "")
            if "TimeoutError" in message:
                timeout_count += 1
                last_timeout_ts = str(event.get("ts") or "")
        out["panel_capture_timeout_events"] = {
            "count": timeout_count,
            "last_timeout_ts": last_timeout_ts,
        }
    return out


def analyze_rollup_state(path: Path, target_date: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"path": str(path), "exists": path.exists(), "target_date": target_date}
    if not path.exists():
        return out
    raw = _load_json(path)
    out["written_at"] = raw.get("written_at")
    out["rows_input"] = raw.get("rows_input")
    out["rows_clean"] = raw.get("rows_clean")
    intervals = raw.get("intervals") or {}
    interval_summary: Dict[str, Any] = {}
    dates_present: set[str] = set()
    for name, meta in intervals.items():
        files = list(meta.get("files") or [])
        interval_dates = sorted(
            {
                str(Path(file_path).name).replace("date=", "").replace(".parquet", "")
                for file_path in files
                if "date=" in str(file_path)
            }
        )
        dates_present.update(interval_dates)
        interval_summary[name] = {
            "rows": meta.get("rows"),
            "dates": interval_dates,
        }
    out["intervals"] = interval_summary
    out["target_date_present"] = target_date in dates_present
    return out


def analyze_data_feed_mirrors(data_feed_dir: Path, target_date: str) -> Dict[str, Any]:
    mirrors: List[Dict[str, Any]] = []
    for path in sorted(data_feed_dir.glob("live_intraday_snapshots*.jsonl")):
        last_ts_ist = ""
        row_count = 0
        for row in _iter_jsonl(path):
            row_count += 1
            last_ts_ist = _epoch_to_ist_iso(row.get("ts"))
        mirrors.append(
            {
                "path": str(path),
                "row_count": row_count,
                "mtime": datetime.fromtimestamp(path.stat().st_mtime, tz=IST).isoformat(),
                "latest_ts_ist": last_ts_ist,
                "latest_date": last_ts_ist[:10] if last_ts_ist else "",
                "matches_target_date": bool(last_ts_ist.startswith(target_date)),
            }
        )
    return {"target_date": target_date, "mirrors": mirrors}


def build_report(target_date: str) -> Dict[str, Any]:
    return {
        "date": target_date,
        "generated_at": datetime.now(tz=IST).isoformat(),
        "live_snapshot_export": analyze_live_snapshot_export(DEFAULT_SNAPSHOTS, target_date),
        "live_dump_export": analyze_live_dump_export(target_date),
        "live_health_surface": analyze_live_health(DEFAULT_LIVE_HEALTH, DEFAULT_PANEL_CAPTURE),
        "rollup_state": analyze_rollup_state(DEFAULT_ROLLUP_STATE, target_date),
        "data_feed_mirrors": analyze_data_feed_mirrors(DEFAULT_DATA_FEED_DIR, target_date),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize March session export and mirror integrity issues.")
    parser.add_argument("--date", required=True, help="Trading date in YYYY-MM-DD format")
    parser.add_argument("--output", default="", help="Optional output JSON path")
    args = parser.parse_args()

    report = build_report(str(args.date))
    rendered = json.dumps(report, indent=2)
    if args.output:
        out = Path(str(args.output)).expanduser().resolve()
        out.write_text(rendered + "\n", encoding="utf-8")
        print(out)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
