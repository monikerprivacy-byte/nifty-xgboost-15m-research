from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from zoneinfo import ZoneInfo

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "nifty_options_master.duckdb"
DEFAULT_SHADOW_DB = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"
DEFAULT_SNAPSHOTS = ROOT / "data" / "live_intraday_snapshots.jsonl"
DEFAULT_TRADE_LOG = ROOT / "data" / "live_trade_log.jsonl"
IST = ZoneInfo("Asia/Kolkata")
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)


@dataclass(frozen=True)
class CandidateEvent:
    symbol: str
    option_type: str
    expiry_date: str
    strike: float
    entry_dt: datetime
    entry_price: float
    source: str
    block_reason: str
    confidence_pct: float
    is_allowed: bool


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Analyze actual trades and blocked side-allowed opportunities for 1.5x/2.0x ride capture."
    )
    ap.add_argument("--date", required=True, help="Trading session date in YYYY-MM-DD format.")
    ap.add_argument("--symbol", default="NIFTY", help="Symbol to analyze.")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="Primary DuckDB path.")
    ap.add_argument("--shadow-db", default=str(DEFAULT_SHADOW_DB), help="Fallback DuckDB snapshot path.")
    ap.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOTS), help="Live snapshots jsonl path.")
    ap.add_argument("--trade-log", default=str(DEFAULT_TRADE_LOG), help="Live trade log jsonl path.")
    ap.add_argument(
        "--assumed-stop-pct",
        type=float,
        default=2.417247772216797,
        help="Assumed stop percent used to judge whether a 1.5x ride was capturable under current stop logic.",
    )
    ap.add_argument(
        "--json-out",
        default="",
        help="Optional path to write the JSON report.",
    )
    return ap.parse_args()


def _parse_dt(raw: Any) -> Optional[datetime]:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt)
    except Exception:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _floor_15m(dt: datetime) -> datetime:
    return dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)


def _safe_float(raw: Any) -> Optional[float]:
    try:
        val = float(raw)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def _in_session(dt: Optional[datetime], session_date: str) -> bool:
    if dt is None:
        return False
    return (
        dt.date().isoformat() == session_date
        and SESSION_OPEN <= dt.timetz().replace(tzinfo=None) <= SESSION_CLOSE
    )


def _load_contract_map(db_path: Path, session_date: str, symbol: str) -> dict[tuple[str, str, float], list[tuple[datetime, float, float, float]]]:
    con = duckdb.connect(str(db_path), read_only=True)
    rows = con.execute(
        """
        SELECT
          ts,
          option_type,
          CAST(expiry_date AS VARCHAR) AS expiry_date,
          strike,
          high,
          low,
          close
        FROM intraday_options_data
        WHERE date = ? AND symbol = ?
        ORDER BY option_type, expiry_date, strike, ts
        """,
        [session_date, symbol],
    ).fetchall()
    con.close()
    out: dict[tuple[str, str, float], list[tuple[datetime, float, float, float]]] = defaultdict(list)
    for ts, option_type, expiry_date, strike, high, low, close in rows:
        out[(str(option_type), str(expiry_date), float(strike))].append(
            (ts, float(high or 0.0), float(low or 0.0), float(close or 0.0))
        )
    return out


def _load_contract_map_with_fallback(
    db_path: Path,
    shadow_db_path: Path,
    session_date: str,
    symbol: str,
) -> tuple[dict[tuple[str, str, float], list[tuple[datetime, float, float, float]]], str]:
    try:
        return _load_contract_map(db_path, session_date, symbol), "primary"
    except duckdb.IOException as exc:
        if "Could not set lock on file" not in str(exc):
            raise
        return _load_contract_map(shadow_db_path, session_date, symbol), "shadow_snapshot_fallback"


def _evaluate_event(
    contract_map: dict[tuple[str, str, float], list[tuple[datetime, float, float, float]]],
    event: CandidateEvent,
    assumed_stop_pct: float,
) -> Optional[Dict[str, Any]]:
    key = (event.option_type, event.expiry_date, float(event.strike))
    pts = contract_map.get(key)
    if not pts or event.entry_price <= 0:
        return None
    entry_naive = event.entry_dt.replace(tzinfo=None)
    future = [pt for pt in pts if pt[0] >= entry_naive]
    if not future:
        return None
    target_15 = event.entry_price * 1.5
    target_20 = event.entry_price * 2.0
    hit_15 = next((pt[0] for pt in future if pt[1] >= target_15), None)
    hit_20 = next((pt[0] for pt in future if pt[1] >= target_20), None)
    subset_15 = [float(pt[2]) for pt in future if hit_15 is None or pt[0] <= hit_15]
    min_low_until_15 = min(subset_15) if subset_15 else None
    max_high = max(float(pt[1]) for pt in future)
    close_last = float(future[-1][3])
    stop_floor = event.entry_price * (1.0 - abs(float(assumed_stop_pct)) / 100.0)
    survives_to_15 = bool(min_low_until_15 is not None and min_low_until_15 >= stop_floor)
    return {
        "source": event.source,
        "block_reason": event.block_reason,
        "entry_dt": event.entry_dt.isoformat(),
        "symbol": event.symbol,
        "option_type": event.option_type,
        "expiry_date": event.expiry_date,
        "strike": float(event.strike),
        "entry_price": float(event.entry_price),
        "confidence_pct": float(event.confidence_pct),
        "is_allowed": bool(event.is_allowed),
        "max_high_after_entry": round(max_high, 4),
        "close_after_entry": round(close_last, 4),
        "hit_1p5x": bool(hit_15),
        "hit_1p5x_at": hit_15.isoformat(sep=" ") if hit_15 else None,
        "hit_2p0x": bool(hit_20),
        "hit_2p0x_at": hit_20.isoformat(sep=" ") if hit_20 else None,
        "minutes_to_1p5x": round((hit_15 - entry_naive).total_seconds() / 60.0, 2) if hit_15 else None,
        "minutes_to_2p0x": round((hit_20 - entry_naive).total_seconds() / 60.0, 2) if hit_20 else None,
        "mae_until_1p5x_or_close_pct": round(((min_low_until_15 / event.entry_price) - 1.0) * 100.0, 2)
        if min_low_until_15 is not None
        else None,
        "survives_assumed_stop_to_1p5x": survives_to_15 if hit_15 else False,
        "assumed_stop_pct": float(assumed_stop_pct),
    }


def _load_actual_trade_events(trade_log_path: Path, session_date: str, symbol: str) -> list[tuple[CandidateEvent, Dict[str, Any]]]:
    out: list[tuple[CandidateEvent, Dict[str, Any]]] = []
    with trade_log_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            opened_at = _parse_dt(row.get("opened_at"))
            if not _in_session(opened_at, session_date):
                continue
            if str(row.get("symbol") or "").upper().strip() != symbol:
                continue
            option_type = str(row.get("option_type") or "").upper().strip()
            expiry_date = str(row.get("expiry") or row.get("expiry_date") or "").strip()
            strike = _safe_float(row.get("strike"))
            entry_price = _safe_float(row.get("entry_price_quote")) or _safe_float(row.get("entry_price"))
            confidence_pct = _safe_float(row.get("entry_confidence")) or _safe_float(row.get("confidence")) or 0.0
            if opened_at is None or not option_type or not expiry_date or strike is None or entry_price is None:
                continue
            event = CandidateEvent(
                symbol=symbol,
                option_type=option_type,
                expiry_date=expiry_date,
                strike=float(strike),
                entry_dt=opened_at,
                entry_price=float(entry_price),
                source="actual_trade",
                block_reason=str(row.get("exit_reason") or ""),
                confidence_pct=float(confidence_pct),
                is_allowed=bool(row.get("is_trade_allowed", False)),
            )
            out.append((event, row))
    return out


def _load_blocked_side_allowed_candidates(
    snapshots_path: Path,
    session_date: str,
    symbol: str,
) -> list[CandidateEvent]:
    dedupe: dict[tuple[str, str, float, str, datetime, str], CandidateEvent] = {}
    with snapshots_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            dt = _parse_dt(row.get("ts_iso"))
            if not _in_session(dt, session_date):
                continue
            if str(row.get("symbol") or "").upper().strip() != symbol:
                continue
            if not bool(row.get("is_allowed", False)):
                continue
            block_reason = str(row.get("entry_block_reason") or "").strip()
            if not block_reason:
                continue
            option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
            expiry_date = str(row.get("expiry_date") or "").strip()
            strike = _safe_float(row.get("strike"))
            entry_price = _safe_float(row.get("contract_ltp"))
            confidence_pct = _safe_float(row.get("confidence_pct")) or 0.0
            if dt is None or not option_type or not expiry_date or strike is None or entry_price is None or entry_price <= 0:
                continue
            key = (option_type, expiry_date, float(strike), block_reason, _floor_15m(dt), str(row.get("signal_selected_at") or ""))
            dedupe.setdefault(
                key,
                CandidateEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(entry_price),
                    source="blocked_side_allowed",
                    block_reason=block_reason,
                    confidence_pct=float(confidence_pct),
                    is_allowed=True,
                ),
            )
    return list(dedupe.values())


def _summarize(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = list(records)
    out: Dict[str, Any] = {"count": int(len(rows))}
    if not rows:
        return out
    for key in ("hit_1p5x", "hit_2p0x", "survives_assumed_stop_to_1p5x"):
        hits = sum(1 for row in rows if bool(row.get(key)))
        out[key] = int(hits)
        out[f"{key}_rate"] = round((100.0 * hits) / len(rows), 2)
    for metric in ("mae_until_1p5x_or_close_pct", "minutes_to_1p5x", "confidence_pct"):
        vals = sorted(
            float(row[metric])
            for row in rows
            if row.get(metric) is not None and math.isfinite(float(row[metric]))
        )
        if vals:
            out[f"avg_{metric}"] = round(sum(vals) / len(vals), 2)
            out[f"median_{metric}"] = round(vals[len(vals) // 2], 2)
    return out


def main() -> int:
    args = _parse_args()
    session_date = date.fromisoformat(str(args.date)).isoformat()
    symbol = str(args.symbol or "").upper().strip()
    db_path = Path(args.db).expanduser().resolve()
    shadow_db_path = Path(args.shadow_db).expanduser().resolve()
    snapshots_path = Path(args.snapshots).expanduser().resolve()
    trade_log_path = Path(args.trade_log).expanduser().resolve()

    contract_map, db_source = _load_contract_map_with_fallback(db_path, shadow_db_path, session_date, symbol)
    trade_events = _load_actual_trade_events(trade_log_path, session_date, symbol)
    blocked_candidates = _load_blocked_side_allowed_candidates(snapshots_path, session_date, symbol)

    actual_trade_results: list[Dict[str, Any]] = []
    for event, trade_row in trade_events:
        ev = _evaluate_event(contract_map, event, assumed_stop_pct=float(abs(args.assumed_stop_pct)))
        if not ev:
            continue
        ev["trade_meta"] = {
            "opened_at": trade_row.get("opened_at"),
            "closed_at": trade_row.get("closed_at"),
            "exit_reason": trade_row.get("exit_reason"),
            "pnl": trade_row.get("pnl"),
            "qty": trade_row.get("qty"),
            "entry_price_quote": trade_row.get("entry_price_quote"),
            "stoploss_pct_entry": trade_row.get("stoploss_pct_entry"),
            "target_gain_pct_entry": trade_row.get("target_gain_pct_entry"),
        }
        actual_trade_results.append(ev)

    blocked_results: list[Dict[str, Any]] = []
    for event in blocked_candidates:
        ev = _evaluate_event(contract_map, event, assumed_stop_pct=float(abs(args.assumed_stop_pct)))
        if ev:
            blocked_results.append(ev)

    blocked_reason_counts = Counter(str(row.get("block_reason") or "") for row in blocked_results)
    blocked_by_side: Dict[str, Dict[str, Any]] = {}
    for side in ("CE", "PE"):
        side_rows = [row for row in blocked_results if str(row.get("option_type") or "") == side]
        if side_rows:
            blocked_by_side[side] = _summarize(side_rows)

    report = {
        "date": session_date,
        "symbol": symbol,
        "db_source": db_source,
        "assumed_stop_pct": float(abs(args.assumed_stop_pct)),
        "actual_trades": {
            "summary": _summarize(actual_trade_results),
            "rows": actual_trade_results,
        },
        "blocked_side_allowed": {
            "summary": _summarize(blocked_results),
            "by_side": blocked_by_side,
            "block_reason_counts": dict(blocked_reason_counts),
            "rows": blocked_results,
        },
    }

    payload = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).expanduser().resolve().write_text(payload)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
