from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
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
LOGS_DIR = ROOT / "logs"
IST = ZoneInfo("Asia/Kolkata")
SESSION_OPEN = time(9, 15)
SESSION_CLOSE = time(15, 30)
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX"}
SHADOW_MODELS = ("baseline", "challenger")


@dataclass(frozen=True)
class ContractEvent:
    symbol: str
    option_type: str
    expiry_date: str
    strike: float
    entry_dt: datetime
    entry_price: float
    confidence_pct: float
    is_allowed: bool


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Compare normal live snapshot signals vs shadow session signals by confidence bucket."
    )
    ap.add_argument("--date", required=True, help="Trading session date in YYYY-MM-DD format.")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="Primary DuckDB path.")
    ap.add_argument(
        "--shadow-db",
        default=str(DEFAULT_SHADOW_DB),
        help="Shadow snapshot DuckDB path used if primary DB is locked.",
    )
    ap.add_argument("--snapshots", default=str(DEFAULT_SNAPSHOTS), help="Live snapshot jsonl path.")
    ap.add_argument(
        "--json-out",
        default="",
        help="Optional path to write the JSON report.",
    )
    return ap.parse_args()


def _parse_ist_dt(raw: Any) -> Optional[datetime]:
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


def _in_session(dt: Optional[datetime], session_date: str) -> bool:
    if dt is None:
        return False
    return (
        dt.date().isoformat() == session_date
        and SESSION_OPEN <= dt.timetz().replace(tzinfo=None) <= SESSION_CLOSE
    )


def _floor_15m(dt: datetime) -> datetime:
    return dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)


def _confidence_bucket(confidence_pct: float) -> str:
    if confidence_pct < 35.0:
        return "<35"
    if confidence_pct < 45.0:
        return "35-45"
    if confidence_pct < 55.0:
        return "45-55"
    return "55+"


def _safe_float(raw: Any) -> Optional[float]:
    try:
        val = float(raw)
    except Exception:
        return None
    return val if math.isfinite(val) else None


def _summarize(records: list[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"count": int(len(records))}
    if not records:
        return out
    for flag in ("hit_1p5x", "hit_2p0x"):
        hits = sum(1 for row in records if bool(row.get(flag)))
        out[flag] = int(hits)
        out[f"{flag}_rate"] = round((100.0 * hits) / len(records), 2)
    for metric in ("max_ret_pct", "close_ret_pct", "mae_pct", "confidence_pct"):
        vals = sorted(
            float(row[metric])
            for row in records
            if row.get(metric) is not None and math.isfinite(float(row[metric]))
        )
        if vals:
            out[f"avg_{metric}"] = round(sum(vals) / len(vals), 2)
            out[f"median_{metric}"] = round(vals[len(vals) // 2], 2)
    out["allowed_count"] = int(sum(1 for row in records if bool(row.get("is_allowed"))))
    return out


def _bucketize(records: list[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for label in ("<35", "35-45", "45-55", "55+"):
        sub = [row for row in records if _confidence_bucket(float(row["confidence_pct"])) == label]
        if sub:
            out[label] = _summarize(sub)
    return out


def _load_contract_maps(db_path: Path, session_date: str) -> tuple[dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]], dict[tuple[str, str, str], list[tuple[datetime, float, float, float, float]]]]:
    con = duckdb.connect(str(db_path), read_only=True)
    rows = con.execute(
        """
        SELECT
          ts,
          symbol,
          option_type,
          CAST(expiry_date AS VARCHAR) AS expiry_date,
          strike,
          high,
          low,
          close
        FROM intraday_options_data
        WHERE date = ?
        ORDER BY symbol, option_type, expiry_date, strike, ts
        """,
        [session_date],
    ).fetchall()
    con.close()
    contract_map: dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]] = defaultdict(list)
    by_sem: dict[tuple[str, str, str], list[tuple[datetime, float, float, float, float]]] = defaultdict(list)
    for ts, symbol, option_type, expiry_date, strike, high, low, close in rows:
        key = (str(symbol), str(option_type), str(expiry_date), float(strike))
        pt = (ts, float(high or 0.0), float(low or 0.0), float(close or 0.0))
        contract_map[key].append(pt)
        by_sem[(str(symbol), str(option_type), str(expiry_date))].append(
            (ts, float(strike), float(high or 0.0), float(low or 0.0), float(close or 0.0))
        )
    for rows_list in by_sem.values():
        rows_list.sort(key=lambda row: (row[0], row[1]))
    return contract_map, by_sem


def _load_contract_maps_with_fallback(
    db_path: Path,
    session_date: str,
    shadow_db_path: Path,
) -> tuple[
    dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]],
    dict[tuple[str, str, str], list[tuple[datetime, float, float, float, float]]],
    str,
]:
    try:
        contract_map, by_sem = _load_contract_maps(db_path, session_date)
        return contract_map, by_sem, "primary"
    except duckdb.IOException as exc:
        msg = str(exc)
        if "Could not set lock on file" not in msg:
            raise
        shadow_db = shadow_db_path.expanduser().resolve()
        if not shadow_db.exists():
            raise
        contract_map, by_sem = _load_contract_maps(shadow_db, session_date)
        return contract_map, by_sem, "shadow_snapshot_fallback"


def _evaluate_event(
    contract_map: dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]],
    event: ContractEvent,
) -> Optional[Dict[str, Any]]:
    pts = contract_map.get((event.symbol, event.option_type, event.expiry_date, event.strike))
    if not pts or event.entry_price <= 0:
        return None
    entry_naive = event.entry_dt.replace(tzinfo=None)
    future = [pt for pt in pts if pt[0] >= entry_naive]
    if not future:
        return None
    max_high = max(pt[1] for pt in future)
    min_low = min(pt[2] for pt in future)
    last_close = future[-1][3]
    return {
        "symbol": event.symbol,
        "option_type": event.option_type,
        "expiry_date": event.expiry_date,
        "strike": event.strike,
        "entry_dt": event.entry_dt.isoformat(),
        "entry_price": event.entry_price,
        "confidence_pct": event.confidence_pct,
        "is_allowed": event.is_allowed,
        "hit_1p5x": bool(max_high >= event.entry_price * 1.5),
        "hit_2p0x": bool(max_high >= event.entry_price * 2.0),
        "max_ret_pct": (max_high / event.entry_price - 1.0) * 100.0,
        "close_ret_pct": (last_close / event.entry_price - 1.0) * 100.0,
        "mae_pct": (min_low / event.entry_price - 1.0) * 100.0,
    }


def _load_normal_events(
    snapshots_path: Path,
    session_date: str,
    index_only: bool = False,
) -> dict[tuple[str, str, float, str, datetime], ContractEvent]:
    events: dict[tuple[str, str, float, str, datetime], ContractEvent] = {}
    with snapshots_path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            dt = _parse_ist_dt(row.get("ts_iso"))
            if not _in_session(dt, session_date):
                continue
            symbol = str(row.get("symbol") or "").upper().strip()
            if not symbol or (index_only and symbol not in INDEX_SYMBOLS):
                continue
            option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
            expiry_date = str(row.get("expiry_date") or "").strip()
            strike = _safe_float(row.get("strike"))
            price = _safe_float(row.get("contract_ltp"))
            confidence_pct = _safe_float(row.get("confidence_pct"))
            if not option_type or not expiry_date or strike is None or price is None or price <= 0 or confidence_pct is None:
                continue
            dedupe_key = (symbol, option_type, float(strike), expiry_date, _floor_15m(dt))
            events.setdefault(
                dedupe_key,
                ContractEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(price),
                    confidence_pct=float(confidence_pct),
                    is_allowed=bool(row.get("is_allowed", False)),
                ),
            )
    return events


def _iter_shadow_prediction_files(session_date: str) -> Iterable[Path]:
    stamp = session_date.replace("-", "")
    archived = sorted(LOGS_DIR.glob(f"shadow_intraday_index_15m_predictions_{stamp}_*.jsonl"))
    latest = LOGS_DIR / "shadow_intraday_index_15m_predictions.jsonl"
    for path in archived:
        yield path
    yield latest


def _load_shadow_events(
    session_date: str,
    by_sem: dict[tuple[str, str, str], list[tuple[datetime, float, float, float, float]]],
) -> tuple[dict[str, dict[tuple[str, str, str, float, datetime], ContractEvent]], Dict[str, int]]:
    per_model: dict[str, dict[tuple[str, str, str, float, datetime], ContractEvent]] = {
        "baseline": {},
        "challenger": {},
    }
    stats = {
        "raw_rows": 0,
        "raw_model_rows": 0,
        "logged_strike_used": 0,
        "mapped_unique_strike": 0,
        "ambiguous_or_missing_strike": 0,
    }
    seen_raw: set[tuple[str, str, str, str, str, float, float]] = set()
    for path in _iter_shadow_prediction_files(session_date):
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if str(row.get("session_date") or "") != session_date:
                    continue
                dt = _parse_ist_dt(row.get("ts"))
                if not _in_session(dt, session_date):
                    continue
                symbol = str(row.get("symbol") or "").upper().strip()
                option_type = str(row.get("option_type") or "").upper().strip()
                if symbol not in INDEX_SYMBOLS or not option_type:
                    continue
                stats["raw_rows"] += 1
                for model_name in SHADOW_MODELS:
                    model_row = row.get(model_name) or {}
                    expiry_date = str(model_row.get("selected_expiry") or "").strip()
                    current_price = _safe_float(model_row.get("current_price"))
                    confidence_pct = _safe_float(model_row.get("confidence_pct"))
                    logged_strike = _safe_float(model_row.get("strike"))
                    if not expiry_date or current_price is None or current_price <= 0 or confidence_pct is None:
                        continue
                    stats["raw_model_rows"] += 1
                    raw_key = (
                        model_name,
                        symbol,
                        option_type,
                        expiry_date,
                        dt.isoformat(),
                        round(current_price, 4),
                        round(confidence_pct, 4),
                        round(logged_strike, 4) if logged_strike is not None else -1.0,
                    )
                    if raw_key in seen_raw:
                        continue
                    seen_raw.add(raw_key)
                    strike: Optional[float] = None
                    if logged_strike is not None and logged_strike > 0:
                        strike = float(logged_strike)
                        stats["logged_strike_used"] += 1
                    else:
                        tol = max(0.05, current_price * 0.0005)
                        matched = [
                            cand for cand in by_sem.get((symbol, option_type, expiry_date), [])
                            if abs(cand[4] - current_price) <= tol
                        ]
                        unique_strikes = sorted({float(cand[1]) for cand in matched})
                        if len(unique_strikes) != 1:
                            stats["ambiguous_or_missing_strike"] += 1
                            continue
                        strike = unique_strikes[0]
                        stats["mapped_unique_strike"] += 1
                    dedupe_key = (symbol, option_type, expiry_date, strike, _floor_15m(dt))
                    per_model[model_name].setdefault(
                        dedupe_key,
                        ContractEvent(
                            symbol=symbol,
                            option_type=option_type,
                            expiry_date=expiry_date,
                            strike=float(strike),
                            entry_dt=dt,
                            entry_price=float(current_price),
                            confidence_pct=float(confidence_pct) * 100.0,
                            is_allowed=bool(model_row.get("is_trade_allowed", False)),
                        ),
                    )
    return per_model, stats


def _evaluate_model_events(
    contract_map: dict[tuple[str, str, str, float], list[tuple[datetime, float, float, float]]],
    events: Iterable[ContractEvent],
) -> list[Dict[str, Any]]:
    out: list[Dict[str, Any]] = []
    for event in events:
        ev = _evaluate_event(contract_map, event)
        if ev:
            out.append(ev)
    return out


def main() -> int:
    args = _parse_args()
    session_date = date.fromisoformat(str(args.date)).isoformat()
    db_path = Path(args.db).expanduser().resolve()
    shadow_db_path = Path(args.shadow_db).expanduser().resolve()
    snapshots_path = Path(args.snapshots).expanduser().resolve()

    contract_map, by_sem, db_source = _load_contract_maps_with_fallback(db_path, session_date, shadow_db_path)

    normal_all_events = _load_normal_events(snapshots_path, session_date, index_only=False)
    normal_index_events = _load_normal_events(snapshots_path, session_date, index_only=True)
    shadow_events, shadow_stats = _load_shadow_events(session_date, by_sem)

    normal_all = _evaluate_model_events(contract_map, normal_all_events.values())
    normal_index = _evaluate_model_events(contract_map, normal_index_events.values())
    shadow_baseline = _evaluate_model_events(contract_map, shadow_events["baseline"].values())
    shadow_challenger = _evaluate_model_events(contract_map, shadow_events["challenger"].values())

    report = {
        "date": session_date,
        "analysis_scope": {
            "session_window_ist": "09:15-15:30",
            "objective_primary": "contract_1p5x_hit_rate",
            "objective_stretch": "contract_2p0x_hit_rate",
            "dedupe_mode": "15m_event_bucket_per_contract",
            "shadow_mapping_rule": "prefer logged strike from shadow prediction rows; fallback to unique symbol+option_type+expiry+price match within tolerance",
            "db_source": db_source,
        },
        "normal_all_15m": _summarize(normal_all),
        "normal_index_15m": _summarize(normal_index),
        "normal_index_15m_buckets": _bucketize(normal_index),
        "shadow_baseline_15m": _summarize(shadow_baseline),
        "shadow_baseline_15m_buckets": _bucketize(shadow_baseline),
        "shadow_challenger_15m": _summarize(shadow_challenger),
        "shadow_challenger_15m_buckets": _bucketize(shadow_challenger),
        "counts": {
            "normal_all_raw": int(len(normal_all_events)),
            "normal_index_raw": int(len(normal_index_events)),
            "shadow_baseline_raw": int(len(shadow_events["baseline"])),
            "shadow_challenger_raw": int(len(shadow_events["challenger"])),
        },
        "shadow_mapping": shadow_stats,
    }

    payload = json.dumps(report, indent=2)
    if args.json_out:
        out_path = Path(args.json_out).expanduser().resolve()
        out_path.write_text(payload)
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
