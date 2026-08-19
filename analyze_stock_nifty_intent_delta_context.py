#!/usr/bin/env python3
"""
Research the stock-vs-NIFTY relation using recent live snapshot evidence.

This analyzer works in two layers:
1. Base selected-row layer:
   - compare stock selected side vs NIFTY selected side
   - measure exact-contract future 1.5x / 2.0x outcomes on the same session
2. Pair-detail layer when both CE and PE rows exist:
   - raw CE/PE confidence spread
   - selected-side tick-flow edge
   - weighted-vs-raw context split
   - contract-delta overlays when available

Output is intended for buyer-first research, not live deployment.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_PATHS = [
    ROOT / "data" / "live_intraday_snapshots.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots1.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots2.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots3.jsonl",
]
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
IST = ZoneInfo("Asia/Kolkata")
INDEX_SYMBOL = "NIFTY"
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY"}


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze stock-vs-NIFTY relation with flow/delta overlays.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument(
        "--include-dates",
        default="",
        help="Optional comma-separated session dates to include (YYYY-MM-DD).",
    )
    parser.add_argument("--min-date", default="", help="Optional inclusive minimum date.")
    parser.add_argument("--max-date", default="", help="Optional inclusive maximum date.")
    return parser.parse_args()


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if out != out:
        return None
    return float(out)


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_dt(value: Any) -> Optional[datetime]:
    txt = str(value or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt)
    except Exception:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=IST)
    return dt.astimezone(IST)


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return float(sum(nums) / len(nums))


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None)
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _corr(xs: List[Optional[float]], ys: List[Optional[float]]) -> Optional[float]:
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pts) < 2:
        return None
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    num = sum((x - mx) * (y - my) for x, y in pts)
    denx = math.sqrt(sum((x - mx) ** 2 for x, _ in pts))
    deny = math.sqrt(sum((y - my) ** 2 for _, y in pts))
    if denx <= 0.0 or deny <= 0.0:
        return None
    return float(num / (denx * deny))


def _round_or_none(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _normalize_paths(raw: str) -> List[Path]:
    out: List[Path] = []
    seen: set[str] = set()
    for chunk in str(raw or "").split(","):
        txt = chunk.strip()
        if not txt:
            continue
        path = Path(txt).expanduser()
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _confidence(row: Dict[str, Any]) -> Optional[float]:
    return _safe_float(row.get("confidence_pct"))


def _selection_confidence(row: Dict[str, Any]) -> Optional[float]:
    return _safe_float(row.get("selection_confidence_pct")) or _confidence(row)


def _entry_price(row: Dict[str, Any]) -> Optional[float]:
    for key in ("contract_current_price", "current_price", "contract_ltp", "contract_ltp_last"):
        value = _safe_float(row.get(key))
        if value is not None and value > 0.0:
            return float(value)
    return None


def _discover_dates(path: Path) -> List[str]:
    counts: Counter[str] = Counter()
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            dt = _parse_dt(row.get("ts_iso"))
            if dt is None:
                continue
            counts[dt.date().isoformat()] += 1
    return sorted(counts)


def _wanted_dates(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for path in snapshot_paths:
        for date_txt in _discover_dates(path):
            if include_dates and date_txt not in include_dates:
                continue
            if min_date and date_txt < min_date:
                continue
            if max_date and date_txt > max_date:
                continue
            if date_txt in seen:
                continue
            seen.add(date_txt)
            out.append(date_txt)
    return sorted(out)


def _row_source_key(path: Path, dt: datetime) -> str:
    return f"{path.resolve()}::{dt.date().isoformat()}"


def _selected_from_state(state: Dict[str, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    ce = state.get("CE")
    pe = state.get("PE")
    explicit_side = ""
    for row in (ce, pe):
        if not row:
            continue
        candidate = str(row.get("selected_side") or "").upper().strip()
        if candidate in {"CE", "PE"}:
            explicit_side = candidate
            break
    if explicit_side == "CE" and ce:
        return ce
    if explicit_side == "PE" and pe:
        return pe
    if ce and pe:
        ce_conf = _selection_confidence(ce) or -10**9
        pe_conf = _selection_confidence(pe) or -10**9
        return ce if ce_conf >= pe_conf else pe
    if ce:
        return ce
    if pe:
        return pe
    return None


def _distance_bucket(abs_steps: Optional[float]) -> str:
    if abs_steps is None:
        return "NA"
    steps = float(abs_steps)
    if steps <= 0.0:
        return "ATM_0"
    if steps <= 1.0:
        return "STEP_1"
    if steps <= 3.0:
        return "STEP_2_3"
    return "STEP_4_PLUS"


def _delta_bucket(favorable_delta: Optional[float]) -> str:
    if favorable_delta is None:
        return "NA"
    if favorable_delta <= 0.10:
        return "LE_0P10"
    if favorable_delta <= 0.25:
        return "P10_0P25"
    if favorable_delta <= 0.45:
        return "P25_0P45"
    return "GT_0P45"


def _norm_pct(numer: Optional[float], denom: Optional[float]) -> Optional[float]:
    if numer is None or denom is None:
        return None
    if abs(float(denom)) <= 1e-9:
        return None
    return float(numer) / float(denom) * 100.0


def _build_snapshot_state(
    snapshot_paths: List[Path],
    target_dates: List[str],
) -> Tuple[
    Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]],
    Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
    Dict[str, int],
]:
    wanted = set(target_dates)
    minute_state: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]] = defaultdict(list)
    rows_by_source: Counter[str] = Counter()

    for path in snapshot_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                dt = _parse_dt(row.get("ts_iso"))
                if dt is None:
                    continue
                session_date = dt.date().isoformat()
                if session_date not in wanted:
                    continue
                option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
                symbol = str(row.get("symbol") or "").upper().strip()
                if not symbol or option_type not in {"CE", "PE"}:
                    continue
                row = dict(row)
                row["symbol"] = symbol
                row["option_type"] = option_type
                row["_dt"] = dt
                row["_session_date"] = session_date
                row["_snapshot_path"] = str(path.resolve())
                row["_minute_bucket"] = dt.replace(second=0, microsecond=0).isoformat()

                rows_by_source[_row_source_key(path, dt)] += 1

                minute_key = (session_date, row["_minute_bucket"], symbol)
                existing = minute_state[minute_key].get(option_type)
                if existing is None or dt >= existing["_dt"]:
                    minute_state[minute_key][option_type] = row

                strike = _safe_float(row.get("strike"))
                price = _entry_price(row)
                expiry_date = str(row.get("expiry_date") or "").strip()
                if strike is not None and expiry_date and price is not None and price > 0.0:
                    contract_paths[(session_date, symbol, option_type, float(strike), expiry_date)].append((dt, float(price)))

    for key, pts in list(contract_paths.items()):
        pts.sort(key=lambda x: x[0])
        deduped: List[Tuple[datetime, float]] = []
        last_dt: Optional[datetime] = None
        for dt, price in pts:
            if last_dt is not None and dt == last_dt:
                deduped[-1] = (dt, price)
            else:
                deduped.append((dt, price))
                last_dt = dt
        contract_paths[key] = deduped

    return minute_state, contract_paths, dict(rows_by_source)


def _future_outcome(
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
    *,
    session_date: str,
    symbol: str,
    option_type: str,
    strike: float,
    expiry_date: str,
    entry_dt: datetime,
    entry_price: float,
) -> Dict[str, Any]:
    path = contract_paths.get((session_date, symbol, option_type, float(strike), expiry_date)) or []
    future = [(dt, px) for dt, px in path if dt > entry_dt and px > 0.0]
    out: Dict[str, Any] = {
        "outcome_ready": bool(future),
        "future_quotes": int(len(future)),
        "hit_1p5x_raw": False,
        "hit_2p0x_raw": False,
        "minutes_to_1p5x_raw": None,
        "minutes_to_2p0x_raw": None,
        "mae_before_1p5x_raw_pct": None,
        "max_runup_raw_pct": None,
    }
    if not future or entry_price <= 0.0:
        return out

    target15 = entry_price * 1.5
    target20 = entry_price * 2.0
    min_quote = entry_price
    max_quote = entry_price
    hit15_dt: Optional[datetime] = None
    hit20_dt: Optional[datetime] = None

    for dt, quote in future:
        if hit15_dt is None:
            min_quote = min(min_quote, quote)
        max_quote = max(max_quote, quote)
        if hit15_dt is None and quote >= target15:
            hit15_dt = dt
        if hit20_dt is None and quote >= target20:
            hit20_dt = dt
        if hit15_dt is not None and hit20_dt is not None:
            break

    out["hit_1p5x_raw"] = bool(hit15_dt is not None)
    out["hit_2p0x_raw"] = bool(hit20_dt is not None)
    out["minutes_to_1p5x_raw"] = (
        round((hit15_dt - entry_dt).total_seconds() / 60.0, 4) if hit15_dt is not None else None
    )
    out["minutes_to_2p0x_raw"] = (
        round((hit20_dt - entry_dt).total_seconds() / 60.0, 4) if hit20_dt is not None else None
    )
    out["mae_before_1p5x_raw_pct"] = round(((min_quote / entry_price) - 1.0) * 100.0, 4)
    out["max_runup_raw_pct"] = round(((max_quote / entry_price) - 1.0) * 100.0, 4)
    return out


def _build_rows(
    minute_state: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]],
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    selected_rows: List[Dict[str, Any]] = []
    pair_rows: List[Dict[str, Any]] = []

    selected_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for key, state in minute_state.items():
        session_date, minute_bucket, symbol = key
        chosen = _selected_from_state(state)
        if chosen is None:
            continue
        selected_map[(session_date, minute_bucket, symbol)] = chosen

    for key, chosen in selected_map.items():
        session_date, minute_bucket, symbol = key
        if symbol in INDEX_SYMBOLS:
            continue
        nifty_row = selected_map.get((session_date, minute_bucket, INDEX_SYMBOL))
        if nifty_row is None:
            continue
        entry_dt = chosen["_dt"]
        entry_price = _entry_price(chosen)
        strike = _safe_float(chosen.get("strike"))
        expiry_date = str(chosen.get("expiry_date") or "").strip()
        if entry_price is None or strike is None or not expiry_date:
            continue

        selected_side = str(chosen.get("option_type") or "").upper().strip()
        favorable_delta = None
        selected_contract_delta = _safe_float(chosen.get("contract_delta"))
        if selected_contract_delta is not None:
            favorable_delta = selected_contract_delta if selected_side == "CE" else -selected_contract_delta

        outcome = _future_outcome(
            contract_paths,
            session_date=session_date,
            symbol=symbol,
            option_type=selected_side,
            strike=float(strike),
            expiry_date=expiry_date,
            entry_dt=entry_dt,
            entry_price=float(entry_price),
        )
        state = minute_state.get(key) or {}
        ce = state.get("CE")
        pe = state.get("PE")
        pair_available = bool(ce and pe)
        raw_spread = None
        weighted_spread = None
        selected_raw_edge = None
        selected_weighted_edge = None
        selected_tick_volume_edge = None
        selected_tick_oi_edge = None
        selected_tick_volume_edge_norm_pct = None
        selected_tick_oi_edge_norm_pct = None
        if pair_available and ce and pe:
            ce_conf = _confidence(ce)
            pe_conf = _confidence(pe)
            if ce_conf is not None and pe_conf is not None:
                raw_spread = float(ce_conf) - float(pe_conf)
                selected_raw_edge = raw_spread if selected_side == "CE" else -raw_spread
            weighted_ce = _safe_float(ce.get("stock_pressure_ce_weighted_confidence_pct"))
            weighted_pe = _safe_float(ce.get("stock_pressure_pe_weighted_confidence_pct"))
            if weighted_ce is not None and weighted_pe is not None:
                weighted_spread = float(weighted_ce) - float(weighted_pe)
                selected_weighted_edge = weighted_spread if selected_side == "CE" else -weighted_spread
            ce_v = _safe_float(ce.get("tick_volume_delta"))
            pe_v = _safe_float(pe.get("tick_volume_delta"))
            ce_oi = _safe_float(ce.get("tick_oi_delta"))
            pe_oi = _safe_float(pe.get("tick_oi_delta"))
            if ce_v is not None and pe_v is not None:
                selected_tick_volume_edge = float(ce_v - pe_v) if selected_side == "CE" else float(pe_v - ce_v)
                pair_volume = (_safe_float(ce.get("contract_volume")) or 0.0) + (_safe_float(pe.get("contract_volume")) or 0.0)
                selected_tick_volume_edge_norm_pct = _norm_pct(selected_tick_volume_edge, pair_volume)
            if ce_oi is not None and pe_oi is not None:
                selected_tick_oi_edge = float(ce_oi - pe_oi) if selected_side == "CE" else float(pe_oi - ce_oi)
                pair_oi = (_safe_float(ce.get("contract_oi")) or 0.0) + (_safe_float(pe.get("contract_oi")) or 0.0)
                selected_tick_oi_edge_norm_pct = _norm_pct(selected_tick_oi_edge, pair_oi)

        selected_payload = {
            "session_date": session_date,
            "minute_bucket": minute_bucket,
            "symbol": symbol,
            "selected_side": selected_side,
            "selected_confidence_pct": _confidence(chosen),
            "selection_confidence_pct": _selection_confidence(chosen),
            "entry_price": float(entry_price),
            "strike": float(strike),
            "expiry_date": expiry_date,
            "auto_quality_pass": _to_bool(chosen.get("auto_quality_pass")),
            "feed_quality_grade": str(chosen.get("feed_quality_grade") or "").upper().strip(),
            "abs_steps_from_atm": _safe_float(chosen.get("abs_steps_from_atm")),
            "distance_bucket": _distance_bucket(_safe_float(chosen.get("abs_steps_from_atm"))),
            "selected_contract_delta": selected_contract_delta,
            "favorable_delta": favorable_delta,
            "delta_bucket": _delta_bucket(favorable_delta),
            "contract_iv": _safe_float(chosen.get("contract_iv")),
            "contract_spread_pct": _safe_float(chosen.get("contract_spread_pct")),
            "contract_reality_grade": str(chosen.get("contract_reality_grade") or "").upper().strip(),
            "tick_volume_delta_selected": _safe_float(chosen.get("tick_volume_delta")),
            "tick_oi_delta_selected": _safe_float(chosen.get("tick_oi_delta")),
            "selected_tick_volume_edge": selected_tick_volume_edge,
            "selected_tick_oi_edge": selected_tick_oi_edge,
            "selected_tick_volume_edge_norm_pct": selected_tick_volume_edge_norm_pct,
            "selected_tick_oi_edge_norm_pct": selected_tick_oi_edge_norm_pct,
            "pair_available": pair_available,
            "selected_raw_edge_pct": selected_raw_edge,
            "selected_weighted_edge_pct": selected_weighted_edge,
            "weighted_spread_pct": _safe_float(chosen.get("stock_pressure_weighted_spread_pct")),
            "stock_pressure_dual_pressure_flag": _to_bool(chosen.get("stock_pressure_dual_pressure_flag")),
            "nifty_selected_side": str(nifty_row.get("option_type") or "").upper().strip(),
            "nifty_selected_confidence_pct": _confidence(nifty_row),
            "against_nifty": str(nifty_row.get("option_type") or "").upper().strip() != selected_side,
            "nifty_pair_available": bool((minute_state.get((session_date, minute_bucket, INDEX_SYMBOL)) or {}).get("CE") and (minute_state.get((session_date, minute_bucket, INDEX_SYMBOL)) or {}).get("PE")),
            "snapshot_path": str(chosen.get("_snapshot_path") or ""),
            **outcome,
        }
        selected_rows.append(selected_payload)

        if pair_available:
            pair_rows.append(dict(selected_payload))

    selected_rows.sort(key=lambda x: (x["session_date"], x["minute_bucket"], x["symbol"]))
    pair_rows.sort(key=lambda x: (x["session_date"], x["minute_bucket"], x["symbol"]))
    return selected_rows, pair_rows


def _rollup(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    eligible = [row for row in rows if bool(row.get("outcome_ready"))]
    hit15 = sum(1 for row in eligible if bool(row.get("hit_1p5x_raw")))
    hit20 = sum(1 for row in eligible if bool(row.get("hit_2p0x_raw")))
    return {
        "rows": int(len(rows)),
        "outcome_ready_rows": int(len(eligible)),
        "sessions": sorted({str(row.get("session_date") or "") for row in rows}),
        "symbols": sorted({str(row.get("symbol") or "") for row in rows}),
        "against_nifty_share": _round_or_none(
            sum(1 for row in rows if bool(row.get("against_nifty"))) / max(1, len(rows))
        ),
        "auto_quality_pass_rate": _round_or_none(
            sum(1 for row in rows if bool(row.get("auto_quality_pass"))) / max(1, len(rows))
        ),
        "pair_available_rate": _round_or_none(
            sum(1 for row in rows if bool(row.get("pair_available"))) / max(1, len(rows))
        ),
        "delta_available_rate": _round_or_none(
            sum(1 for row in rows if row.get("favorable_delta") is not None) / max(1, len(rows))
        ),
        "hit_rate_1p5x": _round_or_none(hit15 / max(1, len(eligible))) if eligible else None,
        "hit_rate_2p0x": _round_or_none(hit20 / max(1, len(eligible))) if eligible else None,
        "median_minutes_to_1p5x_raw": _round_or_none(_median(row.get("minutes_to_1p5x_raw") for row in eligible)),
        "median_minutes_to_2p0x_raw": _round_or_none(_median(row.get("minutes_to_2p0x_raw") for row in eligible)),
        "median_mae_before_1p5x_raw_pct": _round_or_none(_median(row.get("mae_before_1p5x_raw_pct") for row in eligible)),
        "median_max_runup_raw_pct": _round_or_none(_median(row.get("max_runup_raw_pct") for row in eligible)),
        "avg_selected_confidence_pct": _round_or_none(_mean(row.get("selected_confidence_pct") for row in rows)),
        "avg_selection_confidence_pct": _round_or_none(_mean(row.get("selection_confidence_pct") for row in rows)),
        "avg_abs_steps_from_atm": _round_or_none(_mean(row.get("abs_steps_from_atm") for row in rows)),
        "avg_selected_raw_edge_pct": _round_or_none(_mean(row.get("selected_raw_edge_pct") for row in rows)),
        "avg_selected_weighted_edge_pct": _round_or_none(_mean(row.get("selected_weighted_edge_pct") for row in rows)),
        "avg_selected_tick_volume_edge": _round_or_none(_mean(row.get("selected_tick_volume_edge") for row in rows)),
        "avg_selected_tick_volume_edge_norm_pct": _round_or_none(
            _mean(row.get("selected_tick_volume_edge_norm_pct") for row in rows)
        ),
        "avg_selected_tick_oi_edge": _round_or_none(_mean(row.get("selected_tick_oi_edge") for row in rows)),
        "avg_favorable_delta": _round_or_none(_mean(row.get("favorable_delta") for row in rows)),
        "avg_abs_favorable_delta": _round_or_none(
            _mean(abs(float(row["favorable_delta"])) for row in rows if row.get("favorable_delta") is not None)
        ),
        "selected_ce_share": _round_or_none(sum(1 for row in rows if row.get("selected_side") == "CE") / max(1, len(rows))),
        "selected_pe_share": _round_or_none(sum(1 for row in rows if row.get("selected_side") == "PE") / max(1, len(rows))),
    }


def _bucket_rollups(rows: List[Dict[str, Any]], key_name: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    keys = sorted({str(row.get(key_name) or "NA") for row in rows})
    for key in keys:
        bucket_rows = [row for row in rows if str(row.get(key_name) or "NA") == key]
        if not bucket_rows:
            continue
        out[key] = _rollup(bucket_rows)
    return out


def _relation_quality_rollups(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for relation in ("AGAINST", "ALIGNED"):
        relation_rows = [row for row in rows if bool(row.get("against_nifty")) == (relation == "AGAINST")]
        if relation_rows:
            out[relation] = _rollup(relation_rows)
        q_rows = [row for row in relation_rows if bool(row.get("auto_quality_pass"))]
        if q_rows:
            out[f"{relation}_Q_TRUE"] = _rollup(q_rows)
        near_rows = [row for row in relation_rows if (row.get("abs_steps_from_atm") is not None and float(row["abs_steps_from_atm"]) <= 1.0)]
        if near_rows:
            out[f"{relation}_STEP_LE_1"] = _rollup(near_rows)
    return out


def _candidate_rollups(pair_rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    raw_edge_values = [float(row["selected_raw_edge_pct"]) for row in pair_rows if row.get("selected_raw_edge_pct") is not None]
    raw_edge_median = _median(raw_edge_values)
    out: Dict[str, Dict[str, Any]] = {}

    def _filter(name: str, pred) -> None:
        subset = [row for row in pair_rows if pred(row)]
        if subset:
            payload = _rollup(subset)
            payload["definition"] = name
            out[name] = payload

    _filter(
        "quality_step_le_1",
        lambda row: bool(row.get("auto_quality_pass"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0,
    )
    _filter(
        "quality_step_le_1_against_nifty",
        lambda row: bool(row.get("auto_quality_pass"))
        and bool(row.get("against_nifty"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0,
    )
    _filter(
        "quality_step_le_1_against_nifty_raw_edge_ge_median",
        lambda row: raw_edge_median is not None
        and bool(row.get("auto_quality_pass"))
        and bool(row.get("against_nifty"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0
        and row.get("selected_raw_edge_pct") is not None
        and float(row["selected_raw_edge_pct"]) >= float(raw_edge_median),
    )
    _filter(
        "quality_step_le_1_against_nifty_raw_edge_ge_median_flow_pos",
        lambda row: raw_edge_median is not None
        and bool(row.get("auto_quality_pass"))
        and bool(row.get("against_nifty"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0
        and row.get("selected_raw_edge_pct") is not None
        and float(row["selected_raw_edge_pct"]) >= float(raw_edge_median)
        and row.get("selected_tick_volume_edge") is not None
        and float(row["selected_tick_volume_edge"]) > 0.0,
    )
    _filter(
        "quality_step_le_1_against_nifty_raw_edge_ge_median_delta_mid",
        lambda row: raw_edge_median is not None
        and bool(row.get("auto_quality_pass"))
        and bool(row.get("against_nifty"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0
        and row.get("selected_raw_edge_pct") is not None
        and float(row["selected_raw_edge_pct"]) >= float(raw_edge_median)
        and row.get("favorable_delta") is not None
        and 0.10 < float(row["favorable_delta"]) <= 0.45,
    )
    _filter(
        "quality_step_le_1_against_nifty_raw_edge_ge_median_flow_pos_delta_mid",
        lambda row: raw_edge_median is not None
        and bool(row.get("auto_quality_pass"))
        and bool(row.get("against_nifty"))
        and row.get("abs_steps_from_atm") is not None
        and float(row["abs_steps_from_atm"]) <= 1.0
        and row.get("selected_raw_edge_pct") is not None
        and float(row["selected_raw_edge_pct"]) >= float(raw_edge_median)
        and row.get("selected_tick_volume_edge") is not None
        and float(row["selected_tick_volume_edge"]) > 0.0
        and row.get("favorable_delta") is not None
        and 0.10 < float(row["favorable_delta"]) <= 0.45,
    )
    return {
        "raw_edge_median_pct": _round_or_none(raw_edge_median),
        "screens": out,
    }


def _symbol_relation_rollups(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    symbols = sorted({str(row.get("symbol") or "") for row in rows})
    for symbol in symbols:
        symbol_rows = [row for row in rows if row.get("symbol") == symbol]
        if len(symbol_rows) < 20:
            continue
        out[symbol] = {
            "overall": _rollup(symbol_rows),
            "against_nifty": _rollup([row for row in symbol_rows if bool(row.get("against_nifty"))]),
            "aligned_nifty": _rollup([row for row in symbol_rows if not bool(row.get("against_nifty"))]),
        }
    return out


def _correlation_block(rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    return {
        "against_nifty_vs_hit_1p5x": _round_or_none(
            _corr(
                [1.0 if bool(row.get("against_nifty")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
                [1.0 if bool(row.get("hit_1p5x_raw")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
            )
        ),
        "selected_raw_edge_vs_hit_1p5x": _round_or_none(
            _corr(
                [row.get("selected_raw_edge_pct") for row in rows if bool(row.get("outcome_ready"))],
                [1.0 if bool(row.get("hit_1p5x_raw")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
            )
        ),
        "selected_tick_volume_edge_vs_hit_1p5x": _round_or_none(
            _corr(
                [row.get("selected_tick_volume_edge") for row in rows if bool(row.get("outcome_ready"))],
                [1.0 if bool(row.get("hit_1p5x_raw")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
            )
        ),
        "favorable_delta_vs_hit_1p5x": _round_or_none(
            _corr(
                [row.get("favorable_delta") for row in rows if bool(row.get("outcome_ready"))],
                [1.0 if bool(row.get("hit_1p5x_raw")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
            )
        ),
        "abs_steps_vs_hit_1p5x": _round_or_none(
            _corr(
                [row.get("abs_steps_from_atm") for row in rows if bool(row.get("outcome_ready"))],
                [1.0 if bool(row.get("hit_1p5x_raw")) else 0.0 for row in rows if bool(row.get("outcome_ready"))],
            )
        ),
    }


def _markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock vs NIFTY Intent / Delta Context")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Session dates: `{', '.join(payload.get('session_dates') or [])}`")
    lines.append(f"- Snapshot paths: `{len(payload.get('snapshot_paths') or [])}`")
    lines.append(f"- Base selected-row sample: `{payload.get('selected_rows_count')}`")
    lines.append(f"- Pair-detail sample: `{payload.get('pair_rows_count')}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    overall = payload.get("overall") or {}
    lines.append(
        f"- rows=`{overall.get('rows')}` ready=`{overall.get('outcome_ready_rows')}` "
        f"1.5x=`{overall.get('hit_rate_1p5x')}` 2.0x=`{overall.get('hit_rate_2p0x')}` "
        f"med_1.5x_min=`{overall.get('median_minutes_to_1p5x_raw')}` "
        f"med_mae_before_1.5x=`{overall.get('median_mae_before_1p5x_raw_pct')}` "
        f"against_share=`{overall.get('against_nifty_share')}`"
    )
    lines.append("")
    lines.append("## Relation Split")
    lines.append("")
    for key, row in list((payload.get("relation_quality_rollups") or {}).items()):
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` ready=`{row.get('outcome_ready_rows')}` "
            f"1.5x=`{row.get('hit_rate_1p5x')}` 2.0x=`{row.get('hit_rate_2p0x')}` "
            f"avg_steps=`{row.get('avg_abs_steps_from_atm')}` avg_delta=`{row.get('avg_abs_favorable_delta')}`"
        )
    lines.append("")
    lines.append("## Distance Buckets")
    lines.append("")
    for key, row in list((payload.get("distance_bucket_rollups") or {}).items()):
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` 1.5x=`{row.get('hit_rate_1p5x')}` "
            f"2.0x=`{row.get('hit_rate_2p0x')}` qrate=`{row.get('auto_quality_pass_rate')}`"
        )
    lines.append("")
    lines.append("## Pair Detail Buckets")
    lines.append("")
    for section_name in ("pair_relation_rollups", "delta_bucket_rollups", "flow_sign_rollups"):
        section = payload.get(section_name) or {}
        if not section:
            continue
        lines.append(f"### {section_name}")
        for key, row in list(section.items()):
            lines.append(
                f"- `{key}`: rows=`{row.get('rows')}` 1.5x=`{row.get('hit_rate_1p5x')}` "
                f"2.0x=`{row.get('hit_rate_2p0x')}` avg_raw_edge=`{row.get('avg_selected_raw_edge_pct')}` "
                f"avg_flow_edge=`{row.get('avg_selected_tick_volume_edge')}`"
            )
        lines.append("")
    lines.append("## Candidate Screens")
    lines.append("")
    candidate_block = payload.get("candidate_rollups") or {}
    lines.append(f"- raw_edge_median_pct=`{candidate_block.get('raw_edge_median_pct')}`")
    for key, row in list((candidate_block.get("screens") or {}).items()):
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` ready=`{row.get('outcome_ready_rows')}` "
            f"1.5x=`{row.get('hit_rate_1p5x')}` 2.0x=`{row.get('hit_rate_2p0x')}` "
            f"med_mae_before_1.5x=`{row.get('median_mae_before_1p5x_raw_pct')}`"
        )
    lines.append("")
    lines.append("## Correlations")
    lines.append("")
    for key, value in list((payload.get("correlations") or {}).items()):
        lines.append(f"- `{key}` = `{value}`")
    lines.append("")
    lines.append("## Symbol Highlights")
    lines.append("")
    for symbol, block in list((payload.get("symbol_relation_rollups") or {}).items())[:8]:
        overall_row = dict(block.get("overall") or {})
        against_row = dict(block.get("against_nifty") or {})
        lines.append(
            f"- `{symbol}`: overall_1.5x=`{overall_row.get('hit_rate_1p5x')}` "
            f"against_1.5x=`{against_row.get('hit_rate_1p5x')}` "
            f"against_share=`{overall_row.get('against_nifty_share')}`"
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_analysis(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> Dict[str, Any]:
    target_dates = _wanted_dates(snapshot_paths, include_dates, min_date, max_date)
    minute_state, contract_paths, rows_by_source = _build_snapshot_state(snapshot_paths, target_dates)
    selected_rows, pair_rows = _build_rows(minute_state, contract_paths)

    pair_relation_rollups = {
        "AGAINST": _rollup([row for row in pair_rows if bool(row.get("against_nifty"))]),
        "ALIGNED": _rollup([row for row in pair_rows if not bool(row.get("against_nifty"))]),
    }
    delta_bucket_rollups = _bucket_rollups([row for row in pair_rows if row.get("favorable_delta") is not None], "delta_bucket")
    flow_sign_rollups = {
        "FLOW_EDGE_POS": _rollup([row for row in pair_rows if row.get("selected_tick_volume_edge") is not None and float(row["selected_tick_volume_edge"]) > 0.0]),
        "FLOW_EDGE_NONPOS": _rollup([row for row in pair_rows if row.get("selected_tick_volume_edge") is not None and float(row["selected_tick_volume_edge"]) <= 0.0]),
    }

    payload: Dict[str, Any] = {
        "generated_at": _now_ist().isoformat(),
        "snapshot_paths": [str(path.resolve()) for path in snapshot_paths if path.exists()],
        "session_dates": target_dates,
        "rows_by_source": rows_by_source,
        "selected_rows_count": int(len(selected_rows)),
        "pair_rows_count": int(len(pair_rows)),
        "overall": _rollup(selected_rows),
        "relation_quality_rollups": _relation_quality_rollups(selected_rows),
        "distance_bucket_rollups": _bucket_rollups(selected_rows, "distance_bucket"),
        "pair_relation_rollups": {k: v for k, v in pair_relation_rollups.items() if v.get("rows")},
        "delta_bucket_rollups": delta_bucket_rollups,
        "flow_sign_rollups": {k: v for k, v in flow_sign_rollups.items() if v.get("rows")},
        "candidate_rollups": _candidate_rollups(pair_rows),
        "correlations": _correlation_block(pair_rows),
        "symbol_relation_rollups": _symbol_relation_rollups(selected_rows),
    }
    return payload


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    include_dates = [x.strip() for x in str(args.include_dates or "").split(",") if x.strip()]
    payload = run_analysis(snapshot_paths, include_dates, str(args.min_date or "").strip(), str(args.max_date or "").strip())

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"stock_nifty_intent_delta_context_{stamp}.json"
    md_path = LOGS_DIR / f"stock_nifty_intent_delta_context_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "stock_nifty_intent_delta_context_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
