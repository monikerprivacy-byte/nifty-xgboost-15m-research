#!/usr/bin/env python3
"""
Study long-horizon stock option outcomes from live snapshot evidence.

Focus:
- whether flow / "intent velocity" and CE-PE gap widening matter beyond 30m
- whether some effects persist into the next trading day
- whether modern buy/sell gap fields add extra signal
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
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
MARKET_OPEN = time(9, 15)


def _now_ist() -> datetime:
    return datetime.now(tz=IST)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze stock intent/gap effects beyond 30m and into next day.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument("--include-dates", default="", help="Optional comma-separated session dates.")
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


ORDER_GAP_FIELDS = (
    "contract_total_buy_qty",
    "contract_total_sell_qty",
    "contract_tbq",
    "contract_tsq",
)


def _merge_missing_fields(base: Dict[str, Any], fallback: Dict[str, Any], fields: Tuple[str, ...]) -> Dict[str, Any]:
    merged = dict(base)
    for field in fields:
        if merged.get(field) in (None, "") and fallback.get(field) not in (None, ""):
            merged[field] = fallback.get(field)
    return merged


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


def _is_next_trading_day(curr: date, nxt: date) -> bool:
    probe = curr + timedelta(days=1)
    while probe.weekday() >= 5:
        probe += timedelta(days=1)
    return probe == nxt


def _next_trading_day_map(session_dates: List[str]) -> Dict[str, str]:
    parsed = sorted(date.fromisoformat(x) for x in session_dates)
    out: Dict[str, str] = {}
    for idx, curr in enumerate(parsed[:-1]):
        nxt = parsed[idx + 1]
        if _is_next_trading_day(curr, nxt):
            out[curr.isoformat()] = nxt.isoformat()
    return out


def _build_snapshot_state(
    snapshot_paths: List[Path],
    target_dates: List[str],
) -> Tuple[
    Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]],
    Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
]:
    wanted = set(target_dates)
    minute_state: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]] = defaultdict(list)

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
                row["_minute_bucket"] = dt.replace(second=0, microsecond=0).isoformat()

                minute_key = (session_date, row["_minute_bucket"], symbol)
                existing = minute_state[minute_key].get(option_type)
                if existing is None or dt >= existing["_dt"]:
                    minute_state[minute_key][option_type] = (
                        _merge_missing_fields(row, existing, ORDER_GAP_FIELDS) if existing is not None else row
                    )
                elif existing is not None:
                    minute_state[minute_key][option_type] = _merge_missing_fields(existing, row, ORDER_GAP_FIELDS)

                strike = _safe_float(row.get("strike"))
                price = _entry_price(row)
                expiry_date = str(row.get("expiry_date") or "").strip()
                if strike is not None and expiry_date and price is not None and price > 0.0:
                    contract_paths[(symbol, option_type, float(strike), expiry_date)].append((dt, float(price)))

    deduped_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]] = {}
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
        deduped_paths[key] = deduped
    return minute_state, deduped_paths


def _window_metrics(quotes: List[Tuple[datetime, float]], entry_price: float, target_mult: float) -> Tuple[bool, Optional[float], Optional[float]]:
    if not quotes or entry_price <= 0.0:
        return False, None, None
    target = entry_price * target_mult
    hit_dt: Optional[datetime] = None
    max_quote = entry_price
    for dt, quote in quotes:
        max_quote = max(max_quote, quote)
        if hit_dt is None and quote >= target:
            hit_dt = dt
    return bool(hit_dt is not None), (round(((max_quote / entry_price) - 1.0) * 100.0, 4)), (round((hit_dt - quotes[0][0]).total_seconds() / 60.0, 4) if hit_dt is not None else None)


def _future_windows(
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
    *,
    symbol: str,
    option_type: str,
    strike: float,
    expiry_date: str,
    entry_dt: datetime,
    entry_price: float,
    next_session_date: Optional[str],
) -> Dict[str, Any]:
    path = contract_paths.get((symbol, option_type, float(strike), expiry_date)) or []
    future = [(dt, px) for dt, px in path if dt > entry_dt and px > 0.0]
    same_day = entry_dt.date().isoformat()
    entry_plus_30 = entry_dt + timedelta(minutes=30)

    next_open_dt = None
    next_60_dt = None
    if next_session_date:
        next_date_obj = date.fromisoformat(next_session_date)
        next_open_dt = datetime.combine(next_date_obj, MARKET_OPEN, tzinfo=IST)
        next_60_dt = next_open_dt + timedelta(minutes=60)

    same_day_30 = [(dt, px) for dt, px in future if dt.date().isoformat() == same_day and dt <= entry_plus_30]
    same_day_post30 = [(dt, px) for dt, px in future if dt.date().isoformat() == same_day and dt > entry_plus_30]
    next_day_60 = []
    next_day_full = []
    if next_open_dt is not None and next_60_dt is not None:
        next_day_60 = [(dt, px) for dt, px in future if next_open_dt <= dt <= next_60_dt]
        next_day_full = [(dt, px) for dt, px in future if dt.date().isoformat() == next_session_date]

    def _hits(quotes: List[Tuple[datetime, float]]) -> Dict[str, Any]:
        if not quotes or entry_price <= 0.0:
            return {
                "ready": False,
                "hit_1p5x": False,
                "hit_2p0x": False,
                "max_return_pct": None,
            }
        max_quote = max(px for _, px in quotes)
        return {
            "ready": True,
            "hit_1p5x": bool(max_quote >= entry_price * 1.5),
            "hit_2p0x": bool(max_quote >= entry_price * 2.0),
            "max_return_pct": round(((max_quote / entry_price) - 1.0) * 100.0, 4),
        }

    same30 = _hits(same_day_30)
    post30 = _hits(same_day_post30)
    nd60 = _hits(next_day_60)
    ndfull = _hits(next_day_full)

    return {
        "same_day_30_quotes": int(len(same_day_30)),
        "same_day_post30_quotes": int(len(same_day_post30)),
        "next_day_60_quotes": int(len(next_day_60)),
        "next_day_full_quotes": int(len(next_day_full)),
        "hit_1p5x_30m": bool(same30["hit_1p5x"]),
        "hit_2p0x_30m": bool(same30["hit_2p0x"]),
        "max_return_30m_pct": same30["max_return_pct"],
        "hit_1p5x_post30_same_day": bool(post30["hit_1p5x"]),
        "hit_2p0x_post30_same_day": bool(post30["hit_2p0x"]),
        "max_return_post30_same_day_pct": post30["max_return_pct"],
        "next_day_ready": bool(ndfull["ready"]),
        "hit_1p5x_next_day_60m": bool(nd60["hit_1p5x"]),
        "hit_2p0x_next_day_60m": bool(nd60["hit_2p0x"]),
        "max_return_next_day_60m_pct": nd60["max_return_pct"],
        "hit_1p5x_next_day_full": bool(ndfull["hit_1p5x"]),
        "hit_2p0x_next_day_full": bool(ndfull["hit_2p0x"]),
        "max_return_next_day_full_pct": ndfull["max_return_pct"],
    }


def _build_rows(
    minute_state: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]],
    contract_paths: Dict[Tuple[str, str, str, float, str], List[Tuple[datetime, float]]],
    next_day_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    selected_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for key, state in minute_state.items():
        chosen = _selected_from_state(state)
        if chosen is None:
            continue
        selected_map[key] = chosen

    next_day_same_side_first60: Dict[Tuple[str, str], Dict[str, bool]] = defaultdict(lambda: {"CE": False, "PE": False})
    for (session_date, minute_bucket, symbol), chosen in list(selected_map.items()):
        dt = _parse_dt(minute_bucket)
        if dt is None:
            continue
        open_dt = datetime.combine(dt.date(), MARKET_OPEN, tzinfo=IST)
        if dt > open_dt + timedelta(minutes=60):
            continue
        side = str(chosen.get("option_type") or "").upper().strip()
        if side in {"CE", "PE"}:
            next_day_same_side_first60[(session_date, symbol)][side] = True

    rows: List[Dict[str, Any]] = []
    prev_pair_state: Dict[Tuple[str, str], Dict[str, Any]] = {}
    sorted_keys = sorted(selected_map.keys(), key=lambda x: (x[0], x[1], x[2]))
    for key in sorted_keys:
        session_date, minute_bucket, symbol = key
        if symbol in INDEX_SYMBOLS:
            continue
        nifty_row = selected_map.get((session_date, minute_bucket, INDEX_SYMBOL))
        if nifty_row is None:
            continue
        state = minute_state.get(key) or {}
        ce = state.get("CE")
        pe = state.get("PE")
        pair_available = bool(ce and pe)
        chosen = selected_map[key]
        selected_side = str(chosen.get("option_type") or "").upper().strip()
        if selected_side not in {"CE", "PE"}:
            continue
        entry_dt = chosen["_dt"]
        entry_price = _entry_price(chosen)
        strike = _safe_float(chosen.get("strike"))
        expiry_date = str(chosen.get("expiry_date") or "").strip()
        if entry_price is None or strike is None or not expiry_date:
            continue

        selected_raw_edge = None
        selected_tick_volume_edge = None
        selected_tick_oi_edge = None
        supportive_buy_gap = None
        supportive_sell_gap = None
        selected_buy_gap = None
        selected_sell_gap = None
        if pair_available and ce and pe:
            ce_conf = _confidence(ce)
            pe_conf = _confidence(pe)
            if ce_conf is not None and pe_conf is not None:
                raw_spread = float(ce_conf) - float(pe_conf)
                selected_raw_edge = raw_spread if selected_side == "CE" else -raw_spread
            ce_v = _safe_float(ce.get("tick_volume_delta"))
            pe_v = _safe_float(pe.get("tick_volume_delta"))
            if ce_v is not None and pe_v is not None:
                selected_tick_volume_edge = float(ce_v - pe_v) if selected_side == "CE" else float(pe_v - ce_v)
            ce_oi = _safe_float(ce.get("tick_oi_delta"))
            pe_oi = _safe_float(pe.get("tick_oi_delta"))
            if ce_oi is not None and pe_oi is not None:
                selected_tick_oi_edge = float(ce_oi - pe_oi) if selected_side == "CE" else float(pe_oi - ce_oi)
            ce_buy = _safe_float(ce.get("contract_total_buy_qty"))
            pe_buy = _safe_float(pe.get("contract_total_buy_qty"))
            ce_sell = _safe_float(ce.get("contract_total_sell_qty"))
            pe_sell = _safe_float(pe.get("contract_total_sell_qty"))
            if ce_buy is not None and pe_buy is not None:
                selected_buy_gap = float(ce_buy - pe_buy) if selected_side == "CE" else float(pe_buy - ce_buy)
                supportive_buy_gap = selected_buy_gap
            if ce_sell is not None and pe_sell is not None:
                selected_sell_gap = float(ce_sell - pe_sell) if selected_side == "CE" else float(pe_sell - ce_sell)
                supportive_sell_gap = float(pe_sell - ce_sell) if selected_side == "CE" else float(ce_sell - pe_sell)

        prev = prev_pair_state.get((session_date, symbol)) if pair_available else None
        selected_raw_edge_change = None
        selected_tick_volume_edge_change = None
        supportive_buy_gap_change = None
        supportive_sell_gap_change = None
        if prev:
            if selected_raw_edge is not None and prev.get("selected_raw_edge") is not None:
                selected_raw_edge_change = float(selected_raw_edge) - float(prev["selected_raw_edge"])
            if selected_tick_volume_edge is not None and prev.get("selected_tick_volume_edge") is not None:
                selected_tick_volume_edge_change = float(selected_tick_volume_edge) - float(prev["selected_tick_volume_edge"])
            if supportive_buy_gap is not None and prev.get("supportive_buy_gap") is not None:
                supportive_buy_gap_change = float(supportive_buy_gap) - float(prev["supportive_buy_gap"])
            if supportive_sell_gap is not None and prev.get("supportive_sell_gap") is not None:
                supportive_sell_gap_change = float(supportive_sell_gap) - float(prev["supportive_sell_gap"])

        if pair_available:
            prev_pair_state[(session_date, symbol)] = {
                "selected_raw_edge": selected_raw_edge,
                "selected_tick_volume_edge": selected_tick_volume_edge,
                "supportive_buy_gap": supportive_buy_gap,
                "supportive_sell_gap": supportive_sell_gap,
            }

        next_session_date = next_day_map.get(session_date)
        future_windows = _future_windows(
            contract_paths,
            symbol=symbol,
            option_type=selected_side,
            strike=float(strike),
            expiry_date=expiry_date,
            entry_dt=entry_dt,
            entry_price=float(entry_price),
            next_session_date=next_session_date,
        )

        row = {
            "session_date": session_date,
            "minute_bucket": minute_bucket,
            "symbol": symbol,
            "selected_side": selected_side,
            "against_nifty": str(nifty_row.get("option_type") or "").upper().strip() != selected_side,
            "auto_quality_pass": _to_bool(chosen.get("auto_quality_pass")),
            "abs_steps_from_atm": _safe_float(chosen.get("abs_steps_from_atm")),
            "distance_bucket": _distance_bucket(_safe_float(chosen.get("abs_steps_from_atm"))),
            "pair_available": pair_available,
            "selected_confidence_pct": _confidence(chosen),
            "selection_confidence_pct": _selection_confidence(chosen),
            "selected_raw_edge": selected_raw_edge,
            "selected_raw_edge_change": selected_raw_edge_change,
            "selected_tick_volume_edge": selected_tick_volume_edge,
            "selected_tick_volume_edge_change": selected_tick_volume_edge_change,
            "selected_tick_oi_edge": selected_tick_oi_edge,
            "supportive_buy_gap": supportive_buy_gap,
            "supportive_sell_gap": supportive_sell_gap,
            "selected_buy_gap": selected_buy_gap,
            "selected_sell_gap": selected_sell_gap,
            "supportive_buy_gap_change": supportive_buy_gap_change,
            "supportive_sell_gap_change": supportive_sell_gap_change,
            "modern_order_gap_ready": supportive_buy_gap is not None or supportive_sell_gap is not None,
            "next_session_date": next_session_date,
            "next_day_same_side_first60": bool(next_session_date and next_day_same_side_first60.get((next_session_date, symbol), {}).get(selected_side, False)),
            **future_windows,
        }
        row["late_or_next_1p5x_after_miss30"] = bool(
            (not row["hit_1p5x_30m"])
            and (row["hit_1p5x_post30_same_day"] or row["hit_1p5x_next_day_full"])
        )
        row["late_or_next_2p0x_after_miss30"] = bool(
            (not row["hit_2p0x_30m"])
            and (row["hit_2p0x_post30_same_day"] or row["hit_2p0x_next_day_full"])
        )
        rows.append(row)
    return rows


def _rollup(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    next_day_ready = [row for row in rows if bool(row.get("next_day_ready"))]
    miss30 = [row for row in rows if not bool(row.get("hit_1p5x_30m"))]
    return {
        "rows": int(len(rows)),
        "next_day_ready_rows": int(len(next_day_ready)),
        "selected_pe_share": _round_or_none(sum(1 for row in rows if row.get("selected_side") == "PE") / max(1, len(rows))),
        "against_nifty_share": _round_or_none(sum(1 for row in rows if bool(row.get("against_nifty"))) / max(1, len(rows))),
        "auto_quality_pass_rate": _round_or_none(sum(1 for row in rows if bool(row.get("auto_quality_pass"))) / max(1, len(rows))),
        "hit_rate_1p5x_30m": _round_or_none(sum(1 for row in rows if bool(row.get("hit_1p5x_30m"))) / max(1, len(rows))),
        "hit_rate_2p0x_30m": _round_or_none(sum(1 for row in rows if bool(row.get("hit_2p0x_30m"))) / max(1, len(rows))),
        "hit_rate_1p5x_post30_same_day": _round_or_none(sum(1 for row in rows if bool(row.get("hit_1p5x_post30_same_day"))) / max(1, len(rows))),
        "hit_rate_2p0x_post30_same_day": _round_or_none(sum(1 for row in rows if bool(row.get("hit_2p0x_post30_same_day"))) / max(1, len(rows))),
        "hit_rate_1p5x_next_day_60m": _round_or_none(sum(1 for row in next_day_ready if bool(row.get("hit_1p5x_next_day_60m"))) / max(1, len(next_day_ready))) if next_day_ready else None,
        "hit_rate_2p0x_next_day_60m": _round_or_none(sum(1 for row in next_day_ready if bool(row.get("hit_2p0x_next_day_60m"))) / max(1, len(next_day_ready))) if next_day_ready else None,
        "hit_rate_1p5x_next_day_full": _round_or_none(sum(1 for row in next_day_ready if bool(row.get("hit_1p5x_next_day_full"))) / max(1, len(next_day_ready))) if next_day_ready else None,
        "hit_rate_2p0x_next_day_full": _round_or_none(sum(1 for row in next_day_ready if bool(row.get("hit_2p0x_next_day_full"))) / max(1, len(next_day_ready))) if next_day_ready else None,
        "late_or_next_rescue_rate_1p5x_after_miss30": _round_or_none(sum(1 for row in miss30 if bool(row.get("late_or_next_1p5x_after_miss30"))) / max(1, len(miss30))) if miss30 else None,
        "late_or_next_rescue_rate_2p0x_after_miss30": _round_or_none(sum(1 for row in miss30 if bool(row.get("late_or_next_2p0x_after_miss30"))) / max(1, len(miss30))) if miss30 else None,
        "median_max_return_30m_pct": _round_or_none(_median(row.get("max_return_30m_pct") for row in rows)),
        "median_max_return_post30_same_day_pct": _round_or_none(_median(row.get("max_return_post30_same_day_pct") for row in rows)),
        "median_max_return_next_day_60m_pct": _round_or_none(_median(row.get("max_return_next_day_60m_pct") for row in next_day_ready)) if next_day_ready else None,
        "median_max_return_next_day_full_pct": _round_or_none(_median(row.get("max_return_next_day_full_pct") for row in next_day_ready)) if next_day_ready else None,
        "avg_selected_raw_edge": _round_or_none(_mean(row.get("selected_raw_edge") for row in rows)),
        "avg_selected_raw_edge_change": _round_or_none(_mean(row.get("selected_raw_edge_change") for row in rows)),
        "avg_selected_tick_volume_edge": _round_or_none(_mean(row.get("selected_tick_volume_edge") for row in rows)),
        "avg_selected_tick_volume_edge_change": _round_or_none(_mean(row.get("selected_tick_volume_edge_change") for row in rows)),
        "avg_supportive_buy_gap": _round_or_none(_mean(row.get("supportive_buy_gap") for row in rows)),
        "avg_supportive_sell_gap": _round_or_none(_mean(row.get("supportive_sell_gap") for row in rows)),
    }


def _screen_rollups(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}

    def _add(name: str, subset: List[Dict[str, Any]]) -> None:
        if len(subset) >= 10:
            out[name] = _rollup(subset)

    pair_rows = [row for row in rows if bool(row.get("pair_available"))]
    modern_gap_rows = [row for row in rows if bool(row.get("modern_order_gap_ready"))]

    _add("pair_all", pair_rows)
    _add("flow_pos", [row for row in pair_rows if row.get("selected_tick_volume_edge") is not None and float(row["selected_tick_volume_edge"]) > 0.0])
    _add("flow_nonpos", [row for row in pair_rows if row.get("selected_tick_volume_edge") is not None and float(row["selected_tick_volume_edge"]) <= 0.0])
    _add("raw_gap_widening_pos", [row for row in pair_rows if row.get("selected_raw_edge_change") is not None and float(row["selected_raw_edge_change"]) > 0.0])
    _add("raw_gap_widening_nonpos", [row for row in pair_rows if row.get("selected_raw_edge_change") is not None and float(row["selected_raw_edge_change"]) <= 0.0])
    _add(
        "against_step_le_1",
        [
            row for row in pair_rows
            if bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ],
    )
    _add(
        "against_step_le_1_flow_pos",
        [
            row for row in pair_rows
            if bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and row.get("selected_tick_volume_edge") is not None
            and float(row["selected_tick_volume_edge"]) > 0.0
        ],
    )
    _add(
        "against_step_le_1_raw_gap_widening_pos",
        [
            row for row in pair_rows
            if bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and row.get("selected_raw_edge_change") is not None
            and float(row["selected_raw_edge_change"]) > 0.0
        ],
    )
    _add(
        "against_step_le_1_nextday_repeat",
        [
            row for row in pair_rows
            if bool(row.get("against_nifty"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
            and bool(row.get("next_day_same_side_first60"))
        ],
    )
    _add("supportive_buy_gap_pos", [row for row in modern_gap_rows if row.get("supportive_buy_gap") is not None and float(row["supportive_buy_gap"]) > 0.0])
    _add("supportive_buy_gap_nonpos", [row for row in modern_gap_rows if row.get("supportive_buy_gap") is not None and float(row["supportive_buy_gap"]) <= 0.0])
    _add("supportive_sell_gap_pos", [row for row in modern_gap_rows if row.get("supportive_sell_gap") is not None and float(row["supportive_sell_gap"]) > 0.0])
    _add("supportive_sell_gap_nonpos", [row for row in modern_gap_rows if row.get("supportive_sell_gap") is not None and float(row["supportive_sell_gap"]) <= 0.0])
    _add(
        "supportive_sell_gap_pos_nextday_repeat",
        [
            row for row in modern_gap_rows
            if row.get("supportive_sell_gap") is not None
            and float(row["supportive_sell_gap"]) > 0.0
            and bool(row.get("next_day_same_side_first60"))
        ],
    )
    return out


def _correlations(rows: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    pair_rows = [row for row in rows if bool(row.get("pair_available"))]
    next_ready = [row for row in pair_rows if bool(row.get("next_day_ready"))]
    return {
        "selected_tick_volume_edge_vs_post30_same_day_1p5x": _round_or_none(
            _corr(
                [row.get("selected_tick_volume_edge") for row in pair_rows],
                [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in pair_rows],
            )
        ),
        "selected_raw_edge_change_vs_post30_same_day_1p5x": _round_or_none(
            _corr(
                [row.get("selected_raw_edge_change") for row in pair_rows],
                [1.0 if bool(row.get("hit_1p5x_post30_same_day")) else 0.0 for row in pair_rows],
            )
        ),
        "selected_tick_volume_edge_vs_next_day_full_1p5x": _round_or_none(
            _corr(
                [row.get("selected_tick_volume_edge") for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "selected_raw_edge_change_vs_next_day_full_1p5x": _round_or_none(
            _corr(
                [row.get("selected_raw_edge_change") for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "supportive_sell_gap_vs_next_day_full_1p5x": _round_or_none(
            _corr(
                [row.get("supportive_sell_gap") for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
        "next_day_same_side_first60_vs_next_day_full_1p5x": _round_or_none(
            _corr(
                [1.0 if bool(row.get("next_day_same_side_first60")) else 0.0 for row in next_ready],
                [1.0 if bool(row.get("hit_1p5x_next_day_full")) else 0.0 for row in next_ready],
            )
        ),
    }


def _markdown_report(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock Intent / Gap Long-Horizon Research")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- Session dates: `{', '.join(payload.get('session_dates') or [])}`")
    lines.append(f"- Row sample: `{payload.get('rows_count')}`")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    overall = payload.get("overall") or {}
    lines.append(
        f"- rows=`{overall.get('rows')}` next_day_ready=`{overall.get('next_day_ready_rows')}` "
        f"30m_1.5x=`{overall.get('hit_rate_1p5x_30m')}` "
        f"post30_same_day_1.5x=`{overall.get('hit_rate_1p5x_post30_same_day')}` "
        f"next_day_full_1.5x=`{overall.get('hit_rate_1p5x_next_day_full')}` "
        f"late_or_next_rescue_1.5x=`{overall.get('late_or_next_rescue_rate_1p5x_after_miss30')}`"
    )
    lines.append("")
    lines.append("## Correlations")
    lines.append("")
    for key, value in list((payload.get("correlations") or {}).items()):
        lines.append(f"- `{key}` = `{value}`")
    lines.append("")
    lines.append("## Screens")
    lines.append("")
    for key, row in list((payload.get("screen_rollups") or {}).items()):
        lines.append(
            f"- `{key}`: rows=`{row.get('rows')}` 30m_1.5x=`{row.get('hit_rate_1p5x_30m')}` "
            f"post30_same_day_1.5x=`{row.get('hit_rate_1p5x_post30_same_day')}` "
            f"next_day_full_1.5x=`{row.get('hit_rate_1p5x_next_day_full')}` "
            f"late_or_next_rescue_1.5x=`{row.get('late_or_next_rescue_rate_1p5x_after_miss30')}`"
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_analysis(snapshot_paths: List[Path], include_dates: List[str], min_date: str, max_date: str) -> Dict[str, Any]:
    target_dates = _wanted_dates(snapshot_paths, include_dates, min_date, max_date)
    minute_state, contract_paths = _build_snapshot_state(snapshot_paths, target_dates)
    next_day_map = _next_trading_day_map(target_dates)
    rows = _build_rows(minute_state, contract_paths, next_day_map)
    payload: Dict[str, Any] = {
        "generated_at": _now_ist().isoformat(),
        "snapshot_paths": [str(path.resolve()) for path in snapshot_paths if path.exists()],
        "session_dates": target_dates,
        "next_day_map": next_day_map,
        "rows_count": int(len(rows)),
        "overall": _rollup(rows),
        "screen_rollups": _screen_rollups(rows),
        "correlations": _correlations(rows),
    }
    return payload


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    include_dates = [x.strip() for x in str(args.include_dates or "").split(",") if x.strip()]
    payload = run_analysis(snapshot_paths, include_dates, str(args.min_date or "").strip(), str(args.max_date or "").strip())

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"stock_intent_gap_long_horizon_{stamp}.json"
    md_path = LOGS_DIR / f"stock_intent_gap_long_horizon_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "stock_intent_gap_long_horizon_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(payload), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
