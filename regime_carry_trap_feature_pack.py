#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
DEFAULT_SNAPSHOT_PATHS = [
    ROOT / "data" / "live_intraday_snapshots.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots1.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots2.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots3.jsonl",
]
VIRTUAL_CONTRACT_TRUTH_PATH = ROOT / "data" / "virtual_contract_truth.json"
ARTIFACT_DIR = ROOT / "artifacts" / "research_feature_packs"
LOG_DIR = ROOT / "logs"

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX"}
MARKET_OPEN_MINUTE = (9 * 60) + 15
SESSION_MATCH_TOLERANCE_MIN = 20.0
LIVE_SOURCE_TOKENS = ("LIVE", "WS", "DHAN", "UPSTOX")
TIMING_REASON_TOKENS = (
    "opening_window_expired",
    "window_over",
    "window_too_short",
    "late_session",
    "late_for_buyer",
)
ENTRY_RISK_REASON_TOKENS = (
    "entry_price_outside_optimal_zone",
    "moneyness_too_far",
    "spread_too_wide",
    "liquidity_too_low",
)

FEATURE_SCHEMA_FIELDS: List[Tuple[str, str, str]] = [
    ("effective_confidence_pct", "current", "Effective confidence"),
    ("selected_side_total_oi", "current", "Selected-side total OI"),
    ("selected_side_total_volume", "current", "Selected-side total volume"),
    ("selected_side_oi_share_pct", "current", "Selected-side OI share"),
    ("selected_side_volume_share_pct", "current", "Selected-side volume share"),
    ("selected_side_oi_intraday_change_pct", "carry", "Selected-side OI change vs session open"),
    ("selected_side_volume_intraday_change_pct", "carry", "Selected-side volume change vs session open"),
    ("selected_side_oi_day1_same_time_change_pct", "carry", "Selected-side OI change vs prior day"),
    ("selected_side_oi_day2_same_time_change_pct", "carry", "Selected-side OI change vs 2 days back"),
    ("carry_oi_persist_days", "carry", "Positive OI persistence days"),
    ("selected_week_iv_15m", "iv_term", "Selected-side weekly IV 15m"),
    ("selected_month_iv_15m", "iv_term", "Selected-side monthly IV 15m"),
    ("selected_iv_term_spread_15m", "iv_term", "Selected-side front-back IV spread"),
    ("skew_week_iv_15m", "iv_term", "Weekly PE-CE IV spread"),
    ("skew_month_iv_15m", "iv_term", "Monthly PE-CE IV spread"),
    ("selected_front_iv_pct_rank", "iv_term", "Selected-side IV percentile rank"),
    ("expected_daily_move_pct", "gap", "Expected daily move from front IV"),
    ("underlying_gap_pct", "gap", "Underlying gap vs prior close"),
    ("underlying_move_from_open_pct", "gap", "Underlying move from session open"),
    ("gap_vs_implied_move_pct", "gap", "Gap as % of implied daily move"),
    ("realized_vs_implied_move_pct", "gap", "Gap plus intraday move as % of implied daily move"),
    ("gap_paid_already_flag", "gap", "Gap already paid flag"),
    ("late_signal_flag", "trap", "Late signal flag"),
    ("dual_pressure_flag", "trap", "Dual-pressure flag"),
    ("entry_zone_risk_flag", "trap", "Entry zone / moneyness risk flag"),
    ("liquidity_stress_proxy_flag", "trap", "Liquidity stress proxy"),
    ("trap_proxy_score", "trap", "Trap proxy score"),
    ("no_fresh_entry_flag", "trap", "No fresh entry flag"),
    ("regime_phase_proxy", "regime", "Regime phase proxy"),
]


@dataclass
class _SessionSeries:
    minutes: List[float]
    oi_values: List[Optional[float]]
    volume_values: List[Optional[float]]


def _to_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if not np.isfinite(out):
        return None
    return float(out)


def _parse_dt(value: Any) -> Optional[datetime]:
    txt = str(value or "").strip()
    if not txt:
        return None
    try:
        return datetime.fromisoformat(txt.replace("Z", "+00:00"))
    except Exception:
        pass
    raw = _to_float(value)
    if raw is None:
        return None
    try:
        return datetime.fromtimestamp(float(raw))
    except Exception:
        return None


def _build_contract_key(symbol: Any, option_type: Any, expiry: Any, strike: Any) -> str:
    sym = str(symbol or "").strip().upper()
    side = str(option_type or "").strip().upper()
    exp = str(expiry or "").strip()
    try:
        strike_val = int(float(strike or 0))
    except Exception:
        strike_val = 0
    return f"{sym}|{side}|{exp}|{strike_val}"


def _first_non_empty(values: Iterable[Any]) -> Any:
    for value in values:
        if value in (None, "", [], {}):
            continue
        return value
    return None


def _normalize_snapshot_paths(snapshot_paths: Any) -> List[Path]:
    if isinstance(snapshot_paths, (str, Path)):
        paths = [Path(snapshot_paths)]
    else:
        paths = [Path(p) for p in list(snapshot_paths or [])]
    out: List[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _safe_pct_change(current: Optional[float], base: Optional[float]) -> Optional[float]:
    if current is None or base is None or base == 0:
        return None
    return round(((float(current) - float(base)) / float(base)) * 100.0, 6)


def _classify_coverage(present: int, total: int) -> Tuple[float, str]:
    pct = (float(present) * 100.0 / float(total)) if total > 0 else 0.0
    if pct >= 80.0:
        status = "READY"
    elif pct >= 10.0:
        status = "PARTIAL"
    else:
        status = "MISSING"
    return round(pct, 2), status


def _load_lot_size_map(contract_truth_path: Any) -> Dict[str, float]:
    path = Path(contract_truth_path)
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    symbols = payload.get("symbols") if isinstance(payload, dict) else {}
    if not isinstance(symbols, dict):
        return {}
    out: Dict[str, float] = {}
    for symbol, meta in symbols.items():
        if not isinstance(meta, dict):
            continue
        lot_size = _to_float(meta.get("lot_size"))
        if lot_size is None or lot_size <= 0:
            continue
        out[str(symbol or "").strip().upper()] = float(lot_size)
    return out


def _depth_support_from_qty(total_buy_qty: Any, total_sell_qty: Any, lot_size: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    buy_qty = _to_float(total_buy_qty)
    sell_qty = _to_float(total_sell_qty)
    depth_qty: Optional[float] = None
    if buy_qty is not None and buy_qty > 0 and sell_qty is not None and sell_qty > 0:
        depth_qty = float(min(buy_qty, sell_qty))
    elif buy_qty is not None and buy_qty > 0:
        depth_qty = float(buy_qty)
    elif sell_qty is not None and sell_qty > 0:
        depth_qty = float(sell_qty)
    if depth_qty is None or depth_qty <= 0:
        return None, None
    depth_lots = None
    if lot_size is not None and lot_size > 0:
        depth_lots = float(depth_qty / float(lot_size))
    return round(float(depth_qty), 6), (round(float(depth_lots), 6) if depth_lots is not None else None)


def _minutes_from_open(ts_iso: str) -> Optional[float]:
    dt = _parse_dt(ts_iso)
    if dt is None:
        return None
    minute_of_day = (dt.hour * 60) + dt.minute + (dt.second / 60.0)
    return round(float(minute_of_day - MARKET_OPEN_MINUTE), 6)


def _session_bucket(minutes_from_open: Optional[float]) -> str:
    if minutes_from_open is None:
        return "UNKNOWN"
    minute = float(minutes_from_open)
    if minute < 0:
        return "PRE_OPEN"
    if minute < 30:
        return "OPEN"
    if minute < 90:
        return "EARLY"
    if minute < 210:
        return "MID"
    return "LATE"


def _canonical_segment_type(symbol: Any, raw_segment: Any) -> str:
    symbol_txt = str(symbol or "").strip().upper()
    segment = str(raw_segment or "").strip().upper()
    if segment in {"INDEX", "INTRADAY_INDEX_15M"}:
        return "INTRADAY_INDEX_15M"
    if segment in {"STOCK", "INTRADAY_STOCKS_15M"}:
        return "INTRADAY_STOCKS_15M"
    if not segment:
        return "INTRADAY_INDEX_15M" if symbol_txt in INDEX_SYMBOLS else "INTRADAY_STOCKS_15M"
    if "INDEX" in segment:
        return "INTRADAY_INDEX_15M"
    if "STOCK" in segment:
        return "INTRADAY_STOCKS_15M"
    return segment


def _is_live_source(value: Any) -> bool:
    txt = str(value or "").strip().upper()
    return bool(txt) and any(token in txt for token in LIVE_SOURCE_TOKENS)


def _nearest_session_value(series: _SessionSeries, minute_value: Optional[float]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if minute_value is None or not series.minutes:
        return None, None, None
    target = float(minute_value)
    pos = bisect_left(series.minutes, target)
    candidates: List[int] = []
    if pos < len(series.minutes):
        candidates.append(pos)
    if pos > 0:
        candidates.append(pos - 1)
    if not candidates:
        return None, None, None
    best_idx = min(candidates, key=lambda idx: abs(float(series.minutes[idx]) - target))
    diff = abs(float(series.minutes[best_idx]) - target)
    if diff > SESSION_MATCH_TOLERANCE_MIN:
        return None, None, None
    return series.oi_values[best_idx], series.volume_values[best_idx], round(float(diff), 6)


def _median_from_rows(rows: List[Dict[str, Any]], field: str) -> Optional[float]:
    values = [_to_float(row.get(field)) for row in rows]
    values = [value for value in values if value is not None]
    if values:
        return round(float(np.median(values)), 6)
    return None


def _iter_snapshot_events(
    snapshot_paths: List[Path],
    lot_size_map: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    raw_events: List[Dict[str, Any]] = []
    used_paths: List[str] = []
    for snapshot_path in snapshot_paths:
        if not snapshot_path.exists():
            continue
        used_paths.append(str(snapshot_path))
        with snapshot_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                txt = str(raw_line or "").strip()
                if not txt:
                    continue
                try:
                    row = json.loads(txt)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                ts_dt = _parse_dt(row.get("ts_iso") or row.get("ts"))
                if ts_dt is None:
                    continue
                symbol = str(row.get("symbol") or "").strip().upper()
                selected_side = str(
                    row.get("selected_side") or row.get("side") or row.get("option_type") or ""
                ).strip().upper()
                option_row_side = str(row.get("option_type") or row.get("side") or "").strip().upper()
                expiry = row.get("expiry_date") or row.get("expiry")
                strike = row.get("strike")
                contract_key = str(row.get("selected_contract_key") or "").strip().upper()
                if not contract_key and symbol and selected_side and expiry and strike not in (None, ""):
                    contract_key = _build_contract_key(symbol, selected_side, expiry, strike)
                contract_ltp = _to_float(
                    row.get("contract_ltp") or row.get("contract_current_price") or row.get("current_price")
                )
                if not symbol or not selected_side or not contract_key or contract_ltp is None or contract_ltp <= 0:
                    continue
                contract_total_buy_qty = _to_float(row.get("contract_total_buy_qty"))
                contract_total_sell_qty = _to_float(row.get("contract_total_sell_qty"))
                derived_depth_qty, derived_depth_lots = _depth_support_from_qty(
                    contract_total_buy_qty,
                    contract_total_sell_qty,
                    lot_size_map.get(symbol),
                )
                raw_events.append(
                    {
                        "ts_iso": ts_dt.isoformat(),
                        "trade_date": ts_dt.date().isoformat(),
                        "event_ts": float(ts_dt.timestamp()),
                        "symbol": symbol,
                        "segment_type": _canonical_segment_type(symbol, row.get("segment_type")),
                        "selected_side": selected_side,
                        "option_row_side": option_row_side or selected_side,
                        "contract_key": contract_key,
                        "expiry": str(expiry or "").strip(),
                        "strike": _to_float(strike),
                        "contract_ltp": float(contract_ltp),
                        "selection_confidence_pct": _to_float(row.get("selection_confidence_pct")),
                        "confidence_pct": _to_float(
                            row.get("confidence_pct") or row.get("composite_confidence_pct")
                        ),
                        "signal_age_sec": _to_float(row.get("signal_age_sec")),
                        "signal_origin_age_sec": _to_float(row.get("signal_origin_age_sec")),
                        "entry_block_reason": str(row.get("entry_block_reason") or "").strip(),
                        "entry_block_reason_detail": str(row.get("entry_block_reason_detail") or "").strip(),
                        "trade": str(row.get("trade") or "").strip().upper(),
                        "is_allowed": bool(row.get("is_allowed", False) or str(row.get("trade") or "").strip().upper() == "ALLOWED"),
                        "underlying": _to_float(row.get("underlying")),
                        "underlying_source": str(row.get("underlying_source") or "").strip().upper(),
                        "contract_source": str(row.get("contract_source") or "").strip().upper(),
                        "contract_volume": _to_float(row.get("contract_volume")),
                        "contract_oi": _to_float(row.get("contract_oi")),
                        "contract_total_buy_qty": contract_total_buy_qty,
                        "contract_total_sell_qty": contract_total_sell_qty,
                        "contract_depth_support_qty": _to_float(row.get("contract_depth_support_qty")) or derived_depth_qty,
                        "contract_depth_support_lots": _to_float(row.get("contract_depth_support_lots")) or derived_depth_lots,
                        "side_total_oi": _to_float(row.get("side_total_oi")),
                        "side_total_volume": _to_float(row.get("side_total_volume")),
                        "stock_pressure_dual_pressure_flag": bool(row.get("stock_pressure_dual_pressure_flag", False)),
                        "stock_pressure_weighted_spread_pct": _to_float(row.get("stock_pressure_weighted_spread_pct")),
                        "stock_pressure_breadth_confirm_state": str(row.get("stock_pressure_breadth_confirm_state") or "").strip().upper(),
                    }
                )
    if not raw_events:
        raise RuntimeError("No valid snapshot events found for regime/carry/trap feature pack.")
    return raw_events, used_paths


def _collapse_snapshot_rows(snapshot_paths: Any, *, contract_truth_path: Any) -> Tuple[pd.DataFrame, List[str]]:
    paths = _normalize_snapshot_paths(snapshot_paths)
    lot_size_map = _load_lot_size_map(contract_truth_path)
    raw_events, used_paths = _iter_snapshot_events(paths, lot_size_map)
    collapsed_rows: List[Dict[str, Any]] = []
    raw_events.sort(key=lambda row: (str(row["ts_iso"]), str(row["symbol"]), str(row["contract_key"])))
    grouped = groupby(
        raw_events,
        key=lambda row: (str(row["ts_iso"]), str(row["symbol"]), str(row["contract_key"])),
    )
    for (_ts_iso, _symbol, _contract_key), grp_iter in grouped:
        grp = list(grp_iter)
        selected_side = str(_first_non_empty(row.get("selected_side") for row in grp) or "").strip().upper()
        primary = [
            row for row in grp if str(row.get("option_row_side") or "").strip().upper() == selected_side
        ]
        if not primary:
            primary = grp
        ce_rows = [row for row in grp if str(row.get("option_row_side") or "").strip().upper() == "CE"]
        pe_rows = [row for row in grp if str(row.get("option_row_side") or "").strip().upper() == "PE"]
        row = {
            "ts_iso": str(grp[0]["ts_iso"]),
            "trade_date": str(grp[0]["trade_date"]),
            "event_ts": _median_from_rows(grp, "event_ts"),
            "symbol": str(grp[0]["symbol"]),
            "segment_type": str(_first_non_empty(row.get("segment_type") for row in grp) or ""),
            "selected_side": selected_side,
            "contract_key": str(grp[0]["contract_key"]),
            "expiry": str(_first_non_empty(row.get("expiry") for row in primary) or _first_non_empty(row.get("expiry") for row in grp) or ""),
            "strike": _median_from_rows(primary, "strike"),
            "contract_ltp": _median_from_rows(primary, "contract_ltp"),
            "selection_confidence_pct": _median_from_rows(primary, "selection_confidence_pct"),
            "confidence_pct": _median_from_rows(primary, "confidence_pct"),
            "signal_age_sec": _median_from_rows(primary, "signal_age_sec"),
            "signal_origin_age_sec": _median_from_rows(primary, "signal_origin_age_sec"),
            "entry_block_reason": str(_first_non_empty(row.get("entry_block_reason") for row in primary) or _first_non_empty(row.get("entry_block_reason") for row in grp) or ""),
            "entry_block_reason_detail": str(_first_non_empty(row.get("entry_block_reason_detail") for row in primary) or _first_non_empty(row.get("entry_block_reason_detail") for row in grp) or ""),
            "trade": str(_first_non_empty(row.get("trade") for row in primary) or _first_non_empty(row.get("trade") for row in grp) or ""),
            "is_allowed": any(bool(row.get("is_allowed")) for row in grp),
            "underlying": _median_from_rows(primary, "underlying"),
            "underlying_source": str(_first_non_empty(row.get("underlying_source") for row in primary) or _first_non_empty(row.get("underlying_source") for row in grp) or ""),
            "contract_source": str(_first_non_empty(row.get("contract_source") for row in primary) or _first_non_empty(row.get("contract_source") for row in grp) or ""),
            "contract_volume": _median_from_rows(primary, "contract_volume"),
            "contract_oi": _median_from_rows(primary, "contract_oi"),
            "contract_total_buy_qty": _median_from_rows(primary, "contract_total_buy_qty"),
            "contract_total_sell_qty": _median_from_rows(primary, "contract_total_sell_qty"),
            "contract_depth_support_qty": _median_from_rows(primary, "contract_depth_support_qty"),
            "contract_depth_support_lots": _median_from_rows(primary, "contract_depth_support_lots"),
            "stock_pressure_dual_pressure_flag": any(bool(row.get("stock_pressure_dual_pressure_flag")) for row in grp),
            "stock_pressure_weighted_spread_pct": _median_from_rows(grp, "stock_pressure_weighted_spread_pct"),
            "stock_pressure_breadth_confirm_state": str(_first_non_empty(row.get("stock_pressure_breadth_confirm_state") for row in grp) or ""),
            "dup_rows": int(len(grp)),
            "ce_side_total_oi": _median_from_rows(ce_rows, "side_total_oi") if ce_rows else None,
            "pe_side_total_oi": _median_from_rows(pe_rows, "side_total_oi") if pe_rows else None,
            "ce_side_total_volume": _median_from_rows(ce_rows, "side_total_volume") if ce_rows else None,
            "pe_side_total_volume": _median_from_rows(pe_rows, "side_total_volume") if pe_rows else None,
        }
        row["segment_type"] = _canonical_segment_type(row["symbol"], row["segment_type"])
        selected_side_upper = str(row["selected_side"]).upper()
        if selected_side_upper == "CE":
            row["selected_side_total_oi"] = row["ce_side_total_oi"]
            row["selected_side_total_volume"] = row["ce_side_total_volume"]
            row["opposite_side_total_oi"] = row["pe_side_total_oi"]
            row["opposite_side_total_volume"] = row["pe_side_total_volume"]
        else:
            row["selected_side_total_oi"] = row["pe_side_total_oi"]
            row["selected_side_total_volume"] = row["pe_side_total_volume"]
            row["opposite_side_total_oi"] = row["ce_side_total_oi"]
            row["opposite_side_total_volume"] = row["ce_side_total_volume"]
        total_oi = sum(v for v in [row["ce_side_total_oi"], row["pe_side_total_oi"]] if v not in (None, 0))
        total_volume = sum(v for v in [row["ce_side_total_volume"], row["pe_side_total_volume"]] if v not in (None, 0))
        row["selected_side_oi_share_pct"] = round((float(row["selected_side_total_oi"]) * 100.0) / float(total_oi), 6) if row["selected_side_total_oi"] not in (None, 0) and total_oi > 0 else None
        row["selected_side_volume_share_pct"] = round((float(row["selected_side_total_volume"]) * 100.0) / float(total_volume), 6) if row["selected_side_total_volume"] not in (None, 0) and total_volume > 0 else None
        row["effective_confidence_pct"] = row["selection_confidence_pct"] if row["selection_confidence_pct"] is not None else row["confidence_pct"]
        row["minutes_from_open"] = _minutes_from_open(row["ts_iso"])
        row["session_bucket"] = _session_bucket(row["minutes_from_open"])
        collapsed_rows.append(row)
    frame = pd.DataFrame(collapsed_rows).sort_values(["trade_date", "event_ts", "symbol"]).reset_index(drop=True)
    return frame, used_paths


def _load_iv_wide_frame(db_path: Any, *, symbols: List[str], trade_dates: List[str]) -> pd.DataFrame:
    path = Path(db_path)
    if not path.exists() or not symbols or not trade_dates:
        return pd.DataFrame()
    con = duckdb.connect(str(path), read_only=True)
    try:
        sym_values = ",".join("'" + str(sym).replace("'", "''") + "'" for sym in sorted(set(symbols)))
        date_values = ",".join("'" + str(day).replace("'", "''") + "'" for day in sorted(set(trade_dates)))
        query = f"""
            SELECT
                ts,
                CAST(date AS VARCHAR) AS trade_date,
                symbol,
                UPPER(option_type) AS option_type,
                interval_min,
                UPPER(expiry_flag) AS expiry_flag,
                AVG(iv) AS iv
            FROM intraday_option_rolling_data
            WHERE symbol IN ({sym_values})
              AND CAST(date AS VARCHAR) IN ({date_values})
              AND interval_min IN (15, 60)
              AND UPPER(expiry_flag) IN ('WEEK', 'MONTH')
              AND iv IS NOT NULL
            GROUP BY 1, 2, 3, 4, 5, 6
            ORDER BY ts
        """
        raw = con.execute(query).fetchdf()
    finally:
        con.close()
    if raw.empty:
        return pd.DataFrame()
    raw["event_ts"] = raw["ts"].astype("int64") / 1_000_000_000.0
    raw["col_name"] = (
        raw["option_type"].str.lower()
        + "_"
        + raw["expiry_flag"].str.lower()
        + "_iv_"
        + raw["interval_min"].astype(str)
        + "m"
    )
    wide = (
        raw.pivot_table(
            index=["trade_date", "symbol", "event_ts"],
            columns="col_name",
            values="iv",
            aggfunc="median",
        )
        .reset_index()
        .sort_values(["trade_date", "symbol", "event_ts"])
        .reset_index(drop=True)
    )
    wide.columns.name = None
    return wide


def _merge_iv_features(frame: pd.DataFrame, iv_wide: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    iv_cols = [
        "ce_week_iv_15m",
        "pe_week_iv_15m",
        "ce_month_iv_15m",
        "pe_month_iv_15m",
        "ce_week_iv_60m",
        "pe_week_iv_60m",
        "ce_month_iv_60m",
        "pe_month_iv_60m",
    ]
    if iv_wide.empty:
        for col in iv_cols:
            out[col] = None
    else:
        lhs = out.sort_values(["event_ts", "trade_date", "symbol"]).reset_index(drop=True)
        rhs = iv_wide.sort_values(["event_ts", "trade_date", "symbol"]).reset_index(drop=True)
        merged = pd.merge_asof(
            lhs,
            rhs,
            by=["trade_date", "symbol"],
            on="event_ts",
            direction="backward",
        )
        out = merged
        for col in iv_cols:
            if col not in out.columns:
                out[col] = None
    side_mask_ce = out["selected_side"].astype(str).str.upper() == "CE"
    out["selected_week_iv_15m"] = np.where(side_mask_ce, out["ce_week_iv_15m"], out["pe_week_iv_15m"])
    out["selected_month_iv_15m"] = np.where(side_mask_ce, out["ce_month_iv_15m"], out["pe_month_iv_15m"])
    out["selected_week_iv_60m"] = np.where(side_mask_ce, out["ce_week_iv_60m"], out["pe_week_iv_60m"])
    out["selected_month_iv_60m"] = np.where(side_mask_ce, out["ce_month_iv_60m"], out["pe_month_iv_60m"])
    out["selected_iv_term_spread_15m"] = pd.to_numeric(out["selected_week_iv_15m"], errors="coerce") - pd.to_numeric(out["selected_month_iv_15m"], errors="coerce")
    out["selected_iv_term_spread_60m"] = pd.to_numeric(out["selected_week_iv_60m"], errors="coerce") - pd.to_numeric(out["selected_month_iv_60m"], errors="coerce")
    out["skew_week_iv_15m"] = pd.to_numeric(out["pe_week_iv_15m"], errors="coerce") - pd.to_numeric(out["ce_week_iv_15m"], errors="coerce")
    out["skew_month_iv_15m"] = pd.to_numeric(out["pe_month_iv_15m"], errors="coerce") - pd.to_numeric(out["ce_month_iv_15m"], errors="coerce")
    out["selected_front_iv_15m"] = pd.to_numeric(out["selected_week_iv_15m"], errors="coerce")
    out.loc[out["selected_front_iv_15m"].isna(), "selected_front_iv_15m"] = pd.to_numeric(
        out.loc[out["selected_front_iv_15m"].isna(), "selected_month_iv_15m"], errors="coerce"
    )
    out["expected_daily_move_pct"] = pd.to_numeric(out["selected_front_iv_15m"], errors="coerce") / np.sqrt(365.0)
    out["selected_front_iv_pct_rank"] = (
        out.groupby(["symbol", "selected_side"])["selected_front_iv_15m"].rank(method="average", pct=True)
    )
    out["selected_term_spread_pct_rank"] = (
        out.groupby(["symbol", "selected_side"])["selected_iv_term_spread_15m"].rank(method="average", pct=True)
    )
    out["skew_week_pct_rank"] = out.groupby(["symbol"])["skew_week_iv_15m"].rank(method="average", pct=True)
    return out


def _merge_day_context(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    non_null = out.loc[out["underlying"].notna(), ["trade_date", "symbol", "event_ts", "underlying"]].copy()
    if non_null.empty:
        out["day_open_underlying"] = None
        out["day_close_underlying"] = None
        out["prior_close_underlying"] = None
        out["underlying_gap_pct"] = None
        out["underlying_move_from_open_pct"] = None
        return out
    day_rows = []
    for (trade_date, symbol), grp in non_null.groupby(["trade_date", "symbol"], sort=True):
        grp_sorted = grp.sort_values("event_ts")
        day_rows.append(
            {
                "trade_date": str(trade_date),
                "symbol": str(symbol),
                "day_open_underlying": float(grp_sorted["underlying"].iloc[0]),
                "day_close_underlying": float(grp_sorted["underlying"].iloc[-1]),
            }
        )
    day_df = pd.DataFrame(day_rows).sort_values(["symbol", "trade_date"]).reset_index(drop=True)
    day_df["prior_close_underlying"] = day_df.groupby("symbol")["day_close_underlying"].shift(1)
    out = out.merge(day_df, on=["trade_date", "symbol"], how="left")
    out["underlying_gap_pct"] = (
        (pd.to_numeric(out["day_open_underlying"], errors="coerce") - pd.to_numeric(out["prior_close_underlying"], errors="coerce"))
        / pd.to_numeric(out["prior_close_underlying"], errors="coerce")
    ) * 100.0
    out["underlying_move_from_open_pct"] = (
        (pd.to_numeric(out["underlying"], errors="coerce") - pd.to_numeric(out["day_open_underlying"], errors="coerce"))
        / pd.to_numeric(out["day_open_underlying"], errors="coerce")
    ) * 100.0
    return out


def _merge_carry_persistence(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["session_open_selected_side_total_oi"] = np.nan
    out["session_open_selected_side_total_volume"] = np.nan
    out["selected_side_oi_intraday_change_pct"] = np.nan
    out["selected_side_volume_intraday_change_pct"] = np.nan
    out["selected_side_oi_day1_same_time"] = np.nan
    out["selected_side_oi_day2_same_time"] = np.nan
    out["selected_side_volume_day1_same_time"] = np.nan
    out["selected_side_volume_day2_same_time"] = np.nan
    out["selected_side_oi_day1_same_time_change_pct"] = np.nan
    out["selected_side_oi_day2_same_time_change_pct"] = np.nan
    out["selected_side_volume_day1_same_time_change_pct"] = np.nan
    out["selected_side_volume_day2_same_time_change_pct"] = np.nan
    out["carry_oi_persist_days"] = 0
    out["carry_volume_persist_days"] = 0

    day_open_map: Dict[Tuple[str, str, str], Tuple[Optional[float], Optional[float]]] = {}
    by_session: Dict[Tuple[str, str, str], _SessionSeries] = {}
    session_groups = out.groupby(["symbol", "selected_side", "trade_date"], sort=True)
    for key, grp in session_groups:
        grp_sorted = grp.sort_values("minutes_from_open")
        oi_values = [(_to_float(v)) for v in grp_sorted["selected_side_total_oi"].tolist()]
        volume_values = [(_to_float(v)) for v in grp_sorted["selected_side_total_volume"].tolist()]
        minutes = [float(v) for v in grp_sorted["minutes_from_open"].fillna(0.0).tolist()]
        open_oi = next((v for v in oi_values if v is not None and v > 0), None)
        open_volume = next((v for v in volume_values if v is not None and v > 0), None)
        day_open_map[key] = (open_oi, open_volume)
        by_session[key] = _SessionSeries(minutes=minutes, oi_values=oi_values, volume_values=volume_values)

    symbol_side_dates: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for symbol, side, trade_date in by_session.keys():
        symbol_side_dates[(symbol, side)].append(trade_date)
    date_index_by_symbol_side: Dict[Tuple[str, str], Dict[str, int]] = {}
    for key in list(symbol_side_dates):
        ordered = sorted(set(symbol_side_dates[key]))
        symbol_side_dates[key] = ordered
        date_index_by_symbol_side[key] = {trade_date: idx for idx, trade_date in enumerate(ordered)}

    rows = out.to_dict(orient="records")
    for row in rows:
        session_key = (str(row["symbol"]), str(row["selected_side"]), str(row["trade_date"]))
        open_oi, open_volume = day_open_map.get(session_key, (None, None))
        row["session_open_selected_side_total_oi"] = open_oi
        row["session_open_selected_side_total_volume"] = open_volume
        row["selected_side_oi_intraday_change_pct"] = _safe_pct_change(
            _to_float(row.get("selected_side_total_oi")),
            open_oi,
        )
        row["selected_side_volume_intraday_change_pct"] = _safe_pct_change(
            _to_float(row.get("selected_side_total_volume")),
            open_volume,
        )
        symbol_side_key = (str(row["symbol"]), str(row["selected_side"]))
        date_list = symbol_side_dates.get(symbol_side_key, [])
        idx = date_index_by_symbol_side.get(symbol_side_key, {}).get(str(row["trade_date"]), -1)
        persist_oi = 0
        persist_volume = 0
        minute_value = _to_float(row.get("minutes_from_open"))
        prev_dates = []
        if idx > 0:
            prev_dates.append(date_list[idx - 1])
        if idx > 1:
            prev_dates.append(date_list[idx - 2])
        for offset, prev_date in enumerate(prev_dates, start=1):
            series = by_session.get((str(row["symbol"]), str(row["selected_side"]), str(prev_date)))
            prev_oi, prev_volume, match_diff = _nearest_session_value(series, minute_value) if series else (None, None, None)
            if offset == 1:
                row["selected_side_oi_day1_same_time"] = prev_oi
                row["selected_side_volume_day1_same_time"] = prev_volume
            elif offset == 2:
                row["selected_side_oi_day2_same_time"] = prev_oi
                row["selected_side_volume_day2_same_time"] = prev_volume
            current_oi = _to_float(row.get("selected_side_total_oi"))
            current_volume = _to_float(row.get("selected_side_total_volume"))
            oi_change = _safe_pct_change(current_oi, prev_oi)
            volume_change = _safe_pct_change(current_volume, prev_volume)
            if offset == 1:
                row["selected_side_oi_day1_same_time_change_pct"] = oi_change
                row["selected_side_volume_day1_same_time_change_pct"] = volume_change
            elif offset == 2:
                row["selected_side_oi_day2_same_time_change_pct"] = oi_change
                row["selected_side_volume_day2_same_time_change_pct"] = volume_change
            if oi_change is not None and oi_change >= 5.0:
                persist_oi += 1
            if volume_change is not None and volume_change >= 5.0:
                persist_volume += 1
        row["carry_oi_persist_days"] = int(persist_oi)
        row["carry_volume_persist_days"] = int(persist_volume)
    return pd.DataFrame(rows)


def _apply_gap_and_trap_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    expected_daily_move = pd.to_numeric(out["expected_daily_move_pct"], errors="coerce")
    gap_pct = pd.to_numeric(out["underlying_gap_pct"], errors="coerce").abs()
    intraday_move_pct = pd.to_numeric(out["underlying_move_from_open_pct"], errors="coerce").abs()
    out["gap_vs_implied_move_pct"] = np.where(expected_daily_move > 0, (gap_pct / expected_daily_move) * 100.0, np.nan)
    out["realized_vs_implied_move_pct"] = np.where(
        expected_daily_move > 0,
        ((gap_pct + intraday_move_pct) / expected_daily_move) * 100.0,
        np.nan,
    )
    out["gap_paid_already_flag"] = (
        (pd.to_numeric(out["gap_vs_implied_move_pct"], errors="coerce") >= 85.0)
        | (pd.to_numeric(out["realized_vs_implied_move_pct"], errors="coerce") >= 100.0)
    )

    reasons = (out["entry_block_reason"].fillna("") + " " + out["entry_block_reason_detail"].fillna("")).str.lower()
    out["late_signal_flag"] = (
        (pd.to_numeric(out["signal_age_sec"], errors="coerce") >= 900.0)
        | reasons.apply(lambda txt: any(token in txt for token in TIMING_REASON_TOKENS))
    )
    out["entry_zone_risk_flag"] = reasons.apply(lambda txt: any(token in txt for token in ENTRY_RISK_REASON_TOKENS))
    out["dual_pressure_flag"] = out["stock_pressure_dual_pressure_flag"].astype(bool)
    contract_volume = pd.to_numeric(out["contract_volume"], errors="coerce")
    contract_oi = pd.to_numeric(out["contract_oi"], errors="coerce")
    depth_lots = pd.to_numeric(out["contract_depth_support_lots"], errors="coerce")
    live_contract_source = out["contract_source"].apply(_is_live_source)
    out["liquidity_stress_proxy_flag"] = (
        (~live_contract_source)
        | contract_volume.isna()
        | (contract_volume <= 0.0)
        | contract_oi.isna()
        | (contract_oi <= 0.0)
        | (depth_lots.notna() & (depth_lots < 1.0))
    )

    trap_components = pd.DataFrame(
        {
            "gap_paid": out["gap_paid_already_flag"].astype(int),
            "late": out["late_signal_flag"].astype(int),
            "dual": out["dual_pressure_flag"].astype(int),
            "entry_zone": out["entry_zone_risk_flag"].astype(int),
            "liquidity": out["liquidity_stress_proxy_flag"].astype(int),
        }
    )
    out["trap_proxy_score"] = trap_components.sum(axis=1).astype(int)
    out["no_fresh_entry_flag"] = (
        (out["trap_proxy_score"] >= 3)
        | (out["gap_paid_already_flag"] & out["late_signal_flag"])
        | (out["dual_pressure_flag"] & out["liquidity_stress_proxy_flag"])
    )

    carry_build_score = (
        (pd.to_numeric(out["selected_front_iv_pct_rank"], errors="coerce") >= 0.70).astype(int)
        + (pd.to_numeric(out["selected_term_spread_pct_rank"], errors="coerce") >= 0.65).astype(int)
        + (pd.to_numeric(out["carry_oi_persist_days"], errors="coerce").fillna(0) >= 1).astype(int)
        + (
            intraday_move_pct
            <= np.maximum(
                pd.to_numeric(out["expected_daily_move_pct"], errors="coerce").fillna(0.0) * 0.50,
                0.40,
            )
        ).astype(int)
    )
    out["carry_build_score"] = carry_build_score.astype(int)

    phase = np.full(len(out), "CALM", dtype=object)
    phase = np.where(out["gap_paid_already_flag"] & out["no_fresh_entry_flag"], "POST_GAP_DISTRIBUTION", phase)
    phase = np.where(
        (phase == "CALM") & (pd.to_numeric(out["gap_vs_implied_move_pct"], errors="coerce") >= 70.0),
        "GAP_LIVE",
        phase,
    )
    phase = np.where((phase == "CALM") & (pd.to_numeric(out["carry_build_score"], errors="coerce") >= 3), "CARRY_BUILD", phase)
    phase = np.where(
        (phase == "CALM")
        & (
            (pd.to_numeric(out["selected_front_iv_pct_rank"], errors="coerce") >= 0.70)
            | (pd.to_numeric(out["skew_week_pct_rank"], errors="coerce") >= 0.70)
            | (pd.to_numeric(out["carry_oi_persist_days"], errors="coerce").fillna(0) >= 1)
        ),
        "HEDGING_BID",
        phase,
    )
    out["regime_phase_proxy"] = phase
    return out


def build_regime_carry_trap_feature_pack(
    snapshot_path: Any = DEFAULT_SNAPSHOT_PATHS,
    *,
    db_path: Any = DEFAULT_DB_PATH,
    contract_truth_path: Any = VIRTUAL_CONTRACT_TRUTH_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    frame, used_paths = _collapse_snapshot_rows(snapshot_path, contract_truth_path=contract_truth_path)
    iv_wide = _load_iv_wide_frame(
        db_path,
        symbols=sorted(frame["symbol"].dropna().astype(str).unique().tolist()),
        trade_dates=sorted(frame["trade_date"].dropna().astype(str).unique().tolist()),
    )
    frame = _merge_iv_features(frame, iv_wide)
    frame = _merge_day_context(frame)
    frame = _merge_carry_persistence(frame)
    frame = _apply_gap_and_trap_features(frame)
    frame = frame.sort_values(["trade_date", "event_ts", "symbol"]).reset_index(drop=True)

    schema_rows: List[Dict[str, Any]] = []
    total_rows = int(len(frame))
    for field, family, label in FEATURE_SCHEMA_FIELDS:
        present = int(frame[field].notna().sum()) if field in frame.columns else 0
        coverage_pct, status = _classify_coverage(present, total_rows)
        schema_rows.append(
            {
                "field": field,
                "family": family,
                "label": label,
                "present_rows": present,
                "coverage_pct": coverage_pct,
                "status": status,
            }
        )

    def _rate(mask: pd.Series) -> Optional[float]:
        if len(mask) == 0:
            return None
        return round(float(mask.mean()) * 100.0, 2)

    phase_rows: List[Dict[str, Any]] = []
    for phase, grp in frame.groupby("regime_phase_proxy", sort=False):
        phase_rows.append(
            {
                "regime_phase_proxy": str(phase),
                "rows": int(len(grp)),
                "no_fresh_entry_pct": _rate(grp["no_fresh_entry_flag"].astype(float)),
                "trap_proxy_score_avg": round(float(pd.to_numeric(grp["trap_proxy_score"], errors="coerce").fillna(0.0).mean()), 4),
                "gap_paid_pct": _rate(grp["gap_paid_already_flag"].astype(float)),
            }
        )

    segment_side_rows: List[Dict[str, Any]] = []
    for (segment, side), grp in frame.groupby(["segment_type", "selected_side"], sort=False):
        segment_side_rows.append(
            {
                "segment_type": str(segment),
                "selected_side": str(side),
                "rows": int(len(grp)),
                "no_fresh_entry_pct": _rate(grp["no_fresh_entry_flag"].astype(float)),
                "gap_paid_pct": _rate(grp["gap_paid_already_flag"].astype(float)),
                "carry_build_pct": _rate((grp["regime_phase_proxy"] == "CARRY_BUILD").astype(float)),
                "post_gap_distribution_pct": _rate((grp["regime_phase_proxy"] == "POST_GAP_DISTRIBUTION").astype(float)),
            }
        )

    summary = {
        "scope": "regime_carry_trap_feature_pack_v1",
        "snapshot_paths": used_paths,
        "db_path": str(db_path),
        "rows_total": total_rows,
        "unique_symbols": int(frame["symbol"].nunique()),
        "unique_contracts": int(frame["contract_key"].nunique()),
        "trade_dates": sorted(frame["trade_date"].dropna().astype(str).unique().tolist()),
        "phase_counts": {
            str(key): int(val)
            for key, val in frame["regime_phase_proxy"].value_counts(dropna=False).to_dict().items()
        },
        "overall_rates": {
            "no_fresh_entry_pct": _rate(frame["no_fresh_entry_flag"].astype(float)),
            "gap_paid_already_pct": _rate(frame["gap_paid_already_flag"].astype(float)),
            "late_signal_pct": _rate(frame["late_signal_flag"].astype(float)),
            "dual_pressure_pct": _rate(frame["dual_pressure_flag"].astype(float)),
            "liquidity_stress_proxy_pct": _rate(frame["liquidity_stress_proxy_flag"].astype(float)),
            "front_iv_available_pct": _rate(frame["selected_front_iv_15m"].notna().astype(float)),
            "term_spread_available_pct": _rate(frame["selected_iv_term_spread_15m"].notna().astype(float)),
            "carry_1d_available_pct": _rate(frame["selected_side_oi_day1_same_time_change_pct"].notna().astype(float)),
            "carry_2d_available_pct": _rate(frame["selected_side_oi_day2_same_time_change_pct"].notna().astype(float)),
        },
        "phase_breakdown": phase_rows,
        "segment_side_breakdown": segment_side_rows,
        "feature_schema": schema_rows,
        "notes": {
            "regime_phase_proxy": "Proxy phase built from available local persistence, IV term/skew, gap-completion, and trap signals. It is research-only, not a live execution gate.",
            "no_fresh_entry_flag": "Buyer-first suppressor proxy for late / post-gap / dual-pressure / illiquid contexts.",
            "iv_scope": "IV uses intraday_option_rolling_data as a side-level proxy and may be unavailable on some rows.",
            "carry_scope": "Carry persistence currently uses selected-side total OI / volume from persisted snapshots matched by same symbol, side, and approximate session minute.",
        },
    }
    return frame, summary, schema_rows


def write_regime_carry_trap_outputs(
    *,
    features: pd.DataFrame,
    summary: Dict[str, Any],
    schema_rows: List[Dict[str, Any]],
    output_stem: str = "regime_carry_trap_feature_pack",
) -> Dict[str, Path]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_ts = ARTIFACT_DIR / f"{output_stem}_{ts}.csv.gz"
    csv_latest = ARTIFACT_DIR / f"{output_stem}_latest.csv.gz"
    json_ts = LOG_DIR / f"{output_stem}_{ts}.json"
    json_latest = LOG_DIR / f"{output_stem}_latest.json"
    md_ts = LOG_DIR / f"{output_stem}_{ts}.md"
    md_latest = LOG_DIR / f"{output_stem}_latest.md"

    with gzip.open(csv_ts, "wt", encoding="utf-8", newline="") as handle:
        features.to_csv(handle, index=False)
    with gzip.open(csv_latest, "wt", encoding="utf-8", newline="") as handle:
        features.to_csv(handle, index=False)

    payload = dict(summary)
    payload["schema_rows"] = schema_rows
    json_text = json.dumps(payload, indent=2, default=str)
    json_ts.write_text(json_text, encoding="utf-8")
    json_latest.write_text(json_text, encoding="utf-8")

    ready_fields = [row for row in schema_rows if row.get("status") == "READY"]
    partial_fields = [row for row in schema_rows if row.get("status") == "PARTIAL"]
    missing_fields = [row for row in schema_rows if row.get("status") == "MISSING"]
    md_lines = [
        f"# {output_stem.replace('_', ' ').title()}",
        "",
        "## Summary",
        "",
        f"- scope: `{summary.get('scope')}`",
        f"- rows total: `{summary.get('rows_total')}`",
        f"- unique symbols: `{summary.get('unique_symbols')}`",
        f"- unique contracts: `{summary.get('unique_contracts')}`",
        f"- trade dates: `{', '.join(summary.get('trade_dates', []))}`",
        "",
        "## Phase Counts",
        "",
    ]
    for key, val in sorted((summary.get("phase_counts") or {}).items()):
        md_lines.append(f"- `{key}`: `{val}`")
    md_lines.extend(["", "## Overall Rates", ""])
    for key, val in sorted((summary.get("overall_rates") or {}).items()):
        md_lines.append(f"- `{key}`: `{val}`")
    md_lines.extend(
        [
            "",
            "## Phase Breakdown",
            "",
            "| Phase | Rows | No Fresh Entry % | Trap Score Avg | Gap Paid % |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.get("phase_breakdown", []) or []:
        md_lines.append(
            f"| {row['regime_phase_proxy']} | {row['rows']} | {row['no_fresh_entry_pct']} | {row['trap_proxy_score_avg']} | {row['gap_paid_pct']} |"
        )
    md_lines.extend(
        [
            "",
            "## Segment / Side Breakdown",
            "",
            "| Segment | Side | Rows | No Fresh Entry % | Gap Paid % | Carry Build % | Post-Gap Distribution % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.get("segment_side_breakdown", []) or []:
        md_lines.append(
            f"| {row['segment_type']} | {row['selected_side']} | {row['rows']} | {row['no_fresh_entry_pct']} | {row['gap_paid_pct']} | {row['carry_build_pct']} | {row['post_gap_distribution_pct']} |"
        )
    md_lines.extend(
        [
            "",
            "## Feature Schema Availability",
            "",
            f"- ready fields: `{len(ready_fields)}`",
            f"- partial fields: `{len(partial_fields)}`",
            f"- missing fields: `{len(missing_fields)}`",
            "",
            "| Field | Family | Coverage % | Status |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for row in schema_rows:
        md_lines.append(
            f"| `{row['field']}` | {row['family']} | {row['coverage_pct']} | {row['status']} |"
        )
    md_text = "\n".join(md_lines).strip() + "\n"
    md_ts.write_text(md_text, encoding="utf-8")
    md_latest.write_text(md_text, encoding="utf-8")

    return {
        "csv_ts": csv_ts,
        "csv_latest": csv_latest,
        "json_ts": json_ts,
        "json_latest": json_latest,
        "md_ts": md_ts,
        "md_latest": md_latest,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline regime/carry/trap feature pack from persisted snapshots.")
    parser.add_argument(
        "--snapshot-path",
        action="append",
        default=[],
        help="Snapshot JSONL path. Repeat to add multiple files. Defaults to the standard live snapshot stack.",
    )
    parser.add_argument(
        "--db-path",
        default=str(DEFAULT_DB_PATH),
        help="DuckDB path used for IV sidecar supplements.",
    )
    parser.add_argument(
        "--contract-truth-path",
        default=str(VIRTUAL_CONTRACT_TRUTH_PATH),
        help="Contract truth JSON path for lot sizes.",
    )
    parser.add_argument(
        "--output-stem",
        default="regime_carry_trap_feature_pack",
        help="Output stem for csv/json/md artifacts.",
    )
    args = parser.parse_args(argv)

    snapshot_paths = args.snapshot_path or [str(p) for p in DEFAULT_SNAPSHOT_PATHS]
    features, summary, schema_rows = build_regime_carry_trap_feature_pack(
        snapshot_paths,
        db_path=args.db_path,
        contract_truth_path=args.contract_truth_path,
    )
    output_paths = write_regime_carry_trap_outputs(
        features=features,
        summary=summary,
        schema_rows=schema_rows,
        output_stem=str(args.output_stem),
    )
    print(json.dumps({"summary": summary, "outputs": {k: str(v) for k, v in output_paths.items()}}, indent=2, default=str))
    return 0


__all__ = [
    "ARTIFACT_DIR",
    "DEFAULT_DB_PATH",
    "DEFAULT_SNAPSHOT_PATHS",
    "build_regime_carry_trap_feature_pack",
    "write_regime_carry_trap_outputs",
]


if __name__ == "__main__":
    raise SystemExit(main())
