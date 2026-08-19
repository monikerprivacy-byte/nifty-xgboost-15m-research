#!/usr/bin/env python3
from __future__ import annotations

import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import polars as pl


ROOT = Path(__file__).resolve().parent
DEFAULT_SNAPSHOT_PATH = ROOT / "data" / "live_intraday_snapshots.jsonl"
LEGACY_SNAPSHOT_GLOB = ROOT / "data" / "data feed"
DEFAULT_SNAPSHOT_PATHS = [
    ROOT / "data" / "live_intraday_snapshots.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots1.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots2.jsonl",
    ROOT / "data" / "data feed" / "live_intraday_snapshots3.jsonl",
]
ARTIFACT_DIR = ROOT / "artifacts" / "research_label_packs"
LOG_DIR = ROOT / "logs"
PARQUET_1M_DIR = ROOT / "data" / "live_snapshot_parquet" / "1m"
VIRTUAL_CONTRACT_TRUTH_PATH = ROOT / "data" / "virtual_contract_truth.json"

HORIZON_MINUTES = (5, 15, 30)
LOW_CONF_MAX_PCT = 45.0
LOW_CONF_MIN_PCT = 5.0
BUYER_CAPTURE_1P5X_MAE_FLOOR_PCT = -20.0
BUYER_CAPTURE_2P0X_MAE_FLOOR_PCT = -25.0
DUAL_PRESSURE_POP_MIN_PCT = 8.0
LATE_SIGNAL_AGE_SEC = 900.0
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX"}

FEATURE_SCHEMA_FIELDS: List[Tuple[str, str, str]] = [
    ("selection_confidence_pct", "current", "Selection confidence"),
    ("confidence_pct", "current", "Composite confidence"),
    ("signal_age_sec", "current", "Signal age"),
    ("signal_origin_age_sec", "current", "Signal origin age"),
    ("tick_volume_delta", "current", "Tick volume delta"),
    ("tick_oi_delta", "current", "Tick OI delta"),
    ("stock_pressure_dual_pressure_flag", "current", "Dual-pressure flag"),
    ("underlying", "current", "Underlying price"),
    ("entry_block_reason", "current", "Entry block reason"),
    ("contract_source", "current", "Contract source"),
    ("contract_volume", "current", "Contract volume"),
    ("contract_oi", "current", "Contract OI"),
    ("contract_total_buy_qty", "current", "Contract total buy qty"),
    ("contract_total_sell_qty", "current", "Contract total sell qty"),
    ("contract_spread_pct", "desired", "Spread %"),
    ("contract_depth_support_lots", "desired", "Depth support lots"),
    ("contract_depth_support_qty", "desired", "Depth support qty"),
    ("contract_reality_grade", "desired", "Contract reality grade"),
    ("contract_mark_mode", "desired", "Contract mark mode"),
    ("iv", "desired", "Implied volatility"),
    ("oi", "desired", "Open interest"),
    ("delta", "desired", "Delta"),
    ("theta", "desired", "Theta"),
    ("gamma", "desired", "Gamma"),
    ("vega", "desired", "Vega"),
    ("nifty_absorption_tag", "future", "Absorption tag"),
    ("mtf_sync_tag", "future", "MTF sync tag"),
    ("new_money_bias", "future", "New money bias"),
]

TIMING_REASON_TOKENS = (
    "opening_window_expired",
    "window_over",
    "window_too_short",
    "late_session",
    "late_for_buyer",
)


@dataclass
class _TapeSeries:
    times: List[float]
    prices: List[float]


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
        k = int(float(strike or 0))
    except Exception:
        k = 0
    return f"{sym}|{side}|{exp}|{k}"


def _first_non_empty(values: Iterable[Any]) -> Any:
    for value in values:
        if value in (None, ""):
            continue
        return value
    return None


def _confidence_band(conf_pct: Optional[float]) -> str:
    if conf_pct is None:
        return "UNKNOWN"
    val = float(conf_pct)
    if val < 20.0:
        return "LT20"
    if val < 30.0:
        return "20_30"
    if val < 38.0:
        return "30_38"
    if val < 45.0:
        return "38_45"
    if val < 55.0:
        return "45_55"
    return "GTE55"


def _is_low_conf(conf_pct: Optional[float]) -> bool:
    return conf_pct is not None and float(conf_pct) >= LOW_CONF_MIN_PCT and float(conf_pct) < LOW_CONF_MAX_PCT


def _is_late_signal(row: Dict[str, Any]) -> bool:
    signal_age = _to_float(row.get("signal_age_sec"))
    if signal_age is not None and float(signal_age) >= LATE_SIGNAL_AGE_SEC:
        return True
    reason = str(row.get("entry_block_reason") or "").strip().lower()
    return any(token in reason for token in TIMING_REASON_TOKENS)


def _classify_coverage(present: int, total: int) -> Tuple[float, str]:
    pct = (float(present) * 100.0 / float(total)) if total > 0 else 0.0
    if pct >= 80.0:
        status = "READY"
    elif pct >= 10.0:
        status = "PARTIAL"
    else:
        status = "MISSING"
    return round(pct, 2), status


def _window_stats(times: List[float], prices: List[float], entry_idx: int, entry_price: float, end_ts: float) -> Dict[str, Any]:
    end_idx = bisect_right(times, end_ts)
    if end_idx <= entry_idx:
        return {
            "points": 0,
            "max_return_pct": None,
            "min_return_pct": None,
            "hit_1p5x": False,
            "hit_2p0x": False,
            "minutes_to_1p5x": None,
            "minutes_to_2p0x": None,
            "mae_before_1p5x_pct": None,
            "mae_before_2p0x_pct": None,
        }
    window_prices = np.asarray(prices[entry_idx:end_idx], dtype=float)
    window_times = np.asarray(times[entry_idx:end_idx], dtype=float)
    returns = ((window_prices - float(entry_price)) / float(entry_price)) * 100.0
    running_min = np.minimum.accumulate(returns)
    out: Dict[str, Any] = {
        "points": int(len(window_prices)),
        "max_return_pct": round(float(np.max(returns)), 3),
        "min_return_pct": round(float(np.min(returns)), 3),
        "hit_1p5x": False,
        "hit_2p0x": False,
        "minutes_to_1p5x": None,
        "minutes_to_2p0x": None,
        "mae_before_1p5x_pct": None,
        "mae_before_2p0x_pct": None,
    }
    hit_1 = np.where(window_prices >= (float(entry_price) * 1.5))[0]
    if len(hit_1):
        idx = int(hit_1[0])
        out["hit_1p5x"] = True
        out["minutes_to_1p5x"] = round(max(0.0, float(window_times[idx] - window_times[0]) / 60.0), 3)
        out["mae_before_1p5x_pct"] = round(float(running_min[idx]), 3)
    hit_2 = np.where(window_prices >= (float(entry_price) * 2.0))[0]
    if len(hit_2):
        idx = int(hit_2[0])
        out["hit_2p0x"] = True
        out["minutes_to_2p0x"] = round(max(0.0, float(window_times[idx] - window_times[0]) / 60.0), 3)
        out["mae_before_2p0x_pct"] = round(float(running_min[idx]), 3)
    return out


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


def _iter_jsonl_snapshot_events(
    snapshot_paths: List[Path],
    lot_size_map: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, float], List[float]], List[str], set[str]]:
    raw_events: List[Dict[str, Any]] = []
    tape_buckets: Dict[Tuple[str, str, float], List[float]] = defaultdict(list)
    used_paths: List[str] = []
    trade_dates: set[str] = set()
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
                side = str(row.get("selected_side") or row.get("option_type") or row.get("side") or "").strip().upper()
                expiry = row.get("expiry") or row.get("expiry_date")
                strike = row.get("strike")
                contract_key = str(row.get("selected_contract_key") or "").strip().upper()
                if not contract_key and symbol and side and expiry and strike not in (None, ""):
                    contract_key = _build_contract_key(symbol, side, expiry, strike)
                contract_ltp = _to_float(row.get("contract_ltp") or row.get("contract_current_price") or row.get("current_price"))
                if not symbol or not contract_key or contract_ltp is None or contract_ltp <= 0:
                    continue
                ts_iso = ts_dt.isoformat()
                trade_date = ts_dt.date().isoformat()
                trade_dates.add(trade_date)
                tape_buckets[(contract_key, trade_date, float(ts_dt.timestamp()))].append(float(contract_ltp))
                contract_oi = _to_float(row.get("contract_oi"))
                contract_volume = _to_float(row.get("contract_volume"))
                contract_total_buy_qty = _to_float(row.get("contract_total_buy_qty"))
                contract_total_sell_qty = _to_float(row.get("contract_total_sell_qty"))
                derived_depth_qty, derived_depth_lots = _depth_support_from_qty(
                    contract_total_buy_qty,
                    contract_total_sell_qty,
                    lot_size_map.get(symbol),
                )
                raw_events.append(
                    {
                        "ts_iso": ts_iso,
                        "trade_date": trade_date,
                        "event_ts": float(ts_dt.timestamp()),
                        "symbol": symbol,
                        "segment_type": str(row.get("segment_type") or "").strip().upper(),
                        "selected_side": side,
                        "contract_key": contract_key,
                        "expiry": str(expiry or "").strip(),
                        "strike": _to_float(strike),
                        "contract_ltp": float(contract_ltp),
                        "selection_confidence_pct": _to_float(row.get("selection_confidence_pct")),
                        "confidence_pct": _to_float(row.get("confidence_pct") or row.get("composite_confidence_pct")),
                        "signal_age_sec": _to_float(row.get("signal_age_sec")),
                        "signal_origin_age_sec": _to_float(row.get("signal_origin_age_sec")),
                        "tick_volume_delta": _to_float(row.get("tick_volume_delta")),
                        "tick_oi_delta": _to_float(row.get("tick_oi_delta")),
                        "stock_pressure_dual_pressure_flag": bool(row.get("stock_pressure_dual_pressure_flag", False)),
                        "entry_block_reason": str(row.get("entry_block_reason") or "").strip(),
                        "trade": str(row.get("trade") or "").strip().upper(),
                        "is_allowed": bool(row.get("is_allowed", False)),
                        "contract_source": str(row.get("contract_source") or "").strip().upper(),
                        "underlying": _to_float(row.get("underlying")),
                        "underlying_source": str(row.get("underlying_source") or "").strip().upper(),
                        "contract_volume": contract_volume,
                        "contract_oi": contract_oi,
                        "contract_total_buy_qty": contract_total_buy_qty,
                        "contract_total_sell_qty": contract_total_sell_qty,
                        "contract_spread_pct": _to_float(row.get("contract_spread_pct")),
                        "contract_depth_support_lots": _to_float(row.get("contract_depth_support_lots")) or derived_depth_lots,
                        "contract_depth_support_qty": _to_float(row.get("contract_depth_support_qty")) or derived_depth_qty,
                        "contract_reality_grade": str(row.get("contract_reality_grade") or "").strip().upper(),
                        "contract_mark_mode": str(row.get("contract_mark_mode") or "").strip().upper(),
                        "iv": _to_float(row.get("iv") or row.get("contract_iv")),
                        "oi": _to_float(row.get("oi")) or contract_oi,
                        "delta": _to_float(row.get("delta") or row.get("contract_delta")),
                        "theta": _to_float(row.get("theta") or row.get("contract_theta")),
                        "gamma": _to_float(row.get("gamma") or row.get("contract_gamma")),
                        "vega": _to_float(row.get("vega") or row.get("contract_vega")),
                        "nifty_absorption_tag": str(row.get("nifty_absorption_tag") or "").strip().upper(),
                        "mtf_sync_tag": str(row.get("mtf_sync_tag") or "").strip().upper(),
                        "new_money_bias": str(row.get("new_money_bias") or "").strip().upper(),
                    }
                )
    return raw_events, tape_buckets, used_paths, trade_dates


def _iter_parquet_snapshot_events(
    parquet_dir: Any,
    *,
    exclude_trade_dates: set[str],
    lot_size_map: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, float], List[float]], List[str]]:
    path = Path(parquet_dir)
    if not path.exists():
        return [], defaultdict(list), []
    raw_events: List[Dict[str, Any]] = []
    tape_buckets: Dict[Tuple[str, str, float], List[float]] = defaultdict(list)
    used_paths: List[str] = []
    for parquet_path in sorted(path.glob("date=*.parquet")):
        trade_date = parquet_path.stem.split("=", 1)[-1].strip()
        if trade_date in exclude_trade_dates:
            continue
        try:
            df = pl.read_parquet(parquet_path)
        except Exception:
            continue
        if df.is_empty():
            continue
        used_paths.append(str(parquet_path))
        for row in df.iter_rows(named=True):
            symbol = str(row.get("symbol") or "").strip().upper()
            side = str(row.get("side_last") or row.get("option_type") or "").strip().upper()
            expiry = row.get("expiry_date")
            strike = row.get("strike")
            ts_dt = _parse_dt(row.get("ts_last") or row.get("bucket_ts"))
            contract_ltp = _to_float(row.get("contract_ltp_last") or row.get("contract_ltp_mean"))
            if ts_dt is None or not symbol or not side or expiry in (None, "") or strike in (None, "") or contract_ltp is None or contract_ltp <= 0:
                continue
            contract_key = _build_contract_key(symbol, side, expiry, strike)
            ts_iso = ts_dt.isoformat()
            parquet_trade_date = str(row.get("bucket_date") or trade_date or ts_dt.date().isoformat())
            tape_buckets[(contract_key, parquet_trade_date, float(ts_dt.timestamp()))].append(float(contract_ltp))
            contract_volume = _to_float(row.get("contract_volume") or row.get("contract_volume_last"))
            contract_oi = _to_float(row.get("contract_oi") or row.get("contract_oi_last"))
            contract_total_buy_qty = _to_float(row.get("contract_total_buy_qty"))
            contract_total_sell_qty = _to_float(row.get("contract_total_sell_qty"))
            derived_depth_qty, derived_depth_lots = _depth_support_from_qty(
                contract_total_buy_qty,
                contract_total_sell_qty,
                lot_size_map.get(symbol),
            )
            raw_events.append(
                {
                    "ts_iso": ts_iso,
                    "trade_date": parquet_trade_date,
                    "event_ts": float(ts_dt.timestamp()),
                    "symbol": symbol,
                    "segment_type": "INTRADAY_INDEX_15M" if symbol in INDEX_SYMBOLS else "INTRADAY_STOCKS_15M",
                    "selected_side": side,
                    "contract_key": contract_key,
                    "expiry": str(expiry or "").strip(),
                    "strike": _to_float(strike),
                    "contract_ltp": float(contract_ltp),
                    "selection_confidence_pct": _to_float(
                        row.get("selection_confidence_pct")
                        or row.get("selection_confidence_last")
                        or row.get("confidence_last")
                        or row.get("confidence_mean")
                    ),
                    "confidence_pct": _to_float(row.get("confidence_last") or row.get("confidence_mean")),
                    "signal_age_sec": _to_float(row.get("signal_age_sec") or row.get("signal_age_last")),
                    "signal_origin_age_sec": _to_float(row.get("signal_origin_age_sec") or row.get("signal_origin_age_last")),
                    "tick_volume_delta": _to_float(row.get("tick_volume_delta")),
                    "tick_oi_delta": _to_float(row.get("tick_oi_delta")),
                    "stock_pressure_dual_pressure_flag": bool(row.get("stock_pressure_dual_pressure_flag", False)),
                    "entry_block_reason": str(row.get("entry_block_reason") or "").strip(),
                    "trade": str(row.get("trade") or ("BUY" if bool(row.get("any_allowed", False)) else "AVOID")).strip().upper(),
                    "is_allowed": bool(row.get("any_allowed", False)),
                    "contract_source": str(row.get("contract_source_last") or "").strip().upper(),
                    "underlying": _to_float(row.get("underlying_last") or row.get("underlying_mean")),
                    "underlying_source": str(row.get("underlying_source_last") or "").strip().upper(),
                    "contract_volume": contract_volume,
                    "contract_oi": contract_oi,
                    "contract_total_buy_qty": contract_total_buy_qty,
                    "contract_total_sell_qty": contract_total_sell_qty,
                    "contract_spread_pct": _to_float(row.get("contract_spread_pct")),
                    "contract_depth_support_lots": _to_float(row.get("contract_depth_support_lots")) or derived_depth_lots,
                    "contract_depth_support_qty": _to_float(row.get("contract_depth_support_qty")) or derived_depth_qty,
                    "contract_reality_grade": str(row.get("contract_reality_grade") or "").strip().upper(),
                    "contract_mark_mode": str(row.get("contract_mark_mode") or "").strip().upper(),
                    "iv": _to_float(row.get("iv") or row.get("contract_iv")),
                    "oi": _to_float(row.get("oi")) or contract_oi,
                    "delta": _to_float(row.get("delta") or row.get("contract_delta")),
                    "theta": _to_float(row.get("theta") or row.get("contract_theta")),
                    "gamma": _to_float(row.get("gamma") or row.get("contract_gamma")),
                    "vega": _to_float(row.get("vega") or row.get("contract_vega")),
                    "nifty_absorption_tag": str(row.get("nifty_absorption_tag") or "").strip().upper(),
                    "mtf_sync_tag": str(row.get("mtf_sync_tag") or "").strip().upper(),
                    "new_money_bias": str(row.get("new_money_bias") or "").strip().upper(),
                }
            )
    return raw_events, tape_buckets, used_paths


def _collapse_snapshot_rows(
    snapshot_paths: Any,
    *,
    parquet_dir: Any = PARQUET_1M_DIR,
    contract_truth_path: Any = VIRTUAL_CONTRACT_TRUTH_PATH,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], _TapeSeries], List[str]]:
    paths = _normalize_snapshot_paths(snapshot_paths)
    lot_size_map = _load_lot_size_map(contract_truth_path)
    raw_events, tape_buckets, used_paths, jsonl_trade_dates = _iter_jsonl_snapshot_events(paths, lot_size_map)
    parquet_events, parquet_tape, parquet_paths = _iter_parquet_snapshot_events(
        parquet_dir,
        exclude_trade_dates=jsonl_trade_dates,
        lot_size_map=lot_size_map,
    )
    raw_events.extend(parquet_events)
    used_paths.extend(parquet_paths)
    for key, values in parquet_tape.items():
        tape_buckets[key].extend(values)
    if not raw_events:
        raise RuntimeError("No valid snapshot events found for low-confidence label pack.")

    event_df = pd.DataFrame(raw_events)
    collapsed_rows: List[Dict[str, Any]] = []
    for (_ts_iso, _symbol, _contract_key), grp in event_df.groupby(["ts_iso", "symbol", "contract_key"], sort=True):
        numeric_medians = {
            col: (round(float(pd.to_numeric(grp[col], errors="coerce").median()), 6) if pd.to_numeric(grp[col], errors="coerce").notna().any() else None)
            for col in [
                "event_ts",
                "strike",
                "contract_ltp",
                "selection_confidence_pct",
                "confidence_pct",
                "signal_age_sec",
                "signal_origin_age_sec",
                "tick_volume_delta",
                "tick_oi_delta",
                "underlying",
                "contract_volume",
                "contract_oi",
                "contract_total_buy_qty",
                "contract_total_sell_qty",
                "contract_spread_pct",
                "contract_depth_support_lots",
                "contract_depth_support_qty",
                "iv",
                "oi",
                "delta",
                "theta",
                "gamma",
                "vega",
            ]
        }
        row = {
            "ts_iso": str(grp["ts_iso"].iloc[0]),
            "trade_date": str(grp["trade_date"].iloc[0]),
            "symbol": str(grp["symbol"].iloc[0]),
            "segment_type": str(_first_non_empty(grp["segment_type"]) or ""),
            "selected_side": str(_first_non_empty(grp["selected_side"]) or ""),
            "contract_key": str(grp["contract_key"].iloc[0]),
            "expiry": str(_first_non_empty(grp["expiry"]) or ""),
            "entry_block_reason": str(_first_non_empty(grp["entry_block_reason"]) or ""),
            "trade": str(_first_non_empty(grp["trade"]) or ""),
            "contract_source": str(_first_non_empty(grp["contract_source"]) or ""),
            "underlying_source": str(_first_non_empty(grp["underlying_source"]) or ""),
            "contract_reality_grade": str(_first_non_empty(grp["contract_reality_grade"]) or ""),
            "contract_mark_mode": str(_first_non_empty(grp["contract_mark_mode"]) or ""),
            "nifty_absorption_tag": str(_first_non_empty(grp["nifty_absorption_tag"]) or ""),
            "mtf_sync_tag": str(_first_non_empty(grp["mtf_sync_tag"]) or ""),
            "new_money_bias": str(_first_non_empty(grp["new_money_bias"]) or ""),
            "is_allowed": bool(grp["is_allowed"].any()),
            "stock_pressure_dual_pressure_flag": bool(grp["stock_pressure_dual_pressure_flag"].any()),
            "dup_rows": int(len(grp)),
        }
        row.update(numeric_medians)
        if not row["segment_type"]:
            row["segment_type"] = "INDEX" if str(row["symbol"]) in INDEX_SYMBOLS else "STOCK"
        if row.get("oi") is None and row.get("contract_oi") is not None:
            row["oi"] = row.get("contract_oi")
        derived_depth_qty, derived_depth_lots = _depth_support_from_qty(
            row.get("contract_total_buy_qty"),
            row.get("contract_total_sell_qty"),
            lot_size_map.get(str(row["symbol"]).upper()),
        )
        if row.get("contract_depth_support_qty") is None and derived_depth_qty is not None:
            row["contract_depth_support_qty"] = derived_depth_qty
        if row.get("contract_depth_support_lots") is None:
            if derived_depth_lots is not None:
                row["contract_depth_support_lots"] = derived_depth_lots
            else:
                lot_size = lot_size_map.get(str(row["symbol"]).upper())
                depth_qty = _to_float(row.get("contract_depth_support_qty"))
                if lot_size is not None and lot_size > 0 and depth_qty is not None and depth_qty > 0:
                    row["contract_depth_support_lots"] = round(float(depth_qty / float(lot_size)), 6)
        effective_conf = _to_float(row.get("selection_confidence_pct"))
        if effective_conf is None:
            effective_conf = _to_float(row.get("confidence_pct"))
        row["effective_confidence_pct"] = effective_conf
        row["confidence_band"] = _confidence_band(effective_conf)
        row["low_conf_candidate"] = bool(_is_low_conf(effective_conf))
        row["late_signal_flag"] = bool(_is_late_signal(row))
        collapsed_rows.append(row)

    collapsed_df = pd.DataFrame(collapsed_rows).sort_values(["trade_date", "event_ts", "symbol"]).reset_index(drop=True)

    tape_index: Dict[Tuple[str, str], _TapeSeries] = {}
    grouped_tape: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    for (contract_key, trade_date, ts_val), prices in tape_buckets.items():
        grouped_tape[(contract_key, trade_date)].append((float(ts_val), float(np.median(np.asarray(prices, dtype=float)))))
    for key, items in grouped_tape.items():
        items.sort(key=lambda item: item[0])
        tape_index[key] = _TapeSeries(
            times=[float(ts) for ts, _px in items],
            prices=[float(px) for _ts, px in items],
        )
    return collapsed_df, tape_index, used_paths


def build_low_conf_label_pack(
    snapshot_path: Any = DEFAULT_SNAPSHOT_PATHS,
    *,
    parquet_dir: Any = PARQUET_1M_DIR,
    contract_truth_path: Any = VIRTUAL_CONTRACT_TRUTH_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]:
    paths = _normalize_snapshot_paths(snapshot_path)
    existing = [str(p) for p in paths if p.exists()]
    parquet_path = Path(parquet_dir) if parquet_dir not in (None, "") else None
    parquet_exists = bool(parquet_path and parquet_path.exists())
    if not existing and not parquet_exists:
        raise FileNotFoundError(str(snapshot_path))
    frame, tape_index, used_paths = _collapse_snapshot_rows(
        paths,
        parquet_dir=parquet_dir,
        contract_truth_path=contract_truth_path,
    )
    labeled_rows: List[Dict[str, Any]] = []
    label_counter: Counter[str] = Counter()
    for row in frame.to_dict(orient="records"):
        contract_key = str(row.get("contract_key") or "")
        trade_date = str(row.get("trade_date") or "")
        series = tape_index.get((contract_key, trade_date))
        if series is None:
            continue
        entry_ts = float(row["event_ts"])
        entry_price = float(row["contract_ltp"])
        start_idx = bisect_left(series.times, entry_ts)
        if start_idx >= len(series.times):
            continue
        if series.times[start_idx] != entry_ts:
            # Candidate row must have an exact same-contract starting point in the tape.
            continue
        enriched = dict(row)
        until_close = _window_stats(series.times, series.prices, start_idx, entry_price, series.times[-1])
        enriched["exact_points_close"] = int(until_close["points"])
        enriched["exact_max_return_pct_close"] = until_close["max_return_pct"]
        enriched["exact_min_return_pct_close"] = until_close["min_return_pct"]
        enriched["exact_hit_1p5x_close"] = bool(until_close["hit_1p5x"])
        enriched["exact_hit_2p0x_close"] = bool(until_close["hit_2p0x"])
        enriched["exact_minutes_to_1p5x_close"] = until_close["minutes_to_1p5x"]
        enriched["exact_minutes_to_2p0x_close"] = until_close["minutes_to_2p0x"]
        enriched["exact_mae_before_1p5x_close_pct"] = until_close["mae_before_1p5x_pct"]
        enriched["exact_mae_before_2p0x_close_pct"] = until_close["mae_before_2p0x_pct"]
        for horizon in HORIZON_MINUTES:
            stats = _window_stats(series.times, series.prices, start_idx, entry_price, entry_ts + (float(horizon) * 60.0))
            prefix = f"exact_{int(horizon)}m"
            enriched[f"{prefix}_points"] = int(stats["points"])
            enriched[f"{prefix}_max_return_pct"] = stats["max_return_pct"]
            enriched[f"{prefix}_min_return_pct"] = stats["min_return_pct"]
            enriched[f"{prefix}_hit_1p5x"] = bool(stats["hit_1p5x"])
            enriched[f"{prefix}_hit_2p0x"] = bool(stats["hit_2p0x"])
            enriched[f"{prefix}_minutes_to_1p5x"] = stats["minutes_to_1p5x"]
            enriched[f"{prefix}_minutes_to_2p0x"] = stats["minutes_to_2p0x"]
            enriched[f"{prefix}_mae_before_1p5x_pct"] = stats["mae_before_1p5x_pct"]
            enriched[f"{prefix}_mae_before_2p0x_pct"] = stats["mae_before_2p0x_pct"]

        low_conf_candidate = bool(enriched["low_conf_candidate"])
        capture_1p5x_15m = bool(
            low_conf_candidate
            and enriched["exact_15m_hit_1p5x"]
            and (
                enriched["exact_15m_mae_before_1p5x_pct"] is None
                or float(enriched["exact_15m_mae_before_1p5x_pct"]) >= BUYER_CAPTURE_1P5X_MAE_FLOOR_PCT
            )
        )
        capture_2p0x_30m = bool(
            low_conf_candidate
            and enriched["exact_30m_hit_2p0x"]
            and (
                enriched["exact_30m_mae_before_2p0x_pct"] is None
                or float(enriched["exact_30m_mae_before_2p0x_pct"]) >= BUYER_CAPTURE_2P0X_MAE_FLOOR_PCT
            )
        )
        dual_pressure_whipsaw = bool(
            low_conf_candidate
            and bool(enriched.get("stock_pressure_dual_pressure_flag", False))
            and (enriched.get("exact_5m_max_return_pct") is not None and float(enriched["exact_5m_max_return_pct"]) >= DUAL_PRESSURE_POP_MIN_PCT)
            and not bool(enriched.get("exact_15m_hit_1p5x", False))
        )
        late_for_buyer_no_trade = bool(
            low_conf_candidate
            and bool(enriched.get("late_signal_flag", False))
            and not bool(enriched.get("exact_30m_hit_1p5x", False))
        )
        enriched["low_conf_buyer_capture_1p5x"] = capture_1p5x_15m
        enriched["low_conf_buyer_capture_2p0x"] = capture_2p0x_30m
        enriched["dual_pressure_whipsaw"] = dual_pressure_whipsaw
        enriched["late_for_buyer_no_trade"] = late_for_buyer_no_trade
        if capture_1p5x_15m:
            label_counter["low_conf_buyer_capture_1p5x"] += 1
        if capture_2p0x_30m:
            label_counter["low_conf_buyer_capture_2p0x"] += 1
        if dual_pressure_whipsaw:
            label_counter["dual_pressure_whipsaw"] += 1
        if late_for_buyer_no_trade:
            label_counter["late_for_buyer_no_trade"] += 1
        labeled_rows.append(enriched)

    labeled = pd.DataFrame(labeled_rows).sort_values(["trade_date", "event_ts", "symbol"]).reset_index(drop=True)
    if labeled.empty:
        raise RuntimeError("Low-confidence label pack produced no labeled rows.")

    schema_rows: List[Dict[str, Any]] = []
    for field, family, label in FEATURE_SCHEMA_FIELDS:
        present = int(labeled[field].notna().sum()) if field in labeled.columns else 0
        coverage_pct, status = _classify_coverage(present, len(labeled))
        schema_rows.append(
            {
                "field": field,
                "family": family,
                "label": label,
                "present_rows": int(present),
                "coverage_pct": coverage_pct,
                "status": status,
            }
        )

    def _rate(mask: pd.Series) -> Optional[float]:
        if len(mask) == 0:
            return None
        return round(float(mask.mean()) * 100.0, 2)

    low_conf_df = labeled.loc[labeled["low_conf_candidate"]].copy()
    band_rows: List[Dict[str, Any]] = []
    for band, grp in labeled.groupby("confidence_band", sort=False):
        band_rows.append(
            {
                "band": str(band),
                "rows": int(len(grp)),
                "low_conf_rows": int(grp["low_conf_candidate"].sum()),
                "hit_1p5x_15m_pct": _rate(grp["exact_15m_hit_1p5x"].astype(float)),
                "hit_2p0x_30m_pct": _rate(grp["exact_30m_hit_2p0x"].astype(float)),
                "capture_1p5x_pct": _rate(grp["low_conf_buyer_capture_1p5x"].astype(float)),
                "dual_pressure_whipsaw_pct": _rate(grp["dual_pressure_whipsaw"].astype(float)),
            }
        )
    segment_side_rows: List[Dict[str, Any]] = []
    for (segment, side), grp in low_conf_df.groupby(["segment_type", "selected_side"], sort=False):
        segment_side_rows.append(
            {
                "segment_type": str(segment),
                "selected_side": str(side),
                "rows": int(len(grp)),
                "capture_1p5x_pct": _rate(grp["low_conf_buyer_capture_1p5x"].astype(float)),
                "capture_2p0x_pct": _rate(grp["low_conf_buyer_capture_2p0x"].astype(float)),
                "dual_pressure_whipsaw_pct": _rate(grp["dual_pressure_whipsaw"].astype(float)),
                "late_for_buyer_no_trade_pct": _rate(grp["late_for_buyer_no_trade"].astype(float)),
            }
        )
    summary = {
        "scope": "low_conf_manipulated_move_label_pack_v1",
        "snapshot_paths": used_paths,
        "rows_total": int(len(labeled)),
        "low_conf_rows": int(low_conf_df.shape[0]),
        "unique_symbols": int(labeled["symbol"].nunique()),
        "unique_contracts": int(labeled["contract_key"].nunique()),
        "trade_dates": sorted(str(v) for v in labeled["trade_date"].dropna().unique().tolist()),
        "horizons_min": list(HORIZON_MINUTES),
        "low_conf_thresholds": {
            "min_pct": LOW_CONF_MIN_PCT,
            "max_pct": LOW_CONF_MAX_PCT,
        },
        "label_counts": {k: int(v) for k, v in sorted(label_counter.items())},
        "overall_hit_rates": {
            "exact_15m_hit_1p5x_pct": _rate(labeled["exact_15m_hit_1p5x"].astype(float)),
            "exact_30m_hit_2p0x_pct": _rate(labeled["exact_30m_hit_2p0x"].astype(float)),
            "low_conf_buyer_capture_1p5x_pct": _rate(low_conf_df["low_conf_buyer_capture_1p5x"].astype(float)) if not low_conf_df.empty else None,
            "low_conf_buyer_capture_2p0x_pct": _rate(low_conf_df["low_conf_buyer_capture_2p0x"].astype(float)) if not low_conf_df.empty else None,
            "dual_pressure_whipsaw_pct": _rate(low_conf_df["dual_pressure_whipsaw"].astype(float)) if not low_conf_df.empty else None,
            "late_for_buyer_no_trade_pct": _rate(low_conf_df["late_for_buyer_no_trade"].astype(float)) if not low_conf_df.empty else None,
        },
        "confidence_bands": band_rows,
        "segment_side_breakdown": segment_side_rows,
        "feature_schema": schema_rows,
        "label_notes": {
            "low_conf_buyer_capture_1p5x": "Low-confidence row that reached exact 1.5x within 15m with MAE guard.",
            "low_conf_buyer_capture_2p0x": "Low-confidence row that reached exact 2.0x within 30m with MAE guard.",
            "dual_pressure_whipsaw": "Low-confidence dual-pressure row that showed a 5m pop but failed to convert into a 15m 1.5x buyer outcome.",
            "late_for_buyer_no_trade": "Low-confidence row already late by signal age / timing reason and still failed to reach 1.5x in 30m.",
        },
    }
    return labeled, summary, schema_rows


def write_low_conf_label_pack_outputs(
    *,
    labeled: pd.DataFrame,
    summary: Dict[str, Any],
    schema_rows: List[Dict[str, Any]],
    output_stem: str = "low_conf_manipulated_move_label_pack",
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
        labeled.to_csv(handle, index=False)
    with gzip.open(csv_latest, "wt", encoding="utf-8", newline="") as handle:
        labeled.to_csv(handle, index=False)

    payload = dict(summary)
    payload["schema_rows"] = schema_rows
    json_text = json.dumps(payload, indent=2, default=str)
    json_ts.write_text(json_text, encoding="utf-8")
    json_latest.write_text(json_text, encoding="utf-8")

    band_rows = summary.get("confidence_bands", []) or []
    segment_rows = summary.get("segment_side_breakdown", []) or []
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
        f"- low-conf rows: `{summary.get('low_conf_rows')}`",
        f"- unique symbols: `{summary.get('unique_symbols')}`",
        f"- unique contracts: `{summary.get('unique_contracts')}`",
        f"- trade dates: `{', '.join(summary.get('trade_dates', []))}`",
        "",
        "## Label Counts",
        "",
    ]
    for key, val in sorted((summary.get("label_counts") or {}).items()):
        md_lines.append(f"- `{key}`: `{val}`")
    md_lines.extend(
        [
            "",
            "## Overall Hit Rates",
            "",
        ]
    )
    for key, val in sorted((summary.get("overall_hit_rates") or {}).items()):
        md_lines.append(f"- `{key}`: `{val}`")
    md_lines.extend(
        [
            "",
            "## Confidence Bands",
            "",
            "| Band | Rows | Low Conf | 1.5x 15m | 2.0x 30m | Capture 1.5x | Dual Whipsaw |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in band_rows:
        md_lines.append(
            f"| {row['band']} | {row['rows']} | {row['low_conf_rows']} | {row['hit_1p5x_15m_pct']} | {row['hit_2p0x_30m_pct']} | {row['capture_1p5x_pct']} | {row['dual_pressure_whipsaw_pct']} |"
        )
    md_lines.extend(
        [
            "",
            "## Low-Conf Segment / Side Breakdown",
            "",
            "| Segment | Side | Rows | Capture 1.5x | Capture 2.0x | Dual Whipsaw | Late No Trade |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in segment_rows:
        md_lines.append(
            f"| {row['segment_type']} | {row['selected_side']} | {row['rows']} | {row['capture_1p5x_pct']} | {row['capture_2p0x_pct']} | {row['dual_pressure_whipsaw_pct']} | {row['late_for_buyer_no_trade_pct']} |"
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


__all__ = [
    "ARTIFACT_DIR",
    "DEFAULT_SNAPSHOT_PATH",
    "DEFAULT_SNAPSHOT_PATHS",
    "HORIZON_MINUTES",
    "build_low_conf_label_pack",
    "write_low_conf_label_pack_outputs",
]
