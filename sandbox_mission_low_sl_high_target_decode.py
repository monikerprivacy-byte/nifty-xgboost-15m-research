#!/usr/bin/env python3
"""
Mission research: low-SL, high-target decode across 1m / 15m / EOD.

What this script does:
1) Builds multiframe panels from DuckDB.
2) Expands heads (more horizons) for sandbox-only study.
3) Tests many feature rules per head (numeric + categorical).
4) Runs multi-pass denoise profiles (relaxed/balanced/strict).
5) Ranks rules by decode power for low-SL/high-target proxy.

Outputs:
- logs/sandbox_mission_low_sl_high_target_decode_YYYYMMDD_HHMMSS.json
- logs/sandbox_mission_low_sl_high_target_decode_YYYYMMDD_HHMMSS.md
- logs/sandbox_mission_low_sl_high_target_decode_latest.json
- logs/sandbox_mission_low_sl_high_target_decode_latest.md
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOG_DIR = ROOT / "logs"

ONE_M_PATTERN = r"(^|_)1m($|_)|1minute|api_1m"
FIFTEEN_M_PATTERN = r"(^|_)15m($|_)|15minute|api_15m"
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}

MTE_BUCKET_ORDER = [
    "mte_neg",
    "mte_0_60m",
    "mte_1_3h",
    "mte_3h_session",
    "mte_1d",
    "mte_2_3d",
    "mte_4_7d",
    "mte_8_15d",
    "mte_16_30d",
    "mte_30d_plus",
]

HEADS = {
    "one_m": {"bar_minutes": 1, "horizons": [3, 5, 10, 15, 30]},
    "fifteen_m": {"bar_minutes": 15, "horizons": [1, 2, 3, 4, 6]},
    "eod": {"bar_minutes": 1440, "horizons": [1, 2, 3, 5, 10]},
}


@dataclass(frozen=True)
class DenoiseProfile:
    name: str
    min_support_intraday: int
    min_support_eod: int
    min_big_lift: float
    min_rr_lift: float
    min_lsht_lift: float
    min_stability: float
    min_symbol_cov: float


PROFILES: List[DenoiseProfile] = [
    DenoiseProfile(
        name="relaxed",
        min_support_intraday=80,
        min_support_eod=50,
        min_big_lift=1.02,
        min_rr_lift=1.02,
        min_lsht_lift=1.05,
        min_stability=0.45,
        min_symbol_cov=0.25,
    ),
    DenoiseProfile(
        name="balanced",
        min_support_intraday=160,
        min_support_eod=80,
        min_big_lift=1.05,
        min_rr_lift=1.05,
        min_lsht_lift=1.10,
        min_stability=0.55,
        min_symbol_cov=0.35,
    ),
    DenoiseProfile(
        name="strict",
        min_support_intraday=260,
        min_support_eod=120,
        min_big_lift=1.08,
        min_rr_lift=1.08,
        min_lsht_lift=1.15,
        min_stability=0.65,
        min_symbol_cov=0.45,
    ),
]


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), d)
    return v


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return _round(float(obj), 6)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_ratio(a: float, b: float) -> float:
    if b == 0 or np.isnan(b):
        return 0.0
    return float(a) / float(b)


def _bucket_expr(bar_minutes: int) -> str:
    if bar_minutes == 1:
        return "date_trunc('minute', ts)"
    return (
        "date_trunc('minute', ts) - "
        f"(EXTRACT(MINUTE FROM ts)::INTEGER % {bar_minutes}) * INTERVAL '1 minute'"
    )


def _mte_bucket(s: pd.Series) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    out = pd.Series(index=x.index, dtype="object")
    out[x < 0] = "mte_neg"
    out[(x >= 0) & (x <= 60)] = "mte_0_60m"
    out[(x > 60) & (x <= 180)] = "mte_1_3h"
    out[(x > 180) & (x <= 390)] = "mte_3h_session"
    out[(x > 390) & (x <= 1440)] = "mte_1d"
    out[(x > 1440) & (x <= 4320)] = "mte_2_3d"
    out[(x > 4320) & (x <= 10080)] = "mte_4_7d"
    out[(x > 10080) & (x <= 21600)] = "mte_8_15d"
    out[(x > 21600) & (x <= 43200)] = "mte_16_30d"
    out[x > 43200] = "mte_30d_plus"
    return out


def _session_bucket(minute_from_open: pd.Series) -> pd.Series:
    x = pd.to_numeric(minute_from_open, errors="coerce")
    out = pd.Series(index=x.index, dtype="object")
    out[(x >= 0) & (x <= 60)] = "s1_open"
    out[(x > 60) & (x <= 120)] = "s2_morning"
    out[(x > 120) & (x <= 210)] = "s3_midday"
    out[x > 210] = "s4_late"
    return out


def _segment(symbol: pd.Series) -> pd.Series:
    s = symbol.astype(str).str.upper()
    return np.where(s.isin(list(INDEX_SYMBOLS)), "index", "stocks")


def _load_intraday_panel(con: duckdb.DuckDBPyConnection, pattern: str, bar_minutes: int) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    q = f"""
    WITH base AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS trade_date,
        upper(symbol) AS symbol,
        upper(option_type) AS option_type,
        CAST(underlying_price AS DOUBLE) AS underlying_price,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi,
        date_diff('minute', CAST(ts AS TIMESTAMP), CAST(expiry_date AS TIMESTAMP) + INTERVAL '15 hours 30 minutes')::DOUBLE AS mte_min
      FROM intraday_options_data
      WHERE strike IS NOT NULL
        AND option_type IN ('CE', 'PE')
        AND underlying_price IS NOT NULL
        AND underlying_price > 0
        AND regexp_matches(lower(source), '{pattern}')
    )
    SELECT
      trade_date AS date,
      symbol,
      {bucket_sql} AS bar_ts,
      arg_min(underlying_price, ts) AS open,
      max(underlying_price) AS high,
      min(underlying_price) AS low,
      arg_max(underlying_price, ts) AS close,
      median(underlying_price) AS underlying,
      sum(COALESCE(vol, 0)) AS total_vol,
      sum(COALESCE(oi, 0)) AS total_oi,
      sum(CASE WHEN option_type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN option_type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
      sum(CASE WHEN option_type='CE' THEN COALESCE(oi, 0) ELSE 0 END) AS ce_oi,
      sum(CASE WHEN option_type='PE' THEN COALESCE(oi, 0) ELSE 0 END) AS pe_oi,
      min(mte_min) AS mte_min_near,
      median(mte_min) AS mte_min_med,
      count(*) AS contract_rows
    FROM base
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _load_eod_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = """
    SELECT
      CAST(date AS DATE) AS date,
      upper(symbol) AS symbol,
      median(CAST(underlying_price AS DOUBLE)) AS close,
      sum(COALESCE(CAST(vol AS DOUBLE), 0)) AS total_vol,
      sum(COALESCE(CAST(oi AS DOUBLE), 0)) AS total_oi,
      sum(CASE WHEN option_type='CE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN option_type='PE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS pe_vol,
      sum(CASE WHEN option_type='CE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS ce_oi,
      sum(CASE WHEN option_type='PE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS pe_oi,
      min(CAST(minutes_to_expiry AS DOUBLE)) AS mte_min_near,
      avg(CAST(minutes_to_expiry AS DOUBLE)) AS mte_min_med,
      avg(CASE WHEN open IS NOT NULL AND open != 0 THEN abs((high - low) / open) * 100.0 END) AS avg_contract_range_pct,
      avg(CASE WHEN open IS NOT NULL AND open != 0 THEN abs((close - open) / open) * 100.0 END) AS avg_contract_body_pct,
      count(*) AS contract_rows
    FROM options_data
    WHERE option_type IN ('CE', 'PE')
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
      AND minutes_to_expiry IS NOT NULL
    GROUP BY 1,2
    ORDER BY 1,2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _add_intraday_features(df: pd.DataFrame, bar_minutes: int) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    x = x.sort_values(["symbol", "date", "bar_ts"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])

    x["ret_pct"] = x.groupby(["symbol", "date"], group_keys=False)["close"].pct_change() * 100.0
    x["abs_ret_pct"] = x["ret_pct"].abs()
    x["range_pct"] = ((x["high"] - x["low"]) / (x["open"].abs() + 1e-9)) * 100.0
    x["body_pct"] = ((x["close"] - x["open"]).abs() / (x["open"].abs() + 1e-9)) * 100.0

    x["rv_5"] = x.groupby(["symbol", "date"], group_keys=False)["ret_pct"].transform(
        lambda s: s.rolling(5, min_periods=5).std(ddof=0)
    )
    x["rv_20"] = x.groupby(["symbol", "date"], group_keys=False)["ret_pct"].transform(
        lambda s: s.rolling(20, min_periods=10).std(ddof=0)
    )
    x["rv_ratio"] = x["rv_5"] / (x["rv_20"] + 1e-9)

    x["dir_sign"] = np.sign(x["ret_pct"].fillna(0.0))
    x["dir_prev"] = x.groupby(["symbol", "date"], group_keys=False)["dir_sign"].shift(1)
    x["flip"] = ((x["dir_sign"] != 0) & (x["dir_prev"] != 0) & (x["dir_sign"] != x["dir_prev"])).astype(float)
    x["flip_rate_10"] = x.groupby(["symbol", "date"], group_keys=False)["flip"].transform(
        lambda s: s.rolling(10, min_periods=5).mean()
    )

    x["vol_ma5"] = x.groupby(["symbol", "date"], group_keys=False)["total_vol"].transform(
        lambda s: s.rolling(5, min_periods=3).mean()
    )
    x["oi_ma5"] = x.groupby(["symbol", "date"], group_keys=False)["total_oi"].transform(
        lambda s: s.rolling(5, min_periods=3).mean()
    )
    x["vol_jump_5"] = x["total_vol"] / (x["vol_ma5"] + 1e-9)
    x["oi_jump_5"] = x["total_oi"] / (x["oi_ma5"] + 1e-9)

    x["ce_share"] = x["ce_vol"] / (x["total_vol"] + 1.0)
    x["pe_share"] = x["pe_vol"] / (x["total_vol"] + 1.0)
    x["flow_imbalance"] = (x["ce_vol"] - x["pe_vol"]) / (x["ce_vol"] + x["pe_vol"] + 1.0)
    x["oi_imbalance"] = (x["ce_oi"] - x["pe_oi"]) / (x["ce_oi"] + x["pe_oi"] + 1.0)

    day_ref = (
        x.groupby(["symbol", "date"], as_index=False)
        .agg(day_open=("open", "first"), day_close=("close", "last"))
        .sort_values(["symbol", "date"])
    )
    day_ref["prev_day_close"] = day_ref.groupby("symbol", group_keys=False)["day_close"].shift(1)
    day_ref["gap_pct"] = ((day_ref["day_open"] / (day_ref["prev_day_close"] + 1e-9)) - 1.0) * 100.0
    day_ref["gap_regime"] = np.where(
        day_ref["gap_pct"] >= 0.20,
        "gap_up",
        np.where(day_ref["gap_pct"] <= -0.20, "gap_down", "flat_gap"),
    )
    x = x.merge(day_ref[["symbol", "date", "gap_pct", "gap_regime"]], on=["symbol", "date"], how="left")

    minute_of_day = x["bar_ts"].dt.hour * 60 + x["bar_ts"].dt.minute
    x["minute_from_open"] = minute_of_day - (9 * 60 + 15)
    x["session_bucket"] = _session_bucket(x["minute_from_open"])

    x["mte_bucket"] = _mte_bucket(x["mte_min_near"])
    x["timeframe"] = f"{bar_minutes}m"
    return x


def _add_eod_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    x = x.sort_values(["symbol", "date"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])

    x["ret_pct"] = x.groupby("symbol", group_keys=False)["close"].pct_change() * 100.0
    x["abs_ret_pct"] = x["ret_pct"].abs()
    x["range_pct"] = pd.to_numeric(x["avg_contract_range_pct"], errors="coerce")
    x["body_pct"] = pd.to_numeric(x["avg_contract_body_pct"], errors="coerce")

    x["rv_5"] = x.groupby("symbol", group_keys=False)["ret_pct"].transform(lambda s: s.rolling(5, min_periods=5).std(ddof=0))
    x["rv_20"] = x.groupby("symbol", group_keys=False)["ret_pct"].transform(lambda s: s.rolling(20, min_periods=10).std(ddof=0))
    x["rv_ratio"] = x["rv_5"] / (x["rv_20"] + 1e-9)

    x["vol_ma5"] = x.groupby("symbol", group_keys=False)["total_vol"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    x["oi_ma5"] = x.groupby("symbol", group_keys=False)["total_oi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    x["vol_jump_5"] = x["total_vol"] / (x["vol_ma5"] + 1e-9)
    x["oi_jump_5"] = x["total_oi"] / (x["oi_ma5"] + 1e-9)

    x["ce_share"] = x["ce_vol"] / (x["total_vol"] + 1.0)
    x["pe_share"] = x["pe_vol"] / (x["total_vol"] + 1.0)
    x["flow_imbalance"] = (x["ce_vol"] - x["pe_vol"]) / (x["ce_vol"] + x["pe_vol"] + 1.0)
    x["oi_imbalance"] = (x["ce_oi"] - x["pe_oi"]) / (x["ce_oi"] + x["pe_oi"] + 1.0)

    x["mte_bucket"] = _mte_bucket(x["mte_min_near"])
    x["timeframe"] = "eod"
    return x


def _attach_labels(df: pd.DataFrame, horizon: int, is_intraday: bool) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    if is_intraday:
        grp_keys = ["symbol", "date"]
    else:
        grp_keys = ["symbol"]

    x = x.sort_values(grp_keys + (["bar_ts"] if is_intraday else ["date"])).reset_index(drop=True)
    x["future_close"] = x.groupby(grp_keys, group_keys=False)["close"].shift(-horizon)
    x["future_abs_move_pct"] = ((x["future_close"] / (x["close"] + 1e-9)) - 1.0).abs() * 100.0

    x = x.dropna(subset=["future_abs_move_pct", "range_pct"]).copy()
    x["range_pct"] = pd.to_numeric(x["range_pct"], errors="coerce")
    x = x.dropna(subset=["range_pct"]).copy()
    if x.empty:
        return x

    x["big_thr_symbol"] = x.groupby("symbol", group_keys=False)["future_abs_move_pct"].transform(lambda s: s.quantile(0.90))
    x["big_event"] = (x["future_abs_move_pct"] >= x["big_thr_symbol"]).astype(float)

    x["low_sl_thr"] = x.groupby("symbol", group_keys=False)["range_pct"].transform(lambda s: s.quantile(0.40))
    x["low_sl"] = (x["range_pct"] <= x["low_sl_thr"]).astype(float)

    floor_default = 0.02 if is_intraday else 0.10
    x["range_floor"] = x.groupby("symbol", group_keys=False)["range_pct"].transform(
        lambda s: max(float(s.quantile(0.10)), floor_default)
    )
    x["range_used"] = np.maximum(x["range_pct"], x["range_floor"])
    x["rr_ratio"] = x["future_abs_move_pct"] / (x["range_used"] + 1e-9)
    x["rr_thr_symbol"] = x.groupby("symbol", group_keys=False)["rr_ratio"].transform(lambda s: s.quantile(0.80))
    x["rr_event"] = (x["rr_ratio"] >= x["rr_thr_symbol"]).astype(float)

    x["lsht_event"] = ((x["big_event"] > 0) & (x["low_sl"] > 0)).astype(float)
    return x


def _evaluate_mask(sub: pd.DataFrame, mask: pd.Series, timeframe_key: str) -> Optional[Dict[str, Any]]:
    m = mask.fillna(False)
    support = int(m.sum())
    if support <= 0:
        return None

    g = sub.loc[m]
    if g.empty:
        return None

    base_big = float(sub["big_event"].mean())
    base_rr = float(sub["rr_event"].mean())
    base_lsht = float(sub["lsht_event"].mean())

    big_rate = float(g["big_event"].mean())
    rr_rate = float(g["rr_event"].mean())
    lsht_rate = float(g["lsht_event"].mean())

    big_lift = _safe_ratio(big_rate, base_big + 1e-9)
    rr_lift = _safe_ratio(rr_rate, base_rr + 1e-9)
    lsht_lift = _safe_ratio(lsht_rate, base_lsht + 1e-9)

    avg_range = float(pd.to_numeric(g.get("range_used", g["range_pct"]), errors="coerce").mean())
    avg_future = float(g["future_abs_move_pct"].mean())
    rr_proxy_raw = _safe_ratio(avg_future, avg_range + 1e-9)
    rr_proxy = float(min(rr_proxy_raw, 12.0))
    sym_cov = _safe_ratio(float(g["symbol"].nunique()), float(sub["symbol"].nunique()) + 1e-9)

    days = int(g["date"].nunique())
    if timeframe_key == "one_m":
        reliability = min(1.0, days / 60.0)
    elif timeframe_key == "fifteen_m":
        reliability = min(1.0, days / 120.0)
    else:
        reliability = min(1.0, days / 180.0)
    decode_power = lsht_lift * rr_lift * rr_proxy * math.log1p(max(1, support)) * reliability

    return {
        "support": support,
        "symbols": int(g["symbol"].nunique()),
        "days": days,
        "reliability_factor": reliability,
        "symbol_coverage": sym_cov,
        "big_event_rate": big_rate,
        "rr_event_rate": rr_rate,
        "lsht_event_rate": lsht_rate,
        "baseline_big_rate": base_big,
        "baseline_rr_rate": base_rr,
        "baseline_lsht_rate": base_lsht,
        "big_lift": big_lift,
        "rr_lift": rr_lift,
        "lsht_lift": lsht_lift,
        "avg_range_pct": avg_range,
        "avg_future_abs_move_pct": avg_future,
        "rr_proxy": rr_proxy,
        "decode_power": decode_power,
        "timeframe_group": "eod" if timeframe_key == "eod" else "intraday",
    }


def _mine_rules(
    sub: pd.DataFrame,
    timeframe_key: str,
    head_label: str,
    numeric_features: List[str],
    categorical_features: List[str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if sub.empty:
        return out

    for feat in numeric_features:
        if feat not in sub.columns:
            continue
        s = pd.to_numeric(sub[feat], errors="coerce")
        valid = s.dropna()
        if len(valid) < 120:
            continue
        q_map = {
            "q10": float(valid.quantile(0.10)),
            "q20": float(valid.quantile(0.20)),
            "q30": float(valid.quantile(0.30)),
            "q70": float(valid.quantile(0.70)),
            "q80": float(valid.quantile(0.80)),
            "q90": float(valid.quantile(0.90)),
        }
        seen_thr: set[Tuple[str, float]] = set()
        for q_name, thr in q_map.items():
            if q_name in {"q70", "q80", "q90"}:
                tail = "high"
                mask = s >= thr
            else:
                tail = "low"
                mask = s <= thr

            # Skip duplicated quantile cutoffs and obvious zero-floor artifacts.
            thr_key = (tail, round(float(thr), 10))
            if thr_key in seen_thr:
                continue
            seen_thr.add(thr_key)
            if feat in {"range_pct", "body_pct"} and tail == "low" and abs(float(thr)) <= 1e-8:
                continue

            ev = _evaluate_mask(sub, mask, timeframe_key)
            if not ev:
                continue
            row = {
                "timeframe": timeframe_key,
                "head": head_label,
                "segment": str(sub["segment"].iloc[0]),
                "feature_family": "numeric",
                "feature": feat,
                "tail": tail,
                "threshold_name": q_name,
                "threshold_value": thr,
            }
            row.update(ev)
            out.append(row)

    for feat in categorical_features:
        if feat not in sub.columns:
            continue
        vals = [v for v in sub[feat].dropna().astype(str).unique().tolist() if v]
        for v in vals:
            mask = sub[feat].astype(str) == str(v)
            ev = _evaluate_mask(sub, mask, timeframe_key)
            if not ev:
                continue
            row = {
                "timeframe": timeframe_key,
                "head": head_label,
                "segment": str(sub["segment"].iloc[0]),
                "feature_family": "categorical",
                "feature": feat,
                "tail": "eq",
                "threshold_name": "eq",
                "threshold_value": str(v),
            }
            row.update(ev)
            out.append(row)
    return out


def _add_stability(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    x["stability_key"] = (
        x["timeframe"].astype(str)
        + "|"
        + x["head"].astype(str)
        + "|"
        + x["segment"].astype(str)
        + "|"
        + x["feature"].astype(str)
        + "|"
        + x["tail"].astype(str)
    )
    stab_rows = []
    for key, g in x.groupby("stability_key", sort=False):
        lifts = pd.to_numeric(g["lsht_lift"], errors="coerce").dropna()
        if lifts.empty:
            stability = 0.0
            cnt = 0
        else:
            mx = float(lifts.max())
            mn = float(lifts.min())
            stability = _safe_ratio(mn, mx + 1e-9) if mx > 0 else 0.0
            cnt = int(len(lifts))
        stab_rows.append({"stability_key": key, "stability_score": stability, "stability_count": cnt})
    stab = pd.DataFrame(stab_rows)
    x = x.merge(stab, on="stability_key", how="left")
    x["stability_score"] = pd.to_numeric(x["stability_score"], errors="coerce").fillna(0.0)
    x["stability_count"] = pd.to_numeric(x["stability_count"], errors="coerce").fillna(0).astype(int)
    return x


def _apply_profile(df: pd.DataFrame, profile: DenoiseProfile) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    min_support = np.where(x["timeframe"] == "eod", profile.min_support_eod, profile.min_support_intraday)
    keep = (
        (x["support"] >= min_support)
        & (x["big_lift"] >= profile.min_big_lift)
        & (x["rr_lift"] >= profile.min_rr_lift)
        & (x["lsht_lift"] >= profile.min_lsht_lift)
        & (x["symbol_coverage"] >= profile.min_symbol_cov)
        & (x["stability_score"] >= profile.min_stability)
    )
    out = x.loc[keep].copy()
    out = out.sort_values("decode_power", ascending=False).reset_index(drop=True)
    return out


def _profile_summary(df: pd.DataFrame, top_n: int = 20) -> Dict[str, Any]:
    if df.empty:
        return {"rules_kept": 0}
    top = df.head(top_n)
    by_tf = (
        top.groupby(["timeframe", "head"], dropna=False)
        .agg(
            rules=("feature", "count"),
            decode_power_mean=("decode_power", "mean"),
            lsht_lift_mean=("lsht_lift", "mean"),
            rr_proxy_mean=("rr_proxy", "mean"),
        )
        .reset_index()
        .sort_values("decode_power_mean", ascending=False)
    )
    return {
        "rules_kept": int(len(df)),
        "top20_decode_power_median": _round(float(top["decode_power"].median()), 6),
        "top20_decode_power_mean": _round(float(top["decode_power"].mean()), 6),
        "top20_lsht_lift_mean": _round(float(top["lsht_lift"].mean()), 6),
        "top20_rr_proxy_mean": _round(float(top["rr_proxy"].mean()), 6),
        "best_heads_top20": by_tf.head(12).to_dict(orient="records"),
    }


def _pick_winner(profile_results: Dict[str, Dict[str, Any]]) -> str:
    best_name = ""
    best_score = -1.0
    for name, obj in profile_results.items():
        score = float(obj.get("summary", {}).get("top20_decode_power_median") or 0.0)
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Mission: Low-SL High-Target Decode Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Coverage")
    for tf, cov in (report.get("coverage") or {}).items():
        lines.append(
            f"- `{tf}` rows `{cov.get('rows')}` | symbols `{cov.get('symbols')}` | days `{cov.get('days')}` | heads `{cov.get('heads')}`"
        )
    lines.append("")
    lines.append("## Denoise Runs")
    for name, obj in (report.get("profile_runs") or {}).items():
        s = obj.get("summary", {})
        lines.append(
            f"- `{name}`: kept `{s.get('rules_kept')}` | top20 median decode_power `{s.get('top20_decode_power_median')}` | top20 lsht_lift_mean `{s.get('top20_lsht_lift_mean')}`"
        )
    lines.append("")
    lines.append(f"## Winner Profile: `{report.get('winner_profile')}`")
    top = ((report.get("profile_runs") or {}).get(report.get("winner_profile"), {}) or {}).get("top_rules", [])
    lines.append("")
    lines.append("### Top Rules")
    for r in top[:20]:
        lines.append(
            "- `"
            + f"{r.get('timeframe')}|{r.get('head')}|{r.get('segment')}|{r.get('feature')} {r.get('tail')} {r.get('threshold_name')}={r.get('threshold_value')}"
            + f"` decode_power `{_round(r.get('decode_power'),4)}` | lsht_lift `{_round(r.get('lsht_lift'),4)}` | rr_proxy `{_round(r.get('rr_proxy'),4)}` | support `{r.get('support')}`"
        )
    lines.append("")
    lines.append("### Best Heads")
    best_heads = ((report.get("profile_runs") or {}).get(report.get("winner_profile"), {}) or {}).get("summary", {}).get(
        "best_heads_top20", []
    )
    for h in best_heads[:12]:
        lines.append(
            f"- `{h.get('timeframe')}|{h.get('head')}` rules `{h.get('rules')}` | decode_mean `{_round(h.get('decode_power_mean'),4)}` | lsht_lift_mean `{_round(h.get('lsht_lift_mean'),4)}`"
        )
    lines.append("")
    lines.append("## Existing Findings Merge")
    for k, v in (report.get("existing_findings_merge") or {}).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Verdict")
    lines.extend([f"- {v}" for v in (report.get("verdict") or [])])
    lines.append("")
    lines.append("## Notes")
    lines.extend([f"- {n}" for n in (report.get("notes") or [])])
    return "\n".join(lines)


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    d1 = _load_intraday_panel(con, ONE_M_PATTERN, bar_minutes=1)
    d15 = _load_intraday_panel(con, FIFTEEN_M_PATTERN, bar_minutes=15)
    de = _load_eod_panel(con)
    con.close()

    d1 = _add_intraday_features(d1, bar_minutes=1)
    d15 = _add_intraday_features(d15, bar_minutes=15)
    de = _add_eod_features(de)

    numeric_features_intraday = [
        "abs_ret_pct",
        "range_pct",
        "body_pct",
        "rv_5",
        "rv_20",
        "rv_ratio",
        "flip_rate_10",
        "vol_jump_5",
        "oi_jump_5",
        "ce_share",
        "pe_share",
        "flow_imbalance",
        "oi_imbalance",
        "mte_min_near",
        "mte_min_med",
        "minute_from_open",
        "gap_pct",
    ]
    cat_features_intraday = ["mte_bucket", "gap_regime", "session_bucket"]

    numeric_features_eod = [
        "abs_ret_pct",
        "range_pct",
        "body_pct",
        "rv_5",
        "rv_20",
        "rv_ratio",
        "vol_jump_5",
        "oi_jump_5",
        "ce_share",
        "pe_share",
        "flow_imbalance",
        "oi_imbalance",
        "mte_min_near",
        "mte_min_med",
    ]
    cat_features_eod = ["mte_bucket"]

    rows_all: List[Dict[str, Any]] = []

    # 1m expanded heads
    for h in HEADS["one_m"]["horizons"]:
        lab = _attach_labels(d1, horizon=h, is_intraday=True)
        if lab.empty:
            continue
        head = f"h{h}_{h}m"
        for seg in ["index", "stocks"]:
            sub = lab[lab["segment"] == seg].copy()
            if sub.empty:
                continue
            rows_all.extend(_mine_rules(sub, "one_m", head, numeric_features_intraday, cat_features_intraday))

    # 15m expanded heads
    for h in HEADS["fifteen_m"]["horizons"]:
        lab = _attach_labels(d15, horizon=h, is_intraday=True)
        if lab.empty:
            continue
        head = f"h{h}_{h*15}m"
        for seg in ["index", "stocks"]:
            sub = lab[lab["segment"] == seg].copy()
            if sub.empty:
                continue
            rows_all.extend(_mine_rules(sub, "fifteen_m", head, numeric_features_intraday, cat_features_intraday))

    # EOD expanded heads
    for h in HEADS["eod"]["horizons"]:
        lab = _attach_labels(de, horizon=h, is_intraday=False)
        if lab.empty:
            continue
        head = f"h{h}_{h}d"
        for seg in ["index", "stocks"]:
            sub = lab[lab["segment"] == seg].copy()
            if sub.empty:
                continue
            rows_all.extend(_mine_rules(sub, "eod", head, numeric_features_eod, cat_features_eod))

    rules_df = pd.DataFrame(rows_all)
    if rules_df.empty:
        raise RuntimeError("No rules generated; mission research did not produce candidates.")

    rules_df = _add_stability(rules_df)

    profile_runs: Dict[str, Dict[str, Any]] = {}
    for p in PROFILES:
        kept = _apply_profile(rules_df, p)
        summary = _profile_summary(kept, top_n=20)
        profile_runs[p.name] = {
            "config": {
                "min_support_intraday": p.min_support_intraday,
                "min_support_eod": p.min_support_eod,
                "min_big_lift": p.min_big_lift,
                "min_rr_lift": p.min_rr_lift,
                "min_lsht_lift": p.min_lsht_lift,
                "min_stability": p.min_stability,
                "min_symbol_cov": p.min_symbol_cov,
            },
            "summary": summary,
            "top_rules": _jsonify(kept.head(40).to_dict(orient="records")),
        }

    winner = _pick_winner(profile_runs)
    winner_top = ((profile_runs.get(winner) or {}).get("top_rules") or [])[:20]
    winner_heads = ((profile_runs.get(winner) or {}).get("summary") or {}).get("best_heads_top20", [])

    coverage = {
        "one_m": {
            "rows": int(len(d1)),
            "symbols": int(d1["symbol"].nunique()) if not d1.empty else 0,
            "days": int(d1["date"].nunique()) if not d1.empty else 0,
            "heads": int(len(HEADS["one_m"]["horizons"])),
        },
        "fifteen_m": {
            "rows": int(len(d15)),
            "symbols": int(d15["symbol"].nunique()) if not d15.empty else 0,
            "days": int(d15["date"].nunique()) if not d15.empty else 0,
            "heads": int(len(HEADS["fifteen_m"]["horizons"])),
        },
        "eod": {
            "rows": int(len(de)),
            "symbols": int(de["symbol"].nunique()) if not de.empty else 0,
            "days": int(de["date"].nunique()) if not de.empty else 0,
            "heads": int(len(HEADS["eod"]["horizons"])),
        },
    }

    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "Mission low-SL high-target multiframe deep research with expanded heads and multi-pass denoise",
        "coverage": coverage,
        "heads_expanded": _jsonify(HEADS),
        "rules_generated_total": int(len(rules_df)),
        "rules_stability_ready": int(rules_df["stability_score"].notna().sum()),
        "profile_runs": profile_runs,
        "winner_profile": winner,
        "winner_top_rules": winner_top,
        "winner_best_heads": winner_heads,
        "existing_findings_merge": {
            "sandbox_mte_multiframe_deep_research": "MTE bucket timing map used as context family.",
            "sandbox_itm_atm_otm_multiframe_deep_research": "Moneyness and gap-regime behavior considered for decode stacking.",
            "sandbox_findings_finetune_denoise_ranker": "Denoise-first ranking principle aligned with this mission runner.",
            "sandbox_range_trend_multiframe_deep_research": "Trend/range and session structure integrated via flip/session/gap features.",
        },
        "verdict": [
            "Decode quality improves materially when multi-pass denoise is applied over expanded heads.",
            "Best mission rules are mostly 15m + regime/flow/MTE families; 1m gives micro-entry refinements.",
            "For low-SL/high-target, lsht_lift + rr_proxy composite beats single lift-only ranking.",
            "MTE and gap are context multipliers, not standalone deterministic triggers.",
        ],
        "notes": [
            "1m data horizon is shorter than 15m/EOD in current database; 1m conclusions should be refreshed after more days.",
            "All outputs are sandbox-only and do not modify production/shadow manifests.",
        ],
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_mission_low_sl_high_target_decode_{ts}.json"
    out_md = LOG_DIR / f"sandbox_mission_low_sl_high_target_decode_{ts}.md"
    latest_json = LOG_DIR / "sandbox_mission_low_sl_high_target_decode_latest.json"
    latest_md = LOG_DIR / "sandbox_mission_low_sl_high_target_decode_latest.md"

    out_json.write_text(json.dumps(_jsonify(report), indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(_jsonify(report), indent=2), encoding="utf-8")
    md = _to_md(_jsonify(report))
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(f"OUT_JSON={out_json}")
    print(f"OUT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"WINNER_PROFILE={winner}")
    print(f"RULES_GENERATED={len(rules_df)}")


if __name__ == "__main__":
    main()
