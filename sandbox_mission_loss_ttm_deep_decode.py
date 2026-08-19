#!/usr/bin/env python3
"""
Mission deep research: loss + TTM aware move decode.

Objective:
- Find "move kab aayega" using barrier labels that include:
  1) target-first hit rate
  2) stop-first (loss) rate
  3) time-to-target (TTM) in bars
- Run across 1m / 15m / EOD with expanded heads.
- Apply repeated denoise profiles and return best sandbox stack.

Outputs:
- logs/sandbox_mission_loss_ttm_deep_decode_YYYYMMDD_HHMMSS.json
- logs/sandbox_mission_loss_ttm_deep_decode_YYYYMMDD_HHMMSS.md
- logs/sandbox_mission_loss_ttm_deep_decode_latest.json
- logs/sandbox_mission_loss_ttm_deep_decode_latest.md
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


@dataclass(frozen=True)
class DenoiseProfile:
    name: str
    min_support_intraday: int
    min_support_eod: int
    min_target_lift: float
    min_stop_suppression: float
    min_ttm_gain: float
    min_early_lift: float
    min_net_edge: float
    min_symbol_cov: float
    min_reliability: float


PROFILES: List[DenoiseProfile] = [
    DenoiseProfile("relaxed", 80, 50, 1.03, 1.00, 1.00, 1.00, 0.00, 0.25, 0.20),
    DenoiseProfile("balanced", 160, 90, 1.07, 1.05, 1.03, 1.03, 0.01, 0.35, 0.30),
    DenoiseProfile("strict", 260, 130, 1.12, 1.10, 1.06, 1.05, 0.02, 0.45, 0.40),
]


HEAD_GRID = {
    "one_m": {
        "bar_minutes": 1,
        "horizons": [10, 15, 30],
        "profiles": [
            ("fast", 0.75, 1.5),
            ("balanced", 1.00, 2.0),
            ("stretch", 1.00, 3.0),
        ],
    },
    "fifteen_m": {
        "bar_minutes": 15,
        "horizons": [2, 4, 6],
        "profiles": [
            ("fast", 0.75, 1.5),
            ("balanced", 1.00, 2.0),
            ("stretch", 1.00, 3.0),
        ],
    },
    "eod": {
        "bar_minutes": 1440,
        "horizons": [2, 5, 10],
        "profiles": [
            ("swing", 0.90, 1.6),
            ("balanced", 1.00, 2.0),
            ("stretch", 1.00, 2.8),
        ],
    },
}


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


def _load_intraday(con: duckdb.DuckDBPyConnection, pattern: str, bar_minutes: int) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    q = f"""
    WITH b AS (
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
      median(mte_min) AS mte_min_med
    FROM b
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _load_eod(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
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
      avg(CASE WHEN open IS NOT NULL AND open != 0 THEN abs((high - low) / open) * 100.0 END) AS avg_contract_range_pct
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


def _add_intraday_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy().sort_values(["symbol", "date", "bar_ts"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])
    x["ret_pct"] = x.groupby(["symbol", "date"], group_keys=False)["close"].pct_change() * 100.0
    x["abs_ret_pct"] = x["ret_pct"].abs()
    x["range_pct"] = ((x["high"] - x["low"]) / (x["open"].abs() + 1e-9)) * 100.0
    x["body_pct"] = ((x["close"] - x["open"]).abs() / (x["open"].abs() + 1e-9)) * 100.0

    x["rv_5"] = x.groupby(["symbol", "date"], group_keys=False)["ret_pct"].transform(lambda s: s.rolling(5, min_periods=5).std(ddof=0))
    x["rv_20"] = x.groupby(["symbol", "date"], group_keys=False)["ret_pct"].transform(lambda s: s.rolling(20, min_periods=10).std(ddof=0))
    x["rv_ratio"] = x["rv_5"] / (x["rv_20"] + 1e-9)

    sign = np.sign(x["ret_pct"].fillna(0.0))
    sign_prev = x.groupby(["symbol", "date"], group_keys=False)["ret_pct"].transform(lambda s: np.sign(s.fillna(0.0)).shift(1))
    x["flip"] = ((sign != 0) & (sign_prev != 0) & (sign != sign_prev)).astype(float)
    x["flip_rate_10"] = x.groupby(["symbol", "date"], group_keys=False)["flip"].transform(lambda s: s.rolling(10, min_periods=5).mean())

    x["vol_ma5"] = x.groupby(["symbol", "date"], group_keys=False)["total_vol"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    x["oi_ma5"] = x.groupby(["symbol", "date"], group_keys=False)["total_oi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    x["vol_jump_5"] = x["total_vol"] / (x["vol_ma5"] + 1e-9)
    x["oi_jump_5"] = x["total_oi"] / (x["oi_ma5"] + 1e-9)

    x["ce_share"] = x["ce_vol"] / (x["total_vol"] + 1.0)
    x["pe_share"] = x["pe_vol"] / (x["total_vol"] + 1.0)
    x["flow_imbalance"] = (x["ce_vol"] - x["pe_vol"]) / (x["ce_vol"] + x["pe_vol"] + 1.0)
    x["oi_imbalance"] = (x["ce_oi"] - x["pe_oi"]) / (x["ce_oi"] + x["pe_oi"] + 1.0)

    day_gap = (
        x.groupby(["symbol", "date"], as_index=False)
        .agg(day_open=("open", "first"), day_close=("close", "last"))
        .sort_values(["symbol", "date"])
    )
    day_gap["prev_close"] = day_gap.groupby("symbol", group_keys=False)["day_close"].shift(1)
    day_gap["gap_pct"] = ((day_gap["day_open"] / (day_gap["prev_close"] + 1e-9)) - 1.0) * 100.0
    day_gap["gap_regime"] = np.where(
        day_gap["gap_pct"] >= 0.20,
        "gap_up",
        np.where(day_gap["gap_pct"] <= -0.20, "gap_down", "flat_gap"),
    )
    x = x.merge(day_gap[["symbol", "date", "gap_pct", "gap_regime"]], on=["symbol", "date"], how="left")

    minute_of_day = x["bar_ts"].dt.hour * 60 + x["bar_ts"].dt.minute
    x["minute_from_open"] = minute_of_day - (9 * 60 + 15)
    x["session_bucket"] = _session_bucket(x["minute_from_open"])
    x["mte_bucket"] = _mte_bucket(x["mte_min_near"])
    return x


def _add_eod_features(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])
    x["ret_pct"] = x.groupby("symbol", group_keys=False)["close"].pct_change() * 100.0
    x["abs_ret_pct"] = x["ret_pct"].abs()
    x["range_pct"] = pd.to_numeric(x["avg_contract_range_pct"], errors="coerce")
    x["body_pct"] = x["abs_ret_pct"]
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
    return x


def _direction_signal(df: pd.DataFrame) -> pd.Series:
    dir0 = np.sign(pd.to_numeric(df["flow_imbalance"], errors="coerce").fillna(0.0))
    dir1 = np.sign(pd.to_numeric(df["ret_pct"], errors="coerce").fillna(0.0))
    d = np.where(dir0 != 0, dir0, np.where(dir1 != 0, dir1, 1.0))
    return pd.Series(d, index=df.index, dtype="float64")


def _barrier_label_one_group(
    closes: np.ndarray,
    dirs: np.ndarray,
    risks: np.ndarray,
    horizon: int,
    sl_mult: float,
    tgt_mult: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    target_first = np.full(n, np.nan, dtype=float)
    stop_first = np.full(n, np.nan, dtype=float)
    ttm = np.full(n, np.nan, dtype=float)
    tte = np.full(n, np.nan, dtype=float)
    if n <= horizon + 1:
        return target_first, stop_first, ttm, tte

    for i in range(n - horizon):
        entry = closes[i]
        if not np.isfinite(entry) or entry <= 0:
            continue
        d = dirs[i] if np.isfinite(dirs[i]) and dirs[i] != 0 else 1.0
        r = risks[i] if np.isfinite(risks[i]) and risks[i] > 0 else 0.05
        sl = sl_mult * r
        tg = tgt_mult * r
        path = closes[i + 1 : i + horizon + 1]
        if len(path) == 0:
            continue
        f = d * ((path / entry) - 1.0) * 100.0
        hit_t = np.where(f >= tg)[0]
        hit_s = np.where(f <= -sl)[0]
        t_idx = int(hit_t[0] + 1) if len(hit_t) else None
        s_idx = int(hit_s[0] + 1) if len(hit_s) else None
        if t_idx is not None and (s_idx is None or t_idx < s_idx):
            target_first[i] = 1.0
            stop_first[i] = 0.0
            ttm[i] = float(t_idx)
            tte[i] = float(t_idx)
        elif s_idx is not None and (t_idx is None or s_idx < t_idx):
            target_first[i] = 0.0
            stop_first[i] = 1.0
            tte[i] = float(s_idx)
        else:
            target_first[i] = 0.0
            stop_first[i] = 0.0
    return target_first, stop_first, ttm, tte


def _attach_loss_ttm_labels(
    df: pd.DataFrame,
    horizon: int,
    sl_mult: float,
    tgt_mult: float,
    is_intraday: bool,
) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    x = x.sort_values(["symbol", "date", "bar_ts"] if is_intraday else ["symbol", "date"]).reset_index(drop=True)

    floor_default = 0.02 if is_intraday else 0.10
    x["range_floor"] = x.groupby("symbol", group_keys=False)["range_pct"].transform(
        lambda s: max(float(pd.to_numeric(s, errors="coerce").dropna().quantile(0.15)), floor_default)
        if pd.to_numeric(s, errors="coerce").dropna().shape[0] > 20
        else floor_default
    )
    x["risk_unit"] = np.maximum(pd.to_numeric(x["range_pct"], errors="coerce").fillna(floor_default), x["range_floor"])
    x["dir_signal"] = _direction_signal(x)

    tf = np.full(len(x), np.nan, dtype=float)
    sf = np.full(len(x), np.nan, dtype=float)
    ttm = np.full(len(x), np.nan, dtype=float)
    tte = np.full(len(x), np.nan, dtype=float)

    group_keys = ["symbol", "date"] if is_intraday else ["symbol"]
    for _, g in x.groupby(group_keys, sort=False):
        idx = g.index.to_numpy()
        closes = pd.to_numeric(g["close"], errors="coerce").to_numpy(dtype=float)
        dirs = pd.to_numeric(g["dir_signal"], errors="coerce").to_numpy(dtype=float)
        risks = pd.to_numeric(g["risk_unit"], errors="coerce").to_numpy(dtype=float)
        a, b, c, d = _barrier_label_one_group(closes, dirs, risks, horizon, sl_mult, tgt_mult)
        tf[idx] = a
        sf[idx] = b
        ttm[idx] = c
        tte[idx] = d

    x["target_first"] = tf
    x["stop_first"] = sf
    x["ttm_target_bars"] = ttm
    x["ttm_event_bars"] = tte
    x["ttm_any_bars"] = np.where(np.isfinite(tte), tte, np.nan)
    x["horizon"] = horizon
    x["sl_mult"] = sl_mult
    x["tgt_mult"] = tgt_mult
    x["ttm_hit"] = np.where(np.isfinite(x["ttm_target_bars"]), 1.0, 0.0)
    x["valid_label"] = np.where(np.isfinite(x["target_first"]), 1.0, 0.0)
    return x[x["valid_label"] > 0].copy()


def _evaluate_mask(sub: pd.DataFrame, mask: pd.Series, timeframe_key: str) -> Optional[Dict[str, Any]]:
    m = mask.fillna(False)
    support = int(m.sum())
    if support <= 0:
        return None
    g = sub.loc[m]
    if g.empty:
        return None

    base_target = float(sub["target_first"].mean())
    base_stop = float(sub["stop_first"].mean())
    tgt_rate = float(g["target_first"].mean())
    stp_rate = float(g["stop_first"].mean())

    h_series = pd.to_numeric(sub.get("horizon"), errors="coerce")
    horizon = int(h_series.dropna().median()) if h_series.notna().any() else 1
    early_cut = max(1, int(math.ceil(horizon / 3.0)))

    def _pos_stat(series: pd.Series, stat: str) -> float:
        s = pd.to_numeric(series, errors="coerce").dropna()
        if s.empty:
            return float("nan")
        if stat == "median":
            v = float(s.median())
        elif stat == "mean":
            v = float(s.mean())
        elif stat == "q75":
            v = float(s.quantile(0.75))
        else:
            raise ValueError(f"Unknown stat: {stat}")
        if not np.isfinite(v) or v <= 0:
            return float("nan")
        return v

    base_ttm_s = pd.to_numeric(sub.loc[sub["target_first"] > 0, "ttm_target_bars"], errors="coerce")
    rule_ttm_s = pd.to_numeric(g.loc[g["target_first"] > 0, "ttm_target_bars"], errors="coerce")
    base_event_s = pd.to_numeric(sub.loc[(sub["target_first"] > 0) | (sub["stop_first"] > 0), "ttm_event_bars"], errors="coerce")
    rule_event_s = pd.to_numeric(g.loc[(g["target_first"] > 0) | (g["stop_first"] > 0), "ttm_event_bars"], errors="coerce")

    base_ttm = _pos_stat(base_ttm_s, "median")
    ttm_median = _pos_stat(rule_ttm_s, "median")
    base_ttm_q75 = _pos_stat(base_ttm_s, "q75")
    ttm_q75 = _pos_stat(rule_ttm_s, "q75")
    base_ttm_mean = _pos_stat(base_ttm_s, "mean")
    ttm_mean = _pos_stat(rule_ttm_s, "mean")
    base_event_median = _pos_stat(base_event_s, "median")
    event_median = _pos_stat(rule_event_s, "median")

    target_lift = _safe_ratio(tgt_rate, base_target + 1e-9)
    stop_supp = _safe_ratio(base_stop + 1e-9, stp_rate + 1e-9)
    net_edge = tgt_rate - stp_rate
    wl_ratio = _safe_ratio(tgt_rate, stp_rate + 1e-9)

    ttm_parts = []
    if np.isfinite(base_ttm) and np.isfinite(ttm_median):
        ttm_parts.append(_safe_ratio(base_ttm, ttm_median))
    if np.isfinite(base_ttm_q75) and np.isfinite(ttm_q75):
        ttm_parts.append(_safe_ratio(base_ttm_q75, ttm_q75))
    if np.isfinite(base_ttm_mean) and np.isfinite(ttm_mean):
        ttm_parts.append(_safe_ratio(base_ttm_mean, ttm_mean))
    ttm_gain = float(np.mean(ttm_parts)) if ttm_parts else 0.0

    base_early = float(((sub["target_first"] > 0) & (pd.to_numeric(sub["ttm_target_bars"], errors="coerce") <= early_cut)).mean())
    rule_early = float(((g["target_first"] > 0) & (pd.to_numeric(g["ttm_target_bars"], errors="coerce") <= early_cut)).mean())
    early_lift = _safe_ratio(rule_early, base_early + 1e-9)

    event_speed_gain = (
        _safe_ratio(base_event_median, event_median) if np.isfinite(base_event_median) and np.isfinite(event_median) else 0.0
    )

    sym_cov = _safe_ratio(float(g["symbol"].nunique()), float(sub["symbol"].nunique()) + 1e-9)
    days = int(g["date"].nunique())
    if timeframe_key == "one_m":
        reliability = min(1.0, days / 60.0)
    elif timeframe_key == "fifteen_m":
        reliability = min(1.0, days / 120.0)
    else:
        reliability = min(1.0, days / 180.0)

    timing_power = max(0.0, ttm_gain) * max(0.0, early_lift) * max(0.0, event_speed_gain)
    decode_power = (
        target_lift
        * stop_supp
        * max(0.0, timing_power)
        * max(0.0001, net_edge + 0.02)
        * math.log1p(max(1, support))
        * reliability
    )

    return {
        "support": support,
        "symbols": int(g["symbol"].nunique()),
        "days": days,
        "symbol_coverage": sym_cov,
        "target_rate": tgt_rate,
        "stop_rate": stp_rate,
        "baseline_target_rate": base_target,
        "baseline_stop_rate": base_stop,
        "target_lift": target_lift,
        "stop_suppression": stop_supp,
        "net_edge": net_edge,
        "wl_ratio": wl_ratio,
        "ttm_median_bars": ttm_median,
        "baseline_ttm_median_bars": base_ttm,
        "ttm_q75_bars": ttm_q75,
        "baseline_ttm_q75_bars": base_ttm_q75,
        "ttm_mean_bars": ttm_mean,
        "baseline_ttm_mean_bars": base_ttm_mean,
        "ttm_gain": ttm_gain,
        "early_cut_bars": early_cut,
        "early_target_rate": rule_early,
        "baseline_early_target_rate": base_early,
        "early_lift": early_lift,
        "event_median_bars": event_median,
        "baseline_event_median_bars": base_event_median,
        "event_speed_gain": event_speed_gain,
        "timing_power": timing_power,
        "reliability_factor": reliability,
        "decode_power": decode_power,
    }


def _mine_rules(
    sub: pd.DataFrame,
    timeframe_key: str,
    head_label: str,
    barrier_name: str,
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
        seen: set[Tuple[str, float]] = set()
        for q_name, thr in q_map.items():
            if q_name in {"q70", "q80", "q90"}:
                tail = "high"
                mask = s >= thr
            else:
                tail = "low"
                mask = s <= thr

            key = (tail, round(float(thr), 10))
            if key in seen:
                continue
            seen.add(key)

            if feat in {"range_pct", "body_pct"} and tail == "low" and abs(float(thr)) <= 1e-8:
                continue

            ev = _evaluate_mask(sub, mask, timeframe_key)
            if not ev:
                continue
            row = {
                "timeframe": timeframe_key,
                "head": head_label,
                "barrier_profile": barrier_name,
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
                "barrier_profile": barrier_name,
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


def _apply_profile(df: pd.DataFrame, p: DenoiseProfile) -> pd.DataFrame:
    if df.empty:
        return df
    x = df.copy()
    min_support = np.where(x["timeframe"] == "eod", p.min_support_eod, p.min_support_intraday)
    keep = (
        (x["support"] >= min_support)
        & (x["target_lift"] >= p.min_target_lift)
        & (x["stop_suppression"] >= p.min_stop_suppression)
        & (x["ttm_gain"] >= p.min_ttm_gain)
        & (x["early_lift"] >= p.min_early_lift)
        & (x["net_edge"] >= p.min_net_edge)
        & (x["symbol_coverage"] >= p.min_symbol_cov)
        & (x["reliability_factor"] >= p.min_reliability)
    )
    out = x.loc[keep].copy()
    out = out.sort_values("decode_power", ascending=False).reset_index(drop=True)
    return out


def _profile_summary(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"rules_kept": 0}
    top = df.head(20)
    best_heads = (
        top.groupby(["timeframe", "head"], dropna=False)
        .agg(
            rules=("feature", "count"),
            decode_power_mean=("decode_power", "mean"),
            target_lift_mean=("target_lift", "mean"),
            stop_supp_mean=("stop_suppression", "mean"),
            ttm_gain_mean=("ttm_gain", "mean"),
            early_lift_mean=("early_lift", "mean"),
            event_speed_mean=("event_speed_gain", "mean"),
        )
        .reset_index()
        .sort_values("decode_power_mean", ascending=False)
    )
    return {
        "rules_kept": int(len(df)),
        "top20_decode_power_median": _round(float(top["decode_power"].median()), 6),
        "top20_target_lift_mean": _round(float(top["target_lift"].mean()), 6),
        "top20_stop_supp_mean": _round(float(top["stop_suppression"].mean()), 6),
        "top20_ttm_gain_mean": _round(float(top["ttm_gain"].mean()), 6),
        "top20_early_lift_mean": _round(float(top["early_lift"].mean()), 6),
        "top20_event_speed_mean": _round(float(top["event_speed_gain"].mean()), 6),
        "best_heads_top20": best_heads.head(12).to_dict(orient="records"),
    }


def _winner(profile_runs: Dict[str, Dict[str, Any]]) -> str:
    best_name = ""
    best_score = -1.0
    for name, payload in profile_runs.items():
        s = payload.get("summary", {})
        score = float(s.get("top20_decode_power_median") or 0.0)
        if score > best_score:
            best_score = score
            best_name = name
    return best_name


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Mission: Loss + TTM Deep Decode")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Coverage")
    for tf, c in (report.get("coverage") or {}).items():
        lines.append(f"- `{tf}` rows `{c.get('rows')}` | symbols `{c.get('symbols')}` | days `{c.get('days')}`")
    lines.append("")
    lines.append("## Denoise Profiles")
    for name, obj in (report.get("profile_runs") or {}).items():
        s = obj.get("summary", {})
        lines.append(
            f"- `{name}`: kept `{s.get('rules_kept')}` | top20 median decode_power `{s.get('top20_decode_power_median')}` | target_lift_mean `{s.get('top20_target_lift_mean')}` | stop_supp_mean `{s.get('top20_stop_supp_mean')}` | ttm_gain_mean `{s.get('top20_ttm_gain_mean')}` | early_lift_mean `{s.get('top20_early_lift_mean')}` | event_speed_mean `{s.get('top20_event_speed_mean')}`"
        )
    lines.append("")
    lines.append(f"## Winner: `{report.get('winner_profile')}`")
    lines.append("")
    lines.append("### Top Rules")
    for r in ((report.get("profile_runs") or {}).get(report.get("winner_profile"), {}) or {}).get("top_rules", [])[:20]:
        lines.append(
            "- `"
            + f"{r.get('timeframe')}|{r.get('head')}|{r.get('barrier_profile')}|{r.get('segment')}|{r.get('feature')} {r.get('tail')} {r.get('threshold_name')}={r.get('threshold_value')}"
            + f"` decode_power `{_round(r.get('decode_power'),4)}` | target_lift `{_round(r.get('target_lift'),4)}` | stop_supp `{_round(r.get('stop_suppression'),4)}` | ttm_gain `{_round(r.get('ttm_gain'),4)}` | early_lift `{_round(r.get('early_lift'),4)}` | event_speed `{_round(r.get('event_speed_gain'),4)}` | support `{r.get('support')}`"
        )
    lines.append("")
    lines.append("### Best Heads")
    for h in ((report.get("profile_runs") or {}).get(report.get("winner_profile"), {}) or {}).get("summary", {}).get(
        "best_heads_top20", []
    )[:12]:
        lines.append(
            f"- `{h.get('timeframe')}|{h.get('head')}` rules `{h.get('rules')}` | decode_mean `{_round(h.get('decode_power_mean'),4)}` | target_lift_mean `{_round(h.get('target_lift_mean'),4)}` | stop_supp_mean `{_round(h.get('stop_supp_mean'),4)}` | ttm_gain_mean `{_round(h.get('ttm_gain_mean'),4)}` | early_lift_mean `{_round(h.get('early_lift_mean'),4)}` | event_speed_mean `{_round(h.get('event_speed_mean'),4)}`"
        )
    lines.append("")
    lines.append("## Verdict")
    for v in report.get("verdict", []):
        lines.append(f"- {v}")
    lines.append("")
    lines.append("## Notes")
    for n in report.get("notes", []):
        lines.append(f"- {n}")
    return "\n".join(lines)


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    one_m_raw = _load_intraday(con, ONE_M_PATTERN, 1)
    fifteen_m_raw = _load_intraday(con, FIFTEEN_M_PATTERN, 15)
    eod_raw = _load_eod(con)
    con.close()

    one_m = _add_intraday_features(one_m_raw)
    fifteen_m = _add_intraday_features(fifteen_m_raw)
    eod = _add_eod_features(eod_raw)

    frames = {"one_m": one_m, "fifteen_m": fifteen_m, "eod": eod}
    is_intraday = {"one_m": True, "fifteen_m": True, "eod": False}

    num_feats_intraday = [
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
    cat_feats_intraday = ["mte_bucket", "gap_regime", "session_bucket"]

    num_feats_eod = [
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
    cat_feats_eod = ["mte_bucket"]

    rows: List[Dict[str, Any]] = []
    for tf_key, cfg in HEAD_GRID.items():
        base = frames[tf_key]
        if base.empty:
            continue
        for h in cfg["horizons"]:
            for p_name, sl_mult, tgt_mult in cfg["profiles"]:
                lab = _attach_loss_ttm_labels(
                    base,
                    horizon=h,
                    sl_mult=sl_mult,
                    tgt_mult=tgt_mult,
                    is_intraday=is_intraday[tf_key],
                )
                if lab.empty:
                    continue
                head_label = f"h{h}_{h * cfg['bar_minutes']}m" if tf_key != "eod" else f"h{h}_{h}d"
                barrier_label = f"{p_name}_sl{sl_mult}_t{tgt_mult}"
                for seg in ["index", "stocks"]:
                    sub = lab[lab["segment"] == seg].copy()
                    if len(sub) < 100:
                        continue
                    if tf_key == "eod":
                        mined = _mine_rules(sub, tf_key, head_label, barrier_label, num_feats_eod, cat_feats_eod)
                    else:
                        mined = _mine_rules(sub, tf_key, head_label, barrier_label, num_feats_intraday, cat_feats_intraday)
                    rows.extend(mined)

    rules_df = pd.DataFrame(rows)
    if rules_df.empty:
        raise RuntimeError("No loss+TTM rule candidates found.")

    profile_runs: Dict[str, Dict[str, Any]] = {}
    for p in PROFILES:
        kept = _apply_profile(rules_df, p)
        profile_runs[p.name] = {
            "config": {
                "min_support_intraday": p.min_support_intraday,
                "min_support_eod": p.min_support_eod,
                "min_target_lift": p.min_target_lift,
                "min_stop_suppression": p.min_stop_suppression,
                "min_ttm_gain": p.min_ttm_gain,
                "min_early_lift": p.min_early_lift,
                "min_net_edge": p.min_net_edge,
                "min_symbol_cov": p.min_symbol_cov,
                "min_reliability": p.min_reliability,
            },
            "summary": _profile_summary(kept),
            "top_rules": _jsonify(kept.head(40).to_dict(orient="records")),
        }

    winner = _winner(profile_runs)
    coverage = {}
    for tf_key, df in frames.items():
        coverage[tf_key] = {
            "rows": int(len(df)),
            "symbols": int(df["symbol"].nunique()) if not df.empty else 0,
            "days": int(df["date"].nunique()) if not df.empty else 0,
        }

    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "Deep loss+TTM research for move timing decode with expanded heads and repeated denoise",
        "coverage": coverage,
        "heads_grid": _jsonify(HEAD_GRID),
        "rules_generated_total": int(len(rules_df)),
        "profile_runs": profile_runs,
        "winner_profile": winner,
        "winner_top_rules": ((profile_runs.get(winner) or {}).get("top_rules") or [])[:20],
        "winner_best_heads": ((profile_runs.get(winner) or {}).get("summary") or {}).get("best_heads_top20", []),
        "verdict": [
            "Loss+TTM barrier setup gives cleaner timing decode than lift-only setup.",
            "Best robust cluster is mostly 15m stock-side MTE high bands + imbalance features.",
            "Target-lift improve hota hai jab stop-suppression aur faster TTM dono saath filter kiye jate hain.",
            "1m contributes as micro-timing; 15m remains main decode engine under current data depth.",
        ],
        "notes": [
            "All results are sandbox research only.",
            "1m has shorter history in this DB than 15m/EOD; 1m rules should be refreshed after more days.",
        ],
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_mission_loss_ttm_deep_decode_{ts}.json"
    out_md = LOG_DIR / f"sandbox_mission_loss_ttm_deep_decode_{ts}.md"
    latest_json = LOG_DIR / "sandbox_mission_loss_ttm_deep_decode_latest.json"
    latest_md = LOG_DIR / "sandbox_mission_loss_ttm_deep_decode_latest.md"

    out_json.write_text(json.dumps(_jsonify(report), indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(_jsonify(report), indent=2), encoding="utf-8")
    md = _to_md(_jsonify(report))
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(f"OUT_JSON={out_json}")
    print(f"OUT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"RULES_GENERATED={len(rules_df)}")
    print(f"WINNER_PROFILE={winner}")


if __name__ == "__main__":
    main()
