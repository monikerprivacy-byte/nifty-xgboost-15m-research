#!/usr/bin/env python3
"""
Deep multi-timeframe research:
- Range-day vs trend-day behavior on 1m and 15m option-underlying lanes.
- "Halke move" (small bars) ke baad burst probability.
- Move start timing (kitni jaldi major move unfold hota hai).
- EOD features ka next-day trend relation.
- Full-market trend day (breadth) vs normal day differences.
- Cross-frame combos: EOD + 15m + 1m joint signal edge.

Data source:
- DuckDB: data/nifty_options_master.duckdb
- intraday: intraday_options_data (1m + 15m inferred from source tags)
- eod: options_data

Outputs:
- logs/sandbox_range_trend_multiframe_deep_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_range_trend_multiframe_deep_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_range_trend_multiframe_deep_research_latest.json
- logs/sandbox_range_trend_multiframe_deep_research_latest.md
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"

ONE_M_PATTERN = r"(^|_)1m($|_)|1minute"
FIFTEEN_M_PATTERN = r"(^|_)15m($|_)|15minute"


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
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_ratio(a: float, b: float) -> float:
    if b == 0 or np.isnan(b):
        return 0.0
    return float(a) / float(b)


def _quant(v: pd.Series, q: float, default: float = 0.0) -> float:
    if v is None or v.empty:
        return float(default)
    x = pd.to_numeric(v, errors="coerce").dropna()
    if x.empty:
        return float(default)
    return float(x.quantile(q))


def _load_intraday_panel(con: duckdb.DuckDBPyConnection, pattern: str) -> pd.DataFrame:
    q = f"""
    WITH base AS (
        SELECT
            CAST(ts AS TIMESTAMP) AS ts,
            CAST(date AS DATE) AS trade_date,
            symbol,
            source,
            CAST(underlying_price AS DOUBLE) AS underlying_price,
            CAST(vol AS DOUBLE) AS vol,
            CAST(oi AS DOUBLE) AS oi
        FROM intraday_options_data
        WHERE underlying_price IS NOT NULL
          AND underlying_price > 0
          AND regexp_matches(lower(source), '{pattern}')
    )
    SELECT
        trade_date AS date,
        symbol,
        date_trunc('minute', ts) AS bar_ts,
        median(underlying_price) AS underlying,
        sum(COALESCE(vol, 0)) AS option_vol,
        sum(COALESCE(oi, 0)) AS option_oi,
        count(*) AS contract_rows
    FROM base
    GROUP BY 1, 2, 3
    ORDER BY 1, 2, 3
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _load_intraday_source_coverage(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = """
    SELECT
      source,
      count(*) AS rows,
      count(DISTINCT symbol) AS symbols,
      count(DISTINCT CAST(date AS DATE)) AS days,
      min(CAST(ts AS TIMESTAMP)) AS ts_min,
      max(CAST(ts AS TIMESTAMP)) AS ts_max
    FROM intraday_options_data
    GROUP BY 1
    ORDER BY rows DESC
    """
    return con.execute(q).fetchdf()


def _load_eod_daily(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = """
    SELECT
      CAST(date AS DATE) AS date,
      symbol,
      median(CAST(underlying_price AS DOUBLE)) AS underlying_close,
      sum(CASE WHEN option_type='CE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN option_type='PE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS pe_vol,
      sum(CASE WHEN option_type='CE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS ce_oi,
      sum(CASE WHEN option_type='PE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS pe_oi,
      avg(COALESCE(CAST(minutes_to_expiry AS DOUBLE), 0)) AS avg_minutes_to_expiry,
      count(*) AS contract_rows
    FROM options_data
    WHERE underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for c in ["underlying_close", "ce_vol", "pe_vol", "ce_oi", "pe_oi", "avg_minutes_to_expiry"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total_vol"] = df["ce_vol"].fillna(0.0) + df["pe_vol"].fillna(0.0)
    df["total_oi"] = df["ce_oi"].fillna(0.0) + df["pe_oi"].fillna(0.0)
    df["pcr_vol"] = df["pe_vol"] / (df["ce_vol"] + 1.0)
    df["pcr_oi"] = df["pe_oi"] / (df["ce_oi"] + 1.0)
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    grp = df.groupby("symbol", group_keys=False)
    df["ul_ret_1d"] = grp["underlying_close"].pct_change() * 100.0
    df["ul_absret_1d"] = df["ul_ret_1d"].abs()
    df["vol_ratio_5"] = grp["total_vol"].transform(lambda s: s / s.rolling(5, min_periods=3).mean())
    df["oi_ratio_5"] = grp["total_oi"].transform(lambda s: s / s.rolling(5, min_periods=3).mean())
    df["pcr_vol_shift"] = grp["pcr_vol"].diff()
    df["pcr_oi_shift"] = grp["pcr_oi"].diff()
    return df


def _first_hit_minutes(cum_move_pct: pd.Series, target: float, bar_minutes: int) -> Optional[float]:
    if target <= 0:
        return 0.0
    arr = np.where(pd.to_numeric(cum_move_pct, errors="coerce").fillna(0.0).to_numpy() >= float(target))[0]
    if len(arr) == 0:
        return None
    return float(arr[0] * bar_minutes)


def _compute_day_features(panel: pd.DataFrame, bar_minutes: int, min_bars: int) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()

    bars_30 = max(1, int(round(30 / bar_minutes)))
    rows: List[Dict[str, Any]] = []

    for (symbol, date), g0 in panel.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        n = int(len(g))
        if n < min_bars:
            continue

        open_px = float(g["underlying"].iloc[0])
        close_px = float(g["underlying"].iloc[-1])
        high_px = float(g["underlying"].max())
        low_px = float(g["underlying"].min())
        if open_px <= 0:
            continue

        day_return_pct = (close_px / open_px - 1.0) * 100.0
        day_range_pct = ((high_px - low_px) / open_px) * 100.0
        trend_ratio = abs(day_return_pct) / (day_range_pct + 1e-9)

        g["ret_pct"] = g["underlying"].pct_change() * 100.0
        valid_ret = g["ret_pct"].dropna()
        if valid_ret.empty:
            continue

        sign = np.sign(valid_ret.to_numpy())
        sign_prev = np.roll(sign, 1)
        flip_mask = (sign != 0) & (sign_prev != 0) & (sign != sign_prev)
        flip_count = int(flip_mask[1:].sum()) if len(flip_mask) > 1 else 0
        flip_rate = _safe_ratio(flip_count, max(1, len(valid_ret) - 1))

        first = g.iloc[:bars_30].copy()
        early_open = float(first["underlying"].iloc[0])
        early_close = float(first["underlying"].iloc[-1])
        early_high = float(first["underlying"].max())
        early_low = float(first["underlying"].min())
        early_range_pct = ((early_high - early_low) / early_open) * 100.0 if early_open > 0 else np.nan
        early_ret_pct = (early_close / early_open - 1.0) * 100.0 if early_open > 0 else np.nan
        early_abs_ret_pct = abs(early_ret_pct)
        early_rets = first["underlying"].pct_change() * 100.0
        early_up = int((early_rets > 0).sum())
        early_dn = int((early_rets < 0).sum())
        directional_dominance_early = _safe_ratio(abs(early_up - early_dn), max(1, early_up + early_dn))
        early_opt_vol_share = _safe_ratio(float(first["option_vol"].sum()), float(g["option_vol"].sum()) + 1e-9)

        opening_high = early_high
        opening_low = early_low
        above = g["underlying"] > opening_high
        below = g["underlying"] < opening_low
        opening_break_count = int(above.sum() + below.sum())

        reentry_after_first_break = 0
        first_idx = None
        first_side = None
        if bool(above.any()):
            i_up = int(np.where(above.to_numpy())[0][0])
            first_idx = i_up
            first_side = "up"
        if bool(below.any()):
            i_dn = int(np.where(below.to_numpy())[0][0])
            if first_idx is None or i_dn < first_idx:
                first_idx = i_dn
                first_side = "down"
        if first_idx is not None and first_idx + 1 < n:
            later = g.iloc[first_idx + 1 :]
            if first_side == "up":
                reentry_after_first_break = int((later["underlying"] <= opening_high).any())
            elif first_side == "down":
                reentry_after_first_break = int((later["underlying"] >= opening_low).any())

        cum_move_pct = ((g["underlying"] / open_px) - 1.0).abs() * 100.0
        first_hit_25m = _first_hit_minutes(cum_move_pct, 0.25 * day_range_pct, bar_minutes)
        first_hit_50m = _first_hit_minutes(cum_move_pct, 0.50 * day_range_pct, bar_minutes)
        first_hit_75m = _first_hit_minutes(cum_move_pct, 0.75 * day_range_pct, bar_minutes)

        close_loc = (close_px - low_px) / (high_px - low_px + 1e-9)

        rows.append(
            {
                "date": date,
                "symbol": symbol,
                "bars": n,
                "open": open_px,
                "close": close_px,
                "high": high_px,
                "low": low_px,
                "day_return_pct": day_return_pct,
                "day_abs_return_pct": abs(day_return_pct),
                "day_range_pct": day_range_pct,
                "trend_ratio": trend_ratio,
                "bar_abs_ret_mean": float(valid_ret.abs().mean()),
                "bar_abs_ret_std": float(valid_ret.abs().std(ddof=0)),
                "flip_count": flip_count,
                "flip_rate": flip_rate,
                "close_loc_in_day_range": float(close_loc),
                "early_range_pct": float(early_range_pct),
                "early_return_pct": float(early_ret_pct),
                "early_abs_return_pct": float(early_abs_ret_pct),
                "directional_dominance_early": float(directional_dominance_early),
                "early_opt_vol_share": float(early_opt_vol_share),
                "opening_break_count": opening_break_count,
                "reentry_after_first_break": int(reentry_after_first_break),
                "first_hit_min_25pct_range": first_hit_25m,
                "first_hit_min_50pct_range": first_hit_50m,
                "first_hit_min_75pct_range": first_hit_75m,
                "option_vol_day": float(g["option_vol"].sum()),
                "option_oi_last": float(g["option_oi"].iloc[-1]),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _classify_states(day: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    if day.empty:
        return day, {}

    out = day.copy()
    th = {
        "trend_ratio_high_q70": _quant(out["trend_ratio"], 0.70),
        "trend_ratio_low_q35": _quant(out["trend_ratio"], 0.35),
        "abs_return_high_q60": _quant(out["day_abs_return_pct"], 0.60),
        "abs_return_low_q35": _quant(out["day_abs_return_pct"], 0.35),
        "flip_low_q40": _quant(out["flip_rate"], 0.40),
        "flip_high_q60": _quant(out["flip_rate"], 0.60),
        "range_high_q70": _quant(out["day_range_pct"], 0.70),
        "range_mid_q50": _quant(out["day_range_pct"], 0.50),
    }

    out["is_trend"] = (
        (out["trend_ratio"] >= th["trend_ratio_high_q70"])
        & (out["day_abs_return_pct"] >= th["abs_return_high_q60"])
        & (out["flip_rate"] <= th["flip_low_q40"])
    )
    out["is_range"] = (
        (out["trend_ratio"] <= th["trend_ratio_low_q35"])
        & (out["day_abs_return_pct"] <= th["abs_return_low_q35"])
        & (out["flip_rate"] >= th["flip_high_q60"])
    )
    out["is_light_swing"] = (
        (out["day_abs_return_pct"] <= th["abs_return_low_q35"])
        & (out["day_range_pct"] >= th["range_mid_q50"])
        & (out["day_range_pct"] <= th["range_high_q70"])
        & (out["flip_rate"] >= th["flip_high_q60"])
    )

    out["state"] = "mixed"
    out.loc[out["is_trend"], "state"] = "trend"
    out.loc[out["is_range"], "state"] = "range"
    out.loc[(~out["is_trend"]) & (~out["is_range"]) & out["is_light_swing"], "state"] = "light_swing"
    return out, th


def _state_compare(day: pd.DataFrame) -> Dict[str, Any]:
    if day.empty:
        return {"rows": 0}
    metrics = [
        "day_abs_return_pct",
        "day_range_pct",
        "flip_rate",
        "early_range_pct",
        "early_abs_return_pct",
        "directional_dominance_early",
        "early_opt_vol_share",
        "opening_break_count",
        "reentry_after_first_break",
        "first_hit_min_50pct_range",
    ]
    out: Dict[str, Any] = {
        "rows": int(len(day)),
        "symbols": int(day["symbol"].nunique()),
        "days": int(day["date"].nunique()),
        "state_counts": day["state"].value_counts().to_dict(),
        "state_rates": day["state"].value_counts(normalize=True).round(4).to_dict(),
    }
    grp = day.groupby("state", dropna=False)
    out["state_metric_means"] = (
        grp[metrics]
        .mean(numeric_only=True)
        .round(6)
        .replace([np.inf, -np.inf], np.nan)
        .where(lambda x: x.notna(), None)
        .to_dict(orient="index")
    )

    trend = day[day["state"] == "trend"]
    range_day = day[day["state"] == "range"]
    if not trend.empty and not range_day.empty:
        diff = {}
        for c in metrics:
            diff[c] = _round(float(trend[c].mean() - range_day[c].mean()), 6)
        out["trend_minus_range_mean_delta"] = diff
    return out


def _light_move_burst_study(panel: pd.DataFrame, horizon_bars: int, label: str) -> Dict[str, Any]:
    if panel.empty:
        return {"label": label, "sample_rows": 0}
    frames: List[pd.DataFrame] = []
    for (_, _), g0 in panel.groupby(["symbol", "date"], sort=False):
        g = g0.sort_values("bar_ts").copy()
        g["ret_pct"] = g["underlying"].pct_change() * 100.0
        g["future_abs_move_pct"] = ((g["underlying"].shift(-horizon_bars) / g["underlying"]) - 1.0).abs() * 100.0
        g["future_signed_move_pct"] = ((g["underlying"].shift(-horizon_bars) / g["underlying"]) - 1.0) * 100.0
        g["opt_vol_jump"] = g["option_vol"] / g["option_vol"].rolling(5, min_periods=3).mean()
        frames.append(g)
    df = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["ret_pct", "future_abs_move_pct"])
    if df.empty:
        return {"label": label, "sample_rows": 0}

    light_thr = _quant(df["ret_pct"].abs(), 0.30)
    burst_thr = _quant(df["future_abs_move_pct"], 0.90)
    baseline_burst = float((df["future_abs_move_pct"] >= burst_thr).mean())
    light = df["ret_pct"].abs() <= light_thr
    burst = df["future_abs_move_pct"] >= burst_thr
    aligned = np.sign(df["ret_pct"]) == np.sign(df["future_signed_move_pct"])
    light_n = int(light.sum())
    light_burst_rate = float(burst[light].mean()) if light_n > 0 else 0.0
    light_dir_align = float(aligned[light].mean()) if light_n > 0 else 0.0

    # Light move + volume jump
    vj_thr = _quant(df["opt_vol_jump"], 0.75)
    lv = light & (df["opt_vol_jump"] >= vj_thr)
    lv_n = int(lv.sum())
    lv_burst_rate = float(burst[lv].mean()) if lv_n > 0 else 0.0

    return {
        "label": label,
        "horizon_bars": int(horizon_bars),
        "sample_rows": int(len(df)),
        "light_move_threshold_abs_ret_pct_q30": _round(light_thr, 6),
        "burst_threshold_abs_move_pct_q90": _round(burst_thr, 6),
        "baseline_burst_rate": _round(baseline_burst, 6),
        "light_move_rows": light_n,
        "light_move_burst_rate": _round(light_burst_rate, 6),
        "light_move_burst_lift": _round(_safe_ratio(light_burst_rate, baseline_burst + 1e-12), 6),
        "light_move_directional_alignment_rate": _round(light_dir_align, 6),
        "light_move_plus_vol_jump_rows": lv_n,
        "light_move_plus_vol_jump_rate": _round(lv_burst_rate, 6),
        "light_move_plus_vol_jump_lift": _round(_safe_ratio(lv_burst_rate, baseline_burst + 1e-12), 6),
    }


def _timing_summary(day: pd.DataFrame) -> Dict[str, Any]:
    if day.empty:
        return {"rows": 0}
    out: Dict[str, Any] = {"rows": int(len(day))}
    for state in ["trend", "range", "light_swing", "mixed"]:
        s = day[day["state"] == state]
        if s.empty:
            continue
        out[state] = {
            "rows": int(len(s)),
            "first_hit_25_median_min": _round(s["first_hit_min_25pct_range"].median()),
            "first_hit_50_median_min": _round(s["first_hit_min_50pct_range"].median()),
            "first_hit_75_median_min": _round(s["first_hit_min_75pct_range"].median()),
            "opening_reentry_rate": _round(s["reentry_after_first_break"].mean()),
        }
    return out


def _feature_lifts(
    df: pd.DataFrame,
    label_col: str,
    features: Iterable[str],
    min_signals: int = 30,
) -> List[Dict[str, Any]]:
    base = float(pd.to_numeric(df[label_col], errors="coerce").mean())
    if np.isnan(base) or base <= 0:
        return []
    out: List[Dict[str, Any]] = []
    for f in features:
        if f not in df.columns:
            continue
        x = pd.to_numeric(df[f], errors="coerce")
        y = pd.to_numeric(df[label_col], errors="coerce")
        d = pd.DataFrame({"x": x, "y": y}).dropna()
        if len(d) < max(100, min_signals * 2):
            continue
        q25 = float(d["x"].quantile(0.25))
        q75 = float(d["x"].quantile(0.75))
        hi = d["x"] >= q75
        lo = d["x"] <= q25
        hi_n = int(hi.sum())
        lo_n = int(lo.sum())
        if hi_n < min_signals and lo_n < min_signals:
            continue
        hi_rate = float(d.loc[hi, "y"].mean()) if hi_n > 0 else 0.0
        lo_rate = float(d.loc[lo, "y"].mean()) if lo_n > 0 else 0.0
        if hi_rate >= lo_rate:
            tail = "high"
            sig = hi_n
            ev = hi_rate
            thr = q75
        else:
            tail = "low"
            sig = lo_n
            ev = lo_rate
            thr = q25
        if sig < min_signals:
            continue
        out.append(
            {
                "feature": f,
                "tail": tail,
                "signals": sig,
                "event_rate": _round(ev, 6),
                "baseline_event_rate": _round(base, 6),
                "lift": _round(_safe_ratio(ev, base), 6),
                "threshold": _round(thr, 6),
            }
        )
    out.sort(key=lambda r: r["lift"], reverse=True)
    return out


def _market_breadth(day: pd.DataFrame) -> pd.DataFrame:
    if day.empty:
        return pd.DataFrame()
    b = (
        day.groupby("date", as_index=False)
        .agg(
            symbols=("symbol", "nunique"),
            trend_share=("is_trend", "mean"),
            range_share=("is_range", "mean"),
            light_share=("is_light_swing", "mean"),
            abs_ret_median=("day_abs_return_pct", "median"),
            range_median=("day_range_pct", "median"),
            flip_median=("flip_rate", "median"),
            early_range_median=("early_range_pct", "median"),
            opening_reentry_rate=("reentry_after_first_break", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    trend_thr = max(0.35, float(b["trend_share"].quantile(0.85)))
    range_thr = max(0.35, float(b["range_share"].quantile(0.85)))
    b["full_market_trend_threshold"] = trend_thr
    b["full_market_range_threshold"] = range_thr
    b["full_market_trend_day"] = (b["symbols"] >= 4) & (b["trend_share"] >= trend_thr)
    b["full_market_range_day"] = (b["symbols"] >= 4) & (b["range_share"] >= range_thr)
    return b


def _breadth_summary(b: pd.DataFrame) -> Dict[str, Any]:
    if b.empty:
        return {"days": 0}
    out: Dict[str, Any] = {
        "days": int(len(b)),
        "date_start": str(b["date"].min()),
        "date_end": str(b["date"].max()),
        "trend_threshold_used": _round(float(b["full_market_trend_threshold"].iloc[0]), 6),
        "range_threshold_used": _round(float(b["full_market_range_threshold"].iloc[0]), 6),
        "full_market_trend_days": int(b["full_market_trend_day"].sum()),
        "full_market_range_days": int(b["full_market_range_day"].sum()),
    }
    trend = b[b["full_market_trend_day"]]
    nontrend = b[~b["full_market_trend_day"]]
    range_day = b[b["full_market_range_day"]]
    nonrange = b[~b["full_market_range_day"]]
    keys = [
        "trend_share",
        "range_share",
        "abs_ret_median",
        "range_median",
        "flip_median",
        "early_range_median",
        "opening_reentry_rate",
    ]
    if not trend.empty and not nontrend.empty:
        out["full_trend_vs_rest_delta"] = {k: _round(float(trend[k].mean() - nontrend[k].mean()), 6) for k in keys}
    if not range_day.empty and not nonrange.empty:
        out["full_range_vs_rest_delta"] = {k: _round(float(range_day[k].mean() - nonrange[k].mean()), 6) for k in keys}
    out["top_trend_share_days"] = _jsonify(
        b.sort_values("trend_share", ascending=False)
        .head(10)[["date", "symbols", "trend_share", "range_share", "abs_ret_median", "range_median"]]
        .to_dict(orient="records")
    )
    out["top_range_share_days"] = _jsonify(
        b.sort_values("range_share", ascending=False)
        .head(10)[["date", "symbols", "trend_share", "range_share", "abs_ret_median", "range_median"]]
        .to_dict(orient="records")
    )
    return out


def _cross_frame_combo(
    day_1m: pd.DataFrame,
    day_15m: pd.DataFrame,
    eod_daily: pd.DataFrame,
) -> Dict[str, Any]:
    if day_1m.empty or day_15m.empty or eod_daily.empty:
        return {"rows": 0}

    keep_1m = [
        "date",
        "symbol",
        "early_range_pct",
        "early_abs_return_pct",
        "directional_dominance_early",
        "early_opt_vol_share",
        "opening_break_count",
        "reentry_after_first_break",
        "flip_rate",
    ]
    keep_15m = [
        "date",
        "symbol",
        "is_trend",
        "state",
        "day_abs_return_pct",
        "day_range_pct",
        "early_range_pct",
        "early_abs_return_pct",
        "directional_dominance_early",
        "opening_break_count",
        "reentry_after_first_break",
    ]
    keep_eod = [
        "date",
        "symbol",
        "ul_absret_1d",
        "ul_ret_1d",
        "pcr_vol",
        "pcr_oi",
        "pcr_vol_shift",
        "pcr_oi_shift",
        "vol_ratio_5",
        "oi_ratio_5",
        "avg_minutes_to_expiry",
    ]

    d1 = day_1m[keep_1m].rename(columns={c: f"{c}_1m" for c in keep_1m if c not in {"date", "symbol"}})
    d15 = day_15m[keep_15m].rename(columns={c: f"{c}_15m" for c in keep_15m if c not in {"date", "symbol"}})
    de = eod_daily[keep_eod].copy().sort_values(["symbol", "date"])
    for c in [k for k in keep_eod if k not in {"date", "symbol"}]:
        de[f"prev_{c}"] = de.groupby("symbol")[c].shift(1)
    prev_cols = ["date", "symbol"] + [f"prev_{c}" for c in keep_eod if c not in {"date", "symbol"}]
    de = de[prev_cols]

    combo = d15.merge(d1, on=["date", "symbol"], how="inner").merge(de, on=["date", "symbol"], how="inner")
    combo = combo.dropna(subset=["is_trend_15m"]).copy()
    if combo.empty:
        return {"rows": 0}

    y = combo["is_trend_15m"].astype(float)
    baseline = float(y.mean())
    if baseline <= 0:
        return {"rows": int(len(combo)), "baseline_trend_rate": baseline}

    # Thresholds for combo rules
    q = {}
    for c in [
        "early_opt_vol_share_1m",
        "early_range_pct_1m",
        "directional_dominance_early_1m",
        "flip_rate_1m",
        "early_range_pct_15m",
        "prev_ul_absret_1d",
    ]:
        s = pd.to_numeric(combo[c], errors="coerce")
        q[f"{c}_q30"] = _quant(s, 0.30)
        q[f"{c}_q70"] = _quant(s, 0.70)

    rule_compression_expansion = (
        (combo["prev_ul_absret_1d"] <= q["prev_ul_absret_1d_q30"])
        & (combo["early_range_pct_1m"] >= q["early_range_pct_1m_q70"])
        & (combo["directional_dominance_early_1m"] >= q["directional_dominance_early_1m_q70"])
    )
    rule_flow_breakout_clean = (
        (combo["early_opt_vol_share_1m"] >= q["early_opt_vol_share_1m_q70"])
        & (combo["opening_break_count_15m"] > 0)
        & (combo["reentry_after_first_break_15m"] == 0)
    )
    rule_trend_continuation = (
        (combo["prev_ul_absret_1d"] >= q["prev_ul_absret_1d_q70"])
        & (combo["early_range_pct_15m"] >= q["early_range_pct_15m_q70"])
        & (combo["flip_rate_1m"] <= q["flip_rate_1m_q30"])
    )

    rules = {
        "compression_then_expansion": rule_compression_expansion,
        "flow_breakout_clean": rule_flow_breakout_clean,
        "trend_continuation_stack": rule_trend_continuation,
        "or_combo": (rule_compression_expansion | rule_flow_breakout_clean | rule_trend_continuation),
    }

    rule_stats: Dict[str, Any] = {}
    for name, mask in rules.items():
        m = mask.fillna(False)
        n = int(m.sum())
        if n == 0:
            rule_stats[name] = {"signals": 0}
            continue
        ev = float(y[m].mean())
        avg_move = float(pd.to_numeric(combo.loc[m, "day_abs_return_pct_15m"], errors="coerce").mean())
        rule_stats[name] = {
            "signals": n,
            "trend_rate_when_signal": _round(ev, 6),
            "baseline_trend_rate": _round(baseline, 6),
            "lift_vs_baseline": _round(_safe_ratio(ev, baseline), 6),
            "avg_day_abs_return_pct_when_signal": _round(avg_move, 6),
        }

    top_features = _feature_lifts(
        combo,
        label_col="is_trend_15m",
        features=[
            "early_opt_vol_share_1m",
            "early_range_pct_1m",
            "directional_dominance_early_1m",
            "flip_rate_1m",
            "opening_break_count_1m",
            "early_range_pct_15m",
            "early_abs_return_pct_15m",
            "opening_break_count_15m",
            "reentry_after_first_break_15m",
            "prev_ul_absret_1d",
            "prev_pcr_vol_shift",
            "prev_pcr_oi_shift",
            "prev_vol_ratio_5",
            "prev_oi_ratio_5",
            "prev_avg_minutes_to_expiry",
        ],
        min_signals=max(4, int(len(combo) * 0.15)),
    )[:12]

    return {
        "rows": int(len(combo)),
        "symbols": int(combo["symbol"].nunique()),
        "days": int(combo["date"].nunique()),
        "baseline_trend_rate": _round(baseline, 6),
        "rules": rule_stats,
        "top_single_feature_lifts": top_features,
        "thresholds": {k: _round(v, 6) for k, v in q.items()},
    }


def _df_sample(df: pd.DataFrame, n: int = 20) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    cols = [c for c in df.columns if c not in {"open", "close", "high", "low"}]
    s = df.sort_values(["date", "symbol"]).tail(n)[cols]
    return _jsonify(s.to_dict(orient="records"))


def _render_markdown(report: Dict[str, Any]) -> str:
    md: List[str] = []
    md.append("# Range vs Trend Multi-timeframe Deep Research")
    md.append("")
    md.append(f"- Generated at: `{report.get('generated_at')}`")
    md.append(f"- DB path: `{report.get('db_path')}`")
    md.append("")

    cov = report.get("data_coverage", {})
    md.append("## Data Coverage")
    md.append(
        f"- 1m panel rows: `{cov.get('one_m', {}).get('rows', 0)}` | symbols: `{cov.get('one_m', {}).get('symbols', 0)}` | days: `{cov.get('one_m', {}).get('days', 0)}`"
    )
    md.append(
        f"- 15m panel rows: `{cov.get('fifteen_m', {}).get('rows', 0)}` | symbols: `{cov.get('fifteen_m', {}).get('symbols', 0)}` | days: `{cov.get('fifteen_m', {}).get('days', 0)}`"
    )
    md.append(
        f"- EOD rows: `{cov.get('eod', {}).get('rows', 0)}` | symbols: `{cov.get('eod', {}).get('symbols', 0)}` | days: `{cov.get('eod', {}).get('days', 0)}`"
    )
    md.append("")

    for tf in ["one_m", "fifteen_m"]:
        sec = report.get("timeframes", {}).get(tf, {})
        md.append(f"## {sec.get('label', tf)}: Range vs Trend Behavior")
        md.append(f"- State counts: `{sec.get('state_compare', {}).get('state_counts', {})}`")
        md.append(f"- State rates: `{sec.get('state_compare', {}).get('state_rates', {})}`")
        md.append(f"- Trend minus range delta: `{sec.get('state_compare', {}).get('trend_minus_range_mean_delta', {})}`")
        md.append(f"- Move timing summary: `{sec.get('timing_summary', {})}`")
        md.append(f"- Light-move burst study: `{sec.get('light_move_burst_study', {})}`")
        md.append(f"- Top early feature lifts (trend-day): `{sec.get('top_early_feature_lifts', [])[:8]}`")
        md.append("")

    md.append("## EOD -> Next-day Trend (15m label)")
    md.append(f"- Baseline next-day trend rate: `{report.get('eod_next_day', {}).get('baseline_next_day_trend_rate')}`")
    md.append(f"- Top EOD feature lifts: `{report.get('eod_next_day', {}).get('top_feature_lifts', [])[:12]}`")
    md.append("")

    md.append("## Full-market Trend/Range Day")
    md.append(f"- 1m breadth summary: `{report.get('market_breadth', {}).get('one_m', {})}`")
    md.append(f"- 15m breadth summary: `{report.get('market_breadth', {}).get('fifteen_m', {})}`")
    md.append("")

    md.append("## Cross-frame Combo (Prev EOD + Early 15m + Early 1m)")
    md.append(f"- Summary: `{report.get('cross_frame_combo', {})}`")
    md.append("")

    md.append("## Practical Benefit Map")
    pb = report.get("practical_benefits", {})
    md.append(f"- 1m benefit: `{pb.get('one_m')}`")
    md.append(f"- 15m benefit: `{pb.get('fifteen_m')}`")
    md.append(f"- EOD benefit: `{pb.get('eod')}`")
    md.append(f"- Fusion benefit: `{pb.get('fusion')}`")
    md.append("")

    md.append("## How to Use (Move Kab Aayega)")
    for i, line in enumerate(report.get("action_playbook", []), start=1):
        md.append(f"{i}. {line}")
    md.append("")
    return "\n".join(md).strip() + "\n"


def main() -> int:
    if not DB_PATH.exists():
        print(json.dumps({"ok": False, "error": f"DB not found: {DB_PATH}"}, indent=2))
        return 1

    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        one_m = _load_intraday_panel(con, ONE_M_PATTERN)
        fifteen_m = _load_intraday_panel(con, FIFTEEN_M_PATTERN)
        eod = _load_eod_daily(con)
        src_cov = _load_intraday_source_coverage(con)
    finally:
        con.close()

    day_1m = _compute_day_features(one_m, bar_minutes=1, min_bars=120)
    day_15m = _compute_day_features(fifteen_m, bar_minutes=15, min_bars=12)

    day_1m, th_1m = _classify_states(day_1m)
    day_15m, th_15m = _classify_states(day_15m)

    state_1m = _state_compare(day_1m)
    state_15m = _state_compare(day_15m)
    timing_1m = _timing_summary(day_1m)
    timing_15m = _timing_summary(day_15m)
    light_1m = _light_move_burst_study(one_m, horizon_bars=5, label="1m_h5")
    light_15m = _light_move_burst_study(fifteen_m, horizon_bars=2, label="15m_h2")

    min_sig_1m = max(5, int(len(day_1m) * 0.18)) if not day_1m.empty else 5
    min_sig_15m = max(20, int(len(day_15m) * 0.05)) if not day_15m.empty else 20

    top_1m = _feature_lifts(
        day_1m,
        label_col="is_trend",
        features=[
            "early_range_pct",
            "early_abs_return_pct",
            "directional_dominance_early",
            "early_opt_vol_share",
            "opening_break_count",
            "reentry_after_first_break",
            "flip_rate",
        ],
        min_signals=min_sig_1m,
    )[:12]
    top_15m = _feature_lifts(
        day_15m,
        label_col="is_trend",
        features=[
            "early_range_pct",
            "early_abs_return_pct",
            "directional_dominance_early",
            "early_opt_vol_share",
            "opening_break_count",
            "reentry_after_first_break",
            "flip_rate",
        ],
        min_signals=min_sig_15m,
    )[:12]

    # EOD -> next-day trend (using 15m day labels as target)
    eod_next_day: Dict[str, Any]
    if eod.empty or day_15m.empty:
        eod_next_day = {"rows": 0}
    else:
        lbl = day_15m[["date", "symbol", "is_trend"]].copy().rename(columns={"is_trend": "trend_15m"})
        x = eod.merge(lbl, on=["date", "symbol"], how="inner").sort_values(["symbol", "date"]).reset_index(drop=True)
        x["next_day_trend_15m"] = x.groupby("symbol")["trend_15m"].shift(-1)
        x = x.dropna(subset=["next_day_trend_15m"]).copy()
        x["next_day_trend_15m"] = x["next_day_trend_15m"].astype(float)
        lifts = _feature_lifts(
            x,
            label_col="next_day_trend_15m",
            features=[
                "ul_absret_1d",
                "ul_ret_1d",
                "pcr_vol",
                "pcr_oi",
                "pcr_vol_shift",
                "pcr_oi_shift",
                "vol_ratio_5",
                "oi_ratio_5",
                "avg_minutes_to_expiry",
                "total_vol",
                "total_oi",
            ],
            min_signals=25,
        )[:15]
        eod_next_day = {
            "rows": int(len(x)),
            "symbols": int(x["symbol"].nunique()),
            "days": int(x["date"].nunique()),
            "baseline_next_day_trend_rate": _round(float(x["next_day_trend_15m"].mean()), 6),
            "top_feature_lifts": lifts,
        }

    breadth_1m = _market_breadth(day_1m)
    breadth_15m = _market_breadth(day_15m)
    breadth_sum_1m = _breadth_summary(breadth_1m)
    breadth_sum_15m = _breadth_summary(breadth_15m)

    combo = _cross_frame_combo(day_1m, day_15m, eod)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "data_coverage": {
            "one_m": {
                "rows": int(len(one_m)),
                "symbols": int(one_m["symbol"].nunique()) if not one_m.empty else 0,
                "days": int(one_m["date"].nunique()) if not one_m.empty else 0,
                "date_start": str(one_m["date"].min()) if not one_m.empty else None,
                "date_end": str(one_m["date"].max()) if not one_m.empty else None,
            },
            "fifteen_m": {
                "rows": int(len(fifteen_m)),
                "symbols": int(fifteen_m["symbol"].nunique()) if not fifteen_m.empty else 0,
                "days": int(fifteen_m["date"].nunique()) if not fifteen_m.empty else 0,
                "date_start": str(fifteen_m["date"].min()) if not fifteen_m.empty else None,
                "date_end": str(fifteen_m["date"].max()) if not fifteen_m.empty else None,
            },
            "eod": {
                "rows": int(len(eod)),
                "symbols": int(eod["symbol"].nunique()) if not eod.empty else 0,
                "days": int(eod["date"].nunique()) if not eod.empty else 0,
                "date_start": str(eod["date"].min()) if not eod.empty else None,
                "date_end": str(eod["date"].max()) if not eod.empty else None,
            },
            "source_coverage_top": _jsonify(src_cov.head(30).to_dict(orient="records")) if not src_cov.empty else [],
        },
        "timeframes": {
            "one_m": {
                "label": "1m",
                "classification_thresholds": _jsonify(th_1m),
                "state_compare": _jsonify(state_1m),
                "timing_summary": _jsonify(timing_1m),
                "light_move_burst_study": _jsonify(light_1m),
                "top_early_feature_lifts": _jsonify(top_1m),
                "sample_day_rows": _df_sample(day_1m, n=25),
            },
            "fifteen_m": {
                "label": "15m",
                "classification_thresholds": _jsonify(th_15m),
                "state_compare": _jsonify(state_15m),
                "timing_summary": _jsonify(timing_15m),
                "light_move_burst_study": _jsonify(light_15m),
                "top_early_feature_lifts": _jsonify(top_15m),
                "sample_day_rows": _df_sample(day_15m, n=25),
            },
        },
        "eod_next_day": _jsonify(eod_next_day),
        "market_breadth": {
            "one_m": _jsonify(breadth_sum_1m),
            "fifteen_m": _jsonify(breadth_sum_15m),
        },
        "cross_frame_combo": _jsonify(combo),
        "practical_benefits": {
            "one_m": "1m sabse jaldi micro-shift detect karta hai: early flip-rate, early volume-share, and light-move->burst transitions se move-start signal milta hai.",
            "fifteen_m": "15m noise ko compress karta hai: day-state (trend/range/light_swing), breakout-cleanliness, and move-timing ko stable banata hai.",
            "eod": "EOD context next-day bias deta hai: previous-day abs-return regime, PCR shifts, volume/OI pressure se agle din trend probability tilt hoti hai.",
            "fusion": "Best practical edge tab milta hai jab prev-EOD regime + early 15m breakout behavior + early 1m flow alignment ek direction me agree kare.",
        },
        "action_playbook": [
            "Step 1: Previous day EOD regime check karo (abs return regime + PCR shift + vol/oi ratios).",
            "Step 2: Current day first 30m me 1m early_range_pct, directional_dominance_early, early_opt_vol_share evaluate karo.",
            "Step 3: 15m opening range breakout hua to reentry_after_first_break check karo; clean breakout (no quick reentry) ko priority do.",
            "Step 4: Agar 1m flip_rate low + 15m opening breakout clean + EOD regime supportive ho to trend probability baseline se high treat karo.",
            "Step 5: Agar trend_ratio low-type setup + high flip environment ho to range/light-swing posture lo (fades, tighter expectations).",
        ],
        "notes": [
            "Classification thresholds are data-driven quantiles from this dataset; static universal constants nahi hain.",
            "Research lane is descriptive + probabilistic; direct trading deployment ke liye live-gate + risk controls mandatory rahenge.",
            "1m/15m inference is done from source tags in intraday_options_data.",
        ],
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_range_trend_multiframe_deep_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_range_trend_multiframe_deep_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_range_trend_multiframe_deep_research_latest.json"
    latest_md = LOG_DIR / "sandbox_range_trend_multiframe_deep_research_latest.md"

    blob = json.dumps(_jsonify(report), indent=2)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _render_markdown(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "report_json_latest": str(latest_json),
                "one_m_day_rows": int(len(day_1m)),
                "fifteen_m_day_rows": int(len(day_15m)),
                "eod_rows": int(len(eod)),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
