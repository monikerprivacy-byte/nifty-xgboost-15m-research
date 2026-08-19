#!/usr/bin/env python3
"""
Deep research: big-move behavior using candle structure + volume.

Scope:
1) OHLC + option-volume behavior before large 1m moves (NIFTY 50 EQ + NIFTY chain volume).
2) OHLC + option-volume behavior before large 15m moves.
3) Feed-side volume study from intraday research table 1m sources
   (HYBRID_UPSTOX_1M / HYBRID_FYERS_1M / LIVE_GATEWAY).

Outputs:
- logs/sandbox_big_move_candle_volume_feed_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_big_move_candle_volume_feed_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_big_move_candle_volume_feed_research_latest.json
- logs/sandbox_big_move_candle_volume_feed_research_latest.md
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from utils.intraday_table_router import intraday_research_table

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")
DUCKDB_PATH = ROOT / "data" / "nifty_options_master.duckdb"


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _safe_corr(a: pd.Series, b: pd.Series) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    m = x.notna() & y.notna()
    if int(m.sum()) < 20:
        return None
    return float(x[m].corr(y[m]))


def _ratio(a: float, b: float) -> Optional[float]:
    if b == 0 or np.isnan(b):
        return None
    return float(a / b)


def _rule_lifts(
    df: pd.DataFrame,
    event_col: str,
    future_abs_col: str,
    rules: Dict[str, pd.Series],
) -> Dict[str, Any]:
    base = float(df[event_col].mean()) if len(df) else np.nan
    out: Dict[str, Any] = {}
    for name, mask in rules.items():
        m = mask.fillna(False)
        n = int(m.sum())
        if n == 0:
            out[name] = {"signals": 0}
            continue
        rate = float(df.loc[m, event_col].mean())
        out[name] = {
            "signals": n,
            "event_rate_when_signal": _round(rate),
            "baseline_event_rate": _round(base),
            "lift_vs_baseline": _round(_ratio(rate, base)) if base and not np.isnan(base) else None,
            "avg_future_abs_move_pct_when_signal": _round(df.loc[m, future_abs_col].mean()),
        }
    return out


def _top_time_buckets(df: pd.DataFrame, event_col: str, ts_col: str = "minute_ts") -> List[Dict[str, Any]]:
    if df.empty:
        return []
    w = df.copy()
    w["bucket_30m"] = pd.to_datetime(w[ts_col]).dt.floor("30min").dt.strftime("%H:%M")
    g = (
        w.groupby("bucket_30m")[event_col]
        .agg(total_rows="count", event_rows="sum", event_rate="mean")
        .reset_index()
    )
    g = g[g["total_rows"] >= 30].sort_values(["event_rate", "event_rows"], ascending=[False, False]).head(8)
    return [
        {
            "bucket_30m": str(r.bucket_30m),
            "rows": int(r.total_rows),
            "event_rows": int(r.event_rows),
            "event_rate": _round(r.event_rate),
        }
        for r in g.itertuples(index=False)
    ]


def _load_spot_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            CAST(Open AS DOUBLE) AS o,
            CAST(High AS DOUBLE) AS h,
            CAST(Low AS DOUBLE) AS l,
            CAST(Close AS DOUBLE) AS c,
            CAST(Volume AS DOUBLE) AS v
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY 50'
          AND Type = 'EQ'
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        arg_min(o, ts) AS open,
        max(h) AS high,
        min(l) AS low,
        arg_max(c, ts) AS close,
        SUM(COALESCE(v, 0)) AS spot_volume
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _load_opt_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            Type,
            CAST(Volume AS DOUBLE) AS vol
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE', 'FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        SUM(CASE WHEN Type = 'CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type = 'PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type = 'FUT' THEN COALESCE(vol, 0) ELSE 0 END) AS fut_vol
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _load_spot_15m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            CAST(Open AS DOUBLE) AS o,
            CAST(High AS DOUBLE) AS h,
            CAST(Low AS DOUBLE) AS l,
            CAST(Close AS DOUBLE) AS c,
            CAST(Volume AS DOUBLE) AS v
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY 50'
          AND Type = 'EQ'
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) - (EXTRACT(MINUTE FROM ts)::INTEGER % 15) * INTERVAL '1 minute' AS bar_ts,
        arg_min(o, ts) AS open,
        max(h) AS high,
        min(l) AS low,
        arg_max(c, ts) AS close,
        SUM(COALESCE(v, 0)) AS spot_volume
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _load_opt_15m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            Type,
            CAST(Volume AS DOUBLE) AS vol
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE', 'FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) - (EXTRACT(MINUTE FROM ts)::INTEGER % 15) * INTERVAL '1 minute' AS bar_ts,
        SUM(CASE WHEN Type = 'CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type = 'PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type = 'FUT' THEN COALESCE(vol, 0) ELSE 0 END) AS fut_vol
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    return df


def _enrich_candle_features(df: pd.DataFrame, ts_col: str, horizon_bars: int) -> pd.DataFrame:
    if df.empty:
        return df
    out_frames: List[pd.DataFrame] = []
    for _, g in df.groupby("trade_date", sort=True):
        g = g.sort_values(ts_col).copy()

        g["ret_1bar_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        g["future_ret_pct"] = (g["close"].shift(-horizon_bars) / g["close"] - 1.0) * 100.0
        g["future_abs_move_pct"] = g["future_ret_pct"].abs()

        g["range_pct"] = (g["high"] - g["low"]) / g["open"].replace(0, np.nan) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / g["open"].replace(0, np.nan) * 100.0
        g["upper_wick_pct"] = (g["high"] - np.maximum(g["open"], g["close"])) / g["open"].replace(0, np.nan) * 100.0
        g["lower_wick_pct"] = (np.minimum(g["open"], g["close"]) - g["low"]) / g["open"].replace(0, np.nan) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["upper_wick_share"] = g["upper_wick_pct"] / (g["range_pct"] + 1e-9)
        g["lower_wick_share"] = g["lower_wick_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)

        g["opt_total_vol"] = g["ce_vol"] + g["pe_vol"] + g["fut_vol"]
        g["opt_vol_ma20"] = g["opt_total_vol"].rolling(20, min_periods=10).mean()
        g["opt_vol_sd20"] = g["opt_total_vol"].rolling(20, min_periods=10).std()
        g["opt_vol_z20"] = (g["opt_total_vol"] - g["opt_vol_ma20"]) / g["opt_vol_sd20"].replace(0, np.nan)
        g["opt_vol_jump_5"] = g["opt_total_vol"] / g["opt_total_vol"].rolling(5, min_periods=3).mean()

        g["range_jump_5"] = g["range_pct"] / g["range_pct"].rolling(5, min_periods=3).mean()
        g["range_ma20"] = g["range_pct"].rolling(20, min_periods=10).mean()
        g["range_jump_20"] = g["range_pct"] / g["range_ma20"].replace(0, np.nan)
        g["compression_ratio_5_20"] = g["range_pct"].rolling(5, min_periods=3).mean() / g["range_ma20"].replace(0, np.nan)

        out_frames.append(g)
    out = pd.concat(out_frames, ignore_index=True)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _summarize_candle_study(df: pd.DataFrame, ts_col: str, q: float, label: str) -> Dict[str, Any]:
    valid = df.dropna(
        subset=[
            "future_abs_move_pct",
            "future_ret_pct",
            "range_pct",
            "body_pct",
            "body_to_range",
            "close_loc",
            "opt_total_vol",
            "opt_vol_jump_5",
            "range_jump_5",
        ]
    ).copy()
    if valid.empty:
        return {"sample_rows": 0}

    thr = float(valid["future_abs_move_pct"].quantile(q))
    valid["big_event"] = valid["future_abs_move_pct"] >= thr
    base = float(valid["big_event"].mean())

    feature_cols = [
        "range_pct",
        "body_pct",
        "body_to_range",
        "upper_wick_share",
        "lower_wick_share",
        "close_loc",
        "opt_total_vol",
        "opt_vol_z20",
        "opt_vol_jump_5",
        "range_jump_5",
        "compression_ratio_5_20",
    ]
    event = valid[valid["big_event"]]
    non = valid[~valid["big_event"]]
    feature_contrast: Dict[str, Any] = {}
    for col in feature_cols:
        em = float(event[col].mean()) if len(event) else np.nan
        nm = float(non[col].mean()) if len(non) else np.nan
        feature_contrast[col] = {
            "event_mean": _round(em),
            "non_event_mean": _round(nm),
            "event_vs_non_ratio": _round(_ratio(em, nm)) if nm and not np.isnan(nm) else None,
            "corr_with_future_abs_move": _round(_safe_corr(valid[col], valid["future_abs_move_pct"])),
        }

    rules = {
        "vol_jump_gt_1p6": valid["opt_vol_jump_5"] > 1.6,
        "range_jump_gt_1p6_and_vol_jump_gt_1p4": (valid["range_jump_5"] > 1.6) & (valid["opt_vol_jump_5"] > 1.4),
        "compression_breakout": (valid["compression_ratio_5_20"] < 0.75)
        & (valid["range_jump_5"] > 1.5)
        & (valid["opt_vol_jump_5"] > 1.4),
        "bull_pressure_candle": (valid["close_loc"] > 0.72)
        & (valid["body_to_range"] > 0.55)
        & (valid["opt_vol_jump_5"] > 1.3),
        "bear_pressure_candle": (valid["close_loc"] < 0.28)
        & (valid["body_to_range"] > 0.55)
        & (valid["opt_vol_jump_5"] > 1.3),
        "wick_dominance_with_vol": ((valid["upper_wick_share"] > 0.50) | (valid["lower_wick_share"] > 0.50))
        & (valid["opt_vol_jump_5"] > 1.4),
    }
    rule_stats = _rule_lifts(valid, "big_event", "future_abs_move_pct", rules)

    bull_mask = rules["bull_pressure_candle"].fillna(False)
    bear_mask = rules["bear_pressure_candle"].fillna(False)
    bull_hit = float((valid.loc[bull_mask, "future_ret_pct"] > 0).mean()) if int(bull_mask.sum()) else np.nan
    bear_hit = float((valid.loc[bear_mask, "future_ret_pct"] < 0).mean()) if int(bear_mask.sum()) else np.nan

    return {
        "label": label,
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()) if "trade_date" in valid.columns else None,
        "period_start": str(valid["trade_date"].min()) if "trade_date" in valid.columns else None,
        "period_end": str(valid["trade_date"].max()) if "trade_date" in valid.columns else None,
        "horizon_quantile": _round(q),
        "big_move_threshold_pct": _round(thr),
        "baseline_big_event_rate": _round(base),
        "feature_contrast": feature_contrast,
        "rule_stats": rule_stats,
        "directional_hit_rate": {
            "bull_pressure_hit_rate": _round(bull_hit),
            "bear_pressure_hit_rate": _round(bear_hit),
        },
        "top_time_buckets": _top_time_buckets(valid, "big_event", ts_col=ts_col),
    }


def _load_feed_1m(con: duckdb.DuckDBPyConnection, table_name: str) -> pd.DataFrame:
    q = """
    SELECT
        CAST(date AS DATE) AS trade_date,
        date_trunc('minute', ts) AS minute_ts,
        symbol,
        source,
        AVG(underlying_price) AS underlying_price,
        SUM(COALESCE(close, 0) * COALESCE(NULLIF(vol, 0), 1)) / NULLIF(SUM(COALESCE(NULLIF(vol, 0), 1)), 0) AS option_px_wavg,
        SUM(CASE WHEN option_type = 'CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN option_type = 'PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(COALESCE(vol, 0)) AS total_vol,
        SUM(CASE WHEN option_type = 'CE' THEN 1 ELSE 0 END) AS ce_rows,
        SUM(CASE WHEN option_type = 'PE' THEN 1 ELSE 0 END) AS pe_rows,
        COUNT(*) AS row_count
    FROM {table_name}
    WHERE symbol IN ('NIFTY', 'BANKNIFTY')
      AND source IN ('HYBRID_UPSTOX_1M', 'HYBRID_FYERS_1M', 'LIVE_GATEWAY')
    GROUP BY 1, 2, 3, 4
    ORDER BY 1, 2, 3, 4
    """
    df = con.execute(q.format(table_name=table_name)).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _study_feed_volume_patterns(feed: pd.DataFrame) -> Dict[str, Any]:
    if feed.empty:
        return {"sample_rows": 0}
    out: List[pd.DataFrame] = []
    for _, g in feed.groupby(["trade_date", "symbol", "source"], sort=True):
        g = g.sort_values("minute_ts").copy()
        g["ret_1m_pct"] = (g["underlying_price"] / g["underlying_price"].shift(1) - 1.0) * 100.0
        g["future_5m_ret_pct"] = (g["underlying_price"].shift(-5) / g["underlying_price"] - 1.0) * 100.0
        g["future_5m_abs_move_pct"] = g["future_5m_ret_pct"].abs()
        g["option_ret_1m_pct"] = (g["option_px_wavg"] / g["option_px_wavg"].shift(1) - 1.0) * 100.0
        g["future_5m_option_ret_pct"] = (g["option_px_wavg"].shift(-5) / g["option_px_wavg"] - 1.0) * 100.0
        g["future_5m_option_abs_move_pct"] = g["future_5m_option_ret_pct"].abs()

        g["vol_jump_3"] = g["total_vol"] / g["total_vol"].rolling(3, min_periods=2).mean()
        g["vol_ma15"] = g["total_vol"].rolling(15, min_periods=8).mean()
        g["vol_sd15"] = g["total_vol"].rolling(15, min_periods=8).std()
        g["vol_z15"] = (g["total_vol"] - g["vol_ma15"]) / g["vol_sd15"].replace(0, np.nan)

        g["imbalance"] = (g["ce_vol"] - g["pe_vol"]) / (g["total_vol"] + 1.0)
        g["abs_imbalance"] = g["imbalance"].abs()
        g["pe_share"] = g["pe_vol"] / (g["total_vol"] + 1.0)
        g["two_sided_minute"] = (g["ce_rows"] > 0) & (g["pe_rows"] > 0)
        out.append(g)
    df = pd.concat(out, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    if df.empty:
        return {"sample_rows": 0}

    def _target_summary(valid: pd.DataFrame, target_col: str, label: str) -> Dict[str, Any]:
        if valid.empty:
            return {"label": label, "sample_rows": 0}
        thr = float(valid[target_col].quantile(0.90))
        valid = valid.copy()
        valid["big_event"] = valid[target_col] >= thr
        base = float(valid["big_event"].mean())
        rules = {
            "vol_jump_3_gt_1p8": valid["vol_jump_3"] > 1.8,
            "vol_z15_gt_1p5": valid["vol_z15"] > 1.5,
            "abs_imbalance_gt_0p30": valid["abs_imbalance"] > 0.30,
            "vol_jump_and_imbalance": (valid["vol_jump_3"] > 1.5) & (valid["abs_imbalance"] > 0.20),
            "extreme_pe_share_gt_0p70": valid["pe_share"] > 0.70,
            "extreme_ce_share_lt_0p30": valid["pe_share"] < 0.30,
        }
        return {
            "label": label,
            "sample_rows": int(len(valid)),
            "big_move_threshold_p90_pct": _round(thr),
            "baseline_big_event_rate": _round(base),
            "feature_event_correlation": {
                "total_vol": _round(_safe_corr(valid["total_vol"], valid[target_col])),
                "vol_jump_3": _round(_safe_corr(valid["vol_jump_3"], valid[target_col])),
                "vol_z15": _round(_safe_corr(valid["vol_z15"], valid[target_col])),
                "abs_imbalance": _round(_safe_corr(valid["abs_imbalance"], valid[target_col])),
            },
            "rule_stats": _rule_lifts(valid, "big_event", target_col, rules),
            "top_time_buckets": _top_time_buckets(valid, "big_event", ts_col="minute_ts"),
        }

    underlying_valid = df.dropna(subset=["future_5m_abs_move_pct"]).copy()
    option_valid = df.dropna(subset=["future_5m_option_abs_move_pct"]).copy()

    src_rows = []
    for (symbol, source), g in df.groupby(["symbol", "source"], sort=True):
        src_rows.append(
            {
                "symbol": symbol,
                "source": source,
                "rows": int(len(g)),
                "dates": int(g["trade_date"].nunique()),
                "underlying_coverage_ratio": _round(float(g["underlying_price"].notna().mean())),
                "option_px_coverage_ratio": _round(float(g["option_px_wavg"].notna().mean())),
                "avg_total_vol": _round(float(g["total_vol"].mean())),
                "avg_abs_imbalance": _round(float(g["abs_imbalance"].mean())),
                "two_sided_ratio": _round(float(g["two_sided_minute"].mean())),
            }
        )

    return {
        "sample_rows": int(len(df)),
        "sample_days": int(df["trade_date"].nunique()),
        "period_start": str(df["trade_date"].min()),
        "period_end": str(df["trade_date"].max()),
        "symbols": sorted(df["symbol"].unique().tolist()),
        "sources": sorted(df["source"].unique().tolist()),
        "underlying_target_summary": _target_summary(
            underlying_valid, "future_5m_abs_move_pct", "underlying_future_5m_abs"
        ),
        "option_target_summary": _target_summary(
            option_valid, "future_5m_option_abs_move_pct", "option_px_future_5m_abs"
        ),
        "source_symbol_summary": src_rows,
    }


def _render_markdown(report: Dict[str, Any]) -> str:
    s1 = report["study_ohlc_1m"]
    s2 = report["study_ohlc_15m"]
    s3 = report["study_feed_1m"]

    def _fmt_rule(rules: Dict[str, Any], key: str) -> str:
        r = rules.get(key, {})
        if not r or int(r.get("signals", 0)) == 0:
            return f"- `{key}`: no signals"
        return (
            f"- `{key}`: signals={r.get('signals')} | event_rate={r.get('event_rate_when_signal')} | "
            f"lift={r.get('lift_vs_baseline')} | avg_future_abs_move={r.get('avg_future_abs_move_pct_when_signal')}%"
        )

    md: List[str] = []
    md.append("# Big-Move Candle + Volume Deep Research")
    md.append("")
    md.append(f"- Generated at: `{report['generated_at']}`")
    md.append(f"- OHLC source: `{report['ohlc_source_glob']}`")
    md.append(f"- Feed source DB: `{report['duckdb_path']}`")
    md.append(f"- Feed source table: `{report.get('intraday_table')}`")
    md.append("")

    md.append("## Study 1: 1m Candle + Volume before Big Move")
    md.append(f"- Sample rows: `{s1.get('sample_rows', 0)}` across `{s1.get('sample_days', 0)}` days")
    md.append(f"- Big move threshold (p95, future horizon): `{s1.get('big_move_threshold_pct')}`%")
    md.append(f"- Baseline big-event rate: `{s1.get('baseline_big_event_rate')}`")
    md.append("- Strong rule summary:")
    for k in [
        "vol_jump_gt_1p6",
        "range_jump_gt_1p6_and_vol_jump_gt_1p4",
        "compression_breakout",
        "bull_pressure_candle",
        "bear_pressure_candle",
    ]:
        md.append(_fmt_rule(s1.get("rule_stats", {}), k))
    md.append("")

    md.append("## Study 2: 15m Candle + Volume before Big Move")
    md.append(f"- Sample rows: `{s2.get('sample_rows', 0)}` across `{s2.get('sample_days', 0)}` days")
    md.append(f"- Big move threshold (p90, future horizon): `{s2.get('big_move_threshold_pct')}`%")
    md.append(f"- Baseline big-event rate: `{s2.get('baseline_big_event_rate')}`")
    md.append("- Strong rule summary:")
    for k in [
        "vol_jump_gt_1p6",
        "range_jump_gt_1p6_and_vol_jump_gt_1p4",
        "compression_breakout",
        "bull_pressure_candle",
        "bear_pressure_candle",
    ]:
        md.append(_fmt_rule(s2.get("rule_stats", {}), k))
    md.append("")

    md.append("## Study 3: Feed 1m Volume Pattern vs Big Move")
    md.append(f"- Sample rows: `{s3.get('sample_rows', 0)}` across `{s3.get('sample_days', 0)}` days")
    md.append(f"- Symbols: `{', '.join(s3.get('symbols', []))}`")
    md.append(f"- Sources: `{', '.join(s3.get('sources', []))}`")
    u = s3.get("underlying_target_summary", {})
    o = s3.get("option_target_summary", {})

    md.append("### 3A) Underlying target (future 5m abs)")
    md.append(f"- Rows used: `{u.get('sample_rows', 0)}`")
    md.append(f"- Threshold p90: `{u.get('big_move_threshold_p90_pct')}`%")
    md.append(f"- Baseline big-event rate: `{u.get('baseline_big_event_rate')}`")
    md.append("- Rule summary:")
    for k in [
        "vol_jump_3_gt_1p8",
        "vol_z15_gt_1p5",
        "abs_imbalance_gt_0p30",
        "vol_jump_and_imbalance",
        "extreme_pe_share_gt_0p70",
    ]:
        md.append(_fmt_rule(u.get("rule_stats", {}), k))
    md.append("")

    md.append("### 3B) Option premium target (future 5m abs)")
    md.append(f"- Rows used: `{o.get('sample_rows', 0)}`")
    md.append(f"- Threshold p90: `{o.get('big_move_threshold_p90_pct')}`%")
    md.append(f"- Baseline big-event rate: `{o.get('baseline_big_event_rate')}`")
    md.append("- Rule summary:")
    for k in [
        "vol_jump_3_gt_1p8",
        "vol_z15_gt_1p5",
        "abs_imbalance_gt_0p30",
        "vol_jump_and_imbalance",
        "extreme_pe_share_gt_0p70",
    ]:
        md.append(_fmt_rule(o.get("rule_stats", {}), k))
    md.append("")

    md.append("## Feed Source Coverage Notes")
    for row in s3.get("source_symbol_summary", []):
        md.append(
            f"- `{row['symbol']} | {row['source']}`: rows={row['rows']} | dates={row['dates']} | "
            f"underlying_cov={row['underlying_coverage_ratio']} | two_sided_ratio={row['two_sided_ratio']} | "
            f"avg_total_vol={row['avg_total_vol']}"
        )
    md.append("")
    md.append("## Interpretation")
    md.append("- Big moves tend to cluster with sudden volume-jump + range-expansion, not with normal high volume alone.")
    md.append("- Feed-side volume signals are meaningful, but source/symbol side-coverage quality matters.")
    md.append("- If two-sided ratio is low (near 0), imbalance features can be mechanically biased.")
    return "\n".join(md)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        spot_1m = _load_spot_1m(con)
        opt_1m = _load_opt_1m(con)
        spot_15m = _load_spot_15m(con)
        opt_15m = _load_opt_15m(con)
    finally:
        con.close()

    study_1m = {"sample_rows": 0}
    if not spot_1m.empty and not opt_1m.empty:
        f1 = _enrich_candle_features(spot_1m.merge(opt_1m, on=["trade_date", "minute_ts"], how="inner"), "minute_ts", 5)
        study_1m = _summarize_candle_study(f1, ts_col="minute_ts", q=0.95, label="1m_h5")

    study_15m = {"sample_rows": 0}
    if not spot_15m.empty and not opt_15m.empty:
        f15 = _enrich_candle_features(spot_15m.merge(opt_15m, on=["trade_date", "bar_ts"], how="inner"), "bar_ts", 2)
        study_15m = _summarize_candle_study(f15, ts_col="bar_ts", q=0.90, label="15m_h2")

    feed_con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    intraday_table = intraday_research_table()
    try:
        feed_1m = _load_feed_1m(feed_con, intraday_table)
    finally:
        feed_con.close()
    study_feed = _study_feed_volume_patterns(feed_1m)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "ohlc_source_glob": OHLC_GLOB,
        "duckdb_path": str(DUCKDB_PATH),
        "intraday_table": intraday_table,
        "study_ohlc_1m": study_1m,
        "study_ohlc_15m": study_15m,
        "study_feed_1m": study_feed,
        "notes": [
            "OHLC study uses NIFTY 50 EQ price candles and NIFTY CE/PE/FUT volume from local OhlcData parquet.",
            "Feed study uses intraday research table rows from HYBRID_UPSTOX_1M, HYBRID_FYERS_1M, LIVE_GATEWAY.",
            "If a source has one-sided minutes (low two_sided_ratio), imbalance signals are structurally biased.",
        ],
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_big_move_candle_volume_feed_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_big_move_candle_volume_feed_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_big_move_candle_volume_feed_research_latest.json"
    latest_md = LOG_DIR / "sandbox_big_move_candle_volume_feed_research_latest.md"

    out_json.write_text(json.dumps(report, indent=2))
    out_md.write_text(_render_markdown(report))
    latest_json.write_text(out_json.read_text())
    latest_md.write_text(out_md.read_text())

    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"OHLC_1M_ROWS={study_1m.get('sample_rows', 0)}")
    print(f"OHLC_15M_ROWS={study_15m.get('sample_rows', 0)}")
    print(f"FEED_ROWS={study_feed.get('sample_rows', 0)}")


if __name__ == "__main__":
    main()
