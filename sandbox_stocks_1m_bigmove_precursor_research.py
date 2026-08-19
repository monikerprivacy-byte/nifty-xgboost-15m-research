#!/usr/bin/env python3
"""
Deep 1m stock-side big-move precursor research (consolidated).

What this run does:
1) Reads 8-stock historical 1m option-contract candles from DuckDB hybrid lanes.
2) Builds symbol-minute aggregate features and studies pre-big-move signatures.
3) Reads live snapshot 1m lane (underlying_mean) for direct stock-move lens.
4) Pulls key results from earlier 1m studies for side-by-side recap.

Outputs:
- logs/sandbox_stocks_1m_bigmove_precursor_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_stocks_1m_bigmove_precursor_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_stocks_1m_bigmove_precursor_research_latest.json
- logs/sandbox_stocks_1m_bigmove_precursor_research_latest.md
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
LOGS_DIR = ROOT / "logs"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SNAP_GLOB = str(ROOT / "data" / "live_snapshot_parquet" / "1m" / "date=*.parquet")
SYMBOLS = [
    "AXISBANK",
    "BAJFINANCE",
    "BHARTIARTL",
    "HDFCBANK",
    "ICICIBANK",
    "KOTAKBANK",
    "RELIANCE",
    "SBIN",
]
HYBRID_SOURCES = ["HYBRID_MSTOCK_1M", "HYBRID_UPSTOX_1M", "HYBRID_FYERS_1M"]


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _safe_ratio(a: float, b: float) -> Optional[float]:
    if b == 0 or np.isnan(b):
        return None
    return float(a / b)


def _safe_corr(a: pd.Series, b: pd.Series) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    m = x.notna() & y.notna()
    if int(m.sum()) < 40:
        return None
    return float(x[m].corr(y[m]))


def _load_historical_option_lane(con: duckdb.DuckDBPyConnection, table_name: str) -> pd.DataFrame:
    q = f"""
    WITH base AS (
        SELECT
            CAST(date AS DATE) AS trade_date,
            ts,
            symbol,
            expiry_date,
            option_type,
            strike,
            open,
            high,
            low,
            close,
            vol,
            oi
        FROM {table_name}
        WHERE symbol IN ({','.join(['?'] * len(SYMBOLS))})
          AND source IN ({','.join(['?'] * len(HYBRID_SOURCES))})
    ),
    contract_stats AS (
        SELECT
            trade_date,
            symbol,
            expiry_date,
            option_type,
            strike,
            COUNT(*) AS n_rows,
            SUM(COALESCE(vol, 0)) AS sum_vol
        FROM base
        GROUP BY 1,2,3,4,5
    ),
    stable_contracts AS (
        SELECT
            *,
            ROW_NUMBER() OVER (
                PARTITION BY trade_date, symbol
                ORDER BY n_rows DESC, sum_vol DESC, expiry_date ASC
            ) AS rn_symbol
        FROM contract_stats
        WHERE n_rows >= 200
    ),
    picked AS (
        SELECT
            b.trade_date,
            b.ts,
            b.symbol,
            b.option_type,
            b.open,
            b.high,
            b.low,
            b.close,
            b.vol,
            b.oi,
            b.strike,
            b.expiry_date
        FROM base b
        JOIN stable_contracts s
          ON b.trade_date = s.trade_date
         AND b.symbol = s.symbol
         AND b.expiry_date = s.expiry_date
         AND b.option_type = s.option_type
         AND b.strike = s.strike
        WHERE s.rn_symbol <= 20
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        symbol,
        SUM(CASE WHEN option_type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN option_type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(COALESCE(vol, 0)) AS total_vol,
        AVG(open) AS opt_open_mean,
        AVG(high) AS opt_high_mean,
        AVG(low) AS opt_low_mean,
        AVG(close) AS opt_close_mean,
        SUM(COALESCE(close, 0) * COALESCE(NULLIF(vol, 0), 1)) / NULLIF(SUM(COALESCE(NULLIF(vol, 0), 1)), 0) AS option_px_wavg,
        AVG(oi) AS oi_mean,
        COUNT(*) AS contract_rows,
        COUNT(DISTINCT CAST(strike AS VARCHAR) || '_' || option_type || '_' || CAST(expiry_date AS VARCHAR)) AS uniq_contracts
    FROM picked
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    params: List[Any] = list(SYMBOLS) + list(HYBRID_SOURCES)
    df = con.execute(q, params).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _build_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for (_, symbol), g in df.groupby(["trade_date", "symbol"], sort=True):
        g = g.sort_values("minute_ts").copy()

        g["option_ret_1m_pct"] = (g["option_px_wavg"] / g["option_px_wavg"].shift(1) - 1.0) * 100.0
        g["future_5m_option_abs_move_pct"] = ((g["option_px_wavg"].shift(-5) / g["option_px_wavg"]) - 1.0).abs() * 100.0
        g["future_5m_option_abs_logret_pct"] = (
            np.log((g["option_px_wavg"].shift(-5) + 1e-9) / (g["option_px_wavg"] + 1e-9)).abs() * 100.0
        )

        g["range_pct"] = (g["opt_high_mean"] - g["opt_low_mean"]) / (g["opt_open_mean"].abs() + 1e-9) * 100.0
        g["body_pct"] = (g["opt_close_mean"] - g["opt_open_mean"]).abs() / (g["opt_open_mean"].abs() + 1e-9) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)

        g["abs_imbalance"] = (g["ce_vol"] - g["pe_vol"]).abs() / (g["ce_vol"] + g["pe_vol"] + 1.0)
        g["pe_share"] = g["pe_vol"] / (g["ce_vol"] + g["pe_vol"] + 1.0)

        g["last1_range_pct"] = g["range_pct"].shift(1)
        g["last1_body_to_range"] = g["body_to_range"].shift(1)
        g["last1_vol"] = g["total_vol"].shift(1)

        g["pre5_rv"] = g["option_ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_range_mean"] = g["range_pct"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_vol_mean"] = g["total_vol"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_vol_sd"] = g["total_vol"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_vol_cv"] = g["pre5_vol_sd"] / (g["pre5_vol_mean"] + 1.0)
        g["pre5_vol_up_count"] = (g["total_vol"].diff() > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        g["pre5_abs_imbalance_mean"] = g["abs_imbalance"].shift(1).rolling(5, min_periods=5).mean()

        up = (g["option_ret_1m_pct"] > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        dn = (g["option_ret_1m_pct"] < 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        g["pre5_dir_dominance"] = np.maximum(up, dn) / 5.0

        g["prev4_vol_mean"] = g["total_vol"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_vol_vs_prev4"] = g["last1_vol"] / (g["prev4_vol_mean"] + 1.0)
        g["prev4_range_mean"] = g["range_pct"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_range_vs_prev4"] = g["last1_range_pct"] / (g["prev4_range_mean"] + 1e-9)

        out.append(g)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _event_frame_per_symbol_quantile(df: pd.DataFrame, target_col: str, q: float) -> pd.DataFrame:
    out = df.copy()
    out["event_threshold_symbol"] = out.groupby("symbol")[target_col].transform(lambda s: s.quantile(q))
    out["event"] = out[target_col] >= out["event_threshold_symbol"]
    return out


def _lift(df: pd.DataFrame, mask: pd.Series, event_col: str, target_col: str) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    symbols_hit = int(df.loc[m, "symbol"].nunique())
    return {
        "signals": n,
        "symbols_hit": symbols_hit,
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(_safe_ratio(hit, base)) if base > 0 else None,
        "avg_future_abs_move_pct": _round(df.loc[m, target_col].mean()),
    }


def _threshold_sweep(
    df: pd.DataFrame,
    feature: str,
    event_col: str,
    target_col: str,
    min_signals: int,
    min_symbols: int,
) -> Dict[str, Any]:
    vals = pd.to_numeric(df[feature], errors="coerce")
    rows: List[Dict[str, Any]] = []
    quantiles_hi = [0.60, 0.70, 0.80, 0.90, 0.95]
    quantiles_lo = [0.40, 0.30, 0.20, 0.10, 0.05]

    for q in quantiles_hi:
        thr = float(vals.quantile(q))
        mask = vals >= thr
        stat = _lift(df, mask, event_col, target_col)
        stat.update({"tail": "high", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(stat)
    for q in quantiles_lo:
        thr = float(vals.quantile(q))
        mask = vals <= thr
        stat = _lift(df, mask, event_col, target_col)
        stat.update({"tail": "low", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(stat)

    ranked = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    robust = [
        r
        for r in ranked
        if int(r.get("signals", 0)) >= int(min_signals)
        and int(r.get("symbols_hit", 0)) >= int(min_symbols)
        and (r.get("lift") is not None)
    ]
    return {
        "best_overall": ranked[0] if ranked else None,
        "best_robust": robust[0] if robust else None,
        "top_candidates": ranked[:8],
    }


def _top_time_buckets(df: pd.DataFrame, event_col: str) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    x = df.copy()
    x["bucket_30m"] = pd.to_datetime(x["minute_ts"]).dt.floor("30min").dt.strftime("%H:%M")
    g = (
        x.groupby("bucket_30m")[event_col]
        .agg(total_rows="count", event_rows="sum", event_rate="mean")
        .reset_index()
    )
    g = g[g["total_rows"] >= 80].sort_values(["event_rate", "event_rows"], ascending=[False, False]).head(8)
    return [
        {
            "bucket_30m": str(r.bucket_30m),
            "rows": int(r.total_rows),
            "event_rows": int(r.event_rows),
            "event_rate": _round(r.event_rate),
        }
        for r in g.itertuples(index=False)
    ]


def _study_historical_lane(df: pd.DataFrame, q: float) -> Dict[str, Any]:
    target_col = "future_5m_option_abs_logret_pct"
    need_cols = [
        target_col,
        "pre5_rv",
        "pre5_range_mean",
        "pre5_vol_mean",
        "pre5_vol_cv",
        "pre5_vol_up_count",
        "pre5_abs_imbalance_mean",
        "pre5_dir_dominance",
        "last1_vol_vs_prev4",
        "last1_body_to_range",
        "last1_range_vs_prev4",
    ]
    valid = df.dropna(subset=need_cols).copy()
    if valid.empty:
        return {"sample_rows": 0}

    valid = _event_frame_per_symbol_quantile(valid, target_col, q=q)
    baseline = float(valid["event"].mean())

    pre5_rv_q90 = valid.groupby("symbol")["pre5_rv"].transform(lambda s: s.quantile(0.90))
    pre5_range_q90 = valid.groupby("symbol")["pre5_range_mean"].transform(lambda s: s.quantile(0.90))
    imb_q90 = valid.groupby("symbol")["pre5_abs_imbalance_mean"].transform(lambda s: s.quantile(0.90))
    cv_q30 = valid.groupby("symbol")["pre5_vol_cv"].transform(lambda s: s.quantile(0.30))

    rules = {
        "vol_jump_gt_1p6": valid["last1_vol_vs_prev4"] > 1.6,
        "pre5_vol_up_count_ge_4": valid["pre5_vol_up_count"] >= 4,
        "high_pre5_rv_q90": valid["pre5_rv"] >= pre5_rv_q90,
        "high_pre5_range_q90": valid["pre5_range_mean"] >= pre5_range_q90,
        "high_pre5_abs_imbalance_q90": valid["pre5_abs_imbalance_mean"] >= imb_q90,
        "low_cv_structured_build_q30": valid["pre5_vol_cv"] <= cv_q30,
        "pressure_candle_with_vol": (valid["last1_body_to_range"] >= 0.60) & (valid["last1_vol_vs_prev4"] >= 1.4),
        "tiny_range_high_volume": (valid["last1_range_vs_prev4"] <= 0.70) & (valid["last1_vol_vs_prev4"] >= 1.8),
        "sync_build_volup_dirdom": (valid["pre5_vol_up_count"] >= 4) & (valid["pre5_dir_dominance"] >= 0.60),
    }
    rule_stats = {name: _lift(valid, mask, "event", target_col) for name, mask in rules.items()}

    # Temporal robustness: first 70% dates vs last 30% dates.
    uniq_days = sorted(valid["trade_date"].dropna().unique().tolist())
    cut_idx = max(1, int(len(uniq_days) * 0.70))
    first_days = set(uniq_days[:cut_idx])
    late_days = set(uniq_days[cut_idx:])

    first_df = valid[valid["trade_date"].isin(first_days)].copy()
    late_df = valid[valid["trade_date"].isin(late_days)].copy()
    temporal_rules: Dict[str, Any] = {}
    for name, mask in rules.items():
        temporal_rules[name] = {
            "first_70pct_days": _lift(first_df, mask.loc[first_df.index], "event", target_col),
            "last_30pct_days": _lift(late_df, mask.loc[late_df.index], "event", target_col),
        }

    # Symbol consistency for key rules.
    key_rule_names = [
        "high_pre5_rv_q90",
        "high_pre5_abs_imbalance_q90",
        "tiny_range_high_volume",
        "vol_jump_gt_1p6",
    ]
    symbol_rule_consistency: Dict[str, Any] = {}
    for name in key_rule_names:
        mask = rules.get(name)
        if mask is None:
            continue
        rows: List[Dict[str, Any]] = []
        for symbol, g in valid.groupby("symbol", sort=True):
            m = mask.loc[g.index]
            st = _lift(g, m, "event", target_col)
            rows.append({"symbol": symbol, **st})
        symbol_rule_consistency[name] = rows

    min_signals = max(150, int(len(valid) * 0.01))
    min_symbols = 5
    sweep_features = [
        "pre5_rv",
        "pre5_range_mean",
        "pre5_vol_mean",
        "pre5_vol_cv",
        "pre5_abs_imbalance_mean",
        "pre5_vol_up_count",
        "last1_vol_vs_prev4",
        "pre5_dir_dominance",
    ]
    sweeps = {
        f: _threshold_sweep(
            valid,
            feature=f,
            event_col="event",
            target_col=target_col,
            min_signals=min_signals,
            min_symbols=min_symbols,
        )
        for f in sweep_features
    }

    top_robust: List[Dict[str, Any]] = []
    for f, data in sweeps.items():
        br = data.get("best_robust")
        if isinstance(br, dict):
            row = {"feature": f}
            row.update(br)
            top_robust.append(row)
    top_robust = sorted(top_robust, key=lambda r: float(r.get("lift") or 0.0), reverse=True)[:10]

    symbol_rows: List[Dict[str, Any]] = []
    for symbol, g in valid.groupby("symbol", sort=True):
        symbol_rows.append(
            {
                "symbol": symbol,
                "rows": int(len(g)),
                "days": int(g["trade_date"].nunique()),
                "baseline_event_rate": _round(float(g["event"].mean())),
                "mean_future_5m_abs_move_pct": _round(float(g["future_5m_option_abs_move_pct"].mean())),
                "mean_future_5m_abs_logret_pct": _round(float(g[target_col].mean())),
                "corr_pre5_rv_future_abs": _round(_safe_corr(g["pre5_rv"], g[target_col])),
                "corr_pre5_range_future_abs": _round(_safe_corr(g["pre5_range_mean"], g[target_col])),
            }
        )

    return {
        "horizon": target_col,
        "event_quantile_per_symbol": _round(q, 3),
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()),
        "period_start": str(valid["trade_date"].min()),
        "period_end": str(valid["trade_date"].max()),
        "baseline_event_rate": _round(baseline),
        "feature_event_correlation": {
            "pre5_rv": _round(_safe_corr(valid["pre5_rv"], valid[target_col])),
            "pre5_range_mean": _round(_safe_corr(valid["pre5_range_mean"], valid[target_col])),
            "pre5_vol_mean": _round(_safe_corr(valid["pre5_vol_mean"], valid[target_col])),
            "pre5_abs_imbalance_mean": _round(_safe_corr(valid["pre5_abs_imbalance_mean"], valid[target_col])),
        },
        "rule_stats": rule_stats,
        "temporal_rule_consistency": temporal_rules,
        "symbol_rule_consistency": symbol_rule_consistency,
        "best_robust_thresholds": sweeps,
        "top_robust_signatures": top_robust,
        "top_time_buckets": _top_time_buckets(valid, "event"),
        "symbol_summary": symbol_rows,
    }


def _load_live_snapshot_lane(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    SELECT
        CAST(bucket_date AS DATE) AS trade_date,
        CAST(bucket_ts AS TIMESTAMP) AS minute_ts,
        symbol,
        MEDIAN(underlying_mean) AS underlying_px,
        AVG(contract_ltp_mean) AS option_ltp_mean,
        STDDEV_POP(contract_ltp_mean) AS option_ltp_sd,
        COUNT(*) AS contract_rows,
        SUM(COALESCE(samples, 0)) AS samples_sum,
        AVG(CASE WHEN any_allowed THEN 1.0 ELSE 0.0 END) AS allowed_ratio
    FROM read_parquet('{SNAP_GLOB}')
    WHERE symbol IN ({','.join(['?'] * len(SYMBOLS))})
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """
    df = con.execute(q, SYMBOLS).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _build_live_features(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for (_, symbol), g in df.groupby(["trade_date", "symbol"], sort=True):
        g = g.sort_values("minute_ts").copy()

        g["und_ret_1m_pct"] = (g["underlying_px"] / g["underlying_px"].shift(1) - 1.0) * 100.0
        g["future_5m_und_abs_move_pct"] = ((g["underlying_px"].shift(-5) / g["underlying_px"]) - 1.0).abs() * 100.0
        g["pre5_und_rv"] = g["und_ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_und_abs_ret_sum"] = g["und_ret_1m_pct"].abs().shift(1).rolling(5, min_periods=5).sum()

        g["last1_samples"] = g["samples_sum"].shift(1)
        g["prev4_samples_mean"] = g["samples_sum"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_samples_vs_prev4"] = g["last1_samples"] / (g["prev4_samples_mean"] + 1.0)
        g["pre5_contract_rows_mean"] = g["contract_rows"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_option_ltp_sd_mean"] = g["option_ltp_sd"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_allowed_ratio_mean"] = g["allowed_ratio"].shift(1).rolling(5, min_periods=5).mean()

        out.append(g)
    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _study_live_lane(df: pd.DataFrame, q: float) -> Dict[str, Any]:
    need_cols = [
        "future_5m_und_abs_move_pct",
        "pre5_und_rv",
        "pre5_und_abs_ret_sum",
        "last1_samples_vs_prev4",
        "pre5_contract_rows_mean",
        "pre5_option_ltp_sd_mean",
        "pre5_allowed_ratio_mean",
    ]
    valid = df.dropna(subset=need_cols).copy()
    if valid.empty:
        return {"sample_rows": 0}

    valid = _event_frame_per_symbol_quantile(valid, "future_5m_und_abs_move_pct", q=q)

    rv_q90 = valid.groupby("symbol")["pre5_und_rv"].transform(lambda s: s.quantile(0.90))
    absret_q90 = valid.groupby("symbol")["pre5_und_abs_ret_sum"].transform(lambda s: s.quantile(0.90))
    sd_q90 = valid.groupby("symbol")["pre5_option_ltp_sd_mean"].transform(lambda s: s.quantile(0.90))

    rules = {
        "high_pre5_und_rv_q90": valid["pre5_und_rv"] >= rv_q90,
        "high_pre5_und_absret_q90": valid["pre5_und_abs_ret_sum"] >= absret_q90,
        "samples_jump_gt_1p4": valid["last1_samples_vs_prev4"] > 1.4,
        "high_option_ltp_sd_q90": valid["pre5_option_ltp_sd_mean"] >= sd_q90,
        "stable_allowed_ratio_high": valid["pre5_allowed_ratio_mean"] >= 0.90,
    }
    rule_stats = {name: _lift(valid, mask, "event", "future_5m_und_abs_move_pct") for name, mask in rules.items()}

    return {
        "horizon": "future_5m_und_abs_move_pct",
        "event_quantile_per_symbol": _round(q, 3),
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()),
        "period_start": str(valid["trade_date"].min()),
        "period_end": str(valid["trade_date"].max()),
        "baseline_event_rate": _round(float(valid["event"].mean())),
        "feature_event_correlation": {
            "pre5_und_rv": _round(_safe_corr(valid["pre5_und_rv"], valid["future_5m_und_abs_move_pct"])),
            "pre5_und_abs_ret_sum": _round(_safe_corr(valid["pre5_und_abs_ret_sum"], valid["future_5m_und_abs_move_pct"])),
            "pre5_option_ltp_sd_mean": _round(_safe_corr(valid["pre5_option_ltp_sd_mean"], valid["future_5m_und_abs_move_pct"])),
            "last1_samples_vs_prev4": _round(_safe_corr(valid["last1_samples_vs_prev4"], valid["future_5m_und_abs_move_pct"])),
        },
        "rule_stats": rule_stats,
        "symbol_summary": [
            {
                "symbol": symbol,
                "rows": int(len(g)),
                "days": int(g["trade_date"].nunique()),
                "baseline_event_rate": _round(float(g["event"].mean())),
            }
            for symbol, g in valid.groupby("symbol", sort=True)
        ],
        "top_time_buckets": _top_time_buckets(valid, "event"),
    }


def _read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _prior_research_recap() -> Dict[str, Any]:
    prev_last5 = _read_json_if_exists(LOGS_DIR / "sandbox_1m_last5_premove_signature_latest.json")
    prev_big = _read_json_if_exists(LOGS_DIR / "sandbox_big_move_candle_volume_feed_research_latest.json")
    prev_feed = _read_json_if_exists(LOGS_DIR / "sandbox_feed_1m_last5_signature_latest.json")

    recap: Dict[str, Any] = {}

    p95 = ((prev_last5.get("event_studies") or {}).get("p95") if isinstance(prev_last5.get("event_studies"), dict) else None)
    if isinstance(p95, dict):
        recap["prior_ohlc_1m_last5_p95"] = {
            "sample_rows": p95.get("sample_rows"),
            "big_move_threshold_pct": p95.get("big_move_threshold_pct"),
            "baseline_big_event_rate": p95.get("baseline_big_event_rate"),
            "rule_stats": p95.get("rule_stats"),
            "top_time_buckets": p95.get("top_time_buckets"),
        }

    opt_summary = prev_big.get("study_feed_1m", {}).get("option_target_summary") if isinstance(prev_big.get("study_feed_1m"), dict) else None
    if isinstance(opt_summary, dict):
        recap["prior_feed_option_target"] = {
            "sample_rows": opt_summary.get("sample_rows"),
            "big_move_threshold_p90_pct": opt_summary.get("big_move_threshold_p90_pct"),
            "baseline_big_event_rate": opt_summary.get("baseline_big_event_rate"),
            "rule_stats": opt_summary.get("rule_stats"),
        }

    st = prev_feed.get("study") if isinstance(prev_feed.get("study"), dict) else None
    if isinstance(st, dict):
        recap["prior_feed_last5_signature"] = {
            "sample_rows": st.get("sample_rows"),
            "event_threshold_future_5m_option_abs_pct": st.get("event_threshold_future_5m_option_abs_pct"),
            "baseline_event_rate": st.get("baseline_event_rate"),
            "rule_stats": st.get("rule_stats"),
            "best_robust_thresholds": st.get("best_robust_thresholds"),
        }

    return recap


def _consolidated_findings(
    hist_p95: Dict[str, Any],
    hist_p97: Dict[str, Any],
    live_p90: Dict[str, Any],
) -> Dict[str, Any]:
    finding_rows: List[Dict[str, Any]] = []

    def _status_from_lift(lift: Optional[float]) -> str:
        if lift is None:
            return "insufficient"
        lv = float(lift)
        if lv >= 1.5:
            return "strong"
        if lv >= 1.15:
            return "moderate"
        if lv >= 0.9:
            return "neutral"
        return "negative"

    def add_finding(name: str, evidence: str, lift: Optional[float], signals: Optional[int], status: Optional[str] = None) -> None:
        finding_rows.append(
            {
                "pattern": name,
                "status": status or _status_from_lift(lift),
                "evidence": evidence,
                "lift": _round(lift) if lift is not None else None,
                "signals": int(signals) if signals is not None else None,
            }
        )

    h95_rules = hist_p95.get("rule_stats", {}) if isinstance(hist_p95.get("rule_stats"), dict) else {}
    h97_rules = hist_p97.get("rule_stats", {}) if isinstance(hist_p97.get("rule_stats"), dict) else {}
    live_rules = live_p90.get("rule_stats", {}) if isinstance(live_p90.get("rule_stats"), dict) else {}

    sync = h95_rules.get("sync_build_volup_dirdom", {})
    if isinstance(sync, dict):
        add_finding(
            "pre5 volume build + directional dominance",
            "historical option-lane p95",
            sync.get("lift"),
            sync.get("signals"),
        )

    rv95 = h95_rules.get("high_pre5_rv_q90", {})
    rv97 = h97_rules.get("high_pre5_rv_q90", {})
    if isinstance(rv95, dict) and isinstance(rv97, dict):
        add_finding(
            "high pre5 realized-volatility regime",
            "historical option-lane p95+p97",
            min(float(rv95.get("lift") or 0.0), float(rv97.get("lift") or 0.0)),
            min(int(rv95.get("signals") or 0), int(rv97.get("signals") or 0)),
        )

    tiny = h95_rules.get("tiny_range_high_volume", {})
    if isinstance(tiny, dict):
        add_finding(
            "tiny-range + high-volume trigger",
            "historical option-lane p95",
            tiny.get("lift"),
            tiny.get("signals"),
        )

    live_rv = live_rules.get("high_pre5_und_rv_q90", {})
    if isinstance(live_rv, dict):
        add_finding(
            "underlying pre5 RV high (live snapshot lane)",
            "live-snapshot underlying lane p90",
            live_rv.get("lift"),
            live_rv.get("signals"),
        )

    finding_rows = sorted(finding_rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    return {
        "findings_ranked": finding_rows,
        "notes": [
            "Historical lane is broad (hybrid 1m contracts) but uses option basket move as target.",
            "Direct stock (underlying) lane exists only in live-snapshot 1m and has shorter window.",
            "Pattern considered stable only when lift>1 with non-trivial signals.",
        ],
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock 1m Big-Move Precursor Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Symbols: `{', '.join(report.get('symbols', []))}`")
    lines.append("")

    cov = report.get("coverage", {})
    lines.append("## Coverage")
    lines.append(f"- Historical option lane rows: `{cov.get('historical_rows')}`")
    lines.append(f"- Historical option lane days: `{cov.get('historical_days')}`")
    lines.append(f"- Live snapshot underlying lane rows: `{cov.get('live_rows')}`")
    lines.append(f"- Live snapshot underlying lane days: `{cov.get('live_days')}`")
    lines.append("")

    lines.append("## Historical Lane (Option Basket, 8 Stocks)")
    for key in ("p90", "p95", "p97"):
        st = ((report.get("historical_lane") or {}).get("event_studies") or {}).get(key)
        if not isinstance(st, dict):
            continue
        lines.append(f"### {key.upper()}")
        lines.append(f"- Sample rows: `{st.get('sample_rows')}`")
        lines.append(f"- Baseline event rate: `{st.get('baseline_event_rate')}`")
        top = st.get("top_robust_signatures") or []
        if isinstance(top, list) and top:
            lines.append("- Top robust signatures:")
            for row in top[:5]:
                lines.append(
                    f"  - `{row.get('feature')}` {row.get('tail')} q{row.get('quantile')}: "
                    f"lift `{row.get('lift')}`, signals `{row.get('signals')}`, symbols `{row.get('symbols_hit')}`"
                )
        rules = st.get("rule_stats") or {}
        if isinstance(rules, dict):
            for nm in ["high_pre5_rv_q90", "high_pre5_range_q90", "pre5_vol_up_count_ge_4", "tiny_range_high_volume"]:
                rr = rules.get(nm)
                if isinstance(rr, dict):
                    lines.append(
                        f"- Rule `{nm}`: lift `{rr.get('lift')}`, signals `{rr.get('signals')}`, symbols `{rr.get('symbols_hit')}`"
                    )
        tr = st.get("temporal_rule_consistency") or {}
        if isinstance(tr, dict):
            for nm in ["high_pre5_rv_q90", "tiny_range_high_volume", "vol_jump_gt_1p6"]:
                rr = tr.get(nm)
                if not isinstance(rr, dict):
                    continue
                f70 = rr.get("first_70pct_days") if isinstance(rr.get("first_70pct_days"), dict) else {}
                l30 = rr.get("last_30pct_days") if isinstance(rr.get("last_30pct_days"), dict) else {}
                lines.append(
                    f"- Temporal `{nm}`: first70 lift `{f70.get('lift')}` vs last30 lift `{l30.get('lift')}`"
                )
        lines.append("")

    live = report.get("live_underlying_lane", {})
    lines.append("## Live Snapshot Underlying Lane")
    lines.append(f"- Sample rows: `{live.get('sample_rows')}`")
    lines.append(f"- Baseline event rate: `{live.get('baseline_event_rate')}`")
    lr = live.get("rule_stats") or {}
    if isinstance(lr, dict):
        for nm in ["high_pre5_und_rv_q90", "high_pre5_und_absret_q90", "samples_jump_gt_1p4", "high_option_ltp_sd_q90"]:
            rr = lr.get(nm)
            if isinstance(rr, dict):
                lines.append(f"- Rule `{nm}`: lift `{rr.get('lift')}`, signals `{rr.get('signals')}`")
    lines.append("")

    lines.append("## Consolidated Findings")
    cons = report.get("consolidated_findings", {})
    rows = cons.get("findings_ranked") if isinstance(cons, dict) else []
    if isinstance(rows, list):
        for r in rows:
            lines.append(
                f"- `{r.get('pattern')}` -> status `{r.get('status')}`, lift `{r.get('lift')}`, "
                f"signals `{r.get('signals')}`, evidence `{r.get('evidence')}`"
            )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    intraday_table = intraday_research_table()
    with duckdb.connect(DB_PATH, read_only=True) as con:
        hist_raw = _load_historical_option_lane(con, intraday_table)
        hist_feat = _build_historical_features(hist_raw) if not hist_raw.empty else pd.DataFrame()
        live_raw = _load_live_snapshot_lane(con)
        live_feat = _build_live_features(live_raw) if not live_raw.empty else pd.DataFrame()

    hist_studies = {}
    if not hist_feat.empty:
        for q in (0.90, 0.95, 0.97):
            hist_studies[f"p{int(q * 100)}"] = _study_historical_lane(hist_feat, q=q)

    live_study = _study_live_lane(live_feat, q=0.90) if not live_feat.empty else {"sample_rows": 0}
    prior = _prior_research_recap()
    consolidated = _consolidated_findings(
        hist_studies.get("p95", {}) if isinstance(hist_studies, dict) else {},
        hist_studies.get("p97", {}) if isinstance(hist_studies, dict) else {},
        live_study,
    )

    report = {
        "generated_at": datetime.now().isoformat(),
        "symbols": SYMBOLS,
        "data_sources": {
            "duckdb": str(DB_PATH),
            "intraday_table": intraday_table,
            "hybrid_sources": HYBRID_SOURCES,
            "live_snapshot_glob": SNAP_GLOB,
        },
        "coverage": {
            "historical_rows": int(len(hist_feat)) if not hist_feat.empty else 0,
            "historical_days": int(hist_feat["trade_date"].nunique()) if not hist_feat.empty else 0,
            "historical_period_start": str(hist_feat["trade_date"].min()) if not hist_feat.empty else None,
            "historical_period_end": str(hist_feat["trade_date"].max()) if not hist_feat.empty else None,
            "live_rows": int(len(live_feat)) if not live_feat.empty else 0,
            "live_days": int(live_feat["trade_date"].nunique()) if not live_feat.empty else 0,
            "live_period_start": str(live_feat["trade_date"].min()) if not live_feat.empty else None,
            "live_period_end": str(live_feat["trade_date"].max()) if not live_feat.empty else None,
        },
        "prior_research_recap": prior,
        "historical_lane": {
            "lane": "hybrid_1m_option_contract_aggregate",
            "event_studies": hist_studies,
        },
        "live_underlying_lane": live_study,
        "consolidated_findings": consolidated,
        "notes": [
            "Historical lane targets option basket movement because underlying_price is null in current 8-stock hybrid historical rows.",
            "Live snapshot lane directly targets underlying movement but has shorter and uneven date coverage.",
            "Use this as research evidence, not direct production gate replacement.",
        ],
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"sandbox_stocks_1m_bigmove_precursor_research_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_stocks_1m_bigmove_precursor_research_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_stocks_1m_bigmove_precursor_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_stocks_1m_bigmove_precursor_research_latest.md"

    out_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "historical_rows": report["coverage"]["historical_rows"],
                "live_rows": report["coverage"]["live_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
