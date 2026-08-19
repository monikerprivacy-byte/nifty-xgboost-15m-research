#!/usr/bin/env python3
"""
Deep stock-side multi-timeframe research:
- Trend-ending (exhaustion) signs on 1m and 15m.
- Special candle patterns -> expected move and lag (minutes to move).
- Volume-load to move-size mapping.
- 15m range/trend regime behavior.
- EOD context lifts for next-day 15m trend probability.

Outputs:
- logs/sandbox_stocks_trend_end_candle_volume_deep_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_stocks_trend_end_candle_volume_deep_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_stocks_trend_end_candle_volume_deep_research_latest.json
- logs/sandbox_stocks_trend_end_candle_volume_deep_research_latest.md
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"

ONE_M_PATTERN = r"(^|_)1m($|_)|1minute|api_1m"
FIFTEEN_M_PATTERN = r"(^|_)15m($|_)|15minute|api_15m"
INDEX_SYMBOLS = [
    "NIFTY",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "SENSEX",
    "BANKEX",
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
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_ratio(a: float, b: float) -> float:
    if b == 0 or np.isnan(b):
        return 0.0
    return float(a) / float(b)


def _safe_corr(a: pd.Series, b: pd.Series, min_n: int = 40) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    m = x.notna() & y.notna()
    if int(m.sum()) < min_n:
        return None
    xs = x[m]
    ys = y[m]
    if float(xs.std(ddof=0)) == 0.0 or float(ys.std(ddof=0)) == 0.0:
        return None
    return float(xs.corr(ys))


def _in_clause(values: List[str]) -> str:
    escaped = [v.replace("'", "''") for v in values]
    return ",".join(f"'{v}'" for v in escaped)


def _bucket_expr(bar_minutes: int) -> str:
    if bar_minutes == 1:
        return "date_trunc('minute', ts)"
    return (
        "date_trunc('minute', ts) - "
        f"(EXTRACT(MINUTE FROM ts)::INTEGER % {bar_minutes}) * INTERVAL '1 minute'"
    )


def _load_intraday_panel(
    con: duckdb.DuckDBPyConnection,
    source_pattern: str,
    bar_minutes: int,
) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    idx_sql = _in_clause(INDEX_SYMBOLS)
    q = f"""
    WITH base AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS trade_date,
        upper(symbol) AS symbol,
        upper(option_type) AS option_type,
        source,
        CAST(underlying_price AS DOUBLE) AS underlying_price,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi
      FROM intraday_options_data
      WHERE underlying_price IS NOT NULL
        AND underlying_price > 0
        AND regexp_matches(lower(source), '{source_pattern}')
        AND upper(symbol) NOT IN ({idx_sql})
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


def _load_source_coverage(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    idx_sql = _in_clause(INDEX_SYMBOLS)
    q = f"""
    SELECT
      source,
      count(*) AS rows,
      count(DISTINCT upper(symbol)) AS symbols,
      count(DISTINCT CAST(date AS DATE)) AS days,
      min(CAST(ts AS TIMESTAMP)) AS ts_min,
      max(CAST(ts AS TIMESTAMP)) AS ts_max
    FROM intraday_options_data
    WHERE upper(symbol) NOT IN ({idx_sql})
    GROUP BY 1
    ORDER BY rows DESC
    """
    return con.execute(q).fetchdf()


def _load_eod_daily(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    idx_sql = _in_clause(INDEX_SYMBOLS)
    q = f"""
    SELECT
      CAST(date AS DATE) AS date,
      upper(symbol) AS symbol,
      median(CAST(underlying_price AS DOUBLE)) AS underlying_close,
      sum(CASE WHEN upper(option_type)='CE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS ce_vol,
      sum(CASE WHEN upper(option_type)='PE' THEN COALESCE(CAST(vol AS DOUBLE), 0) ELSE 0 END) AS pe_vol,
      sum(CASE WHEN upper(option_type)='CE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS ce_oi,
      sum(CASE WHEN upper(option_type)='PE' THEN COALESCE(CAST(oi AS DOUBLE), 0) ELSE 0 END) AS pe_oi,
      avg(COALESCE(CAST(minutes_to_expiry AS DOUBLE), 0)) AS avg_minutes_to_expiry,
      count(*) AS contract_rows
    FROM options_data
    WHERE underlying_price IS NOT NULL
      AND underlying_price > 0
      AND upper(symbol) NOT IN ({idx_sql})
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    for c in [
        "underlying_close",
        "ce_vol",
        "pe_vol",
        "ce_oi",
        "pe_oi",
        "avg_minutes_to_expiry",
    ]:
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


def _build_bar_features(
    panel: pd.DataFrame,
    bar_minutes: int,
    max_h: int,
    min_bars_per_day: int,
) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()

    out: List[pd.DataFrame] = []
    for (_, _), g0 in panel.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        if int(len(g)) < min_bars_per_day:
            continue

        ts_hm = g["bar_ts"].dt.strftime("%H:%M")
        g = g[(ts_hm >= "09:20") & (ts_hm <= "15:20")].copy()
        if int(len(g)) < min_bars_per_day:
            continue

        g["ret_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        g["abs_ret_pct"] = g["ret_pct"].abs()
        g["dir"] = np.sign(g["ret_pct"]).astype(float)

        g["range_pct"] = (g["high"] - g["low"]) / (g["open"].abs() + 1e-9) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / (g["open"].abs() + 1e-9) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)
        g["upper_wick_share"] = (
            g["high"] - np.maximum(g["open"], g["close"])
        ) / ((g["high"] - g["low"]) + 1e-9)
        g["lower_wick_share"] = (
            np.minimum(g["open"], g["close"]) - g["low"]
        ) / ((g["high"] - g["low"]) + 1e-9)
        g["directional_close_strength"] = np.where(g["dir"] >= 0, g["close_loc"], 1.0 - g["close_loc"])
        g["rejection_wick_share"] = np.where(g["dir"] >= 0, g["upper_wick_share"], g["lower_wick_share"])
        g["trend_wick_share"] = np.where(g["dir"] >= 0, g["lower_wick_share"], g["upper_wick_share"])

        g["flow_imbalance"] = (g["ce_vol"] - g["pe_vol"]) / (g["ce_vol"] + g["pe_vol"] + 1.0)
        g["abs_flow_imbalance"] = g["flow_imbalance"].abs()
        g["flow_alignment"] = g["flow_imbalance"] * g["dir"]

        g["vol_ma20"] = g["total_vol"].rolling(20, min_periods=10).mean()
        g["vol_sd20"] = g["total_vol"].rolling(20, min_periods=10).std()
        g["vol_z20"] = (g["total_vol"] - g["vol_ma20"]) / (g["vol_sd20"] + 1e-9)
        g["vol_ratio_prev20"] = g["total_vol"] / (g["total_vol"].shift(1).rolling(20, min_periods=8).mean() + 1.0)
        g["vol_decay_1"] = g["total_vol"].shift(-1) / (g["total_vol"] + 1.0)

        g["rv3"] = g["ret_pct"].rolling(3, min_periods=3).std()
        g["rv20"] = g["ret_pct"].rolling(20, min_periods=10).std()
        g["move_z20"] = g["abs_ret_pct"] / (g["rv20"] + 1e-9)
        g["pre5_abs_ret_sum"] = g["abs_ret_pct"].shift(1).rolling(5, min_periods=5).sum()
        g["rv3_drop_1"] = g["rv3"].shift(-1) / (g["rv3"] + 1e-9)

        up = (g["ret_pct"] > 0).astype(float)
        dn = (g["ret_pct"] < 0).astype(float)
        g["pre5_up"] = up.shift(1).rolling(5, min_periods=5).sum()
        g["pre5_dn"] = dn.shift(1).rolling(5, min_periods=5).sum()
        g["pre5_dir_dominance"] = np.maximum(g["pre5_up"], g["pre5_dn"]) / 5.0
        g["pre5_flip_rate"] = (
            (np.sign(g["ret_pct"]).diff().abs() > 0).astype(float).shift(1).rolling(5, min_periods=5).mean()
        )

        for h in range(1, max_h + 1):
            fut = (g["close"].shift(-h) / g["close"] - 1.0) * 100.0
            g[f"future_raw_{h}"] = fut
            g[f"future_abs_{h}"] = fut.abs()
            g[f"future_signed_{h}"] = g["dir"] * fut

        out.append(g)

    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _first_hit_minutes(
    row: pd.Series,
    max_h: int,
    threshold: float,
    bar_minutes: int,
) -> Optional[float]:
    for h in range(1, max_h + 1):
        v = row.get(f"future_abs_{h}")
        if pd.notna(v) and float(v) >= float(threshold):
            return float(h * bar_minutes)
    return None


def _lift_stats(
    df: pd.DataFrame,
    mask: pd.Series,
    event_col: str,
    move_col: str,
) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    return {
        "signals": n,
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(hit / base) if base > 0 else None,
        "avg_future_move_pct": _round(df.loc[m, move_col].mean()),
    }


def _exhaustion_study(
    feats: pd.DataFrame,
    label: str,
    move_q: float,
    h: int,
) -> Dict[str, Any]:
    req = [
        "ret_pct",
        "abs_ret_pct",
        "dir",
        "rejection_wick_share",
        "directional_close_strength",
        "trend_wick_share",
        "body_to_range",
        "range_pct",
        "vol_z20",
        "vol_ratio_prev20",
        "vol_decay_1",
        "flow_alignment",
        "abs_flow_imbalance",
        "move_z20",
        "pre5_abs_ret_sum",
        "rv3_drop_1",
    ] + [f"future_signed_{k}" for k in range(1, h + 1)]
    x = feats.dropna(subset=req).copy()
    if x.empty:
        return {"label": label, "sample_rows": 0}

    move_thr = float(x["abs_ret_pct"].quantile(move_q))
    ev = x[(x["abs_ret_pct"] >= move_thr) & (x["dir"] != 0)].copy()
    if ev.empty:
        return {"label": label, "sample_rows": 0}

    fut_cols = [f"future_signed_{k}" for k in range(1, h + 1)]
    ev["future_worst_h"] = ev[fut_cols].min(axis=1)
    ev["future_best_h"] = ev[fut_cols].max(axis=1)
    ev["future_net_h"] = ev[f"future_signed_{h}"]

    reversal = ev["future_worst_h"] <= (-0.35 * ev["abs_ret_pct"])
    stall = (ev["future_net_h"] <= (0.15 * ev["abs_ret_pct"])) & (ev["future_best_h"] <= (0.25 * ev["abs_ret_pct"]))
    ev["exhaust_any"] = reversal | stall

    base = float(ev["exhaust_any"].mean())
    feat_cols = [
        "rejection_wick_share",
        "directional_close_strength",
        "trend_wick_share",
        "body_to_range",
        "range_pct",
        "vol_z20",
        "vol_ratio_prev20",
        "vol_decay_1",
        "flow_alignment",
        "abs_flow_imbalance",
        "move_z20",
        "pre5_abs_ret_sum",
        "rv3_drop_1",
        "pre5_flip_rate",
        "pre5_dir_dominance",
    ]

    rows: List[Dict[str, Any]] = []
    min_signals = max(30, int(len(ev) * 0.04))
    min_days = max(8, int(ev["date"].nunique() * 0.20))
    for c in feat_cols:
        s = pd.to_numeric(ev[c], errors="coerce")
        if s.dropna().empty:
            continue
        for q in [0.80, 0.90, 0.95]:
            thr = float(s.quantile(q))
            m = s >= thr
            st = _lift_stats(ev, m, "exhaust_any", "future_net_h")
            st["days_hit"] = int(ev.loc[m.fillna(False), "date"].nunique())
            st.update({"feature": c, "tail": "high", "quantile": _round(q, 2), "threshold": _round(thr)})
            rows.append(st)
        for q in [0.20, 0.10, 0.05]:
            thr = float(s.quantile(q))
            m = s <= thr
            st = _lift_stats(ev, m, "exhaust_any", "future_net_h")
            st["days_hit"] = int(ev.loc[m.fillna(False), "date"].nunique())
            st.update({"feature": c, "tail": "low", "quantile": _round(q, 2), "threshold": _round(thr)})
            rows.append(st)

    ranked = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    robust = [
        r
        for r in ranked
        if int(r.get("signals", 0)) >= min_signals
        and int(r.get("days_hit", 0)) >= min_days
        and r.get("lift") is not None
    ]

    q_rej90 = float(ev["rejection_wick_share"].quantile(0.90))
    q_close30 = float(ev["directional_close_strength"].quantile(0.30))
    q_align30 = float(ev["flow_alignment"].quantile(0.30))
    q_movez90 = float(ev["move_z20"].quantile(0.90))
    q_volz80 = float(ev["vol_z20"].quantile(0.80))
    q_b2r30 = float(ev["body_to_range"].quantile(0.30))
    q_rvdrop20 = float(ev["rv3_drop_1"].quantile(0.20))

    combos = {
        "wick_reject_and_weak_close": (ev["rejection_wick_share"] >= q_rej90)
        & (ev["directional_close_strength"] <= q_close30),
        "extreme_move_and_flow_divergence": (ev["move_z20"] >= q_movez90) & (ev["flow_alignment"] <= q_align30),
        "high_volume_small_body": (ev["vol_z20"] >= q_volz80) & (ev["body_to_range"] <= q_b2r30),
        "post_move_rv_drop": (ev["rv3_drop_1"] <= q_rvdrop20) & (ev["future_signed_1"] <= 0.0),
    }
    combo_stats = {k: _lift_stats(ev, m, "exhaust_any", "future_net_h") for k, m in combos.items()}

    corr = {c: _round(_safe_corr(ev[c], ev["exhaust_any"].astype(float))) for c in feat_cols}
    return {
        "label": label,
        "horizon_bars": int(h),
        "move_quantile": _round(move_q, 3),
        "sample_rows": int(len(x)),
        "big_move_rows": int(len(ev)),
        "sample_days": int(ev["date"].nunique()),
        "period_start": str(ev["date"].min()),
        "period_end": str(ev["date"].max()),
        "big_move_threshold_pct": _round(move_thr),
        "baseline_exhaust_rate": _round(base),
        "top_robust_parameters": robust[:12],
        "combo_rule_stats": combo_stats,
        "feature_exhaust_correlation": corr,
        "exhaust_definition": {
            "reversal": "future_worst_h <= -0.35 * current_abs_move",
            "stall": "future_net_h <= 0.15 * current_abs_move AND future_best_h <= 0.25 * current_abs_move",
        },
    }


def _special_candle_study(
    feats: pd.DataFrame,
    label: str,
    h: int,
    max_h: int,
    bar_minutes: int,
) -> Dict[str, Any]:
    req = [
        "dir",
        "range_pct",
        "body_to_range",
        "rejection_wick_share",
        "directional_close_strength",
        "vol_z20",
        "vol_ratio_prev20",
        "pre5_abs_ret_sum",
        f"future_abs_{h}",
        f"future_signed_{h}",
    ]
    x = feats.dropna(subset=req).copy()
    if x.empty:
        return {"label": label, "sample_rows": 0}

    move_thr = float(x[f"future_abs_{h}"].quantile(0.90))
    x["big_move_h"] = x[f"future_abs_{h}"] >= move_thr

    q = {
        "range20": float(x["range_pct"].quantile(0.20)),
        "range30": float(x["range_pct"].quantile(0.30)),
        "range80": float(x["range_pct"].quantile(0.80)),
        "body30": float(x["body_to_range"].quantile(0.30)),
        "body70": float(x["body_to_range"].quantile(0.70)),
        "rej90": float(x["rejection_wick_share"].quantile(0.90)),
        "close35": float(x["directional_close_strength"].quantile(0.35)),
        "volz80": float(x["vol_z20"].quantile(0.80)),
        "volz90": float(x["vol_z20"].quantile(0.90)),
        "vr90": float(x["vol_ratio_prev20"].quantile(0.90)),
        "vr75": float(x["vol_ratio_prev20"].quantile(0.75)),
        "pre5_30": float(x["pre5_abs_ret_sum"].quantile(0.30)),
    }

    patterns = {
        "tiny_body_high_volume": (x["body_to_range"] <= q["body30"])
        & (x["range_pct"] <= q["range30"])
        & ((x["vol_z20"] >= q["volz90"]) | (x["vol_ratio_prev20"] >= q["vr90"])),
        "expansion_breakout": (x["body_to_range"] >= q["body70"])
        & (x["range_pct"] >= q["range80"])
        & (x["vol_ratio_prev20"] >= q["vr75"]),
        "rejection_wick_pattern": (x["rejection_wick_share"] >= q["rej90"])
        & (x["directional_close_strength"] <= q["close35"]),
        "compression_inside_like": (x["range_pct"] <= q["range20"])
        & (x["pre5_abs_ret_sum"] <= q["pre5_30"])
        & (x["vol_z20"] <= q["volz80"]),
    }

    x["first_hit_minutes"] = x.apply(
        lambda r: _first_hit_minutes(r, max_h=max_h, threshold=move_thr, bar_minutes=bar_minutes),
        axis=1,
    )
    base_rate = float(x["big_move_h"].mean())

    out: Dict[str, Any] = {}
    for name, mask in patterns.items():
        m = mask.fillna(False)
        n = int(m.sum())
        if n == 0:
            out[name] = {"signals": 0}
            continue
        s = x.loc[m].copy()
        hit = float(s["big_move_h"].mean())
        lag = pd.to_numeric(s.loc[s["big_move_h"], "first_hit_minutes"], errors="coerce").dropna()
        align = float((s[f"future_signed_{h}"] > 0).mean())
        out[name] = {
            "signals": n,
            "big_move_rate_h": _round(hit),
            "baseline_big_move_rate_h": _round(base_rate),
            "lift_vs_baseline": _round(hit / base_rate) if base_rate > 0 else None,
            "avg_future_abs_move_pct_h": _round(s[f"future_abs_{h}"].mean()),
            "directional_alignment_rate_h": _round(align),
            "median_lag_minutes_to_bigmove": _round(lag.median()) if not lag.empty else None,
            "p75_lag_minutes_to_bigmove": _round(lag.quantile(0.75)) if not lag.empty else None,
        }

    return {
        "label": label,
        "horizon_bars": int(h),
        "sample_rows": int(len(x)),
        "big_move_threshold_pct_h": _round(move_thr),
        "baseline_big_move_rate_h": _round(base_rate),
        "patterns": out,
    }


def _volume_move_ladder(
    feats: pd.DataFrame,
    label: str,
    h: int,
) -> Dict[str, Any]:
    req = ["vol_ratio_prev20", "vol_z20", f"future_abs_{h}"]
    x = feats.dropna(subset=req).copy()
    if x.empty:
        return {"label": label, "sample_rows": 0}

    x["future_abs_h"] = x[f"future_abs_{h}"]
    thr = float(x["future_abs_h"].quantile(0.90))
    x["big_move_h"] = x["future_abs_h"] >= thr
    x["vol_bucket"] = pd.qcut(
        x["vol_ratio_prev20"].rank(method="first"),
        q=5,
        labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"],
    )
    x["flow_bucket"] = pd.qcut(
        x["vol_z20"].rank(method="first"),
        q=5,
        labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"],
    )

    def _bucket_stats(col: str) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for bucket, g in x.groupby(col, observed=True):
            if len(g) < 40:
                continue
            rows.append(
                {
                    "bucket": str(bucket),
                    "rows": int(len(g)),
                    "median_vol_ratio_prev20": _round(g["vol_ratio_prev20"].median()),
                    "median_vol_z20": _round(g["vol_z20"].median()),
                    "avg_future_abs_move_pct_h": _round(g["future_abs_h"].mean()),
                    "p90_future_abs_move_pct_h": _round(g["future_abs_h"].quantile(0.90)),
                    "big_move_rate_h": _round(g["big_move_h"].mean()),
                }
            )
        return rows

    by_vol_ratio = _bucket_stats("vol_bucket")
    by_vol_z20 = _bucket_stats("flow_bucket")
    corr_ratio = _safe_corr(x["vol_ratio_prev20"], x["future_abs_h"], min_n=80)
    corr_z20 = _safe_corr(x["vol_z20"], x["future_abs_h"], min_n=80)
    return {
        "label": label,
        "horizon_bars": int(h),
        "sample_rows": int(len(x)),
        "big_move_threshold_pct_h": _round(thr),
        "corr_vol_ratio_to_future_abs_move": _round(corr_ratio),
        "corr_vol_z20_to_future_abs_move": _round(corr_z20),
        "ladder_by_vol_ratio_prev20": by_vol_ratio,
        "ladder_by_vol_z20": by_vol_z20,
    }


def _day_features(panel: pd.DataFrame, bar_minutes: int, min_bars: int) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    bars_30 = max(1, int(round(30 / bar_minutes)))
    rows: List[Dict[str, Any]] = []
    for (symbol, trade_date), g0 in panel.groupby(["symbol", "date"], sort=True):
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

        day_ret = (close_px / open_px - 1.0) * 100.0
        day_abs = abs(day_ret)
        day_rng = ((high_px - low_px) / open_px) * 100.0
        trend_ratio = day_abs / (day_rng + 1e-9)

        g["ret_pct"] = g["underlying"].pct_change() * 100.0
        ret = g["ret_pct"].dropna()
        if ret.empty:
            continue
        sign = np.sign(ret.to_numpy())
        sign_prev = np.roll(sign, 1)
        flip = ((sign != 0) & (sign_prev != 0) & (sign != sign_prev))
        flip_rate = _safe_ratio(int(flip[1:].sum()) if len(flip) > 1 else 0, max(1, len(ret) - 1))

        first = g.iloc[:bars_30]
        first_open = float(first["underlying"].iloc[0])
        first_close = float(first["underlying"].iloc[-1])
        first_high = float(first["underlying"].max())
        first_low = float(first["underlying"].min())
        early_range = ((first_high - first_low) / first_open) * 100.0 if first_open > 0 else np.nan
        early_ret = (first_close / first_open - 1.0) * 100.0 if first_open > 0 else np.nan
        early_abs = abs(early_ret)

        open_high = first_high
        open_low = first_low
        above = g["underlying"] > open_high
        below = g["underlying"] < open_low
        open_break_count = int(above.sum() + below.sum())

        reentry_after_break = 0
        first_idx: Optional[int] = None
        first_side: Optional[str] = None
        if bool(above.any()):
            i = int(np.where(above.to_numpy())[0][0])
            first_idx = i
            first_side = "up"
        if bool(below.any()):
            j = int(np.where(below.to_numpy())[0][0])
            if first_idx is None or j < first_idx:
                first_idx = j
                first_side = "down"
        if first_idx is not None and first_idx + 1 < n:
            later = g.iloc[first_idx + 1 :]
            if first_side == "up":
                reentry_after_break = int((later["underlying"] <= open_high).any())
            elif first_side == "down":
                reentry_after_break = int((later["underlying"] >= open_low).any())

        rows.append(
            {
                "symbol": symbol,
                "date": trade_date,
                "bars": n,
                "day_return_pct": day_ret,
                "day_abs_return_pct": day_abs,
                "day_range_pct": day_rng,
                "trend_ratio": trend_ratio,
                "flip_rate": flip_rate,
                "early_range_pct": early_range,
                "early_abs_return_pct": early_abs,
                "opening_break_count": open_break_count,
                "reentry_after_first_break": reentry_after_break,
                "early_opt_vol_share": _safe_ratio(float(first["total_vol"].sum()), float(g["total_vol"].sum()) + 1e-9),
            }
        )
    if not rows:
        return pd.DataFrame()

    day = pd.DataFrame(rows)
    q_trend = float(day["trend_ratio"].quantile(0.65))
    q_abs = float(day["day_abs_return_pct"].quantile(0.65))
    q_flip_hi = float(day["flip_rate"].quantile(0.60))
    q_flip_lo = float(day["flip_rate"].quantile(0.40))
    q_trend_low = float(day["trend_ratio"].quantile(0.35))
    q_abs_mid = float(day["day_abs_return_pct"].quantile(0.50))

    is_trend = (day["trend_ratio"] >= q_trend) & (day["day_abs_return_pct"] >= q_abs) & (day["flip_rate"] <= q_flip_lo)
    is_range = (day["trend_ratio"] <= q_trend_low) & (day["flip_rate"] >= q_flip_hi) & (day["day_abs_return_pct"] <= q_abs_mid)
    state = np.where(is_trend, "trend", np.where(is_range, "range", "mixed"))
    day["state"] = state
    day["is_trend"] = (day["state"] == "trend").astype(int)
    day["is_range"] = (day["state"] == "range").astype(int)
    return day


def _regime_delta(day: pd.DataFrame) -> Dict[str, Any]:
    if day.empty:
        return {"sample_rows": 0}
    tr = day[day["state"] == "trend"]
    rg = day[day["state"] == "range"]
    metrics = [
        "day_abs_return_pct",
        "day_range_pct",
        "flip_rate",
        "early_range_pct",
        "early_abs_return_pct",
        "opening_break_count",
        "reentry_after_first_break",
        "early_opt_vol_share",
    ]
    deltas = {}
    if not tr.empty and not rg.empty:
        for c in metrics:
            deltas[c] = _round(float(tr[c].mean()) - float(rg[c].mean()))
    return {
        "rows": int(len(day)),
        "symbols": int(day["symbol"].nunique()),
        "days": int(day["date"].nunique()),
        "state_counts": day["state"].value_counts().to_dict(),
        "trend_vs_range_delta": deltas,
    }


def _eod_nextday_trend_lifts(eod: pd.DataFrame, day15: pd.DataFrame) -> Dict[str, Any]:
    if eod.empty or day15.empty:
        return {"rows": 0}

    d = day15[["symbol", "date", "is_trend"]].copy().sort_values(["symbol", "date"])
    d["next_day_is_trend"] = d.groupby("symbol")["is_trend"].shift(-1)
    x = eod.merge(d[["symbol", "date", "next_day_is_trend"]], on=["symbol", "date"], how="inner")
    x = x.dropna(subset=["next_day_is_trend"]).copy()
    if x.empty:
        return {"rows": 0}
    x["next_day_is_trend"] = x["next_day_is_trend"].astype(int)

    base = float(x["next_day_is_trend"].mean())
    feat_cols = [
        "total_vol",
        "total_oi",
        "vol_ratio_5",
        "oi_ratio_5",
        "pcr_vol",
        "pcr_oi",
        "pcr_vol_shift",
        "pcr_oi_shift",
        "ul_absret_1d",
        "avg_minutes_to_expiry",
    ]
    rows: List[Dict[str, Any]] = []
    min_signals = max(20, int(len(x) * 0.06))
    for c in feat_cols:
        s = pd.to_numeric(x[c], errors="coerce")
        if s.dropna().empty:
            continue
        for tail, q in [("high", 0.70), ("high", 0.80), ("low", 0.30), ("low", 0.20)]:
            thr = float(s.quantile(q))
            if tail == "high":
                m = s >= thr
            else:
                m = s <= thr
            n = int(m.sum())
            if n < min_signals:
                continue
            hit = float(x.loc[m, "next_day_is_trend"].mean())
            rows.append(
                {
                    "feature": c,
                    "tail": tail,
                    "quantile": _round(q, 2),
                    "threshold": _round(thr),
                    "signals": n,
                    "event_rate": _round(hit),
                    "baseline_event_rate": _round(base),
                    "lift": _round(hit / base) if base > 0 else None,
                }
            )
    top = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)[:12]
    return {
        "rows": int(len(x)),
        "symbols": int(x["symbol"].nunique()),
        "days": int(x["date"].nunique()),
        "baseline_nextday_trend_rate": _round(base),
        "top_feature_lifts": top,
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stocks Trend-End Candle-Volume Deep Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {})
    if isinstance(cov, dict):
        one = cov.get("one_m", {})
        fifteen = cov.get("fifteen_m", {})
        eod = cov.get("eod", {})
        lines.append(
            f"- Coverage 1m: rows `{one.get('rows')}`, symbols `{one.get('symbols')}`, days `{one.get('days')}`"
        )
        lines.append(
            f"- Coverage 15m: rows `{fifteen.get('rows')}`, symbols `{fifteen.get('symbols')}`, days `{fifteen.get('days')}`"
        )
        lines.append(
            f"- Coverage EOD: rows `{eod.get('rows')}`, symbols `{eod.get('symbols')}`, days `{eod.get('days')}`"
        )
    lines.append("")

    regime = report.get("regime_15m", {})
    if isinstance(regime, dict):
        lines.append("## 15m Trend vs Range")
        lines.append(f"- State mix: `{regime.get('state_counts')}`")
        lines.append(f"- Trend vs Range delta: `{regime.get('trend_vs_range_delta')}`")
        lines.append("")

    exhaust = report.get("trend_end_signals", {})
    if isinstance(exhaust, dict):
        lines.append("## Trend-End Signs")
        for k in ["one_m_q90_h5", "one_m_q95_h5", "fifteen_m_q90_h3"]:
            st = exhaust.get(k)
            if not isinstance(st, dict):
                continue
            lines.append(f"### {k}")
            lines.append(f"- Baseline exhaust: `{st.get('baseline_exhaust_rate')}`")
            top = st.get("top_robust_parameters") or []
            if isinstance(top, list):
                for r in top[:6]:
                    lines.append(
                        f"- `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')} -> "
                        f"lift `{r.get('lift')}`, signals `{r.get('signals')}`"
                    )
            cs = st.get("combo_rule_stats", {})
            if isinstance(cs, dict):
                for nm, rr in cs.items():
                    if isinstance(rr, dict):
                        lines.append(f"- Combo `{nm}`: lift `{rr.get('lift')}`, signals `{rr.get('signals')}`")
            lines.append("")

    candles = report.get("special_candle_move_lag", {})
    if isinstance(candles, dict):
        lines.append("## Special Candle -> Move Lag")
        for nm in ["one_m", "fifteen_m"]:
            st = candles.get(nm)
            if not isinstance(st, dict):
                continue
            lines.append(f"### {nm}")
            lines.append(f"- Big-move threshold: `{st.get('big_move_threshold_pct_h')}`")
            pats = st.get("patterns", {})
            if isinstance(pats, dict):
                for p, rr in pats.items():
                    if isinstance(rr, dict):
                        lines.append(
                            f"- `{p}`: lift `{rr.get('lift_vs_baseline')}`, "
                            f"median_lag_min `{rr.get('median_lag_minutes_to_bigmove')}`, "
                            f"avg_move `{rr.get('avg_future_abs_move_pct_h')}`"
                        )
            lines.append("")

    ladder = report.get("volume_load_vs_move", {})
    if isinstance(ladder, dict):
        lines.append("## Volume Load -> Move")
        for nm in ["one_m", "fifteen_m"]:
            st = ladder.get(nm)
            if not isinstance(st, dict):
                continue
            lines.append(f"### {nm}")
            lines.append(
                f"- Corr(vol_ratio_prev20, future_abs_move): `{st.get('corr_vol_ratio_to_future_abs_move')}`"
            )
            lines.append(f"- Corr(vol_z20, future_abs_move): `{st.get('corr_vol_z20_to_future_abs_move')}`")
            by = st.get("ladder_by_vol_ratio_prev20") or []
            for r in by:
                lines.append(
                    f"- `{r.get('bucket')}`: median_vol_ratio `{r.get('median_vol_ratio_prev20')}` -> "
                    f"avg_move `{r.get('avg_future_abs_move_pct_h')}`, big_move_rate `{r.get('big_move_rate_h')}`"
                )
            lines.append("")

    eod = report.get("eod_to_nextday_trend_lifts", {})
    if isinstance(eod, dict):
        lines.append("## EOD -> Next-day Trend Lift")
        lines.append(f"- Baseline next-day trend rate: `{eod.get('baseline_nextday_trend_rate')}`")
        top = eod.get("top_feature_lifts") or []
        for r in top[:8]:
            lines.append(
                f"- `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')} "
                f"-> lift `{r.get('lift')}`, threshold `{r.get('threshold')}`"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        src_cov = _load_source_coverage(con)
        p1 = _load_intraday_panel(con, ONE_M_PATTERN, bar_minutes=1)
        p15 = _load_intraday_panel(con, FIFTEEN_M_PATTERN, bar_minutes=15)
        eod = _load_eod_daily(con)

    f1 = _build_bar_features(p1, bar_minutes=1, max_h=12, min_bars_per_day=140)
    f15 = _build_bar_features(p15, bar_minutes=15, max_h=6, min_bars_per_day=18)
    d15 = _day_features(p15, bar_minutes=15, min_bars=18)

    report = {
        "generated_at": datetime.now().isoformat(),
        "data_source": {
            "duckdb_path": str(DB_PATH),
            "one_m_source_pattern": ONE_M_PATTERN,
            "fifteen_m_source_pattern": FIFTEEN_M_PATTERN,
            "excluded_index_symbols": INDEX_SYMBOLS,
        },
        "source_coverage_top": src_cov.head(20).to_dict(orient="records"),
        "coverage": {
            "one_m": {
                "rows": int(len(f1)),
                "symbols": int(f1["symbol"].nunique()) if not f1.empty else 0,
                "days": int(f1["date"].nunique()) if not f1.empty else 0,
            },
            "fifteen_m": {
                "rows": int(len(f15)),
                "symbols": int(f15["symbol"].nunique()) if not f15.empty else 0,
                "days": int(f15["date"].nunique()) if not f15.empty else 0,
            },
            "eod": {
                "rows": int(len(eod)),
                "symbols": int(eod["symbol"].nunique()) if not eod.empty else 0,
                "days": int(eod["date"].nunique()) if not eod.empty else 0,
            },
        },
        "regime_15m": _regime_delta(d15),
        "trend_end_signals": {
            "one_m_q90_h5": _exhaustion_study(f1, label="1m_q90_h5", move_q=0.90, h=5),
            "one_m_q95_h5": _exhaustion_study(f1, label="1m_q95_h5", move_q=0.95, h=5),
            "fifteen_m_q90_h3": _exhaustion_study(f15, label="15m_q90_h3", move_q=0.90, h=3),
        },
        "special_candle_move_lag": {
            "one_m": _special_candle_study(f1, label="1m", h=5, max_h=12, bar_minutes=1),
            "fifteen_m": _special_candle_study(f15, label="15m", h=3, max_h=6, bar_minutes=15),
        },
        "volume_load_vs_move": {
            "one_m": _volume_move_ladder(f1, label="1m", h=5),
            "fifteen_m": _volume_move_ladder(f15, label="15m", h=3),
        },
        "eod_to_nextday_trend_lifts": _eod_nextday_trend_lifts(eod, d15),
        "practical_benefit_map": {
            "one_m": "1m early exhaustion and entry-timing frame: special candle lag + fast flow divergence detect karta hai.",
            "fifteen_m": "15m regime frame: trend vs range clean separation aur continuation vs reentry quality detect hoti hai.",
            "eod": "EOD next-day prior deta hai: volume/OI/PCR/expiry context se trend-probability tilt milta hai.",
            "fusion": "Best workflow: EOD bias -> 15m regime gate -> 1m timing/exit guard.",
        },
        "notes": [
            "This research is stock-side (index symbols excluded).",
            "Trend-end output should be used as de-risk/exit confidence layer, not a single hard block rule.",
        ],
    }
    report = _jsonify(report)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_stocks_trend_end_candle_volume_deep_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_stocks_trend_end_candle_volume_deep_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_stocks_trend_end_candle_volume_deep_research_latest.json"
    latest_md = LOG_DIR / "sandbox_stocks_trend_end_candle_volume_deep_research_latest.md"

    blob = json.dumps(report, indent=2, default=str)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "coverage": report.get("coverage", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
