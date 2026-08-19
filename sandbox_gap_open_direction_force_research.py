#!/usr/bin/env python3
"""
Deep research: gap-up / gap-down opening signatures for direction + force.

Question answered:
- Gap day start par kaunse patterns se continuation vs fade ka edge milta hai?
- Kitni force se move ja sakta hai (directional excursion) iske early markers kaunse hain?

Data:
- Spot: NIFTY 50 EQ (15s->1m aggregate) from OhlcData parquet.
- Options/Futures flow: NIFTY CE/PE/FUT from OhlcData parquet.

Outputs:
- logs/sandbox_gap_open_direction_force_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_gap_open_direction_force_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_gap_open_direction_force_research_latest.json
- logs/sandbox_gap_open_direction_force_research_latest.md
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")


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
    xs = x[m]
    ys = y[m]
    if float(xs.std(ddof=0)) == 0.0 or float(ys.std(ddof=0)) == 0.0:
        return None
    return float(xs.corr(ys))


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
    df["hhmm"] = df["minute_ts"].dt.strftime("%H:%M")
    return df


def _load_opt_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            Type,
            CAST(Volume AS DOUBLE) AS vol,
            CAST(OI AS DOUBLE) AS oi
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE', 'FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        SUM(CASE WHEN Type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type='FUT' THEN COALESCE(vol, 0) ELSE 0 END) AS fut_vol,
        SUM(CASE WHEN Type='CE' THEN COALESCE(oi, 0) ELSE 0 END) AS ce_oi,
        SUM(CASE WHEN Type='PE' THEN COALESCE(oi, 0) ELSE 0 END) AS pe_oi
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


def _val_at(g: pd.DataFrame, hhmm: str, col: str) -> Optional[float]:
    s = g.loc[g["hhmm"] == hhmm, col]
    if s.empty:
        return None
    return float(s.iloc[-1])


def _safe_pos(v: float) -> float:
    if v is None:
        return 0.0
    if np.isnan(v) or np.isinf(v):
        return 0.0
    return max(0.0, float(v))


def _build_day_panel(spot: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    if spot.empty or opt.empty:
        return pd.DataFrame()

    merged = spot.merge(opt, on=["trade_date", "minute_ts"], how="inner").sort_values(["trade_date", "minute_ts"])
    if merged.empty:
        return pd.DataFrame()
    merged["hhmm"] = merged["minute_ts"].dt.strftime("%H:%M")
    merged = merged[(merged["hhmm"] >= "09:15") & (merged["hhmm"] <= "15:29")].copy()
    if merged.empty:
        return pd.DataFrame()

    # Spot daily anchors for previous day context.
    anchors: List[Dict[str, Any]] = []
    for d, g in spot.groupby("trade_date", sort=True):
        g = g[(g["hhmm"] >= "09:15") & (g["hhmm"] <= "15:29")].sort_values("minute_ts")
        if g.empty:
            continue
        open_915 = _val_at(g, "09:15", "open")
        close_1529 = _val_at(g, "15:29", "close")
        if open_915 is None or close_1529 is None:
            continue
        anchors.append(
            {
                "trade_date": d,
                "open_915": float(open_915),
                "close_1529": float(close_1529),
                "day_high": float(g["high"].max()),
                "day_low": float(g["low"].min()),
            }
        )
    adf = pd.DataFrame(anchors).sort_values("trade_date").reset_index(drop=True)
    if adf.empty:
        return pd.DataFrame()

    adf["prev_close_1529"] = adf["close_1529"].shift(1)
    adf["prev_open_915"] = adf["open_915"].shift(1)
    adf["prev_day_high"] = adf["day_high"].shift(1)
    adf["prev_day_low"] = adf["day_low"].shift(1)

    rows: List[Dict[str, Any]] = []
    for r in adf.itertuples(index=False):
        if pd.isna(r.prev_close_1529):
            continue
        d = r.trade_date
        g = merged[merged["trade_date"] == d].sort_values("minute_ts").copy()
        if g.empty:
            continue

        # Option flow is treated as cumulative-like; transform to positive incremental flow.
        g["ce_flow"] = g["ce_vol"].diff().fillna(g["ce_vol"]).clip(lower=0.0)
        g["pe_flow"] = g["pe_vol"].diff().fillna(g["pe_vol"]).clip(lower=0.0)
        g["fut_flow"] = g["fut_vol"].diff().fillna(g["fut_vol"]).clip(lower=0.0)
        g["opt_flow"] = g["ce_flow"] + g["pe_flow"] + g["fut_flow"]

        w5 = g[(g["hhmm"] >= "09:15") & (g["hhmm"] <= "09:19")]
        w15 = g[(g["hhmm"] >= "09:15") & (g["hhmm"] <= "09:29")]
        if w5.empty or w15.empty:
            continue

        open_915 = float(r.open_915)
        prev_close = float(r.prev_close_1529)
        close_0915 = _val_at(g, "09:15", "close")
        close_0919 = _val_at(g, "09:19", "close")
        close_0929 = _val_at(g, "09:29", "close")
        close_0930 = _val_at(g, "09:30", "close")
        close_1030 = _val_at(g, "10:30", "close")
        close_1230 = _val_at(g, "12:30", "close")
        close_1529 = _val_at(g, "15:29", "close")
        if close_0915 is None or close_0919 is None or close_0929 is None or close_1529 is None:
            continue

        gap_pct = ((open_915 / prev_close) - 1.0) * 100.0 if prev_close > 0 else np.nan
        gap_dir = float(np.sign(gap_pct))
        gap_abs = abs(float(gap_pct)) if pd.notna(gap_pct) else np.nan

        first5_high = float(w5["high"].max())
        first5_low = float(w5["low"].min())
        first15_high = float(w15["high"].max())
        first15_low = float(w15["low"].min())

        first1_ret_pct = ((close_0915 / open_915) - 1.0) * 100.0 if open_915 > 0 else np.nan
        first5_ret_pct = ((close_0919 / open_915) - 1.0) * 100.0 if open_915 > 0 else np.nan
        first15_ret_pct = ((close_0929 / open_915) - 1.0) * 100.0 if open_915 > 0 else np.nan
        first5_range_pct = ((first5_high - first5_low) / open_915) * 100.0 if open_915 > 0 else np.nan
        first15_range_pct = ((first15_high - first15_low) / open_915) * 100.0 if open_915 > 0 else np.nan

        body15_pct = (abs(close_0929 - open_915) / open_915) * 100.0 if open_915 > 0 else np.nan
        body_to_range_15 = body15_pct / (first15_range_pct + 1e-9)
        close_loc_15 = (close_0929 - first15_low) / ((first15_high - first15_low) + 1e-9)
        upper_wick_share_15 = (first15_high - max(open_915, close_0929)) / ((first15_high - first15_low) + 1e-9)
        lower_wick_share_15 = (min(open_915, close_0929) - first15_low) / ((first15_high - first15_low) + 1e-9)

        gap_points = abs(open_915 - prev_close)
        if gap_dir > 0:
            fill_pts = max(0.0, open_915 - first15_low)
            ext_pts = max(0.0, first15_high - open_915)
            directional_close_strength_15 = close_loc_15
            rejection_wick_share_15 = upper_wick_share_15
            trend_wick_share_15 = lower_wick_share_15
            dir_excursion_pct = ((float(r.day_high) - open_915) / open_915) * 100.0 if open_915 > 0 else np.nan
            opp_excursion_pct = ((open_915 - float(r.day_low)) / open_915) * 100.0 if open_915 > 0 else np.nan
        elif gap_dir < 0:
            fill_pts = max(0.0, first15_high - open_915)
            ext_pts = max(0.0, open_915 - first15_low)
            directional_close_strength_15 = 1.0 - close_loc_15
            rejection_wick_share_15 = lower_wick_share_15
            trend_wick_share_15 = upper_wick_share_15
            dir_excursion_pct = ((open_915 - float(r.day_low)) / open_915) * 100.0 if open_915 > 0 else np.nan
            opp_excursion_pct = ((float(r.day_high) - open_915) / open_915) * 100.0 if open_915 > 0 else np.nan
        else:
            fill_pts = np.nan
            ext_pts = np.nan
            directional_close_strength_15 = np.nan
            rejection_wick_share_15 = np.nan
            trend_wick_share_15 = np.nan
            dir_excursion_pct = np.nan
            opp_excursion_pct = np.nan

        gap_fill_ratio_15 = fill_pts / (gap_points + 1e-9) if pd.notna(fill_pts) else np.nan
        gap_extension_ratio_15 = ext_pts / (gap_points + 1e-9) if pd.notna(ext_pts) else np.nan

        ce_flow_15 = float(w15["ce_flow"].sum())
        pe_flow_15 = float(w15["pe_flow"].sum())
        fut_flow_15 = float(w15["fut_flow"].sum())
        opt_flow_15 = float(w15["opt_flow"].sum())
        opt_flow_5 = float(w5["opt_flow"].sum())
        spot_vol_15 = float(w15["spot_volume"].sum())
        spot_vol_5 = float(w5["spot_volume"].sum())
        flow_imbalance_15 = (ce_flow_15 - pe_flow_15) / (ce_flow_15 + pe_flow_15 + 1.0)
        flow_align_gap_15 = flow_imbalance_15 * gap_dir
        abs_flow_imbalance_15 = abs(flow_imbalance_15)

        open_close_ret_pct = ((close_1529 / open_915) - 1.0) * 100.0 if open_915 > 0 else np.nan
        ret_0930_close_pct = ((close_1529 / close_0930) - 1.0) * 100.0 if close_0930 and close_0930 > 0 else np.nan
        ret_0930_1030_pct = ((close_1030 / close_0930) - 1.0) * 100.0 if close_0930 and close_1030 and close_0930 > 0 else np.nan
        ret_0930_1230_pct = ((close_1230 / close_0930) - 1.0) * 100.0 if close_0930 and close_1230 and close_0930 > 0 else np.nan
        force_ratio = dir_excursion_pct / (opp_excursion_pct + 1e-9) if pd.notna(dir_excursion_pct) else np.nan

        prev_day_range_pct = (
            ((float(r.prev_day_high) - float(r.prev_day_low)) / float(r.prev_close_1529)) * 100.0
            if float(r.prev_close_1529) > 0
            else np.nan
        )
        prev_day_ret_pct = (
            ((float(r.prev_close_1529) / float(r.prev_open_915)) - 1.0) * 100.0
            if float(r.prev_open_915) > 0
            else np.nan
        )
        gap_vs_prev_range = gap_abs / (prev_day_range_pct + 1e-9) if pd.notna(prev_day_range_pct) else np.nan

        rows.append(
            {
                "trade_date": d,
                "gap_pct": gap_pct,
                "gap_abs_pct": gap_abs,
                "gap_dir": gap_dir,
                "open_915": open_915,
                "prev_close_1529": prev_close,
                "prev_day_range_pct": prev_day_range_pct,
                "prev_day_ret_pct": prev_day_ret_pct,
                "gap_vs_prev_range": gap_vs_prev_range,
                "first1_ret_pct": first1_ret_pct,
                "first5_ret_pct": first5_ret_pct,
                "first15_ret_pct": first15_ret_pct,
                "first1_ret_align_pct": first1_ret_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "first5_ret_align_pct": first5_ret_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "first15_ret_align_pct": first15_ret_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "first5_range_pct": first5_range_pct,
                "first15_range_pct": first15_range_pct,
                "body_to_range_15": body_to_range_15,
                "directional_close_strength_15": directional_close_strength_15,
                "rejection_wick_share_15": rejection_wick_share_15,
                "trend_wick_share_15": trend_wick_share_15,
                "gap_fill_ratio_15": gap_fill_ratio_15,
                "gap_extension_ratio_15": gap_extension_ratio_15,
                "spot_vol_5": spot_vol_5,
                "spot_vol_15": spot_vol_15,
                "ce_flow_15": ce_flow_15,
                "pe_flow_15": pe_flow_15,
                "fut_flow_15": fut_flow_15,
                "opt_flow_5": opt_flow_5,
                "opt_flow_15": opt_flow_15,
                "flow_imbalance_15": flow_imbalance_15,
                "flow_align_gap_15": flow_align_gap_15,
                "abs_flow_imbalance_15": abs_flow_imbalance_15,
                "open_close_ret_pct": open_close_ret_pct,
                "ret_0930_close_pct": ret_0930_close_pct,
                "ret_0930_1030_pct": ret_0930_1030_pct,
                "ret_0930_1230_pct": ret_0930_1230_pct,
                "open_close_align_pct": open_close_ret_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "ret_0930_close_align_pct": ret_0930_close_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "ret_0930_1030_align_pct": ret_0930_1030_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "ret_0930_1230_align_pct": ret_0930_1230_pct * gap_dir if pd.notna(gap_dir) else np.nan,
                "dir_excursion_pct": dir_excursion_pct,
                "opp_excursion_pct": opp_excursion_pct,
                "force_ratio": force_ratio,
            }
        )

    panel = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
    if panel.empty:
        return panel

    for c in ["spot_vol_15", "opt_flow_15", "first15_range_pct", "gap_abs_pct", "abs_flow_imbalance_15"]:
        m20 = panel[c].shift(1).rolling(20, min_periods=8).mean()
        s20 = panel[c].shift(1).rolling(20, min_periods=8).std()
        m5 = panel[c].shift(1).rolling(5, min_periods=3).mean()
        panel[f"{c}_z20"] = (panel[c] - m20) / (s20 + 1e-9)
        panel[f"{c}_jump5"] = panel[c] / (m5 + 1e-9)

    panel["continue_close"] = (panel["open_close_align_pct"] > 0.0).astype(float)
    panel["continue_0930_close"] = (panel["ret_0930_close_align_pct"] > 0.0).astype(float)
    panel["fade_close"] = (panel["open_close_align_pct"] < 0.0).astype(float)
    panel["fade_0930_close"] = (panel["ret_0930_close_align_pct"] < 0.0).astype(float)
    return panel


def _lift(df: pd.DataFrame, mask: pd.Series, event_col: str, score_col: str) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    return {
        "signals": n,
        "days_hit": int(df.loc[m, "trade_date"].nunique()),
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(hit / base) if base > 0 else None,
        "avg_score": _round(df.loc[m, score_col].mean()),
    }


def _threshold_sweep(
    df: pd.DataFrame,
    feature: str,
    event_col: str,
    score_col: str,
    min_signals: int,
    min_days: int,
) -> Dict[str, Any]:
    s = pd.to_numeric(df[feature], errors="coerce")
    rows: List[Dict[str, Any]] = []
    for q in [0.60, 0.70, 0.80, 0.90, 0.95]:
        thr = float(s.quantile(q))
        m = s >= thr
        st = _lift(df, m, event_col=event_col, score_col=score_col)
        st.update({"tail": "high", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)
    for q in [0.40, 0.30, 0.20, 0.10, 0.05]:
        thr = float(s.quantile(q))
        m = s <= thr
        st = _lift(df, m, event_col=event_col, score_col=score_col)
        st.update({"tail": "low", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)

    ranked = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    robust = [
        r
        for r in ranked
        if int(r.get("signals", 0)) >= min_signals
        and int(r.get("days_hit", 0)) >= min_days
        and r.get("lift") is not None
    ]
    return {
        "best_overall": ranked[0] if ranked else None,
        "best_robust": robust[0] if robust else None,
        "top_candidates": ranked[:8],
    }


def _temporal_consistency(
    df: pd.DataFrame,
    event_col: str,
    score_col: str,
    rules: Dict[str, pd.Series],
) -> Dict[str, Any]:
    days = sorted(df["trade_date"].dropna().unique().tolist())
    if not days:
        return {}
    cut = max(1, int(len(days) * 0.70))
    first = set(days[:cut])
    last = set(days[cut:])
    first_df = df[df["trade_date"].isin(first)]
    last_df = df[df["trade_date"].isin(last)]
    out: Dict[str, Any] = {}
    for name, mask in rules.items():
        out[name] = {
            "first_70pct_days": _lift(first_df, mask.loc[first_df.index], event_col, score_col),
            "last_30pct_days": _lift(last_df, mask.loc[last_df.index], event_col, score_col),
        }
    return out


def _top_robust_from_sweeps(sweeps: Dict[str, Any]) -> List[Dict[str, Any]]:
    top: List[Dict[str, Any]] = []
    for c, sw in sweeps.items():
        br = sw.get("best_robust")
        if not isinstance(br, dict):
            continue
        row = {"feature": c}
        row.update(br)
        top.append(row)
    return sorted(top, key=lambda r: float(r.get("lift") or 0.0), reverse=True)[:12]


def _study_segment(panel: pd.DataFrame, mask: pd.Series, label: str) -> Dict[str, Any]:
    base_cols = [
        "gap_abs_pct",
        "gap_vs_prev_range",
        "prev_day_range_pct",
        "prev_day_ret_pct",
        "first1_ret_align_pct",
        "first5_ret_align_pct",
        "first15_ret_align_pct",
        "first5_range_pct",
        "first15_range_pct",
        "body_to_range_15",
        "directional_close_strength_15",
        "rejection_wick_share_15",
        "trend_wick_share_15",
        "gap_fill_ratio_15",
        "gap_extension_ratio_15",
        "spot_vol_15_z20",
        "spot_vol_15_jump5",
        "opt_flow_15_z20",
        "opt_flow_15_jump5",
        "flow_align_gap_15",
        "abs_flow_imbalance_15",
        "abs_flow_imbalance_15_z20",
        "abs_flow_imbalance_15_jump5",
        "gap_abs_pct_z20",
        "gap_abs_pct_jump5",
    ]
    target_cols = [
        "continue_close",
        "continue_0930_close",
        "open_close_align_pct",
        "ret_0930_close_align_pct",
        "dir_excursion_pct",
        "opp_excursion_pct",
        "force_ratio",
    ]
    x = panel.loc[mask].copy()
    x = x.dropna(subset=[c for c in base_cols + target_cols if c in x.columns])
    x = x[(x["gap_dir"] != 0) & (x["gap_abs_pct"] > 0.0)].copy()
    if x.empty:
        return {"label": label, "sample_days": 0}

    force_thr = float(x["dir_excursion_pct"].quantile(0.70))
    x["strong_force"] = (x["dir_excursion_pct"] >= force_thr).astype(float)
    x["trend_day"] = (
        (x["continue_0930_close"] > 0)
        & (x["strong_force"] > 0)
        & (x["force_ratio"] >= 1.20)
    ).astype(float)

    min_signals = max(8, int(len(x) * 0.18))
    min_days = max(8, int(x["trade_date"].nunique() * 0.28))

    sweeps_cont = {
        c: _threshold_sweep(
            x,
            c,
            event_col="continue_0930_close",
            score_col="ret_0930_close_align_pct",
            min_signals=min_signals,
            min_days=min_days,
        )
        for c in base_cols
    }
    sweeps_force = {
        c: _threshold_sweep(
            x,
            c,
            event_col="strong_force",
            score_col="dir_excursion_pct",
            min_signals=min_signals,
            min_days=min_days,
        )
        for c in base_cols
    }

    top_cont = _top_robust_from_sweeps(sweeps_cont)
    top_force = _top_robust_from_sweeps(sweeps_force)

    q_ext70 = float(x["gap_extension_ratio_15"].quantile(0.70))
    q_fill70 = float(x["gap_fill_ratio_15"].quantile(0.70))
    q_flow60 = float(x["flow_align_gap_15"].quantile(0.60))
    q_flow40 = float(x["flow_align_gap_15"].quantile(0.40))
    q_r15_lo = float(x["first15_range_pct"].quantile(0.30))
    q_r15_hi = float(x["first15_range_pct"].quantile(0.70))
    q_ret15_hi = float(x["first15_ret_align_pct"].quantile(0.60))
    q_rej80 = float(x["rejection_wick_share_15"].quantile(0.80))
    q_trend60 = float(x["trend_wick_share_15"].quantile(0.60))

    combo_rules = {
        "drive_plus_aligned_flow": (
            (x["gap_extension_ratio_15"] >= q_ext70)
            & (x["flow_align_gap_15"] >= q_flow60)
            & (x["first15_ret_align_pct"] >= q_ret15_hi)
        ),
        "early_fill_plus_opp_flow": (
            (x["gap_fill_ratio_15"] >= q_fill70)
            & (x["flow_align_gap_15"] <= q_flow40)
        ),
        "narrow_orb_flow_follow": (
            (x["first15_range_pct"] <= q_r15_lo)
            & (x["flow_align_gap_15"] >= q_flow60)
            & (x["trend_wick_share_15"] >= q_trend60)
        ),
        "wide_orb_rejection": (
            (x["first15_range_pct"] >= q_r15_hi)
            & (x["rejection_wick_share_15"] >= q_rej80)
        ),
    }

    combo_stats = {}
    for nm, m in combo_rules.items():
        combo_stats[nm] = {
            "continuation_0930_close": _lift(x, m, "continue_0930_close", "ret_0930_close_align_pct"),
            "strong_force": _lift(x, m, "strong_force", "dir_excursion_pct"),
        }

    temporal = {
        "continuation_0930_close": _temporal_consistency(
            x, event_col="continue_0930_close", score_col="ret_0930_close_align_pct", rules=combo_rules
        ),
        "strong_force": _temporal_consistency(
            x, event_col="strong_force", score_col="dir_excursion_pct", rules=combo_rules
        ),
    }

    corr = {
        c: {
            "cont_0930_close": _round(_safe_corr(x[c], x["continue_0930_close"].astype(float))),
            "strong_force": _round(_safe_corr(x[c], x["strong_force"].astype(float))),
        }
        for c in base_cols
    }

    return {
        "label": label,
        "sample_days": int(len(x)),
        "period_start": str(x["trade_date"].min()),
        "period_end": str(x["trade_date"].max()),
        "gap_abs_pct": {
            "median": _round(x["gap_abs_pct"].median()),
            "q80": _round(x["gap_abs_pct"].quantile(0.80)),
            "q95": _round(x["gap_abs_pct"].quantile(0.95)),
        },
        "baselines": {
            "continue_close_rate": _round(x["continue_close"].mean()),
            "continue_0930_close_rate": _round(x["continue_0930_close"].mean()),
            "strong_force_rate": _round(x["strong_force"].mean()),
            "trend_day_rate": _round(x["trend_day"].mean()),
            "median_ret_0930_close_align_pct": _round(x["ret_0930_close_align_pct"].median()),
            "median_dir_excursion_pct": _round(x["dir_excursion_pct"].median()),
            "median_opp_excursion_pct": _round(x["opp_excursion_pct"].median()),
            "median_force_ratio": _round(x["force_ratio"].median()),
        },
        "force_threshold_q70_pct": _round(force_thr),
        "feature_event_correlation": corr,
        "continuation_parameter_sweeps": sweeps_cont,
        "force_parameter_sweeps": sweeps_force,
        "top_robust_continuation_parameters": top_cont,
        "top_robust_force_parameters": top_force,
        "combo_rule_stats": combo_stats,
        "combo_temporal_consistency": temporal,
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Gap Open Direction + Force Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Sample days: `{report.get('sample_days')}`")
    lines.append(f"- Period: `{report.get('period_start')}` -> `{report.get('period_end')}`")
    gt = report.get("gap_thresholds", {})
    if isinstance(gt, dict):
        lines.append(
            f"- Non-flat gap cutoff: `{gt.get('nonflat_cutoff_pct')}` | strong cutoff: `{gt.get('strong_cutoff_pct')}`"
        )
    lines.append("")

    studies = report.get("segment_studies", {})
    if isinstance(studies, dict):
        for key in sorted(studies.keys()):
            st = studies.get(key)
            if not isinstance(st, dict):
                continue
            lines.append(f"## {key}")
            lines.append(f"- Sample days: `{st.get('sample_days')}`")
            bas = st.get("baselines", {})
            if isinstance(bas, dict):
                lines.append(
                    f"- Baseline continuation(0930->close): `{bas.get('continue_0930_close_rate')}` | "
                    f"strong-force rate: `{bas.get('strong_force_rate')}`"
                )
                lines.append(
                    f"- Median dir/opp excursion %: `{bas.get('median_dir_excursion_pct')}` / "
                    f"`{bas.get('median_opp_excursion_pct')}`"
                )
            topc = st.get("top_robust_continuation_parameters") or []
            if isinstance(topc, list) and topc:
                lines.append("- Top continuation parameters:")
                for r in topc[:5]:
                    lines.append(
                        f"  - `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')}: "
                        f"lift `{r.get('lift')}`, signals `{r.get('signals')}`, days `{r.get('days_hit')}`"
                    )
            topf = st.get("top_robust_force_parameters") or []
            if isinstance(topf, list) and topf:
                lines.append("- Top force parameters:")
                for r in topf[:5]:
                    lines.append(
                        f"  - `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')}: "
                        f"lift `{r.get('lift')}`, signals `{r.get('signals')}`, days `{r.get('days_hit')}`"
                    )
            cs = st.get("combo_rule_stats") or {}
            if isinstance(cs, dict):
                for nm in ["drive_plus_aligned_flow", "early_fill_plus_opp_flow", "narrow_orb_flow_follow", "wide_orb_rejection"]:
                    rr = cs.get(nm)
                    if not isinstance(rr, dict):
                        continue
                    c1 = rr.get("continuation_0930_close") if isinstance(rr.get("continuation_0930_close"), dict) else {}
                    c2 = rr.get("strong_force") if isinstance(rr.get("strong_force"), dict) else {}
                    lines.append(
                        f"- Combo `{nm}`: cont lift `{c1.get('lift')}` (signals `{c1.get('signals')}`), "
                        f"force lift `{c2.get('lift')}`"
                    )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect() as con:
        spot = _load_spot_1m(con)
        opt = _load_opt_1m(con)

    if spot.empty or opt.empty:
        report = {
            "generated_at": datetime.now().isoformat(),
            "sample_days": 0,
            "period_start": None,
            "period_end": None,
            "note": "No NIFTY spot/option data available in OhlcData.",
            "segment_studies": {},
        }
    else:
        panel = _build_day_panel(spot, opt)
        if panel.empty:
            report = {
                "generated_at": datetime.now().isoformat(),
                "sample_days": 0,
                "period_start": None,
                "period_end": None,
                "note": "Gap day panel build produced no rows.",
                "segment_studies": {},
            }
        else:
            gap_abs = pd.to_numeric(panel["gap_abs_pct"], errors="coerce").dropna()
            nonflat_cut = float(max(0.03, gap_abs.quantile(0.50))) if not gap_abs.empty else 0.03
            strong_cut = float(max(nonflat_cut * 1.5, gap_abs.quantile(0.80))) if not gap_abs.empty else 0.08

            segment_studies = {
                "all_nonflat": _study_segment(
                    panel,
                    mask=(panel["gap_abs_pct"] >= nonflat_cut),
                    label="all_nonflat",
                ),
                "gap_up_nonflat": _study_segment(
                    panel,
                    mask=(panel["gap_dir"] > 0) & (panel["gap_abs_pct"] >= nonflat_cut),
                    label="gap_up_nonflat",
                ),
                "gap_down_nonflat": _study_segment(
                    panel,
                    mask=(panel["gap_dir"] < 0) & (panel["gap_abs_pct"] >= nonflat_cut),
                    label="gap_down_nonflat",
                ),
                "gap_up_strong": _study_segment(
                    panel,
                    mask=(panel["gap_dir"] > 0) & (panel["gap_abs_pct"] >= strong_cut),
                    label="gap_up_strong",
                ),
                "gap_down_strong": _study_segment(
                    panel,
                    mask=(panel["gap_dir"] < 0) & (panel["gap_abs_pct"] >= strong_cut),
                    label="gap_down_strong",
                ),
            }

            report = {
                "generated_at": datetime.now().isoformat(),
                "sample_days": int(len(panel)),
                "period_start": str(panel["trade_date"].min()),
                "period_end": str(panel["trade_date"].max()),
                "gap_thresholds": {
                    "nonflat_cutoff_pct": _round(nonflat_cut),
                    "strong_cutoff_pct": _round(strong_cut),
                    "gap_abs_pct_quantiles": {
                        "q25": _round(gap_abs.quantile(0.25)),
                        "q50": _round(gap_abs.quantile(0.50)),
                        "q70": _round(gap_abs.quantile(0.70)),
                        "q80": _round(gap_abs.quantile(0.80)),
                        "q90": _round(gap_abs.quantile(0.90)),
                        "q95": _round(gap_abs.quantile(0.95)),
                    },
                },
                "data_source": {
                    "ohlc_glob": OHLC_GLOB,
                    "spot_name": "NIFTY 50 EQ",
                    "option_name": "NIFTY CE/PE/FUT",
                },
                "segment_studies": segment_studies,
                "notes": [
                    "Continuation event = 09:30->close return aligned with opening gap direction.",
                    "Strong force event = directional excursion >= q70 within each segment.",
                    "Use as additive start-of-day bias score; avoid single hard trigger deployment.",
                ],
            }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_gap_open_direction_force_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_gap_open_direction_force_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_gap_open_direction_force_research_latest.json"
    latest_md = LOG_DIR / "sandbox_gap_open_direction_force_research_latest.md"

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
                "sample_days": report.get("sample_days", 0),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

