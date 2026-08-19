#!/usr/bin/env python3
"""
Deep ITM/ATM/OTM multi-timeframe research.

What this run answers:
- ITM / ATM / OTM (including deep ITM/deep OTM) par behavior kaise badalta hai.
- 1m, 15m, EOD mein moneyness-level changes.
- CE/PE split, directional alignment, big-move lift, expiry-regime effects.

Outputs:
- logs/sandbox_itm_atm_otm_multiframe_deep_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_itm_atm_otm_multiframe_deep_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_itm_atm_otm_multiframe_deep_research_latest.json
- logs/sandbox_itm_atm_otm_multiframe_deep_research_latest.md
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
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}

MNY_ATM_BAND_PCT = 0.30
MNY_DEEP_PCT = 1.00
GAP_FLAT_BAND_PCT = 0.20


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


def _bucket_expr(bar_minutes: int) -> str:
    if bar_minutes == 1:
        return "date_trunc('minute', ts)"
    return (
        "date_trunc('minute', ts) - "
        f"(EXTRACT(MINUTE FROM ts)::INTEGER % {bar_minutes}) * INTERVAL '1 minute'"
    )


def _mny_bucket(m: pd.Series) -> pd.Series:
    x = pd.to_numeric(m, errors="coerce")
    out = pd.Series(index=x.index, dtype="object")
    out[(x >= MNY_DEEP_PCT)] = "deep_itm"
    out[(x >= MNY_ATM_BAND_PCT) & (x < MNY_DEEP_PCT)] = "itm"
    out[(x > -MNY_ATM_BAND_PCT) & (x < MNY_ATM_BAND_PCT)] = "atm"
    out[(x <= -MNY_ATM_BAND_PCT) & (x > -MNY_DEEP_PCT)] = "otm"
    out[(x <= -MNY_DEEP_PCT)] = "deep_otm"
    return out


def _expiry_bucket(days_to_expiry: pd.Series) -> pd.Series:
    d = pd.to_numeric(days_to_expiry, errors="coerce")
    out = pd.Series(index=d.index, dtype="object")
    out[(d <= 1)] = "d0_1"
    out[(d >= 2) & (d <= 5)] = "d2_5"
    out[(d >= 6) & (d <= 15)] = "d6_15"
    out[(d >= 16)] = "d16p"
    return out


def _segment(symbol: pd.Series) -> pd.Series:
    s = symbol.astype(str).str.upper()
    return np.where(s.isin(list(INDEX_SYMBOLS)), "index", "stocks")


def _gap_regime(gap_pct: pd.Series) -> pd.Series:
    g = pd.to_numeric(gap_pct, errors="coerce")
    out = pd.Series(index=g.index, dtype="object")
    out[g >= GAP_FLAT_BAND_PCT] = "gap_up"
    out[g <= -GAP_FLAT_BAND_PCT] = "gap_down"
    out[(g > -GAP_FLAT_BAND_PCT) & (g < GAP_FLAT_BAND_PCT)] = "flat_gap"
    return out


def _load_intraday_agg(
    con: duckdb.DuckDBPyConnection,
    pattern: str,
    bar_minutes: int,
) -> pd.DataFrame:
    bucket_sql = _bucket_expr(bar_minutes)
    q = f"""
    WITH base AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS trade_date,
        upper(symbol) AS symbol,
        upper(option_type) AS option_type,
        CAST(expiry_date AS DATE) AS expiry_date,
        CAST(strike AS DOUBLE) AS strike,
        CAST(open AS DOUBLE) AS open,
        CAST(high AS DOUBLE) AS high,
        CAST(low AS DOUBLE) AS low,
        CAST(close AS DOUBLE) AS close,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi,
        CAST(underlying_price AS DOUBLE) AS underlying_price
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
      option_type,
      expiry_date,
      strike,
      {bucket_sql} AS bar_ts,
      arg_min(open, ts) AS open,
      max(high) AS high,
      min(low) AS low,
      arg_max(close, ts) AS close,
      sum(COALESCE(vol, 0)) AS vol,
      avg(COALESCE(oi, 0)) AS oi,
      median(underlying_price) AS underlying,
      count(*) AS source_rows
    FROM base
    GROUP BY 1,2,3,4,5,6
    ORDER BY 1,2,3,4,5,6
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["bar_ts"] = pd.to_datetime(df["bar_ts"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _load_eod_agg(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = """
    SELECT
      CAST(date AS DATE) AS date,
      upper(symbol) AS symbol,
      upper(option_type) AS option_type,
      CAST(expiry_date AS DATE) AS expiry_date,
      CAST(strike AS DOUBLE) AS strike,
      avg(CAST(open AS DOUBLE)) AS open,
      avg(CAST(high AS DOUBLE)) AS high,
      avg(CAST(low AS DOUBLE)) AS low,
      avg(CAST(close AS DOUBLE)) AS close,
      sum(COALESCE(CAST(vol AS DOUBLE), 0)) AS vol,
      avg(COALESCE(CAST(oi AS DOUBLE), 0)) AS oi,
      median(CAST(underlying_price AS DOUBLE)) AS underlying,
      count(*) AS source_rows
    FROM options_data
    WHERE strike IS NOT NULL
      AND option_type IN ('CE', 'PE')
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2,3,4,5
    ORDER BY 1,2,3,4,5
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _add_core_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["segment"] = _segment(x["symbol"])
    x["contract_ret_pct"] = (x["close"] / (x["open"] + 1e-9) - 1.0) * 100.0
    x["range_pct"] = (x["high"] - x["low"]) / (x["open"].abs() + 1e-9) * 100.0
    x["body_pct"] = (x["close"] - x["open"]).abs() / (x["open"].abs() + 1e-9) * 100.0
    x["days_to_expiry"] = (pd.to_datetime(x["expiry_date"]) - pd.to_datetime(x["date"])).dt.days
    x["expiry_bucket"] = _expiry_bucket(x["days_to_expiry"])

    # Signed moneyness (positive => ITM for both CE/PE)
    ce_signed = (x["underlying"] - x["strike"]) / (x["underlying"] + 1e-9) * 100.0
    pe_signed = (x["strike"] - x["underlying"]) / (x["underlying"] + 1e-9) * 100.0
    x["mny_signed_pct"] = np.where(x["option_type"] == "CE", ce_signed, pe_signed)
    x["mny_abs_pct"] = x["mny_signed_pct"].abs()
    x["mny_bucket"] = _mny_bucket(x["mny_signed_pct"])
    return x


def _attach_future_underlying_move_intraday(df: pd.DataFrame, horizon_bars: int) -> pd.DataFrame:
    if df.empty:
        return df
    u = (
        df.groupby(["date", "symbol", "bar_ts"], as_index=False)["underlying"]
        .median()
        .sort_values(["symbol", "date", "bar_ts"])
    )
    out_rows: List[pd.DataFrame] = []
    for (_, _), g0 in u.groupby(["symbol", "date"], sort=True):
        g = g0.sort_values("bar_ts").copy()
        g["future_abs_move_pct"] = ((g["underlying"].shift(-horizon_bars) / g["underlying"]) - 1.0).abs() * 100.0
        g["future_signed_move_pct"] = ((g["underlying"].shift(-horizon_bars) / g["underlying"]) - 1.0) * 100.0
        out_rows.append(g)
    u2 = pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()
    if u2.empty:
        return df.assign(future_abs_move_pct=np.nan, future_signed_move_pct=np.nan, event_big_move=False)
    u2["big_thr_symbol"] = u2.groupby("symbol")["future_abs_move_pct"].transform(lambda s: s.quantile(0.90))
    u2["event_big_move"] = u2["future_abs_move_pct"] >= u2["big_thr_symbol"]
    m = df.merge(
        u2[["date", "symbol", "bar_ts", "future_abs_move_pct", "future_signed_move_pct", "event_big_move"]],
        on=["date", "symbol", "bar_ts"],
        how="left",
    )
    return m


def _attach_future_underlying_move_eod(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    u = (
        df.groupby(["date", "symbol"], as_index=False)["underlying"]
        .median()
        .sort_values(["symbol", "date"])
    )
    out_rows: List[pd.DataFrame] = []
    for symbol, g0 in u.groupby("symbol", sort=True):
        g = g0.sort_values("date").copy()
        g["future_abs_move_pct"] = ((g["underlying"].shift(-1) / g["underlying"]) - 1.0).abs() * 100.0
        g["future_signed_move_pct"] = ((g["underlying"].shift(-1) / g["underlying"]) - 1.0) * 100.0
        out_rows.append(g)
    u2 = pd.concat(out_rows, ignore_index=True) if out_rows else pd.DataFrame()
    if u2.empty:
        return df.assign(future_abs_move_pct=np.nan, future_signed_move_pct=np.nan, event_big_move=False)
    u2["big_thr_symbol"] = u2.groupby("symbol")["future_abs_move_pct"].transform(lambda s: s.quantile(0.90))
    u2["event_big_move"] = u2["future_abs_move_pct"] >= u2["big_thr_symbol"]
    m = df.merge(
        u2[["date", "symbol", "future_abs_move_pct", "future_signed_move_pct", "event_big_move"]],
        on=["date", "symbol"],
        how="left",
    )
    return m


def _build_intraday_gap_map(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build day-level gap map from intraday underlying series.
    gap_pct = (day_open - prev_day_close) / prev_day_close * 100
    """
    if df.empty:
        return pd.DataFrame(columns=["date", "symbol", "gap_pct", "gap_regime"])
    u = (
        df.groupby(["date", "symbol", "bar_ts"], as_index=False)["underlying"]
        .median()
        .sort_values(["symbol", "date", "bar_ts"])
    )
    rows: List[pd.DataFrame] = []
    for symbol, g0 in u.groupby("symbol", sort=True):
        g = g0.sort_values(["date", "bar_ts"]).copy()
        day = g.groupby("date", as_index=False).agg(
            day_open=("underlying", "first"),
            day_close=("underlying", "last"),
        )
        day = day.sort_values("date").copy()
        day["prev_close"] = day["day_close"].shift(1)
        day["gap_pct"] = ((day["day_open"] / (day["prev_close"] + 1e-9)) - 1.0) * 100.0
        day["gap_regime"] = _gap_regime(day["gap_pct"])
        day["symbol"] = symbol
        rows.append(day[["date", "symbol", "gap_pct", "gap_regime"]])
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out


def _attach_gap_context(df: pd.DataFrame, gap_map: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.assign(gap_pct=np.nan, gap_regime=np.nan)
    if gap_map.empty:
        return df.assign(gap_pct=np.nan, gap_regime=np.nan)
    m = df.merge(gap_map[["date", "symbol", "gap_pct", "gap_regime"]], on=["date", "symbol"], how="left")
    return m


def _add_directional_alignment(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    contract_sign = np.sign(pd.to_numeric(x["contract_ret_pct"], errors="coerce").fillna(0.0))
    future_sign = np.sign(pd.to_numeric(x["future_signed_move_pct"], errors="coerce").fillna(0.0))
    # CE: same direction; PE: opposite direction
    expected_sign = np.where(x["option_type"] == "CE", future_sign, -future_sign)
    valid = (contract_sign != 0) & (expected_sign != 0)
    align = np.where(valid, (contract_sign == expected_sign).astype(float), np.nan)
    x["directional_align"] = align
    return x


def _bucket_summary(df: pd.DataFrame, timeframe: str) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0}
    buckets_order = ["deep_itm", "itm", "atm", "otm", "deep_otm"]
    out: Dict[str, Any] = {}
    for seg in ["index", "stocks"]:
        sub = df[df["segment"] == seg].copy()
        if sub.empty:
            out[seg] = {"rows": 0}
            continue
        base_event = float(sub["event_big_move"].mean())
        base_align = float(pd.to_numeric(sub["directional_align"], errors="coerce").dropna().mean())
        rows: List[Dict[str, Any]] = []
        for b in buckets_order:
            g = sub[sub["mny_bucket"] == b].copy()
            if g.empty:
                rows.append({"bucket": b, "rows": 0})
                continue
            event_rate = float(g["event_big_move"].mean())
            align = float(pd.to_numeric(g["directional_align"], errors="coerce").dropna().mean())
            ret_std = float(pd.to_numeric(g["contract_ret_pct"], errors="coerce").std(ddof=0))
            fmove = float(pd.to_numeric(g["future_abs_move_pct"], errors="coerce").mean())
            snr = _safe_ratio(fmove, abs(ret_std) + 1e-9)
            rows.append(
                {
                    "bucket": b,
                    "rows": int(len(g)),
                    "symbols": int(g["symbol"].nunique()),
                    "days": int(g["date"].nunique()),
                    "avg_contract_ret_pct": _round(g["contract_ret_pct"].mean()),
                    "median_contract_ret_pct": _round(g["contract_ret_pct"].median()),
                    "avg_range_pct": _round(g["range_pct"].mean()),
                    "avg_body_pct": _round(g["body_pct"].mean()),
                    "avg_vol": _round(g["vol"].mean()),
                    "avg_oi": _round(g["oi"].mean()),
                    "event_big_move_rate": _round(event_rate),
                    "event_lift_vs_segment_baseline": _round(_safe_ratio(event_rate, base_event)) if base_event > 0 else None,
                    "avg_future_abs_move_pct": _round(fmove),
                    "directional_align_rate": _round(align),
                    "align_delta_vs_segment": _round(align - base_align) if not np.isnan(base_align) else None,
                    "contract_ret_std": _round(ret_std),
                    "signal_to_noise_proxy": _round(snr),
                    "noise_proxy_1_minus_align": _round(1.0 - align) if not np.isnan(align) else None,
                }
            )
        by_bucket = pd.DataFrame(rows)
        # Best picks (with minimum support)
        if timeframe == "1m":
            min_rows = 300
        elif timeframe == "15m":
            min_rows = 1000
        else:
            min_rows = 1000
        robust = by_bucket[by_bucket["rows"] >= min_rows].copy()
        best_event = robust.sort_values("event_lift_vs_segment_baseline", ascending=False).head(1)
        best_align = robust.sort_values("directional_align_rate", ascending=False).head(1)
        best_snr = robust.sort_values("signal_to_noise_proxy", ascending=False).head(1)
        out[seg] = {
            "rows": int(len(sub)),
            "symbols": int(sub["symbol"].nunique()),
            "days": int(sub["date"].nunique()),
            "segment_baseline_event_rate": _round(base_event),
            "segment_baseline_align_rate": _round(base_align),
            "by_mny_bucket": rows,
            "best_bucket_event_lift": (best_event.to_dict(orient="records")[0] if not best_event.empty else None),
            "best_bucket_alignment": (best_align.to_dict(orient="records")[0] if not best_align.empty else None),
            "best_bucket_signal_to_noise": (best_snr.to_dict(orient="records")[0] if not best_snr.empty else None),
        }
    return out


def _option_type_breakdown(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0}
    rows: List[Dict[str, Any]] = []
    for seg in ["index", "stocks"]:
        sub = df[df["segment"] == seg]
        for opt in ["CE", "PE"]:
            g0 = sub[sub["option_type"] == opt]
            for b, g in g0.groupby("mny_bucket", dropna=False):
                if g.empty:
                    continue
                rows.append(
                    {
                        "segment": seg,
                        "option_type": opt,
                        "bucket": str(b),
                        "rows": int(len(g)),
                        "event_big_move_rate": _round(g["event_big_move"].mean()),
                        "directional_align_rate": _round(pd.to_numeric(g["directional_align"], errors="coerce").mean()),
                        "avg_contract_ret_pct": _round(g["contract_ret_pct"].mean()),
                        "avg_future_abs_move_pct": _round(g["future_abs_move_pct"].mean()),
                    }
                )
    return {"rows": rows}


def _expiry_regime_breakdown(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0}
    rows: List[Dict[str, Any]] = []
    for seg in ["index", "stocks"]:
        sub = df[df["segment"] == seg]
        for exb, g0 in sub.groupby("expiry_bucket", dropna=False):
            for b, g in g0.groupby("mny_bucket", dropna=False):
                if g.empty:
                    continue
                rows.append(
                    {
                        "segment": seg,
                        "expiry_bucket": str(exb),
                        "mny_bucket": str(b),
                        "rows": int(len(g)),
                        "event_big_move_rate": _round(g["event_big_move"].mean()),
                        "directional_align_rate": _round(pd.to_numeric(g["directional_align"], errors="coerce").mean()),
                        "avg_vol": _round(g["vol"].mean()),
                    }
                )
    return {"rows": rows}


def _gap_mny_breakdown(df: pd.DataFrame, timeframe: str) -> Dict[str, Any]:
    if df.empty:
        return {"rows": []}
    rows: List[Dict[str, Any]] = []
    for seg in ["index", "stocks"]:
        sub = df[df["segment"] == seg].copy()
        if sub.empty:
            continue
        # Baseline inside each segment+gap regime.
        for gap_regime, g0 in sub.groupby("gap_regime", dropna=False):
            if g0.empty:
                continue
            base_event = float(pd.to_numeric(g0["event_big_move"], errors="coerce").mean())
            base_align = float(pd.to_numeric(g0["directional_align"], errors="coerce").dropna().mean())
            for bucket, g in g0.groupby("mny_bucket", dropna=False):
                if g.empty:
                    continue
                event_rate = float(pd.to_numeric(g["event_big_move"], errors="coerce").mean())
                align = float(pd.to_numeric(g["directional_align"], errors="coerce").dropna().mean())
                # Gap-follow behavior: does future underlying continue in gap direction?
                gap_sign = np.sign(pd.to_numeric(g["gap_pct"], errors="coerce"))
                fut_sign = np.sign(pd.to_numeric(g["future_signed_move_pct"], errors="coerce"))
                valid = (gap_sign != 0) & (fut_sign != 0)
                gap_follow = float((gap_sign[valid] == fut_sign[valid]).mean()) if bool(valid.any()) else np.nan
                rows.append(
                    {
                        "segment": seg,
                        "gap_regime": str(gap_regime),
                        "mny_bucket": str(bucket),
                        "rows": int(len(g)),
                        "symbols": int(g["symbol"].nunique()),
                        "days": int(g["date"].nunique()),
                        "avg_gap_pct": _round(pd.to_numeric(g["gap_pct"], errors="coerce").mean()),
                        "event_big_move_rate": _round(event_rate),
                        "event_lift_vs_gap_baseline": _round(_safe_ratio(event_rate, base_event)) if base_event > 0 else None,
                        "directional_align_rate": _round(align),
                        "align_delta_vs_gap_baseline": _round(align - base_align) if not np.isnan(base_align) else None,
                        "gap_follow_rate": _round(gap_follow),
                        "avg_future_abs_move_pct": _round(pd.to_numeric(g["future_abs_move_pct"], errors="coerce").mean()),
                    }
                )
    if not rows:
        return {"rows": []}
    x = pd.DataFrame(rows)
    if timeframe == "1m":
        min_rows = 150
    elif timeframe == "15m":
        min_rows = 500
    else:
        min_rows = 500
    robust = x[x["rows"] >= min_rows].copy()
    best_rows: List[Dict[str, Any]] = []
    for (seg, gap), g in robust.groupby(["segment", "gap_regime"], sort=True):
        be = g.sort_values("event_lift_vs_gap_baseline", ascending=False).head(1)
        ba = g.sort_values("directional_align_rate", ascending=False).head(1)
        bf = g.sort_values("gap_follow_rate", ascending=False).head(1)
        best_rows.append(
            {
                "segment": seg,
                "gap_regime": gap,
                "best_event_bucket": (be["mny_bucket"].iloc[0] if not be.empty else None),
                "best_event_lift": _round(be["event_lift_vs_gap_baseline"].iloc[0]) if not be.empty else None,
                "best_align_bucket": (ba["mny_bucket"].iloc[0] if not ba.empty else None),
                "best_align_rate": _round(ba["directional_align_rate"].iloc[0]) if not ba.empty else None,
                "best_gap_follow_bucket": (bf["mny_bucket"].iloc[0] if not bf.empty else None),
                "best_gap_follow_rate": _round(bf["gap_follow_rate"].iloc[0]) if not bf.empty else None,
            }
        )
    return {"rows": rows, "best_by_segment_gap": best_rows}


def _cross_timeframe_consistency(report_blocks: Dict[str, Any]) -> Dict[str, Any]:
    # Extract best event-lift bucket per segment/timeframe and see consistency
    rows: List[Dict[str, Any]] = []
    for tf, block in report_blocks.items():
        if not isinstance(block, dict):
            continue
        for seg in ["index", "stocks"]:
            b = block.get("bucket_summary", {}).get(seg, {})
            best = b.get("best_bucket_event_lift") if isinstance(b, dict) else None
            if isinstance(best, dict):
                rows.append(
                    {
                        "timeframe": tf,
                        "segment": seg,
                        "best_bucket_event_lift": best.get("bucket"),
                        "event_lift": best.get("event_lift_vs_segment_baseline"),
                        "rows": best.get("rows"),
                    }
                )
    if not rows:
        return {"rows": []}
    x = pd.DataFrame(rows)
    consistency = []
    for seg, g in x.groupby("segment", sort=True):
        mode_bucket = g["best_bucket_event_lift"].mode()
        consistency.append(
            {
                "segment": seg,
                "timeframes": int(len(g)),
                "most_common_best_bucket": (mode_bucket.iloc[0] if not mode_bucket.empty else None),
                "bucket_counts": g["best_bucket_event_lift"].value_counts().to_dict(),
            }
        )
    return {"rows": rows, "consistency": consistency}


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# ITM/ATM/OTM Multi-timeframe Deep Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {})
    for tf in ["one_m", "fifteen_m", "eod"]:
        c = cov.get(tf, {})
        if isinstance(c, dict):
            lines.append(f"- {tf}: rows `{c.get('rows')}`, symbols `{c.get('symbols')}`, days `{c.get('days')}`")
    lines.append("")

    for tf_key, title in [("one_m", "1m"), ("fifteen_m", "15m"), ("eod", "EOD")]:
        block = report.get("timeframes", {}).get(tf_key, {})
        if not isinstance(block, dict):
            continue
        lines.append(f"## {title}")
        for seg in ["index", "stocks"]:
            b = block.get("bucket_summary", {}).get(seg, {})
            if not isinstance(b, dict):
                continue
            lines.append(f"### {seg}")
            lines.append(
                f"- Baseline event rate `{b.get('segment_baseline_event_rate')}` | baseline align `{b.get('segment_baseline_align_rate')}`"
            )
            best_ev = b.get("best_bucket_event_lift")
            best_al = b.get("best_bucket_alignment")
            best_sn = b.get("best_bucket_signal_to_noise")
            if isinstance(best_ev, dict):
                lines.append(
                    f"- Best event-lift bucket: `{best_ev.get('bucket')}` lift `{best_ev.get('event_lift_vs_segment_baseline')}` rows `{best_ev.get('rows')}`"
                )
            if isinstance(best_al, dict):
                lines.append(
                    f"- Best alignment bucket: `{best_al.get('bucket')}` align `{best_al.get('directional_align_rate')}`"
                )
            if isinstance(best_sn, dict):
                lines.append(
                    f"- Best signal/noise bucket: `{best_sn.get('bucket')}` snr `{best_sn.get('signal_to_noise_proxy')}`"
                )
            rows = b.get("by_mny_bucket") or []
            for r in rows:
                lines.append(
                    f"- `{r.get('bucket')}` rows `{r.get('rows')}` lift `{r.get('event_lift_vs_segment_baseline')}` "
                    f"align `{r.get('directional_align_rate')}` snr `{r.get('signal_to_noise_proxy')}`"
                )
            lines.append("")

        gap = block.get("gap_mny_breakdown", {})
        if isinstance(gap, dict):
            lines.append(f"### {title} Gap Context")
            best = gap.get("best_by_segment_gap") or []
            for r in best:
                lines.append(
                    f"- `{r.get('segment')} | {r.get('gap_regime')}` best_event `{r.get('best_event_bucket')}` "
                    f"(lift `{r.get('best_event_lift')}`), best_align `{r.get('best_align_bucket')}` "
                    f"(rate `{r.get('best_align_rate')}`), best_gap_follow `{r.get('best_gap_follow_bucket')}` "
                    f"(rate `{r.get('best_gap_follow_rate')}`)"
                )
            lines.append("")
    ct = report.get("cross_timeframe_consistency", {})
    if isinstance(ct, dict):
        lines.append("## Cross-timeframe Consistency")
        for r in ct.get("consistency", []) or []:
            lines.append(
                f"- `{r.get('segment')}` most-common best bucket: `{r.get('most_common_best_bucket')}` "
                f"counts `{r.get('bucket_counts')}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        d1_raw = _load_intraday_agg(con, ONE_M_PATTERN, bar_minutes=1)
        d15_raw = _load_intraday_agg(con, FIFTEEN_M_PATTERN, bar_minutes=15)
        de_raw = _load_eod_agg(con)

    d1 = _add_core_features(d1_raw)
    d15 = _add_core_features(d15_raw)
    de = _add_core_features(de_raw)

    gap_map_1m = _build_intraday_gap_map(d1)
    gap_map_15m = _build_intraday_gap_map(d15)

    d1 = _attach_future_underlying_move_intraday(d1, horizon_bars=5)
    d15 = _attach_future_underlying_move_intraday(d15, horizon_bars=2)
    de = _attach_future_underlying_move_eod(de)

    d1 = _attach_gap_context(d1, gap_map_1m)
    d15 = _attach_gap_context(d15, gap_map_15m)
    # EOD open-gap context derived from 15m day open-vs-prev-close map.
    de = _attach_gap_context(de, gap_map_15m)

    d1 = _add_directional_alignment(d1)
    d15 = _add_directional_alignment(d15)
    de = _add_directional_alignment(de)

    tf_blocks = {
        "one_m": {
            "bucket_summary": _bucket_summary(d1, timeframe="1m"),
            "option_type_breakdown": _option_type_breakdown(d1),
            "expiry_regime_breakdown": _expiry_regime_breakdown(d1),
            "gap_mny_breakdown": _gap_mny_breakdown(d1, timeframe="1m"),
            "config": {"horizon_bars": 5},
        },
        "fifteen_m": {
            "bucket_summary": _bucket_summary(d15, timeframe="15m"),
            "option_type_breakdown": _option_type_breakdown(d15),
            "expiry_regime_breakdown": _expiry_regime_breakdown(d15),
            "gap_mny_breakdown": _gap_mny_breakdown(d15, timeframe="15m"),
            "config": {"horizon_bars": 2},
        },
        "eod": {
            "bucket_summary": _bucket_summary(de, timeframe="eod"),
            "option_type_breakdown": _option_type_breakdown(de),
            "expiry_regime_breakdown": _expiry_regime_breakdown(de),
            "gap_mny_breakdown": _gap_mny_breakdown(de, timeframe="eod"),
            "config": {"horizon_days": 1},
        },
    }

    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "Deep ITM/ATM/OTM level changes research across 1m/15m/EOD",
        "mny_thresholds_pct": {
            "atm_band_abs_pct": MNY_ATM_BAND_PCT,
            "deep_abs_pct": MNY_DEEP_PCT,
            "buckets": ["deep_itm", "itm", "atm", "otm", "deep_otm"],
        },
        "gap_thresholds_pct": {
            "flat_band_abs_pct": GAP_FLAT_BAND_PCT,
            "labels": ["gap_up", "flat_gap", "gap_down"],
        },
        "coverage": {
            "one_m": {
                "rows": int(len(d1)),
                "symbols": int(d1["symbol"].nunique()) if not d1.empty else 0,
                "days": int(d1["date"].nunique()) if not d1.empty else 0,
            },
            "fifteen_m": {
                "rows": int(len(d15)),
                "symbols": int(d15["symbol"].nunique()) if not d15.empty else 0,
                "days": int(d15["date"].nunique()) if not d15.empty else 0,
            },
            "eod": {
                "rows": int(len(de)),
                "symbols": int(de["symbol"].nunique()) if not de.empty else 0,
                "days": int(de["date"].nunique()) if not de.empty else 0,
            },
        },
        "timeframes": tf_blocks,
        "cross_timeframe_consistency": _cross_timeframe_consistency(tf_blocks),
        "notes": [
            "Directional alignment is CE/PE aware: CE should align with future underlying sign, PE should inverse-align.",
            "Big move event is symbol-wise q90 future underlying abs move per timeframe.",
            "Gap regime = day open vs previous day close (from intraday underlying map).",
            "Use robust rows filter while acting on buckets.",
        ],
    }
    report = _jsonify(report)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_itm_atm_otm_multiframe_deep_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_itm_atm_otm_multiframe_deep_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_itm_atm_otm_multiframe_deep_research_latest.json"
    latest_md = LOG_DIR / "sandbox_itm_atm_otm_multiframe_deep_research_latest.md"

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
