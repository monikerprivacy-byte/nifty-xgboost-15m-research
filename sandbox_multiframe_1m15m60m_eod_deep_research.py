#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

SYMBOLS = [
    "NIFTY",
    "BANKNIFTY",
    "RELIANCE",
    "HDFCBANK",
    "BHARTIARTL",
    "ICICIBANK",
    "BAJFINANCE",
    "SBIN",
    "AXISBANK",
    "KOTAKBANK",
]

SRC_1M = "dhan_api_1m_180d"
SRC_15M = "dhan_api_15m_180d"
SRC_60M = "dhan_api_60m_180d"


@dataclass
class Coverage:
    source: str
    rows: int
    symbols: int
    days: int
    min_ts: Optional[str]
    max_ts: Optional[str]


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def _to_sign(x: float) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _first_px_between(g: pd.DataFrame, h1: int, m1: int, h2: int, m2: int, first: bool = True) -> Optional[float]:
    hm = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    lo = h1 * 60 + m1
    hi = h2 * 60 + m2
    w = g.loc[(hm >= lo) & (hm <= hi)]
    if w.empty:
        return None
    if first:
        return float(w.iloc[0]["px"])
    return float(w.iloc[-1]["px"])


def _daily_from_1m(df_1m: pd.DataFrame) -> pd.DataFrame:
    if df_1m.empty:
        return pd.DataFrame()
    d = (
        df_1m.sort_values(["symbol", "ts"])
        .groupby(["symbol", "date"], as_index=False)
        .agg(
            day_open=("px", "first"),
            day_close=("px", "last"),
            day_high=("px", "max"),
            day_low=("px", "min"),
            bars=("px", "count"),
            opt_vol=("vol", "sum"),
            opt_oi_last=("oi", "last"),
        )
    )
    d["day_ret_pct"] = (d["day_close"] / d["day_open"] - 1.0) * 100.0
    d["range_pct"] = (d["day_high"] - d["day_low"]) / d["day_open"] * 100.0
    d["trend_ratio"] = np.where(
        (d["day_high"] - d["day_low"]) > 0,
        np.abs(d["day_close"] - d["day_open"]) / (d["day_high"] - d["day_low"]),
        0.0,
    )

    # Direction persistence inside day.
    out_rows: List[Dict[str, object]] = []
    for (sym, dt), g in df_1m.groupby(["symbol", "date"], sort=False):
        g = g.sort_values("ts").copy()
        g["ret1"] = g["px"].pct_change().fillna(0.0)
        day_ret = float((g.iloc[-1]["px"] / g.iloc[0]["px"] - 1.0) * 100.0)
        day_sign = _to_sign(day_ret)
        if day_sign == 0:
            pers = 0.0
        else:
            rsign = g["ret1"].apply(_to_sign)
            nz = rsign[rsign != 0]
            if nz.empty:
                pers = 0.0
            else:
                pers = float((nz == day_sign).mean())

        # Window moves requested repeatedly by user.
        px_0915 = _first_px_between(g, 9, 15, 9, 25, first=True)
        px_1000 = _first_px_between(g, 9, 55, 10, 5, first=False)
        px_1300 = _first_px_between(g, 12, 55, 13, 5, first=True)
        px_1400 = _first_px_between(g, 13, 55, 14, 5, first=False)
        px_1530 = _first_px_between(g, 15, 25, 15, 30, first=False)

        morning_ret = None
        midday_ret = None
        late_ret = None
        if px_0915 and px_1000:
            morning_ret = (px_1000 / px_0915 - 1.0) * 100.0
        if px_1300 and px_1400:
            midday_ret = (px_1400 / px_1300 - 1.0) * 100.0
        if px_1400 and px_1530:
            late_ret = (px_1530 / px_1400 - 1.0) * 100.0

        out_rows.append(
            {
                "symbol": sym,
                "date": dt,
                "day_persistence": pers,
                "morning_ret_pct": morning_ret,
                "midday_ret_pct": midday_ret,
                "late_ret_pct": late_ret,
            }
        )

    extra = pd.DataFrame(out_rows)
    d = d.merge(extra, on=["symbol", "date"], how="left")
    d = d.sort_values(["symbol", "date"]).reset_index(drop=True)
    d["prev_close"] = d.groupby("symbol")["day_close"].shift(1)
    d["gap_pct"] = (d["day_open"] / d["prev_close"] - 1.0) * 100.0
    return d


def _build_15m_ohlc_from_1m(df_1m: pd.DataFrame) -> pd.DataFrame:
    if df_1m.empty:
        return pd.DataFrame()
    rows: List[pd.DataFrame] = []
    for sym, g in df_1m.groupby("symbol", sort=False):
        x = g.sort_values("ts").set_index("ts")[["px", "vol", "oi"]]
        rs = x.resample("15min", label="right", closed="right").agg({"px": ["first", "max", "min", "last"], "vol": "sum", "oi": "last"})
        rs.columns = ["open", "high", "low", "close", "vol", "oi"]
        rs = rs.dropna(subset=["open", "high", "low", "close"]).reset_index()
        rs["symbol"] = sym
        rs["date"] = rs["ts"].dt.date
        rows.append(rs)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    # Keep exchange trading window.
    hm = out["ts"].dt.hour * 60 + out["ts"].dt.minute
    out = out[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 30)].copy()
    out["bar_ret_pct"] = (out["close"] / out["open"] - 1.0) * 100.0
    out["range"] = out["high"] - out["low"]
    out["body"] = (out["close"] - out["open"]).abs()
    out["body_ratio"] = np.where(out["range"] > 0, out["body"] / out["range"], 0.0)
    out["upper_wick_ratio"] = np.where(
        out["range"] > 0,
        (out["high"] - out[["open", "close"]].max(axis=1)) / out["range"],
        0.0,
    )
    out["lower_wick_ratio"] = np.where(
        out["range"] > 0,
        (out[["open", "close"]].min(axis=1) - out["low"]) / out["range"],
        0.0,
    )
    out = out.sort_values(["symbol", "ts"]).reset_index(drop=True)
    out["next2_ret_pct"] = (
        out.groupby("symbol")["close"].shift(-2) / out["close"] - 1.0
    ) * 100.0
    return out


def _build_60m_from_1m(df_1m: pd.DataFrame) -> pd.DataFrame:
    if df_1m.empty:
        return pd.DataFrame()
    rows: List[pd.DataFrame] = []
    for sym, g in df_1m.groupby("symbol", sort=False):
        x = g.sort_values("ts").set_index("ts")[["px", "vol", "oi"]]
        rs = x.resample("60min", label="right", closed="right").agg({"px": "last", "vol": "sum", "oi": "last"})
        rs = rs.dropna(subset=["px"]).reset_index()
        rs["symbol"] = sym
        rs["date"] = rs["ts"].dt.date
        rows.append(rs)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    hm = out["ts"].dt.hour * 60 + out["ts"].dt.minute
    out = out[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 30)].copy()
    return out.sort_values(["symbol", "ts"]).reset_index(drop=True)


def _hourly_direction_signal(df_60: pd.DataFrame, daily: pd.DataFrame) -> Dict[str, float]:
    if df_60.empty or daily.empty:
        return {}
    # 60m source contains one price-point per bar from provider; use bar-to-bar move.
    x = df_60.sort_values(["symbol", "ts"]).copy()
    x["bar_move_pct"] = (x.groupby("symbol")["px"].pct_change()) * 100.0
    day_rows: List[Dict[str, object]] = []
    for (sym, dt), g in x.groupby(["symbol", "date"], sort=False):
        g = g.sort_values("ts")
        if len(g) < 3:
            continue
        p0 = float(g.iloc[0]["px"])
        p2 = float(g.iloc[2]["px"])
        first2_move = (p2 / p0 - 1.0) * 100.0
        day_rows.append({"symbol": sym, "date": dt, "first2h_move_pct": first2_move})
    d60 = pd.DataFrame(day_rows)
    if d60.empty:
        return {}
    m = daily.merge(d60, on=["symbol", "date"], how="inner")
    if m.empty:
        return {}

    m["day_sign"] = m["day_ret_pct"].apply(_to_sign)
    m["h2_sign"] = m["first2h_move_pct"].apply(_to_sign)
    strong = m[m["first2h_move_pct"].abs() >= 0.60].copy()
    if strong.empty:
        return {"sample": 0}
    strong["dir_hit"] = (strong["day_sign"] == strong["h2_sign"]).astype(int)
    strong["trend_day"] = (
        (strong["day_ret_pct"].abs() >= 1.0) & (strong["trend_ratio"] >= 0.50)
    ).astype(int)
    return {
        "sample": int(len(strong)),
        "dir_hit_rate": float(strong["dir_hit"].mean()),
        "trend_day_rate": float(strong["trend_day"].mean()),
        "avg_day_ret_abs_pct": float(strong["day_ret_pct"].abs().mean()),
    }


def _itm_atm_otm_effect(con: duckdb.DuckDBPyConnection) -> Dict[str, float]:
    # Use 1m source to analyze option flow vs next 30m underlying move.
    q = f"""
    WITH base AS (
      SELECT
        ts,
        symbol,
        option_type,
        strike,
        underlying_price,
        COALESCE(vol, 0.0) AS vol
      FROM intraday_options_data
      WHERE source = '{SRC_1M}'
        AND symbol IN ({",".join(["?"] * len(SYMBOLS))})
        AND underlying_price IS NOT NULL
        AND underlying_price > 0
    ),
    tagged AS (
      SELECT
        ts,
        symbol,
        CASE
          WHEN ABS(strike - underlying_price) / underlying_price <= 0.005 THEN 'ATM'
          WHEN option_type = 'CE' AND strike > underlying_price THEN 'OTM'
          WHEN option_type = 'PE' AND strike < underlying_price THEN 'OTM'
          ELSE 'ITM'
        END AS bucket,
        vol
      FROM base
    ),
    agg AS (
      SELECT
        ts,
        symbol,
        SUM(CASE WHEN bucket='OTM' THEN vol ELSE 0 END) AS otm_vol,
        SUM(CASE WHEN bucket='ATM' THEN vol ELSE 0 END) AS atm_vol,
        SUM(CASE WHEN bucket='ITM' THEN vol ELSE 0 END) AS itm_vol,
        SUM(vol) AS total_vol
      FROM tagged
      GROUP BY 1,2
    ),
    px AS (
      SELECT
        ts,
        symbol,
        median(underlying_price) AS px
      FROM intraday_options_data
      WHERE source = '{SRC_1M}'
        AND symbol IN ({",".join(["?"] * len(SYMBOLS))})
        AND underlying_price IS NOT NULL
        AND underlying_price > 0
      GROUP BY 1,2
    )
    SELECT
      a.ts,
      a.symbol,
      a.otm_vol,
      a.atm_vol,
      a.itm_vol,
      a.total_vol,
      p.px
    FROM agg a
    JOIN px p USING (ts, symbol)
    ORDER BY symbol, ts
    """
    params = SYMBOLS + SYMBOLS
    df = con.execute(q, params).df()
    if df.empty:
        return {}

    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    df["next30_abs_ret_pct"] = (
        (df.groupby("symbol")["px"].shift(-30) / df["px"] - 1.0).abs() * 100.0
    )
    df["otm_share"] = np.where(df["total_vol"] > 0, df["otm_vol"] / df["total_vol"], 0.0)
    df = df.dropna(subset=["next30_abs_ret_pct"]).copy()
    if df.empty:
        return {}

    p90 = float(df["otm_share"].quantile(0.90))
    top = df[df["otm_share"] >= p90]
    base = df
    if top.empty:
        return {"sample": int(len(df)), "otm_p90": p90}
    th = 0.60
    return {
        "sample": int(len(df)),
        "otm_p90": p90,
        "top_bucket_sample": int(len(top)),
        "avg_next30_abs_ret_base": float(base["next30_abs_ret_pct"].mean()),
        "avg_next30_abs_ret_top_otm": float(top["next30_abs_ret_pct"].mean()),
        "big_move_rate_base_abs_gt_0_60pct": float((base["next30_abs_ret_pct"] >= th).mean()),
        "big_move_rate_top_otm_abs_gt_0_60pct": float((top["next30_abs_ret_pct"] >= th).mean()),
    }


def _eod_context_alignment(con: duckdb.DuckDBPyConnection, daily: pd.DataFrame) -> Dict[str, float]:
    if daily.empty:
        return {}
    q = f"""
    SELECT
      date,
      symbol,
      median(underlying_price) AS eod_px
    FROM options_data
    WHERE symbol IN ({",".join(["?"] * len(SYMBOLS))})
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2
    ORDER BY symbol, date
    """
    eod = con.execute(q, SYMBOLS).df()
    if eod.empty:
        return {}
    eod["date"] = pd.to_datetime(eod["date"]).dt.date
    eod = eod.sort_values(["symbol", "date"]).reset_index(drop=True)
    eod["ma5"] = eod.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    eod["ma20"] = eod.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    eod["eod_trend_sign"] = np.sign(eod["ma5"] - eod["ma20"]).fillna(0).astype(int)

    m = daily.merge(eod[["date", "symbol", "eod_trend_sign"]], on=["date", "symbol"], how="inner")
    m = m.dropna(subset=["morning_ret_pct"]).copy()
    if m.empty:
        return {}
    m["morning_sign"] = m["morning_ret_pct"].apply(_to_sign)
    m["day_sign"] = m["day_ret_pct"].apply(_to_sign)
    m = m[(m["morning_sign"] != 0) & (m["eod_trend_sign"] != 0)].copy()
    if m.empty:
        return {}

    m["align"] = (m["morning_sign"] == m["eod_trend_sign"]).astype(int)
    m["trend_day"] = (
        (m["day_ret_pct"].abs() >= 1.0) & (m["trend_ratio"] >= 0.50)
    ).astype(int)
    a = m[m["align"] == 1]
    b = m[m["align"] == 0]
    return {
        "sample": int(len(m)),
        "aligned_sample": int(len(a)),
        "misaligned_sample": int(len(b)),
        "trend_day_rate_when_aligned": float(a["trend_day"].mean()) if len(a) else 0.0,
        "trend_day_rate_when_misaligned": float(b["trend_day"].mean()) if len(b) else 0.0,
        "day_dir_hit_when_aligned": float((a["day_sign"] == a["morning_sign"]).mean()) if len(a) else 0.0,
        "day_dir_hit_when_misaligned": float((b["day_sign"] == b["morning_sign"]).mean()) if len(b) else 0.0,
    }


def _load_intraday_underlying(
    con: duckdb.DuckDBPyConnection,
    source: Optional[str],
    table_name: str = "intraday_options_data",
) -> pd.DataFrame:
    if table_name not in {"intraday_options_data", "intraday_options_data_60m"}:
        raise ValueError(f"unsupported table: {table_name}")
    where_source = "AND source = ?" if source else ""
    q = f"""
    SELECT
      ts,
      CAST(ts AS DATE) AS date,
      symbol,
      median(underlying_price) AS px,
      sum(COALESCE(vol, 0.0)) AS vol,
      sum(COALESCE(oi, 0.0)) AS oi
    FROM {table_name}
    WHERE 1=1
      {where_source}
      AND symbol IN ({",".join(["?"] * len(SYMBOLS))})
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2,3
    ORDER BY symbol, ts
    """
    params: List[object] = [source] if source else []
    params.extend(SYMBOLS)
    df = con.execute(q, params).df()
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"])
        df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _coverage_for_df(source: str, df: pd.DataFrame) -> Coverage:
    if df.empty:
        return Coverage(source, 0, 0, 0, None, None)
    return Coverage(
        source=source,
        rows=int(len(df)),
        symbols=int(df["symbol"].nunique()),
        days=int(df["date"].nunique()),
        min_ts=str(df["ts"].min()),
        max_ts=str(df["ts"].max()),
    )


def run() -> Dict[str, object]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        df_1m = _load_intraday_underlying(con, SRC_1M)
        df_15m = _load_intraday_underlying(con, SRC_15M)
        df_60m = _load_intraday_underlying(con, SRC_60M)
        df_60m_source = SRC_60M
        if df_60m.empty:
            df_60m = _load_intraday_underlying(con, None, table_name="intraday_options_data_60m")
            df_60m_source = "intraday_options_data_60m:any_source"
        if df_60m.empty or int(df_60m["symbol"].nunique()) < 5 or int(df_60m["date"].nunique()) < 20:
            derived_60m = _build_60m_from_1m(df_1m)
            if not derived_60m.empty:
                df_60m = derived_60m
                df_60m_source = "derived_from_1m"

        cov = [
            _coverage_for_df(SRC_1M, df_1m),
            _coverage_for_df(SRC_15M, df_15m),
            _coverage_for_df(df_60m_source, df_60m),
        ]

        daily = _daily_from_1m(df_1m)
        out: Dict[str, object] = {
            "generated_at": datetime.now().isoformat(),
            "mode": "multiframe_1m_15m_60m_eod_deep_research",
            "symbols": SYMBOLS,
            "coverage": [c.__dict__ for c in cov],
            "daily_sample_symbol_days": int(len(daily)),
        }

        if daily.empty:
            out["error"] = "No daily sample built from 1m source."
            return out

        daily["trend_day"] = ((daily["day_ret_pct"].abs() >= 1.0) & (daily["trend_ratio"] >= 0.50)).astype(int)
        daily["range_day"] = ((daily["day_ret_pct"].abs() <= 0.45) & (daily["trend_ratio"] <= 0.35)).astype(int)
        daily["day_sign"] = daily["day_ret_pct"].apply(_to_sign)
        daily["morning_sign"] = daily["morning_ret_pct"].fillna(0.0).apply(_to_sign)
        daily["midday_sign"] = daily["midday_ret_pct"].fillna(0.0).apply(_to_sign)
        daily["late_sign"] = daily["late_ret_pct"].fillna(0.0).apply(_to_sign)

        # Core regime stats.
        trend = daily[daily["trend_day"] == 1]
        rng = daily[daily["range_day"] == 1]
        out["regime"] = {
            "trend_day_count": int(len(trend)),
            "range_day_count": int(len(rng)),
            "trend_day_rate": float(trend.shape[0] / max(1, daily.shape[0])),
            "range_day_rate": float(rng.shape[0] / max(1, daily.shape[0])),
            "avg_day_ret_abs_trend": float(trend["day_ret_pct"].abs().mean()) if len(trend) else 0.0,
            "avg_day_ret_abs_range": float(rng["day_ret_pct"].abs().mean()) if len(rng) else 0.0,
            "avg_persistence_trend": float(trend["day_persistence"].mean()) if len(trend) else 0.0,
            "avg_persistence_range": float(rng["day_persistence"].mean()) if len(rng) else 0.0,
        }

        # Gap behavior.
        g = daily.dropna(subset=["gap_pct"]).copy()
        if not g.empty:
            g["gap_abs"] = g["gap_pct"].abs()
            big_gap = g[g["gap_abs"] >= 0.60]
            out["gap"] = {
                "sample": int(len(g)),
                "big_gap_sample_abs_ge_0_60pct": int(len(big_gap)),
                "trend_day_rate_base": float(g["trend_day"].mean()),
                "trend_day_rate_big_gap": float(big_gap["trend_day"].mean()) if len(big_gap) else 0.0,
                "day_sign_follows_gap_sign_rate_big_gap": float((big_gap["day_sign"] == big_gap["gap_pct"].apply(_to_sign)).mean()) if len(big_gap) else 0.0,
            }
        else:
            out["gap"] = {"sample": 0}

        # Time-of-day transfer.
        x = daily.dropna(subset=["morning_ret_pct", "midday_ret_pct", "late_ret_pct"]).copy()
        if not x.empty:
            morning_strong = x[x["morning_ret_pct"].abs() >= 0.35]
            midday_strong = x[x["midday_ret_pct"].abs() >= 0.25]
            out["time_transfer"] = {
                "sample": int(len(x)),
                "morning_to_day_dir_hit": float((x["morning_sign"] == x["day_sign"]).mean()),
                "morning_strong_sample_abs_ge_0_35pct": int(len(morning_strong)),
                "morning_strong_to_trend_day_rate": float(morning_strong["trend_day"].mean()) if len(morning_strong) else 0.0,
                "midday_to_late_dir_hit": float((x["midday_sign"] == x["late_sign"]).mean()),
                "midday_strong_sample_abs_ge_0_25pct": int(len(midday_strong)),
                "midday_strong_to_late_continuation_rate": float((midday_strong["midday_sign"] == midday_strong["late_sign"]).mean()) if len(midday_strong) else 0.0,
            }
        else:
            out["time_transfer"] = {"sample": 0}

        # 15m candle-volume behaviors (built from 1m underlying).
        bars15 = _build_15m_ohlc_from_1m(df_1m)
        if not bars15.empty:
            q_vol = bars15.groupby("symbol")["vol"].transform(lambda s: s.quantile(0.90))
            bars15["high_vol"] = (bars15["vol"] >= q_vol).astype(int)
            bars15["strong_body"] = (bars15["body_ratio"] >= 0.65).astype(int)
            hv = bars15[bars15["high_vol"] == 1]
            hv_strong = bars15[(bars15["high_vol"] == 1) & (bars15["strong_body"] == 1)].copy()
            if not hv_strong.empty:
                hv_strong["bar_sign"] = hv_strong["bar_ret_pct"].apply(_to_sign)
                hv_strong["next_sign"] = hv_strong["next2_ret_pct"].fillna(0.0).apply(_to_sign)
                cont = (hv_strong["bar_sign"] == hv_strong["next_sign"]) & (hv_strong["bar_sign"] != 0)
                cont_rate = float(cont.mean())
            else:
                cont_rate = 0.0

            # Trend-exhaustion signature:
            b = bars15.sort_values(["symbol", "ts"]).copy()
            b["bar_sign"] = b["bar_ret_pct"].apply(_to_sign)
            b["run3_same"] = (
                (b.groupby("symbol")["bar_sign"].shift(2) == b.groupby("symbol")["bar_sign"].shift(1))
                & (b.groupby("symbol")["bar_sign"].shift(1) == b["bar_sign"])
                & (b["bar_sign"] != 0)
            )
            b["vol_decline3"] = (
                (b["vol"] < b.groupby("symbol")["vol"].shift(1))
                & (b.groupby("symbol")["vol"].shift(1) < b.groupby("symbol")["vol"].shift(2))
            )
            ex = b[b["run3_same"] & b["vol_decline3"]].copy()
            if not ex.empty:
                ex["next_sign"] = ex["next2_ret_pct"].fillna(0.0).apply(_to_sign)
                ex["reversal"] = (ex["next_sign"] == -ex["bar_sign"]).astype(int)
                ex_rev = float(ex["reversal"].mean())
            else:
                ex_rev = 0.0

            out["candle_15m"] = {
                "sample": int(len(bars15)),
                "high_vol_sample": int(len(hv)),
                "high_vol_avg_next2_abs_ret": float(hv["next2_ret_pct"].abs().mean()) if len(hv) else 0.0,
                "base_avg_next2_abs_ret": float(bars15["next2_ret_pct"].abs().mean()),
                "high_vol_strong_body_sample": int(len(hv_strong)),
                "high_vol_strong_body_continuation_rate": cont_rate,
                "exhaustion_sample_run3_and_vol_decline": int(len(ex)),
                "exhaustion_reversal_rate_next2": ex_rev,
            }
        else:
            out["candle_15m"] = {"sample": 0}

        out["hourly_60m"] = _hourly_direction_signal(df_60m, daily)
        out["itm_atm_otm"] = _itm_atm_otm_effect(con)
        out["eod_alignment"] = _eod_context_alignment(con, daily)
        return out
    finally:
        con.close()


def _to_md(r: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# Multiframe Deep Research (1m + 15m + 60m + EOD)")
    lines.append("")
    lines.append(f"- Generated: {r.get('generated_at')}")
    lines.append(f"- Daily sample (symbol-days): {r.get('daily_sample_symbol_days')}")
    lines.append("")
    lines.append("## Coverage")
    for c in r.get("coverage", []):
        lines.append(
            f"- {c['source']}: rows={c['rows']}, symbols={c['symbols']}, days={c['days']}, "
            f"min_ts={c['min_ts']}, max_ts={c['max_ts']}"
        )
    lines.append("")

    def sec(name: str, key: str) -> None:
        lines.append(f"## {name}")
        obj = r.get(key, {})
        if not isinstance(obj, dict):
            lines.append(f"- {obj}")
            lines.append("")
            return
        for k, v in obj.items():
            lines.append(f"- {k}: {v}")
        lines.append("")

    sec("Regime", "regime")
    sec("Gap", "gap")
    sec("Time Transfer", "time_transfer")
    sec("15m Candle", "candle_15m")
    sec("60m Signal", "hourly_60m")
    sec("ITM/ATM/OTM", "itm_atm_otm")
    sec("EOD Alignment", "eod_alignment")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    res = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"sandbox_multiframe_1m15m60m_eod_deep_research_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_multiframe_1m15m60m_eod_deep_research_{ts}.md"
    latest_json = LOGS_DIR / "sandbox_multiframe_1m15m60m_eod_deep_research_latest.json"
    latest_md = LOGS_DIR / "sandbox_multiframe_1m15m60m_eod_deep_research_latest.md"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(res), encoding="utf-8")
    latest_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(res), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
