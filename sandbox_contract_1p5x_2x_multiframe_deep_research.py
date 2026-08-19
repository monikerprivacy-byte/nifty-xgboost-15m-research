#!/usr/bin/env python3
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOG_DIR = ROOT / "logs"

SRC = "dhan_api_1m_180d"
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
INDEX_SET = {"NIFTY", "BANKNIFTY"}


@dataclass
class StackSpec:
    name: str
    description: str


STACKS: List[StackSpec] = [
    StackSpec("s1_open_strict", "open_abs>=q70 & open_range>=q70 & open_flip<=q30 & breakout present"),
    StackSpec("s2_open_strict_vol", "s1 + open_vol_ratio>=q70"),
    StackSpec("s3_open_15m_clean", "s2 + 15m align + no early reentry"),
    StackSpec("s4_open_15m_1h_eod_full", "s3 + 1h align + prev-EOD trend align"),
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
    if isinstance(obj, list):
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


def _to_sign(x: float) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def _load_underlying_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    placeholders = ",".join(["?"] * len(SYMBOLS))
    q = f"""
    SELECT
      ts,
      CAST(ts AS DATE) AS d,
      symbol,
      MEDIAN(underlying_price) AS px,
      SUM(COALESCE(vol, 0.0)) AS total_vol,
      SUM(CASE WHEN option_type='CE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS ce_vol,
      SUM(CASE WHEN option_type='PE' THEN COALESCE(vol, 0.0) ELSE 0.0 END) AS pe_vol
    FROM intraday_options_data
    WHERE source = ?
      AND symbol IN ({placeholders})
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2,3
    ORDER BY symbol, ts
    """
    df = con.execute(q, [SRC, *SYMBOLS]).df()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["d"] = pd.to_datetime(df["d"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy()


def _load_contract_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    placeholders = ",".join(["?"] * len(SYMBOLS))
    q = f"""
    SELECT
      ts,
      CAST(ts AS DATE) AS d,
      symbol,
      option_type,
      CAST(strike AS DOUBLE) AS strike,
      CAST(expiry_date AS DATE) AS expiry_date,
      CAST(open AS DOUBLE) AS open,
      CAST(high AS DOUBLE) AS high,
      CAST(low AS DOUBLE) AS low,
      CAST(close AS DOUBLE) AS close,
      CAST(vol AS DOUBLE) AS vol,
      CAST(oi AS DOUBLE) AS oi,
      CAST(underlying_price AS DOUBLE) AS underlying_price
    FROM intraday_options_data
    WHERE source = ?
      AND symbol IN ({placeholders})
      AND option_type IN ('CE', 'PE')
      AND strike IS NOT NULL
      AND expiry_date IS NOT NULL
      AND close IS NOT NULL
      AND close > 0
      AND high IS NOT NULL
      AND low IS NOT NULL
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    ORDER BY symbol, ts, option_type, expiry_date, strike
    """
    df = con.execute(q, [SRC, *SYMBOLS]).df()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["d"] = pd.to_datetime(df["d"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df = df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy()
    return df


def _load_prev_eod_context(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    placeholders = ",".join(["?"] * len(SYMBOLS))
    q = f"""
    SELECT
      CAST(date AS DATE) AS d,
      symbol,
      MEDIAN(CAST(underlying_price AS DOUBLE)) AS eod_px,
      SUM(COALESCE(CAST(vol AS DOUBLE), 0.0)) AS eod_vol
    FROM options_data
    WHERE symbol IN ({placeholders})
      AND underlying_price IS NOT NULL
      AND underlying_price > 0
    GROUP BY 1,2
    ORDER BY symbol, d
    """
    eod = con.execute(q, SYMBOLS).df()
    if eod.empty:
        return eod
    eod["d"] = pd.to_datetime(eod["d"]).dt.date
    eod = eod.sort_values(["symbol", "d"]).reset_index(drop=True)
    eod["ret1_pct"] = eod.groupby("symbol")["eod_px"].pct_change() * 100.0
    eod["absret1"] = eod["ret1_pct"].abs()
    eod["ma5"] = eod.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    eod["ma20"] = eod.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    eod["trend_sign"] = np.sign(eod["ma5"] - eod["ma20"]).fillna(0).astype(int)
    eod["vol_ma5"] = eod.groupby("symbol")["eod_vol"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    eod["vol_ratio"] = eod["eod_vol"] / (eod["vol_ma5"] + 1e-9)
    for c in ["ret1_pct", "absret1", "trend_sign", "vol_ratio"]:
        eod[f"prev_{c}"] = eod.groupby("symbol")[c].shift(1)
    return eod[["d", "symbol", "prev_ret1_pct", "prev_absret1", "prev_trend_sign", "prev_vol_ratio"]].copy()


def _first_px(g: pd.DataFrame, lo: int, hi: int, first: bool = True) -> Optional[float]:
    hm = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    w = g.loc[(hm >= lo) & (hm <= hi)]
    if w.empty:
        return None
    return float(w.iloc[0]["px"] if first else w.iloc[-1]["px"])


def _open_flip_rate(open_w: pd.DataFrame) -> float:
    r = (open_w["px"] / open_w["px"].shift(1) - 1.0).dropna() * 100.0
    s = r.apply(_to_sign)
    nz = s[s != 0]
    if len(nz) <= 1:
        return 1.0
    flips = int((nz.iloc[1:].to_numpy() != nz.iloc[:-1].to_numpy()).sum())
    return _safe_div(flips, len(nz) - 1)


def _build_day_features(panel: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for (sym, day), g in panel.groupby(["symbol", "d"], sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        open_w = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(15, 29))].copy()
        conf_w = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(30, 45))].copy()
        if len(open_w) < 10 or conf_w.empty:
            continue
        p_open = float(open_w.iloc[0]["px"])
        p_929 = float(open_w.iloc[-1]["px"])
        if p_open <= 0 or p_929 <= 0:
            continue

        open_hi = float(open_w["px"].max())
        open_lo = float(open_w["px"].min())
        open_abs = abs((p_929 / p_open - 1.0) * 100.0)
        open_range = ((open_hi - open_lo) / p_open) * 100.0
        flip_rate = _open_flip_rate(open_w)

        open_vol = float(open_w["total_vol"].sum())
        ce = float(open_w["ce_vol"].sum())
        pe = float(open_w["pe_vol"].sum())
        open_imb_abs = abs((ce - pe) / (ce + pe + 1.0))

        break_side = 0
        break_ts: Optional[pd.Timestamp] = None
        break_px: Optional[float] = None
        for _, r in conf_w.iterrows():
            px = float(r["px"])
            if px > open_hi:
                break_side = 1
                break_ts = pd.to_datetime(r["ts"])
                break_px = px
                break
            if px < open_lo:
                break_side = -1
                break_ts = pd.to_datetime(r["ts"])
                break_px = px
                break

        # 15m behavior around open.
        p_945 = _first_px(g, 9 * 60 + 44, 9 * 60 + 46, first=False)
        p_1000 = _first_px(g, 9 * 60 + 59, 10 * 60 + 1, first=False)
        ret_0930_0945 = None
        ret_0945_1000 = None
        post_break_15m_align = None
        if p_945 and p_929:
            ret_0930_0945 = (float(p_945) / float(p_929) - 1.0) * 100.0
        if p_945 and p_1000:
            ret_0945_1000 = (float(p_1000) / float(p_945) - 1.0) * 100.0
        if break_side != 0 and break_px and p_1000:
            post_break_15m_align = int(_to_sign((float(p_1000) / float(break_px) - 1.0) * 100.0) == break_side)

        # Reentry after breakout by 10:15.
        reentry_1015 = None
        if break_side != 0 and break_ts is not None:
            t_end = pd.Timestamp.combine(pd.Timestamp(day), datetime.strptime("10:15", "%H:%M").time())
            later = g.loc[(g["ts"] > break_ts) & (g["ts"] <= t_end)].copy()
            if later.empty:
                reentry_1015 = 0
            elif break_side > 0:
                reentry_1015 = int((later["px"] <= open_hi).any())
            else:
                reentry_1015 = int((later["px"] >= open_lo).any())

        # 1h behavior from open lane.
        p_1030 = _first_px(g, 10 * 60 + 29, 10 * 60 + 31, first=False)
        p_1130 = _first_px(g, 11 * 60 + 29, 11 * 60 + 31, first=False)
        first_hour_ret = None
        second_hour_ret = None
        first2h_ret = None
        first2h_sign = 0
        accel_1h = 0
        if p_929 and p_1030:
            first_hour_ret = (float(p_1030) / float(p_929) - 1.0) * 100.0
        if p_1030 and p_1130:
            second_hour_ret = (float(p_1130) / float(p_1030) - 1.0) * 100.0
        if p_929 and p_1130:
            first2h_ret = (float(p_1130) / float(p_929) - 1.0) * 100.0
            first2h_sign = _to_sign(first2h_ret)
        if first_hour_ret is not None and second_hour_ret is not None:
            s1 = _to_sign(first_hour_ret)
            s2 = _to_sign(second_hour_ret)
            accel_1h = int((s1 != 0) and (s1 == s2) and (abs(second_hour_ret) >= abs(first_hour_ret)))

        rows.append(
            {
                "symbol": sym,
                "d": day,
                "segment": "index" if sym in INDEX_SET else "stocks8",
                "open_abs_pct": open_abs,
                "open_range_pct": open_range,
                "open_flip_rate": flip_rate,
                "open_vol": open_vol,
                "open_imb_abs": open_imb_abs,
                "break_side": int(break_side),
                "break_ts": break_ts,
                "break_px": break_px,
                "break_minute_from_0930": ((break_ts.hour * 60 + break_ts.minute) - (9 * 60 + 30)) if break_ts is not None else None,
                "ret_0930_0945_pct": ret_0930_0945,
                "ret_0945_1000_pct": ret_0945_1000,
                "post_break_15m_align": post_break_15m_align,
                "reentry_1015": reentry_1015,
                "first_hour_ret_pct": first_hour_ret,
                "second_hour_ret_pct": second_hour_ret,
                "first2h_ret_pct": first2h_ret,
                "first2h_sign": first2h_sign,
                "accel_1h": accel_1h,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["symbol", "d"]).reset_index(drop=True)
    out["open_abs_q70"] = out.groupby("symbol")["open_abs_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    out["open_range_q70"] = out.groupby("symbol")["open_range_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    out["open_flip_q30"] = out.groupby("symbol")["open_flip_rate"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.30))
    out["open_vol_med20"] = out.groupby("symbol")["open_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    out["open_vol_ratio20"] = out["open_vol"] / (out["open_vol_med20"] + 1e-9)
    out["open_vol_ratio_q70"] = out.groupby("symbol")["open_vol_ratio20"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    return out


def _build_signal_flags(x: pd.DataFrame) -> pd.DataFrame:
    y = x.copy()
    s1 = (
        (y["break_side"] != 0)
        & (y["open_abs_pct"] >= y["open_abs_q70"])
        & (y["open_range_pct"] >= y["open_range_q70"])
        & (y["open_flip_rate"] <= y["open_flip_q30"])
    )
    s2 = s1 & (y["open_vol_ratio20"] >= y["open_vol_ratio_q70"])
    s3 = s2 & (y["post_break_15m_align"] == 1) & (y["reentry_1015"] == 0)
    s4 = s3 & (y["first2h_sign"] == y["break_side"]) & (y["prev_trend_sign"] == y["break_side"])

    y["s1_open_strict"] = s1.fillna(False)
    y["s2_open_strict_vol"] = s2.fillna(False)
    y["s3_open_15m_clean"] = s3.fillna(False)
    y["s4_open_15m_1h_eod_full"] = s4.fillna(False)
    return y


def _build_atm_selector(contract: pd.DataFrame) -> pd.DataFrame:
    if contract.empty:
        return contract
    x = contract.copy()
    x["mny_abs"] = (x["strike"] - x["underlying_price"]).abs() / (x["underlying_price"] + 1e-9)
    x = x.sort_values(
        ["symbol", "d", "ts", "option_type", "mny_abs", "expiry_date", "vol"],
        ascending=[True, True, True, True, True, True, False],
    )
    x = x.drop_duplicates(subset=["symbol", "d", "ts", "option_type"], keep="first").reset_index(drop=True)
    return x[
        [
            "symbol",
            "d",
            "ts",
            "option_type",
            "strike",
            "expiry_date",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "underlying_price",
        ]
    ].copy()


def _nearest_atm_row(
    atm_side_day: pd.DataFrame,
    entry_ts: pd.Timestamp,
    max_gap_min: int = 2,
) -> Optional[pd.Series]:
    if atm_side_day.empty:
        return None
    z = atm_side_day.copy()
    z["delta_min"] = (z["ts"] - entry_ts).abs().dt.total_seconds() / 60.0
    z = z.sort_values(["delta_min", "ts"]).reset_index(drop=True)
    if z.empty:
        return None
    if float(z.iloc[0]["delta_min"]) > float(max_gap_min):
        return None
    return z.iloc[0]


def _first_touch_contract(
    contract_day: pd.DataFrame,
    entry_ts: pd.Timestamp,
    entry_px: float,
    mult: float,
) -> Tuple[bool, Optional[float], Optional[pd.Timestamp]]:
    if contract_day.empty or entry_px <= 0:
        return False, None, None
    path = contract_day.loc[contract_day["ts"] >= entry_ts].sort_values("ts").copy()
    if path.empty:
        return False, None, None
    thr = float(entry_px) * float(mult)
    hit = path.loc[path["high"] >= thr]
    if hit.empty:
        return False, None, None
    t = pd.to_datetime(hit.iloc[0]["ts"])
    mins = float((t - entry_ts).total_seconds() / 60.0)
    return True, mins, t


def _mae_before(
    contract_day: pd.DataFrame,
    entry_ts: pd.Timestamp,
    entry_px: float,
    until_ts: Optional[pd.Timestamp],
) -> Optional[float]:
    if contract_day.empty or entry_px <= 0:
        return None
    p = contract_day.loc[contract_day["ts"] >= entry_ts].sort_values("ts").copy()
    if p.empty:
        return None
    if until_ts is not None:
        p = p.loc[p["ts"] <= until_ts]
        if p.empty:
            return None
    min_low = float(p["low"].min())
    return ((min_low / entry_px) - 1.0) * 100.0


def _evaluate_stack(
    events: pd.DataFrame,
    atm: pd.DataFrame,
    contract: pd.DataFrame,
    stack_col: str,
) -> Dict[str, Any]:
    ev = events.loc[events[stack_col] == True].copy()
    out: Dict[str, Any] = {
        "signals": int(len(ev)),
        "covered_contract": 0,
        "coverage_rate": 0.0,
        "hit_rate_1p5x": 0.0,
        "hit_rate_2p0x": 0.0,
        "median_minutes_to_1p5x": None,
        "median_minutes_to_2p0x": None,
        "p75_minutes_to_1p5x": None,
        "p75_minutes_to_2p0x": None,
        "mae_before_1p5x_median_pct": None,
        "mae_before_2p0x_median_pct": None,
        "entry_break_minute_median": None,
        "rows": [],
    }
    if ev.empty:
        return out

    rows: List[Dict[str, Any]] = []
    for _, r in ev.iterrows():
        if pd.isna(r.get("break_ts")) or int(r.get("break_side", 0)) == 0:
            continue
        side = "CE" if int(r["break_side"]) > 0 else "PE"
        sym = str(r["symbol"])
        day = r["d"]
        entry_ts = pd.to_datetime(r["break_ts"])

        atm_sd = atm.loc[
            (atm["symbol"] == sym)
            & (atm["d"] == day)
            & (atm["option_type"] == side)
        ].copy()
        atm_row = _nearest_atm_row(atm_sd, entry_ts, max_gap_min=2)
        if atm_row is None:
            continue
        strike = float(atm_row["strike"])
        expiry = atm_row["expiry_date"]
        entry_px = float(atm_row["close"]) if float(atm_row["close"]) > 0 else float(atm_row["open"])
        if entry_px <= 0:
            continue
        cpath = contract.loc[
            (contract["symbol"] == sym)
            & (contract["d"] == day)
            & (contract["option_type"] == side)
            & (contract["strike"] == strike)
            & (contract["expiry_date"] == expiry)
        ].copy()
        cpath = cpath.sort_values("ts")
        if cpath.empty:
            continue

        h15, m15, t15 = _first_touch_contract(cpath, entry_ts, entry_px, 1.5)
        h20, m20, t20 = _first_touch_contract(cpath, entry_ts, entry_px, 2.0)
        mae15 = _mae_before(cpath, entry_ts, entry_px, t15)
        mae20 = _mae_before(cpath, entry_ts, entry_px, t20)
        max_mult = float(cpath.loc[cpath["ts"] >= entry_ts, "high"].max() / entry_px)

        rows.append(
            {
                "symbol": sym,
                "segment": r["segment"],
                "d": day,
                "side": side,
                "entry_ts": entry_ts,
                "entry_px": entry_px,
                "strike": strike,
                "expiry_date": str(expiry),
                "hit_1p5x": int(h15),
                "hit_2p0x": int(h20),
                "minutes_to_1p5x": m15,
                "minutes_to_2p0x": m20,
                "mae_before_1p5x_pct": mae15,
                "mae_before_2p0x_pct": mae20,
                "max_multiplier": max_mult,
                "break_minute_from_0930": r.get("break_minute_from_0930"),
                "open_abs_pct": r.get("open_abs_pct"),
                "open_range_pct": r.get("open_range_pct"),
                "open_flip_rate": r.get("open_flip_rate"),
                "open_vol_ratio20": r.get("open_vol_ratio20"),
                "post_break_15m_align": r.get("post_break_15m_align"),
                "reentry_1015": r.get("reentry_1015"),
                "first2h_sign": r.get("first2h_sign"),
                "accel_1h": r.get("accel_1h"),
                "prev_trend_sign": r.get("prev_trend_sign"),
                "prev_absret1": r.get("prev_absret1"),
            }
        )

    if not rows:
        return out
    z = pd.DataFrame(rows)
    out["covered_contract"] = int(len(z))
    out["coverage_rate"] = _safe_div(len(z), len(ev))
    out["hit_rate_1p5x"] = float(z["hit_1p5x"].mean())
    out["hit_rate_2p0x"] = float(z["hit_2p0x"].mean())
    t15 = z.loc[z["hit_1p5x"] == 1, "minutes_to_1p5x"].dropna()
    t20 = z.loc[z["hit_2p0x"] == 1, "minutes_to_2p0x"].dropna()
    if not t15.empty:
        out["median_minutes_to_1p5x"] = float(t15.median())
        out["p75_minutes_to_1p5x"] = float(t15.quantile(0.75))
    if not t20.empty:
        out["median_minutes_to_2p0x"] = float(t20.median())
        out["p75_minutes_to_2p0x"] = float(t20.quantile(0.75))
    m15 = z["mae_before_1p5x_pct"].dropna()
    m20 = z["mae_before_2p0x_pct"].dropna()
    if not m15.empty:
        out["mae_before_1p5x_median_pct"] = float(m15.median())
    if not m20.empty:
        out["mae_before_2p0x_median_pct"] = float(m20.median())
    out["entry_break_minute_median"] = float(z["break_minute_from_0930"].dropna().median()) if z["break_minute_from_0930"].notna().any() else None
    out["rows"] = _jsonify(z.to_dict(orient="records"))
    return out


def _micro_change_block(rows: pd.DataFrame, hit_col: str) -> Dict[str, Any]:
    if rows.empty or hit_col not in rows.columns:
        return {"sample": int(len(rows))}
    x = rows.copy()
    if x[hit_col].nunique() <= 1:
        return {"sample": int(len(x))}

    hit = x.loc[x[hit_col] == 1].copy()
    miss = x.loc[x[hit_col] == 0].copy()
    if hit.empty or miss.empty:
        return {"sample": int(len(x))}

    def dmean(c: str) -> Optional[float]:
        a = pd.to_numeric(hit[c], errors="coerce").dropna()
        b = pd.to_numeric(miss[c], errors="coerce").dropna()
        if a.empty or b.empty:
            return None
        return float(a.mean() - b.mean())

    out = {
        "sample": int(len(x)),
        "hit_sample": int(len(hit)),
        "miss_sample": int(len(miss)),
        "1m_micro": {
            "delta_open_abs_pct_hit_minus_miss": dmean("open_abs_pct"),
            "delta_open_range_pct_hit_minus_miss": dmean("open_range_pct"),
            "delta_open_flip_rate_hit_minus_miss": dmean("open_flip_rate"),
            "delta_open_vol_ratio20_hit_minus_miss": dmean("open_vol_ratio20"),
            "delta_break_minute_hit_minus_miss": dmean("break_minute_from_0930"),
        },
        "15m_micro": {
            "post_break_15m_align_rate_hit": float(pd.to_numeric(hit["post_break_15m_align"], errors="coerce").fillna(0).mean()),
            "post_break_15m_align_rate_miss": float(pd.to_numeric(miss["post_break_15m_align"], errors="coerce").fillna(0).mean()),
            "reentry_1015_rate_hit": float(pd.to_numeric(hit["reentry_1015"], errors="coerce").fillna(0).mean()),
            "reentry_1015_rate_miss": float(pd.to_numeric(miss["reentry_1015"], errors="coerce").fillna(0).mean()),
        },
        "1h_micro": {
            "accel_1h_rate_hit": float(pd.to_numeric(hit["accel_1h"], errors="coerce").fillna(0).mean()),
            "accel_1h_rate_miss": float(pd.to_numeric(miss["accel_1h"], errors="coerce").fillna(0).mean()),
            "first2h_sign_align_break_rate_hit": float((pd.to_numeric(hit["first2h_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(hit["side"].map({"CE": 1, "PE": -1}), errors="coerce").fillna(0).astype(int)).mean()),
            "first2h_sign_align_break_rate_miss": float((pd.to_numeric(miss["first2h_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(miss["side"].map({"CE": 1, "PE": -1}), errors="coerce").fillna(0).astype(int)).mean()),
        },
        "eod_micro": {
            "prev_trend_align_rate_hit": float((pd.to_numeric(hit["prev_trend_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(hit["side"].map({"CE": 1, "PE": -1}), errors="coerce").fillna(0).astype(int)).mean()),
            "prev_trend_align_rate_miss": float((pd.to_numeric(miss["prev_trend_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(miss["side"].map({"CE": 1, "PE": -1}), errors="coerce").fillna(0).astype(int)).mean()),
            "delta_prev_absret1_hit_minus_miss": dmean("prev_absret1"),
        },
    }
    return _jsonify(out)


def _segment_summary(rows: pd.DataFrame) -> Dict[str, Any]:
    if rows.empty:
        return {}
    out: Dict[str, Any] = {}
    for seg, g in rows.groupby("segment", sort=False):
        t15 = g.loc[g["hit_1p5x"] == 1, "minutes_to_1p5x"].dropna()
        t20 = g.loc[g["hit_2p0x"] == 1, "minutes_to_2p0x"].dropna()
        out[str(seg)] = {
            "sample": int(len(g)),
            "hit_rate_1p5x": float(g["hit_1p5x"].mean()),
            "hit_rate_2p0x": float(g["hit_2p0x"].mean()),
            "median_minutes_to_1p5x": float(t15.median()) if not t15.empty else None,
            "median_minutes_to_2p0x": float(t20.median()) if not t20.empty else None,
            "mae_before_1p5x_median_pct": float(g["mae_before_1p5x_pct"].dropna().median()) if g["mae_before_1p5x_pct"].notna().any() else None,
            "mae_before_2p0x_median_pct": float(g["mae_before_2p0x_pct"].dropna().median()) if g["mae_before_2p0x_pct"].notna().any() else None,
        }
    return _jsonify(out)


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_underlying_panel(con)
        contract = _load_contract_1m(con)
        prev_eod = _load_prev_eod_context(con)
    finally:
        con.close()

    if panel.empty or contract.empty:
        return {"ok": False, "error": "Missing panel or contract data for source dhan_api_1m_180d"}

    day = _build_day_features(panel)
    if day.empty:
        return {"ok": False, "error": "No day features built."}
    day = day.merge(prev_eod, on=["symbol", "d"], how="left")
    day = _build_signal_flags(day)

    atm = _build_atm_selector(contract)

    stack_results: Dict[str, Any] = {}
    best_stack = None
    best_score = -1.0
    for st in STACKS:
        res = _evaluate_stack(day, atm, contract, st.name)
        rows = pd.DataFrame(res.get("rows", []))
        seg = _segment_summary(rows) if not rows.empty else {}
        micro15 = _micro_change_block(rows, "hit_1p5x") if not rows.empty else {"sample": 0}
        micro20 = _micro_change_block(rows, "hit_2p0x") if not rows.empty else {"sample": 0}
        res["segment_summary"] = seg
        res["micro_changes_hit_1p5x"] = micro15
        res["micro_changes_hit_2p0x"] = micro20
        res["description"] = st.description
        # score: prioritize 1.5x then 2x with coverage guard.
        score = float(res.get("hit_rate_1p5x", 0.0)) + 0.6 * float(res.get("hit_rate_2p0x", 0.0))
        if int(res.get("covered_contract", 0)) >= 10:
            score += 0.10
        if score > best_score:
            best_score = score
            best_stack = st.name
        stack_results[st.name] = _jsonify(res)

    coverage = {
        "underlying_rows_1m": int(len(panel)),
        "contract_rows_1m": int(len(contract)),
        "day_rows": int(len(day)),
        "days": int(day["d"].nunique()),
        "symbols": int(day["symbol"].nunique()),
        "period_start": str(day["d"].min()),
        "period_end": str(day["d"].max()),
    }

    out = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "all-old-findings rechecked for contract 1.5x/2.0x targets with multiframe micro changes",
        "source_1m": SRC,
        "coverage": coverage,
        "stack_results": stack_results,
        "best_stack_by_multiplier_score": best_stack,
        "best_stack_score": _round(best_score, 6),
    }
    return _jsonify(out)


def _mk_lines(r: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    lines.append("# Contract 1.5x / 2.0x Multiframe Deep Research")
    lines.append("")
    lines.append(f"- Generated: `{r.get('generated_at')}`")
    lines.append(f"- Source: `{r.get('source_1m')}`")
    cov = r.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: rows1m={cov.get('underlying_rows_1m')} | contracts={cov.get('contract_rows_1m')} | "
        f"day_rows={cov.get('day_rows')} | days={cov.get('days')} | symbols={cov.get('symbols')}"
    )
    lines.append(f"- Period: `{cov.get('period_start')} -> {cov.get('period_end')}`")
    lines.append("")
    lines.append(f"- Best stack: `{r.get('best_stack_by_multiplier_score')}` (score `{r.get('best_stack_score')}`)")
    lines.append("")

    sr = r.get("stack_results", {}) or {}
    for name, x in sr.items():
        lines.append(f"## {name}")
        lines.append(f"- Rule: `{x.get('description')}`")
        lines.append(
            f"- signals={x.get('signals')} | covered={x.get('covered_contract')} | coverage={_round(x.get('coverage_rate'))}"
        )
        lines.append(
            f"- hit_1.5x={_round(x.get('hit_rate_1p5x'))} | hit_2.0x={_round(x.get('hit_rate_2p0x'))}"
        )
        lines.append(
            f"- ttm_1.5x_med/p75={_round(x.get('median_minutes_to_1p5x'))}/{_round(x.get('p75_minutes_to_1p5x'))} min"
        )
        lines.append(
            f"- ttm_2.0x_med/p75={_round(x.get('median_minutes_to_2p0x'))}/{_round(x.get('p75_minutes_to_2p0x'))} min"
        )
        lines.append(
            f"- mae_before_1.5x={_round(x.get('mae_before_1p5x_median_pct'))}% | "
            f"mae_before_2.0x={_round(x.get('mae_before_2p0x_median_pct'))}%"
        )
        seg = x.get("segment_summary", {}) or {}
        if seg:
            lines.append("- Segment summary:")
            for k, v in seg.items():
                lines.append(
                    f"  - {k}: sample={v.get('sample')}, hit1.5={_round(v.get('hit_rate_1p5x'))}, "
                    f"hit2.0={_round(v.get('hit_rate_2p0x'))}, ttm1.5={_round(v.get('median_minutes_to_1p5x'))}"
                )
        m15 = x.get("micro_changes_hit_1p5x", {}) or {}
        if int(m15.get("sample", 0)) > 0:
            m1 = (m15.get("1m_micro") or {})
            m15b = (m15.get("15m_micro") or {})
            m1h = (m15.get("1h_micro") or {})
            meod = (m15.get("eod_micro") or {})
            lines.append("- Micro change (hit1.5x vs miss):")
            lines.append(
                f"  - 1m: d_open_abs={_round(m1.get('delta_open_abs_pct_hit_minus_miss'))}, "
                f"d_flip={_round(m1.get('delta_open_flip_rate_hit_minus_miss'))}, "
                f"d_break_min={_round(m1.get('delta_break_minute_hit_minus_miss'))}"
            )
            lines.append(
                f"  - 15m: align_hit/miss={_round(m15b.get('post_break_15m_align_rate_hit'))}/"
                f"{_round(m15b.get('post_break_15m_align_rate_miss'))}, "
                f"reentry_hit/miss={_round(m15b.get('reentry_1015_rate_hit'))}/"
                f"{_round(m15b.get('reentry_1015_rate_miss'))}"
            )
            lines.append(
                f"  - 1h: accel_hit/miss={_round(m1h.get('accel_1h_rate_hit'))}/"
                f"{_round(m1h.get('accel_1h_rate_miss'))}, "
                f"sign_align_hit/miss={_round(m1h.get('first2h_sign_align_break_rate_hit'))}/"
                f"{_round(m1h.get('first2h_sign_align_break_rate_miss'))}"
            )
            lines.append(
                f"  - EOD: prev_trend_align_hit/miss={_round(meod.get('prev_trend_align_rate_hit'))}/"
                f"{_round(meod.get('prev_trend_align_rate_miss'))}, "
                f"d_prev_absret={_round(meod.get('delta_prev_absret1_hit_minus_miss'))}"
            )
        lines.append("")
    return lines


def _to_md(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        return "# Contract 1.5x / 2.0x Multiframe Deep Research\n\n- Failed\n- error: `{}`\n".format(
            r.get("error")
        )
    return "\n".join(_mk_lines(r)).strip() + "\n"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    res = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_contract_1p5x_2x_multiframe_deep_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_contract_1p5x_2x_multiframe_deep_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_contract_1p5x_2x_multiframe_deep_research_latest.json"
    latest_md = LOG_DIR / "sandbox_contract_1p5x_2x_multiframe_deep_research_latest.md"
    out_json.write_text(json.dumps(res, ensure_ascii=True, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(res), encoding="utf-8")
    latest_json.write_text(json.dumps(res, ensure_ascii=True, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(res), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={res.get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
