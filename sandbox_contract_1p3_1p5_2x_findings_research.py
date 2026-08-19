#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, date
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
STOCKS8 = [s for s in SYMBOLS if s not in INDEX_SET]
TARGET_MULTS = [1.3, 1.5, 2.0]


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


def _load_contract_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    placeholders = ",".join(["?"] * len(SYMBOLS))
    q = f"""
    SELECT
      ts,
      CAST(ts AS DATE) AS d,
      symbol,
      option_type,
      CAST(strike AS DOUBLE) AS strike,
      CAST(expiry_date AS DATE) AS expiry_date,
      CAST(open AS DOUBLE) AS open_px,
      CAST(high AS DOUBLE) AS high_px,
      CAST(low AS DOUBLE) AS low_px,
      CAST(close AS DOUBLE) AS close_px,
      CAST(vol AS DOUBLE) AS vol,
      CAST(oi AS DOUBLE) AS oi,
      CAST(underlying_price AS DOUBLE) AS ul_px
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
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy()


def _load_prev_eod(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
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
    df = con.execute(q, SYMBOLS).df()
    if df.empty:
        return df
    df["d"] = pd.to_datetime(df["d"]).dt.date
    df = df.sort_values(["symbol", "d"]).reset_index(drop=True)
    df["ret1_pct"] = df.groupby("symbol")["eod_px"].pct_change() * 100.0
    df["absret1"] = df["ret1_pct"].abs()
    df["ma5"] = df.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(5, min_periods=5).mean())
    df["ma20"] = df.groupby("symbol")["eod_px"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["trend_sign"] = np.sign(df["ma5"] - df["ma20"]).fillna(0).astype(int)
    for c in ["ret1_pct", "absret1", "trend_sign"]:
        df[f"prev_{c}"] = df.groupby("symbol")[c].shift(1)
    return df[["d", "symbol", "prev_ret1_pct", "prev_absret1", "prev_trend_sign"]].copy()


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
    for (sym, d), g in panel.groupby(["symbol", "d"], sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        ow = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(15, 29))].copy()
        cw = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(30, 45))].copy()
        if len(ow) < 10:
            continue
        p_open = float(ow.iloc[0]["px"])
        p_929 = float(ow.iloc[-1]["px"])
        if p_open <= 0 or p_929 <= 0:
            continue

        open_ret = (p_929 / p_open - 1.0) * 100.0
        open_sign = _to_sign(open_ret)
        open_hi = float(ow["px"].max())
        open_lo = float(ow["px"].min())
        open_abs = abs(open_ret)
        open_range = (open_hi - open_lo) / p_open * 100.0
        open_flip = _open_flip_rate(ow)
        open_vol = float(ow["total_vol"].sum())
        open_imb = abs((float(ow["ce_vol"].sum()) - float(ow["pe_vol"].sum())) / (float(ow["ce_vol"].sum()) + float(ow["pe_vol"].sum()) + 1.0))

        break_side = 0
        break_ts: Optional[pd.Timestamp] = None
        break_px: Optional[float] = None
        if not cw.empty:
            for _, r in cw.iterrows():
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

        p_945 = _first_px(g, 9 * 60 + 44, 9 * 60 + 46, first=False)
        p_1000 = _first_px(g, 9 * 60 + 59, 10 * 60 + 1, first=False)
        p_1030 = _first_px(g, 10 * 60 + 29, 10 * 60 + 31, first=False)
        p_1130 = _first_px(g, 11 * 60 + 29, 11 * 60 + 31, first=False)

        ret_0930_0945 = (float(p_945) / p_929 - 1.0) * 100.0 if p_945 else None
        ret_0945_1000 = (float(p_1000) / float(p_945) - 1.0) * 100.0 if (p_945 and p_1000) else None
        first_hour_ret = (float(p_1030) / p_929 - 1.0) * 100.0 if p_1030 else None
        second_hour_ret = (float(p_1130) / float(p_1030) - 1.0) * 100.0 if (p_1030 and p_1130) else None
        first2h_ret = (float(p_1130) / p_929 - 1.0) * 100.0 if p_1130 else None
        first2h_sign = _to_sign(first2h_ret) if first2h_ret is not None else 0
        accel_1h = 0
        if first_hour_ret is not None and second_hour_ret is not None:
            s1 = _to_sign(first_hour_ret)
            s2 = _to_sign(second_hour_ret)
            accel_1h = int((s1 != 0) and (s1 == s2) and (abs(second_hour_ret) >= abs(first_hour_ret)))

        post_break_15m_align = None
        if break_side != 0 and break_px and p_1000:
            post_break_15m_align = int(_to_sign((float(p_1000) / float(break_px) - 1.0) * 100.0) == break_side)

        reentry_1015 = None
        if break_side != 0 and break_ts is not None:
            end_ts = pd.Timestamp.combine(pd.Timestamp(d), datetime.strptime("10:15", "%H:%M").time())
            later = g.loc[(g["ts"] > break_ts) & (g["ts"] <= end_ts)].copy()
            if later.empty:
                reentry_1015 = 0
            elif break_side > 0:
                reentry_1015 = int((later["px"] <= open_hi).any())
            else:
                reentry_1015 = int((later["px"] >= open_lo).any())

        rows.append(
            {
                "symbol": sym,
                "d": d,
                "segment": "index" if sym in INDEX_SET else "stocks8",
                "open_ret_pct": open_ret,
                "open_sign": open_sign,
                "open_abs_pct": open_abs,
                "open_range_pct": open_range,
                "open_flip_rate": open_flip,
                "open_vol": open_vol,
                "open_imb_abs": open_imb,
                "break_side": break_side,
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
    x = pd.DataFrame(rows)
    if x.empty:
        return x
    x = x.sort_values(["symbol", "d"]).reset_index(drop=True)
    x["open_abs_q70"] = x.groupby("symbol")["open_abs_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    x["open_range_q70"] = x.groupby("symbol")["open_range_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    x["open_flip_q30"] = x.groupby("symbol")["open_flip_rate"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.30))
    x["open_vol_med20"] = x.groupby("symbol")["open_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    x["open_vol_ratio20"] = x["open_vol"] / (x["open_vol_med20"] + 1e-9)
    x["open_vol_ratio_q70"] = x.groupby("symbol")["open_vol_ratio20"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    x["open_imb_q70"] = x.groupby("symbol")["open_imb_abs"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.70))
    return x


def _add_breadth(day: pd.DataFrame) -> pd.DataFrame:
    if day.empty:
        return day
    out = day.copy()
    b_rows: List[Dict[str, Any]] = []
    for d, g in out[out["symbol"].isin(STOCKS8)].groupby("d", sort=False):
        nz = g[g["open_sign"] != 0]
        if nz.empty:
            b_rows.append({"d": d, "stocks_pos_ratio": np.nan, "stocks_neg_ratio": np.nan})
            continue
        n = float(len(nz))
        b_rows.append(
            {
                "d": d,
                "stocks_pos_ratio": float((nz["open_sign"] > 0).sum() / n),
                "stocks_neg_ratio": float((nz["open_sign"] < 0).sum() / n),
            }
        )
    b = pd.DataFrame(b_rows)
    out = out.merge(b, on="d", how="left")
    out["breadth_consensus_break"] = np.where(
        out["break_side"] > 0,
        out["stocks_pos_ratio"],
        np.where(out["break_side"] < 0, out["stocks_neg_ratio"], np.nan),
    )
    out["breadth_q80"] = out["breadth_consensus_break"].quantile(0.80)
    out["eod_prev_absret_q70"] = out["prev_absret1"].quantile(0.70)
    return out


def _best_front_expiry(g_day: pd.DataFrame, day: date) -> Optional[date]:
    ex = sorted([x for x in g_day["expiry_date"].dropna().unique() if x >= day])
    if not ex:
        return None
    return ex[0]


def _first_touch_time(cpath: pd.DataFrame, entry_ts: pd.Timestamp, thr_px: float) -> Optional[float]:
    p = cpath.loc[cpath["ts"] >= entry_ts].sort_values("ts")
    if p.empty:
        return None
    h = p.loc[p["high_px"] >= thr_px]
    if h.empty:
        return None
    t = pd.to_datetime(h.iloc[0]["ts"])
    return float((t - entry_ts).total_seconds() / 60.0)


def _day_contract_opportunity(day: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, r in day.iterrows():
        sym = str(r["symbol"])
        d = r["d"]
        g = opt.loc[(opt["symbol"] == sym) & (opt["d"] == d)].copy()
        if g.empty:
            rows.append({"symbol": sym, "d": d, "entry_contracts": 0})
            continue
        ex0 = _best_front_expiry(g, d)
        if ex0 is None:
            rows.append({"symbol": sym, "d": d, "entry_contracts": 0})
            continue
        g = g.loc[g["expiry_date"] == ex0].copy()

        entry = g.loc[
            (g["ts"].dt.hour == 9)
            & (g["ts"].dt.minute.between(30, 32))
            & (g["close_px"].between(3.0, 150.0))
            & (g["vol"] >= 50.0)
        ].copy()
        if entry.empty:
            rows.append({"symbol": sym, "d": d, "entry_contracts": 0})
            continue

        break_side = int(r.get("break_side", 0))
        dir_side = "CE" if break_side > 0 else ("PE" if break_side < 0 else None)

        # Cache by contract id for speed.
        by_key: Dict[Tuple[str, float], pd.DataFrame] = {}
        for (ot, st), gg in g.groupby(["option_type", "strike"], sort=False):
            by_key[(str(ot), float(st))] = gg.sort_values("ts").copy()

        stats: Dict[str, Any] = {
            "symbol": sym,
            "d": d,
            "entry_contracts": int(len(entry)),
            "front_expiry": str(ex0),
            "best_multiplier": 0.0,
        }
        for m in TARGET_MULTS:
            stats[f"hit_any_{str(m).replace('.', 'p')}x"] = 0
            stats[f"hit_dir_{str(m).replace('.', 'p')}x"] = 0
            stats[f"ttm_any_{str(m).replace('.', 'p')}x_min"] = None
            stats[f"ttm_dir_{str(m).replace('.', 'p')}x_min"] = None

        any_ttm: Dict[float, List[float]] = {m: [] for m in TARGET_MULTS}
        dir_ttm: Dict[float, List[float]] = {m: [] for m in TARGET_MULTS}

        for _, e in entry.iterrows():
            key = (str(e["option_type"]), float(e["strike"]))
            cpath = by_key.get(key)
            if cpath is None or cpath.empty:
                continue
            entry_ts = pd.to_datetime(e["ts"])
            entry_px = float(e["close_px"])
            if entry_px <= 0:
                continue
            p = cpath.loc[cpath["ts"] >= entry_ts]
            if p.empty:
                continue
            max_mult = float(p["high_px"].max() / entry_px)
            if max_mult > float(stats["best_multiplier"]):
                stats["best_multiplier"] = max_mult

            is_dir = (dir_side is not None) and (str(e["option_type"]) == dir_side)
            for m in TARGET_MULTS:
                thr = float(entry_px * m)
                ttm = _first_touch_time(cpath, entry_ts, thr)
                if ttm is not None:
                    stats[f"hit_any_{str(m).replace('.', 'p')}x"] = 1
                    any_ttm[m].append(float(ttm))
                    if is_dir:
                        stats[f"hit_dir_{str(m).replace('.', 'p')}x"] = 1
                        dir_ttm[m].append(float(ttm))

        for m in TARGET_MULTS:
            if any_ttm[m]:
                stats[f"ttm_any_{str(m).replace('.', 'p')}x_min"] = float(min(any_ttm[m]))
            if dir_ttm[m]:
                stats[f"ttm_dir_{str(m).replace('.', 'p')}x_min"] = float(min(dir_ttm[m]))

        rows.append(stats)
    return pd.DataFrame(rows)


def _lift_block(df: pd.DataFrame, target_col: str, rules: Dict[str, pd.Series], min_support: int = 8) -> Dict[str, Any]:
    out: Dict[str, Any] = {"target_col": target_col}
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0)
    base = float(y.mean())
    out["baseline_rate"] = base
    rule_rows: Dict[str, Any] = {}
    for rn, rm in rules.items():
        m = rm.fillna(False)
        n = int(m.sum())
        if n < min_support:
            continue
        yr = float(y[m].mean())
        lift = _safe_div(yr, base) if base > 0 else 0.0
        rule_rows[rn] = {
            "signals": n,
            "rate": yr,
            "lift": lift,
        }
    out["rules"] = _jsonify(rule_rows)
    return out


def _micro_delta(df: pd.DataFrame, hit_col: str) -> Dict[str, Any]:
    x = df.copy()
    y = pd.to_numeric(x[hit_col], errors="coerce").fillna(0.0)
    h = x[y == 1]
    m = x[y == 0]
    if h.empty or m.empty:
        return {"sample": int(len(x)), "hit_sample": int(len(h)), "miss_sample": int(len(m))}

    def dmean(c: str) -> Optional[float]:
        a = pd.to_numeric(h[c], errors="coerce").dropna()
        b = pd.to_numeric(m[c], errors="coerce").dropna()
        if a.empty or b.empty:
            return None
        return float(a.mean() - b.mean())

    return _jsonify(
        {
            "sample": int(len(x)),
            "hit_sample": int(len(h)),
            "miss_sample": int(len(m)),
            "one_m": {
                "delta_open_abs_pct": dmean("open_abs_pct"),
                "delta_open_range_pct": dmean("open_range_pct"),
                "delta_open_flip_rate": dmean("open_flip_rate"),
                "delta_open_vol_ratio20": dmean("open_vol_ratio20"),
                "delta_open_imb_abs": dmean("open_imb_abs"),
            },
            "fifteen_m": {
                "delta_ret_0930_0945_pct": dmean("ret_0930_0945_pct"),
                "post_break_align_rate_hit": float(pd.to_numeric(h["post_break_15m_align"], errors="coerce").fillna(0).mean()),
                "post_break_align_rate_miss": float(pd.to_numeric(m["post_break_15m_align"], errors="coerce").fillna(0).mean()),
                "reentry_1015_rate_hit": float(pd.to_numeric(h["reentry_1015"], errors="coerce").fillna(0).mean()),
                "reentry_1015_rate_miss": float(pd.to_numeric(m["reentry_1015"], errors="coerce").fillna(0).mean()),
            },
            "one_h": {
                "delta_first2h_ret_pct": dmean("first2h_ret_pct"),
                "accel_1h_rate_hit": float(pd.to_numeric(h["accel_1h"], errors="coerce").fillna(0).mean()),
                "accel_1h_rate_miss": float(pd.to_numeric(m["accel_1h"], errors="coerce").fillna(0).mean()),
            },
            "eod_prev": {
                "delta_prev_absret1": dmean("prev_absret1"),
                "prev_trend_align_rate_hit": float((pd.to_numeric(h["prev_trend_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(h["break_side"], errors="coerce").fillna(0).astype(int)).mean()),
                "prev_trend_align_rate_miss": float((pd.to_numeric(m["prev_trend_sign"], errors="coerce").fillna(0).astype(int) == pd.to_numeric(m["break_side"], errors="coerce").fillna(0).astype(int)).mean()),
            },
        }
    )


def _segment_rates(df: pd.DataFrame, hit_col: str, ttm_col: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for seg, g in df.groupby("segment", sort=False):
        t = pd.to_numeric(g[ttm_col], errors="coerce").dropna()
        out[str(seg)] = {
            "sample": int(len(g)),
            "rate": float(pd.to_numeric(g[hit_col], errors="coerce").fillna(0).mean()),
            "median_ttm_min": float(t.median()) if not t.empty else None,
            "p75_ttm_min": float(t.quantile(0.75)) if not t.empty else None,
        }
    return _jsonify(out)


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_underlying_panel(con)
        opt = _load_contract_panel(con)
        prev_eod = _load_prev_eod(con)
    finally:
        con.close()

    if panel.empty or opt.empty:
        return {"ok": False, "error": "No panel or contract data found."}

    day = _build_day_features(panel)
    if day.empty:
        return {"ok": False, "error": "No day features built."}
    day = day.merge(prev_eod, on=["symbol", "d"], how="left")
    day = _add_breadth(day)
    opp = _day_contract_opportunity(day, opt)
    x = day.merge(opp, on=["symbol", "d"], how="left")
    x = x.sort_values(["symbol", "d"]).reset_index(drop=True)

    rules = {
        "open_abs_q70": x["open_abs_pct"] >= x["open_abs_q70"],
        "open_low_flip_q30": x["open_flip_rate"] <= x["open_flip_q30"],
        "open_vol_ratio_q70": x["open_vol_ratio20"] >= x["open_vol_ratio_q70"],
        "open_imb_q70": x["open_imb_abs"] >= x["open_imb_q70"],
        "break_present": x["break_side"] != 0,
        "break_clean_no_reentry": (x["break_side"] != 0) & (x["reentry_1015"] == 0),
        "fifteen_m_align": x["post_break_15m_align"] == 1,
        "one_h_accel": x["accel_1h"] == 1,
        "eod_prev_trend_align_break": (x["break_side"] != 0) & (x["prev_trend_sign"] == x["break_side"]),
        "eod_prev_absret_high_q70": x["prev_absret1"] >= x["eod_prev_absret_q70"],
        "breadth_consensus_high_q80": x["breadth_consensus_break"] >= x["breadth_q80"],
        "combo_old_findings_core": (
            (x["open_abs_pct"] >= x["open_abs_q70"])
            & (x["open_flip_rate"] <= x["open_flip_q30"])
            & (x["open_vol_ratio20"] >= x["open_vol_ratio_q70"])
            & (x["break_side"] != 0)
        ),
        "combo_multiframe_full": (
            (x["open_abs_pct"] >= x["open_abs_q70"])
            & (x["open_flip_rate"] <= x["open_flip_q30"])
            & (x["break_side"] != 0)
            & (x["post_break_15m_align"] == 1)
            & (x["accel_1h"] == 1)
            & (x["prev_trend_sign"] == x["break_side"])
        ),
    }

    result_targets: Dict[str, Any] = {}
    for m in TARGET_MULTS:
        tag = str(m).replace(".", "p")
        any_hit = f"hit_any_{tag}x"
        dir_hit = f"hit_dir_{tag}x"
        any_ttm = f"ttm_any_{tag}x_min"
        dir_ttm = f"ttm_dir_{tag}x_min"
        result_targets[f"{m}x"] = {
            "baseline_any_rate": float(pd.to_numeric(x[any_hit], errors="coerce").fillna(0).mean()),
            "baseline_dir_rate": float(pd.to_numeric(x[dir_hit], errors="coerce").fillna(0).mean()),
            "any_ttm_median_min": float(pd.to_numeric(x.loc[pd.to_numeric(x[any_hit], errors="coerce").fillna(0) == 1, any_ttm], errors="coerce").dropna().median())
            if not pd.to_numeric(x.loc[pd.to_numeric(x[any_hit], errors="coerce").fillna(0) == 1, any_ttm], errors="coerce").dropna().empty
            else None,
            "dir_ttm_median_min": float(pd.to_numeric(x.loc[pd.to_numeric(x[dir_hit], errors="coerce").fillna(0) == 1, dir_ttm], errors="coerce").dropna().median())
            if not pd.to_numeric(x.loc[pd.to_numeric(x[dir_hit], errors="coerce").fillna(0) == 1, dir_ttm], errors="coerce").dropna().empty
            else None,
            "segment_any_rate": _segment_rates(x, any_hit, any_ttm),
            "segment_dir_rate": _segment_rates(x, dir_hit, dir_ttm),
            "rule_lifts_any": _lift_block(x, any_hit, rules, min_support=8),
            "rule_lifts_dir": _lift_block(x, dir_hit, rules, min_support=8),
            "micro_change_any_hit_vs_miss": _micro_delta(x, any_hit),
            "micro_change_dir_hit_vs_miss": _micro_delta(x, dir_hit),
        }

    out = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "old findings remap to contract multiplier targets (1.3x/1.5x/2.0x) with 1m+15m+1h+EOD micro changes",
        "source_1m": SRC,
        "coverage": {
            "underlying_rows_1m": int(len(panel)),
            "contract_rows_1m": int(len(opt)),
            "day_rows": int(len(x)),
            "days": int(x["d"].nunique()),
            "symbols": int(x["symbol"].nunique()),
            "period_start": str(x["d"].min()),
            "period_end": str(x["d"].max()),
        },
        "contract_universe_filter": {
            "entry_window": "09:30-09:32",
            "front_expiry_only": True,
            "entry_close_band": [3.0, 150.0],
            "entry_min_volume": 50.0,
        },
        "target_results": _jsonify(result_targets),
    }
    return _jsonify(out)


def _to_md(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        return "# Contract 1.3x/1.5x/2.0x Findings Research\n\n- Failed\n- error: `{}`\n".format(r.get("error"))
    lines: List[str] = []
    lines.append("# Contract 1.3x / 1.5x / 2.0x Findings Deep Research")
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
    lines.append(f"- Contract universe filter: `{r.get('contract_universe_filter')}`")
    lines.append("")

    for k, v in (r.get("target_results") or {}).items():
        lines.append(f"## Target {k}")
        lines.append(
            f"- baseline_any={_round(v.get('baseline_any_rate'))} | baseline_dir={_round(v.get('baseline_dir_rate'))} | "
            f"ttm_any_med={_round(v.get('any_ttm_median_min'))}m | ttm_dir_med={_round(v.get('dir_ttm_median_min'))}m"
        )
        lines.append(f"- segment_any: `{v.get('segment_any_rate')}`")
        lines.append(f"- segment_dir: `{v.get('segment_dir_rate')}`")

        ra = ((v.get("rule_lifts_any") or {}).get("rules") or {})
        if ra:
            lines.append("- Top rule lifts (any):")
            top = sorted(
                ra.items(),
                key=lambda kv: float((kv[1] or {}).get("lift", 0.0)),
                reverse=True,
            )[:8]
            for rn, rv in top:
                lines.append(
                    f"  - {rn}: signals={rv.get('signals')}, rate={_round(rv.get('rate'))}, lift={_round(rv.get('lift'))}"
                )
        rd = ((v.get("rule_lifts_dir") or {}).get("rules") or {})
        if rd:
            lines.append("- Top rule lifts (directional):")
            topd = sorted(
                rd.items(),
                key=lambda kv: float((kv[1] or {}).get("lift", 0.0)),
                reverse=True,
            )[:8]
            for rn, rv in topd:
                lines.append(
                    f"  - {rn}: signals={rv.get('signals')}, rate={_round(rv.get('rate'))}, lift={_round(rv.get('lift'))}"
                )

        m = v.get("micro_change_any_hit_vs_miss") or {}
        if m:
            lines.append("- Micro change (any-hit vs miss):")
            lines.append(f"  - 1m: `{(m.get('one_m') or {})}`")
            lines.append(f"  - 15m: `{(m.get('fifteen_m') or {})}`")
            lines.append(f"  - 1h: `{(m.get('one_h') or {})}`")
            lines.append(f"  - EOD: `{(m.get('eod_prev') or {})}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    res = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_contract_1p3_1p5_2x_findings_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_contract_1p3_1p5_2x_findings_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_contract_1p3_1p5_2x_findings_research_latest.json"
    latest_md = LOG_DIR / "sandbox_contract_1p3_1p5_2x_findings_research_latest.md"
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
