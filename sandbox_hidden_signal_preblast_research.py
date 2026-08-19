#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from sandbox_contract_1p3_1p5_2x_findings_research import (
    DB_PATH,
    INDEX_SET,
    _add_breadth,
    _build_day_features,
    _load_contract_panel,
    _load_prev_eod,
    _load_underlying_panel,
)


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
SRC = "dhan_api_1m_180d"
TARGETS = [1.5, 2.0, 5.0]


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
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _segment(sym: str) -> str:
    return "index" if str(sym).upper().strip() in INDEX_SET else "stocks8"


def _front_expiry(opt: pd.DataFrame) -> pd.DataFrame:
    return opt.groupby(["symbol", "d"], as_index=False)["expiry_date"].min().rename(columns={"expiry_date": "front_expiry"})


def _add_eod_compression_features(day: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    if day.empty or panel.empty:
        return day
    d = (
        panel.groupby(["symbol", "d"], as_index=False)
        .agg(day_hi=("px", "max"), day_lo=("px", "min"), day_open=("px", "first"))
        .sort_values(["symbol", "d"])
        .reset_index(drop=True)
    )
    d["eod_range_pct"] = ((pd.to_numeric(d["day_hi"], errors="coerce") - pd.to_numeric(d["day_lo"], errors="coerce")) / pd.to_numeric(d["day_open"], errors="coerce").replace(0, np.nan)) * 100.0
    d["range3_prev_mean"] = d.groupby("symbol")["eod_range_pct"].transform(lambda s: s.shift(1).rolling(3, min_periods=3).mean())
    d["range20_prev_mean"] = d.groupby("symbol")["eod_range_pct"].transform(lambda s: s.shift(1).rolling(20, min_periods=10).mean())
    d["compression_ratio_3v20"] = d["range3_prev_mean"] / (d["range20_prev_mean"] + 1e-9)
    out = day.merge(
        d[["symbol", "d", "eod_range_pct", "range3_prev_mean", "range20_prev_mean", "compression_ratio_3v20"]],
        on=["symbol", "d"],
        how="left",
    )
    return out


def _build_entry_universe(front_opt: pd.DataFrame) -> pd.DataFrame:
    x = front_opt.copy()
    hm = x["ts"].dt.hour * 60 + x["ts"].dt.minute
    u = x.loc[(hm >= 9 * 60 + 30) & (hm <= 9 * 60 + 32)].copy()
    if u.empty:
        return u

    key_cols = ["symbol", "d", "expiry_date", "option_type", "ts"]
    atm_map: Dict[Tuple[Any, ...], Tuple[float, float]] = {}
    for k, g in u.groupby(key_cols, sort=False):
        ul = float(pd.to_numeric(g["ul_px"], errors="coerce").median())
        s = np.sort(pd.to_numeric(g["strike"], errors="coerce").dropna().to_numpy())
        if len(s) == 0:
            continue
        i = int(np.argmin(np.abs(s - ul)))
        atm = float(s[i])
        us = np.unique(s)
        step = 1.0
        if len(us) > 1:
            d = np.diff(us)
            d = d[d > 0]
            if len(d):
                step = float(np.median(d))
        atm_map[k] = (atm, step if step > 0 else 1.0)

    e = u.loc[u["close_px"].between(1.0, 120.0) & (pd.to_numeric(u["vol"], errors="coerce").fillna(0.0) >= 50.0)].copy()
    if e.empty:
        return e
    e = e.sort_values("ts").drop_duplicates(subset=["symbol", "d", "expiry_date", "option_type", "strike"], keep="first")

    def _atm_step(r: pd.Series) -> Tuple[Optional[float], Optional[float]]:
        return atm_map.get((r["symbol"], r["d"], r["expiry_date"], r["option_type"], r["ts"]), (None, None))

    mapped = e.apply(_atm_step, axis=1, result_type="expand")
    mapped.columns = ["atm_strike", "strike_step"]
    e = pd.concat([e.reset_index(drop=True), mapped.reset_index(drop=True)], axis=1)
    e["strike_step"] = pd.to_numeric(e["strike_step"], errors="coerce").fillna(1.0)

    ce = e["option_type"] == "CE"
    pe = e["option_type"] == "PE"
    e["signed_otm_points"] = 0.0
    e.loc[ce, "signed_otm_points"] = pd.to_numeric(e.loc[ce, "strike"], errors="coerce") - pd.to_numeric(e.loc[ce, "atm_strike"], errors="coerce")
    e.loc[pe, "signed_otm_points"] = pd.to_numeric(e.loc[pe, "atm_strike"], errors="coerce") - pd.to_numeric(e.loc[pe, "strike"], errors="coerce")
    e["moneyness_depth"] = e["signed_otm_points"] / e["strike_step"].replace(0, 1.0)
    # Focus OTM window that is tradable and frequently sampled.
    e = e.loc[pd.to_numeric(e["moneyness_depth"], errors="coerce").between(0.5, 6.0, inclusive="both")].copy()
    e["segment"] = e["symbol"].apply(_segment)
    return e.reset_index(drop=True)


def _first_touch(path: pd.DataFrame, entry_ts: pd.Timestamp, thr_px: float) -> Tuple[Optional[float], Optional[pd.Timestamp]]:
    p = path.loc[path["ts"] >= entry_ts, ["ts", "high_px"]].copy()
    if p.empty:
        return None, None
    h = pd.to_numeric(p["high_px"], errors="coerce").to_numpy()
    m = h >= float(thr_px)
    if not m.any():
        return None, None
    i = int(np.argmax(m))
    t = pd.to_datetime(p.iloc[i]["ts"])
    return float((t - entry_ts).total_seconds() / 60.0), t


def _last_close_le(path: pd.DataFrame, t: pd.Timestamp) -> Optional[float]:
    p = path.loc[path["ts"] <= t, "close_px"]
    p = pd.to_numeric(p, errors="coerce").dropna()
    if p.empty:
        return None
    return float(p.iloc[-1])


def _ret_over(path: pd.DataFrame, entry_ts: pd.Timestamp, entry_px: float, mins: int) -> Optional[float]:
    px = _last_close_le(path.loc[path["ts"] >= entry_ts], entry_ts + timedelta(minutes=int(mins)))
    if px is None or entry_px <= 0:
        return None
    return float((float(px) / float(entry_px) - 1.0) * 100.0)


def _rows_to_path(front_opt: pd.DataFrame) -> Dict[Tuple[Any, ...], pd.DataFrame]:
    return {
        k: g.sort_values("ts").reset_index(drop=True)
        for k, g in front_opt.groupby(["symbol", "d", "expiry_date", "option_type", "strike"], sort=False)
    }


def _entry_price_map(entry_slice: pd.DataFrame) -> Dict[Tuple[Any, ...], float]:
    out: Dict[Tuple[Any, ...], float] = {}
    for _, r in entry_slice.iterrows():
        k = (r["symbol"], r["d"], r["expiry_date"], r["option_type"], r["ts"], float(r["strike"]))
        out[k] = float(r["close_px"])
    return out


def _build_pattern_rows(front_opt: pd.DataFrame, entries: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    if entries.empty:
        return entries
    cpaths = _rows_to_path(front_opt)
    hm = front_opt["ts"].dt.hour * 60 + front_opt["ts"].dt.minute
    entry_slice = front_opt.loc[(hm >= 9 * 60 + 30) & (hm <= 9 * 60 + 32)].copy()
    pmap = _entry_price_map(entry_slice)
    day_map: Dict[Tuple[Any, Any], Dict[str, Any]] = {(r["symbol"], r["d"]): r.to_dict() for _, r in day.iterrows()}

    # 15m bar map (contract-level) for front-running signal.
    b = front_opt.copy()
    b["bar_ts"] = pd.to_datetime(b["ts"]).dt.floor("15min")
    b = b.sort_values(["symbol", "expiry_date", "option_type", "strike", "bar_ts", "ts"]).reset_index(drop=True)
    bar = (
        b.groupby(["symbol", "expiry_date", "option_type", "strike", "bar_ts"], as_index=False)
        .agg(vol_15m=("vol", "sum"), open_15m=("open_px", "first"), close_15m=("close_px", "last"))
        .sort_values(["symbol", "expiry_date", "option_type", "strike", "bar_ts"])
        .reset_index(drop=True)
    )
    bar["vol_ma10_prev"] = bar.groupby(["symbol", "expiry_date", "option_type", "strike"])["vol_15m"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).mean())
    bar["vol_ratio_15m"] = pd.to_numeric(bar["vol_15m"], errors="coerce") / (pd.to_numeric(bar["vol_ma10_prev"], errors="coerce") + 1e-9)
    bar["ret_15m_bar_pct"] = ((pd.to_numeric(bar["close_15m"], errors="coerce") / pd.to_numeric(bar["open_15m"], errors="coerce").replace(0, np.nan)) - 1.0) * 100.0
    bar_map: Dict[Tuple[Any, ...], Tuple[Optional[float], Optional[float]]] = {}
    for _, rr in bar.iterrows():
        k = (str(rr["symbol"]), rr["expiry_date"], str(rr["option_type"]), float(rr["strike"]), pd.to_datetime(rr["bar_ts"]))
        bar_map[k] = (_round(rr.get("vol_ratio_15m"), 8), _round(rr.get("ret_15m_bar_pct"), 8))

    rows: List[Dict[str, Any]] = []
    for _, e in entries.iterrows():
        sym, d, exp, side, strike = str(e["symbol"]), e["d"], e["expiry_date"], str(e["option_type"]), float(e["strike"])
        key = (sym, d, exp, side, strike)
        path = cpaths.get(key)
        if path is None or path.empty:
            continue
        entry_ts = pd.to_datetime(e["ts"])
        entry_px = float(e["close_px"])
        if entry_px <= 0:
            continue

        p = path.loc[path["ts"] >= entry_ts].copy()
        if p.empty:
            continue
        out: Dict[str, Any] = {
            "symbol": sym,
            "d": d,
            "segment": str(e["segment"]),
            "expiry_date": exp,
            "option_type": side,
            "strike": strike,
            "entry_ts": entry_ts,
            "entry_px": entry_px,
            "moneyness_depth": _round(e.get("moneyness_depth"), 6),
            "max_mult": float(pd.to_numeric(p["high_px"], errors="coerce").max() / entry_px),
        }

        # Outcomes.
        for t in TARGETS:
            tag = str(t).replace(".", "p")
            ttm, hit_ts = _first_touch(path, entry_ts, entry_px * float(t))
            out[f"hit_{tag}x"] = int(ttm is not None)
            out[f"ttm_{tag}x_min"] = ttm
            out[f"hit_ts_{tag}x"] = hit_ts

        # Pre-computed ret helpers.
        ret10 = _ret_over(path, entry_ts, entry_px, 10)
        ret15 = _ret_over(path, entry_ts, entry_px, 15)
        ret30 = _ret_over(path, entry_ts, entry_px, 30)
        out["ret_10m_pct"] = ret10
        out["ret_15m_pct"] = ret15
        out["ret_30m_pct"] = ret30

        # Pattern 1: OI hollow-out (writers unwind while price still controlled).
        oi_entry = float(pd.to_numeric(pd.Series([e.get("oi")]), errors="coerce").fillna(0.0).iloc[0])
        oi30 = pd.to_numeric(path.loc[(path["ts"] >= entry_ts) & (path["ts"] <= entry_ts + timedelta(minutes=30)), "oi"], errors="coerce").dropna()
        oi_30 = float(oi30.iloc[-1]) if not oi30.empty else None
        oi_drop = ((oi_30 - oi_entry) / oi_entry * 100.0) if (oi_30 is not None and oi_entry > 0) else None
        out["oi_drop_30m_pct"] = oi_drop
        out["sig_oi_hollow"] = int((oi_drop is not None) and (oi_drop <= -10.0) and (ret30 is not None) and (ret30 >= 0.0) and (ret30 <= 3.0))

        # Pattern 2: Volume-price divergence (quiet accumulation).
        pre = path.loc[(path["ts"] < entry_ts) & (path["ts"] >= entry_ts - timedelta(minutes=20))].copy()
        post10 = path.loc[(path["ts"] >= entry_ts) & (path["ts"] <= entry_ts + timedelta(minutes=10))].copy()
        pre_avg = float(pd.to_numeric(pre["vol"], errors="coerce").dropna().mean()) if not pre.empty else None
        post_sum = float(pd.to_numeric(post10["vol"], errors="coerce").dropna().sum()) if not post10.empty else None
        exp_10 = float(pre_avg * 10.0) if pre_avg is not None else None
        rvol = _safe_div(post_sum, exp_10) if (post_sum is not None and exp_10 and exp_10 > 0) else None
        hi10 = float(pd.to_numeric(post10["high_px"], errors="coerce").max()) if not post10.empty else None
        lo10 = float(pd.to_numeric(post10["low_px"], errors="coerce").min()) if not post10.empty else None
        range10 = ((hi10 - lo10) / entry_px * 100.0) if (hi10 is not None and lo10 is not None and entry_px > 0) else None
        out["rvol_10m"] = rvol
        out["range_10m_pct"] = range10
        out["sig_volume_divergence"] = int((rvol is not None) and (rvol >= 3.0) and (range10 is not None) and (range10 <= 1.0) and (ret10 is not None) and (abs(ret10) <= 2.0))

        # Pattern 3: Leader-lag catch-up (ITM+ATM lead, OTM lags).
        atm = float(e.get("atm_strike")) if pd.notna(e.get("atm_strike")) else None
        step = float(e.get("strike_step")) if pd.notna(e.get("strike_step")) else None
        itm = None
        if atm is not None and step is not None and step > 0:
            itm = (atm - step) if side == "CE" else (atm + step)
        atm_entry_px = pmap.get((sym, d, exp, side, entry_ts, float(atm))) if atm is not None else None
        itm_entry_px = pmap.get((sym, d, exp, side, entry_ts, float(itm))) if itm is not None else None
        atm_path = cpaths.get((sym, d, exp, side, float(atm))) if atm is not None else None
        itm_path = cpaths.get((sym, d, exp, side, float(itm))) if itm is not None else None
        atm_ret10 = _ret_over(atm_path, entry_ts, float(atm_entry_px), 10) if (atm_path is not None and atm_entry_px) else None
        itm_ret10 = _ret_over(itm_path, entry_ts, float(itm_entry_px), 10) if (itm_path is not None and itm_entry_px) else None
        lag_gap = None
        if atm_ret10 is not None and itm_ret10 is not None and ret10 is not None:
            lag_gap = float(((atm_ret10 + itm_ret10) * 0.5) - ret10)
        out["atm_ret_10m_pct"] = atm_ret10
        out["itm_ret_10m_pct"] = itm_ret10
        out["lag_gap_10m_pct"] = lag_gap
        out["sig_leader_lag_strict"] = int((itm_ret10 is not None) and (itm_ret10 >= 10.0) and (atm_ret10 is not None) and (atm_ret10 >= 5.0) and (ret10 is not None) and (ret10 <= 0.0))

        # Pattern 4: Order-flow imbalance proxy (absorption).
        post15 = path.loc[(path["ts"] >= entry_ts) & (path["ts"] <= entry_ts + timedelta(minutes=15))].copy()
        buy_vol = float(pd.to_numeric(post15.loc[pd.to_numeric(post15["close_px"], errors="coerce") >= pd.to_numeric(post15["open_px"], errors="coerce"), "vol"], errors="coerce").dropna().sum()) if not post15.empty else 0.0
        sell_vol = float(pd.to_numeric(post15.loc[pd.to_numeric(post15["close_px"], errors="coerce") < pd.to_numeric(post15["open_px"], errors="coerce"), "vol"], errors="coerce").dropna().sum()) if not post15.empty else 0.0
        # Cap extreme ratios when sell volume is near-zero to avoid unstable quantiles.
        imb = float((buy_vol + 1.0) / (sell_vol + 1.0))
        imb = float(min(imb, 20.0))
        lo15 = float(pd.to_numeric(post15["low_px"], errors="coerce").min()) if not post15.empty else None
        draw15 = ((lo15 / entry_px - 1.0) * 100.0) if (lo15 is not None and entry_px > 0) else None
        out["buy_sell_vol_ratio_15m"] = imb
        out["drawdown_15m_pct"] = draw15
        out["sig_orderflow_absorb"] = int((imb >= 1.3) and (draw15 is not None) and (draw15 <= -0.5) and (ret15 is not None) and (ret15 >= 0.0))

        # Gemini Pattern: 15m volume front-running (completed bar just before entry).
        prev_bar_ts = pd.to_datetime(entry_ts).floor("15min") - timedelta(minutes=15)
        vr15, br15 = bar_map.get((sym, exp, side, strike, prev_bar_ts), (None, None))
        out["pre15m_vol_ratio"] = vr15
        out["pre15m_bar_ret_pct"] = br15
        out["sig_15m_front_running"] = int((vr15 is not None) and (vr15 >= 3.0) and (br15 is not None) and (abs(float(br15)) <= 1.0))

        # Gemini Pattern: 1m OI squeeze + breakout trigger.
        pre15 = path.loc[(path["ts"] < entry_ts) & (path["ts"] >= entry_ts - timedelta(minutes=15))].copy()
        post5 = path.loc[(path["ts"] >= entry_ts) & (path["ts"] <= entry_ts + timedelta(minutes=5))].copy()
        pre15_high = float(pd.to_numeric(pre15["high_px"], errors="coerce").max()) if not pre15.empty else None
        post5_high = float(pd.to_numeric(post5["high_px"], errors="coerce").max()) if not post5.empty else None
        oi5 = float(pd.to_numeric(post5["oi"], errors="coerce").dropna().iloc[-1]) if not post5.empty and pd.to_numeric(post5["oi"], errors="coerce").dropna().shape[0] > 0 else None
        oi_drop_5 = ((oi5 - oi_entry) / oi_entry * 100.0) if (oi5 is not None and oi_entry > 0) else None
        breakout_1m = (pre15_high is not None and post5_high is not None and post5_high > pre15_high)
        out["pre15_high_px"] = pre15_high
        out["post5_high_px"] = post5_high
        out["oi_drop_5m_pct"] = oi_drop_5
        out["sig_1m_oi_squeeze_breakout"] = int(bool(breakout_1m) and (oi_drop_5 is not None) and (oi_drop_5 <= -5.0))

        # Multi-timeframe context (15m + EOD from underlying lane).
        dctx = day_map.get((sym, d), {})
        bside = int(pd.to_numeric(pd.Series([dctx.get("break_side")]), errors="coerce").fillna(0).iloc[0])
        side_align = int((side == "CE" and bside > 0) or (side == "PE" and bside < 0))
        reentry = int(pd.to_numeric(pd.Series([dctx.get("reentry_1015")]), errors="coerce").fillna(0).iloc[0])
        align15 = int(pd.to_numeric(pd.Series([dctx.get("post_break_15m_align")]), errors="coerce").fillna(0).iloc[0])
        accel1h = int(pd.to_numeric(pd.Series([dctx.get("accel_1h")]), errors="coerce").fillna(0).iloc[0])
        prev_trend = int(pd.to_numeric(pd.Series([dctx.get("prev_trend_sign")]), errors="coerce").fillna(0).iloc[0])
        prev_abs = float(pd.to_numeric(pd.Series([dctx.get("prev_absret1")]), errors="coerce").fillna(np.nan).iloc[0]) if pd.notna(dctx.get("prev_absret1")) else None
        prev_abs_q70 = float(pd.to_numeric(pd.Series([dctx.get("eod_prev_absret_q70")]), errors="coerce").fillna(np.nan).iloc[0]) if pd.notna(dctx.get("eod_prev_absret_q70")) else None
        out["ctx_side_align"] = side_align
        out["ctx_15m_clean_align"] = int((side_align == 1) and (reentry == 0) and (align15 == 1))
        out["ctx_15m_break_clean"] = int((reentry == 0) and (bside != 0))
        out["ctx_1h_accel"] = accel1h
        out["ctx_eod_trend_align"] = int((side_align == 1) and (prev_trend == bside) and (bside != 0))
        out["ctx_eod_absret_high"] = int((prev_abs is not None) and (prev_abs_q70 is not None) and (prev_abs >= prev_abs_q70))
        comp = dctx.get("compression_ratio_3v20")
        comp_ok = (comp is not None) and pd.notna(comp)
        out["eod_compression_ratio_3v20"] = _round(comp, 8) if comp_ok else None
        out["sig_eod_compression_spring"] = int(comp_ok and (float(comp) <= 0.75))

        rows.append(out)
    return pd.DataFrame(rows)


def _pattern_stats(df: pd.DataFrame, sig_col: str, window_min: int, min_support: int = 8) -> Dict[str, Any]:
    if df.empty or sig_col not in df.columns:
        return {"signal": sig_col, "window_min": int(window_min), "signals": 0}
    m = pd.to_numeric(df[sig_col], errors="coerce").fillna(0).astype(int) == 1
    n = int(m.sum())
    base15 = float(pd.to_numeric(df["hit_1p5x"], errors="coerce").fillna(0).mean())
    base2 = float(pd.to_numeric(df["hit_2p0x"], errors="coerce").fillna(0).mean())
    base5 = float(pd.to_numeric(df["hit_5p0x"], errors="coerce").fillna(0).mean())
    if n < min_support:
        return {
            "signal": sig_col,
            "window_min": int(window_min),
            "signals": n,
            "baseline_hit_1p5x": base15,
            "baseline_hit_2x": base2,
            "baseline_hit_5x": base5,
            "insufficient_support": True,
        }
    sub = df.loc[m].copy()
    hit15 = float(pd.to_numeric(sub["hit_1p5x"], errors="coerce").fillna(0).mean())
    hit2 = float(pd.to_numeric(sub["hit_2p0x"], errors="coerce").fillna(0).mean())
    hit5 = float(pd.to_numeric(sub["hit_5p0x"], errors="coerce").fillna(0).mean())
    t15 = pd.to_numeric(sub.loc[pd.to_numeric(sub["hit_1p5x"], errors="coerce").fillna(0) == 1, "ttm_1p5x_min"], errors="coerce").dropna()
    t2 = pd.to_numeric(sub.loc[pd.to_numeric(sub["hit_2p0x"], errors="coerce").fillna(0) == 1, "ttm_2p0x_min"], errors="coerce").dropna()
    pre15 = pd.to_numeric(sub.loc[pd.to_numeric(sub["hit_1p5x"], errors="coerce").fillna(0) == 1, "ttm_1p5x_min"], errors="coerce").dropna()
    pre2 = pd.to_numeric(sub.loc[pd.to_numeric(sub["hit_2p0x"], errors="coerce").fillna(0) == 1, "ttm_2p0x_min"], errors="coerce").dropna()
    prehit15 = float((pre15 > float(window_min)).mean()) if not pre15.empty else None
    prehit2 = float((pre2 > float(window_min)).mean()) if not pre2.empty else None

    seg_rows: Dict[str, Any] = {}
    for seg, g in sub.groupby("segment", sort=False):
        seg_rows[str(seg)] = {
            "sample": int(len(g)),
            "hit_1p5x": float(pd.to_numeric(g["hit_1p5x"], errors="coerce").fillna(0).mean()),
            "hit_2x": float(pd.to_numeric(g["hit_2p0x"], errors="coerce").fillna(0).mean()),
            "hit_5x": float(pd.to_numeric(g["hit_5p0x"], errors="coerce").fillna(0).mean()),
        }

    def _ctx(mask: pd.Series) -> Dict[str, Any]:
        mm = m & mask.fillna(False)
        k = int(mm.sum())
        if k == 0:
            return {"signals": 0}
        gg = df.loc[mm]
        return {
            "signals": k,
            "hit_1p5x": float(pd.to_numeric(gg["hit_1p5x"], errors="coerce").fillna(0).mean()),
            "hit_2x": float(pd.to_numeric(gg["hit_2p0x"], errors="coerce").fillna(0).mean()),
            "lift_2x_vs_signal": _safe_div(float(pd.to_numeric(gg["hit_2p0x"], errors="coerce").fillna(0).mean()), hit2) if hit2 > 0 else None,
        }

    return _jsonify(
        {
            "signal": sig_col,
            "window_min": int(window_min),
            "signals": n,
            "baseline_hit_1p5x": base15,
            "baseline_hit_2x": base2,
            "baseline_hit_5x": base5,
            "hit_1p5x": hit15,
            "hit_2x": hit2,
            "hit_5x": hit5,
            "lift_1p5x": _safe_div(hit15, base15) if base15 > 0 else None,
            "lift_2x": _safe_div(hit2, base2) if base2 > 0 else None,
            "lift_5x": _safe_div(hit5, base5) if base5 > 0 else None,
            "median_ttm_1p5x_min": float(t15.median()) if not t15.empty else None,
            "median_ttm_2x_min": float(t2.median()) if not t2.empty else None,
            "prehit_1p5x_rate_signal_before_target": prehit15,
            "prehit_2x_rate_signal_before_target": prehit2,
            "by_segment": seg_rows,
            "with_15m_clean_align": _ctx(pd.to_numeric(df["ctx_15m_clean_align"], errors="coerce").fillna(0).astype(int) == 1),
            "with_1h_accel": _ctx(pd.to_numeric(df["ctx_1h_accel"], errors="coerce").fillna(0).astype(int) == 1),
            "with_eod_trend_align": _ctx(pd.to_numeric(df["ctx_eod_trend_align"], errors="coerce").fillna(0).astype(int) == 1),
            "with_eod_absret_high": _ctx(pd.to_numeric(df["ctx_eod_absret_high"], errors="coerce").fillna(0).astype(int) == 1),
        }
    )


def _rank_patterns(stats: List[Dict[str, Any]], min_support: int = 10) -> List[Dict[str, Any]]:
    rows = [r for r in stats if int(r.get("signals", 0) or 0) >= int(min_support)]
    rows = sorted(
        rows,
        key=lambda x: (
            float(x.get("lift_2x") or 0.0),
            float(x.get("prehit_2x_rate_signal_before_target") or 0.0),
            int(x.get("signals", 0) or 0),
        ),
        reverse=True,
    )
    return _jsonify(rows)


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_underlying_panel(con)
        opt = _load_contract_panel(con)
        prev = _load_prev_eod(con)
    finally:
        con.close()
    if panel.empty or opt.empty:
        return {"ok": False, "error": "missing panel/contract data"}

    fex = _front_expiry(opt)
    front_opt = opt.merge(fex, on=["symbol", "d"], how="inner")
    front_opt = front_opt.loc[front_opt["expiry_date"] == front_opt["front_expiry"]].copy()
    entries = _build_entry_universe(front_opt)
    if entries.empty:
        return {"ok": False, "error": "no OTM entry universe"}

    day = _build_day_features(panel)
    day = day.merge(prev, on=["symbol", "d"], how="left")
    day = _add_breadth(day)
    day = _add_eod_compression_features(day, panel)
    feats = _build_pattern_rows(front_opt, entries, day)
    if feats.empty:
        return {"ok": False, "error": "no feature rows"}

    # Adaptive leader-lag from data quantile.
    lag_q80 = float(pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce").dropna().quantile(0.80)) if pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce").dropna().shape[0] > 0 else 0.0
    feats["sig_leader_lag_adaptive"] = (
        (pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce") >= lag_q80)
        & (pd.to_numeric(feats["atm_ret_10m_pct"], errors="coerce") > 0)
        & (pd.to_numeric(feats["itm_ret_10m_pct"], errors="coerce") > 0)
        & (pd.to_numeric(feats["ret_10m_pct"], errors="coerce") <= 2.0)
    ).fillna(False).astype(int)

    # Gemini pattern adaptives.
    comp_q35 = float(pd.to_numeric(feats["eod_compression_ratio_3v20"], errors="coerce").dropna().quantile(0.35)) if pd.to_numeric(feats["eod_compression_ratio_3v20"], errors="coerce").dropna().shape[0] > 0 else 0.85
    pre15_vol_q80 = float(pd.to_numeric(feats["pre15m_vol_ratio"], errors="coerce").dropna().quantile(0.80)) if pd.to_numeric(feats["pre15m_vol_ratio"], errors="coerce").dropna().shape[0] > 0 else 2.0
    pre15_ret_abs_q40 = float(pd.to_numeric(feats["pre15m_bar_ret_pct"], errors="coerce").abs().dropna().quantile(0.40)) if pd.to_numeric(feats["pre15m_bar_ret_pct"], errors="coerce").abs().dropna().shape[0] > 0 else 1.0
    oi5_q25 = float(pd.to_numeric(feats["oi_drop_5m_pct"], errors="coerce").dropna().quantile(0.25)) if pd.to_numeric(feats["oi_drop_5m_pct"], errors="coerce").dropna().shape[0] > 0 else -4.0

    feats["sig_eod_compression_spring_adaptive"] = (
        (pd.to_numeric(feats["eod_compression_ratio_3v20"], errors="coerce") <= comp_q35)
        & (pd.to_numeric(feats["eod_compression_ratio_3v20"], errors="coerce") < 1.0)
    ).fillna(False).astype(int)

    feats["sig_15m_front_running_adaptive"] = (
        (pd.to_numeric(feats["pre15m_vol_ratio"], errors="coerce") >= pre15_vol_q80)
        & (pd.to_numeric(feats["pre15m_bar_ret_pct"], errors="coerce").abs() <= max(1.0, pre15_ret_abs_q40))
    ).fillna(False).astype(int)

    breakout_now = (
        (pd.to_numeric(feats["post5_high_px"], errors="coerce") > pd.to_numeric(feats["pre15_high_px"], errors="coerce"))
    ).fillna(False)
    feats["sig_1m_oi_squeeze_breakout_adaptive"] = (
        breakout_now
        & (pd.to_numeric(feats["oi_drop_5m_pct"], errors="coerce") <= min(-3.0, oi5_q25))
    ).fillna(False).astype(int)

    feats["sig_combo_eod15m1m_strict"] = (
        (pd.to_numeric(feats["sig_eod_compression_spring"], errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(feats["sig_15m_front_running"], errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(feats["sig_1m_oi_squeeze_breakout"], errors="coerce").fillna(0).astype(int) == 1)
    ).astype(int)
    feats["sig_combo_eod15m1m_adaptive"] = (
        (pd.to_numeric(feats["sig_eod_compression_spring_adaptive"], errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(feats["sig_15m_front_running_adaptive"], errors="coerce").fillna(0).astype(int) == 1)
        & (pd.to_numeric(feats["sig_1m_oi_squeeze_breakout_adaptive"], errors="coerce").fillna(0).astype(int) == 1)
    ).astype(int)
    # Adaptive pattern thresholds for higher support while keeping behavior intent.
    oi_q20 = float(pd.to_numeric(feats["oi_drop_30m_pct"], errors="coerce").dropna().quantile(0.20)) if pd.to_numeric(feats["oi_drop_30m_pct"], errors="coerce").dropna().shape[0] > 0 else -5.0
    rvol_q80 = float(pd.to_numeric(feats["rvol_10m"], errors="coerce").dropna().quantile(0.80)) if pd.to_numeric(feats["rvol_10m"], errors="coerce").dropna().shape[0] > 0 else 1.5
    range_q40 = float(pd.to_numeric(feats["range_10m_pct"], errors="coerce").dropna().quantile(0.40)) if pd.to_numeric(feats["range_10m_pct"], errors="coerce").dropna().shape[0] > 0 else 2.0
    lag_q70 = float(pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce").dropna().quantile(0.70)) if pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce").dropna().shape[0] > 0 else lag_q80
    imb_q70 = float(pd.to_numeric(feats["buy_sell_vol_ratio_15m"], errors="coerce").dropna().quantile(0.70)) if pd.to_numeric(feats["buy_sell_vol_ratio_15m"], errors="coerce").dropna().shape[0] > 0 else 1.1
    dd_q40 = float(pd.to_numeric(feats["drawdown_15m_pct"], errors="coerce").dropna().quantile(0.40)) if pd.to_numeric(feats["drawdown_15m_pct"], errors="coerce").dropna().shape[0] > 0 else -0.2

    feats["sig_oi_hollow_adaptive"] = (
        (pd.to_numeric(feats["oi_drop_30m_pct"], errors="coerce") <= oi_q20)
        & (pd.to_numeric(feats["oi_drop_30m_pct"], errors="coerce") < 0)
        & (pd.to_numeric(feats["ret_30m_pct"], errors="coerce") >= -0.5)
        & (pd.to_numeric(feats["ret_30m_pct"], errors="coerce") <= 4.0)
    ).fillna(False).astype(int)

    feats["sig_volume_divergence_adaptive"] = (
        (pd.to_numeric(feats["rvol_10m"], errors="coerce") >= rvol_q80)
        & (pd.to_numeric(feats["range_10m_pct"], errors="coerce") <= range_q40)
        & (pd.to_numeric(feats["ret_10m_pct"], errors="coerce").abs() <= 3.0)
    ).fillna(False).astype(int)

    feats["sig_leader_lag_adaptive"] = (
        (pd.to_numeric(feats["lag_gap_10m_pct"], errors="coerce") >= lag_q70)
        & (pd.to_numeric(feats["atm_ret_10m_pct"], errors="coerce") >= 0.5)
        & (pd.to_numeric(feats["itm_ret_10m_pct"], errors="coerce") >= 1.0)
        & (pd.to_numeric(feats["ret_10m_pct"], errors="coerce") <= 2.5)
    ).fillna(False).astype(int)

    feats["sig_orderflow_absorb_adaptive"] = (
        (pd.to_numeric(feats["buy_sell_vol_ratio_15m"], errors="coerce") >= imb_q70)
        & (pd.to_numeric(feats["drawdown_15m_pct"], errors="coerce") <= dd_q40)
        & (pd.to_numeric(feats["ret_15m_pct"], errors="coerce") >= -0.2)
    ).fillna(False).astype(int)

    pattern_cfg = [
        ("sig_oi_hollow", 30),
        ("sig_oi_hollow_adaptive", 30),
        ("sig_volume_divergence", 10),
        ("sig_volume_divergence_adaptive", 10),
        ("sig_leader_lag_strict", 10),
        ("sig_leader_lag_adaptive", 10),
        ("sig_orderflow_absorb", 15),
        ("sig_orderflow_absorb_adaptive", 15),
        ("sig_eod_compression_spring", 1),
        ("sig_eod_compression_spring_adaptive", 1),
        ("sig_15m_front_running", 15),
        ("sig_15m_front_running_adaptive", 15),
        ("sig_1m_oi_squeeze_breakout", 5),
        ("sig_1m_oi_squeeze_breakout_adaptive", 5),
        ("sig_combo_eod15m1m_strict", 15),
        ("sig_combo_eod15m1m_adaptive", 15),
    ]

    stats = [_pattern_stats(feats, c, w, min_support=8) for c, w in pattern_cfg]
    ranked = _rank_patterns(stats, min_support=8)

    confirmed = []
    for r in ranked:
        if float(r.get("lift_2x") or 0.0) >= 1.25 and float(r.get("prehit_2x_rate_signal_before_target") or 0.0) >= 0.60:
            confirmed.append(
                {
                    "signal": r.get("signal"),
                    "signals": r.get("signals"),
                    "lift_2x": r.get("lift_2x"),
                    "prehit_2x": r.get("prehit_2x_rate_signal_before_target"),
                    "hit_2x": r.get("hit_2x"),
                }
            )

    out = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "Hidden signal pre-bigmove research (OI hollow, volume divergence, leader-lag, orderflow absorb) with 1m/15m/EOD context",
        "source_1m": SRC,
        "coverage": {
            "period_start": str(feats["d"].min()),
            "period_end": str(feats["d"].max()),
            "days": int(feats["d"].nunique()),
            "symbols": int(feats["symbol"].nunique()),
            "front_contract_rows": int(len(front_opt)),
            "entries_otm": int(len(entries)),
            "feature_rows": int(len(feats)),
            "segment_counts": _jsonify(feats["segment"].value_counts().to_dict()),
        },
        "targets_baseline": {
            "hit_1p5x": float(pd.to_numeric(feats["hit_1p5x"], errors="coerce").fillna(0).mean()),
            "hit_2x": float(pd.to_numeric(feats["hit_2p0x"], errors="coerce").fillna(0).mean()),
            "hit_5x": float(pd.to_numeric(feats["hit_5p0x"], errors="coerce").fillna(0).mean()),
        },
        "adaptive_thresholds": {
            "lag_gap_10m_q80_pct": lag_q80,
            "lag_gap_10m_q70_pct": lag_q70,
            "oi_drop_30m_q20_pct": oi_q20,
            "rvol_10m_q80": rvol_q80,
            "range_10m_q40_pct": range_q40,
            "imbalance_15m_q70": imb_q70,
            "drawdown_15m_q40_pct": dd_q40,
            "eod_compression_q35_ratio": comp_q35,
            "pre15m_vol_ratio_q80": pre15_vol_q80,
            "pre15m_bar_absret_q40": pre15_ret_abs_q40,
            "oi_drop_5m_q25_pct": oi5_q25,
        },
        "pattern_stats": _jsonify(stats),
        "pattern_rank_by_2x_lift": _jsonify(ranked),
        "confirmed_pre_bigmove_patterns": _jsonify(confirmed),
    }
    return _jsonify(out)


def _to_md(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        return f"# Hidden Signal Pre-Bigmove Research\n\n- Failed\n- error: `{r.get('error')}`\n"
    lines: List[str] = []
    lines.append("# Hidden Signal Pre-Bigmove Research (1m/15m/EOD)")
    lines.append("")
    lines.append(f"- Generated: `{r.get('generated_at')}`")
    lines.append(f"- Source: `{r.get('source_1m')}`")
    lines.append(f"- Coverage: `{r.get('coverage')}`")
    lines.append(f"- Baseline targets: `{r.get('targets_baseline')}`")
    lines.append(f"- Adaptive thresholds: `{r.get('adaptive_thresholds')}`")
    lines.append("")
    lines.append("## Pattern Ranking (2x Lift)")
    for row in (r.get("pattern_rank_by_2x_lift") or [])[:10]:
        lines.append(
            f"- `{row.get('signal')}` | signals `{row.get('signals')}` | hit2x `{_round(row.get('hit_2x'))}` | "
            f"lift2x `{_round(row.get('lift_2x'))}` | prehit2x `{_round(row.get('prehit_2x_rate_signal_before_target'))}`"
        )
    lines.append("")
    lines.append("## Confirmed Pre-Bigmove Patterns")
    lines.append(f"- `{r.get('confirmed_pre_bigmove_patterns')}`")
    lines.append("")
    lines.append("## Full Pattern Stats")
    lines.append(f"- `{r.get('pattern_stats')}`")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    r = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_hidden_signal_preblast_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_hidden_signal_preblast_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_hidden_signal_preblast_research_latest.json"
    latest_md = LOG_DIR / "sandbox_hidden_signal_preblast_research_latest.md"
    out_json.write_text(json.dumps(r, ensure_ascii=True, indent=2), encoding="utf-8")
    out_md.write_text(_to_md(r), encoding="utf-8")
    latest_json.write_text(json.dumps(r, ensure_ascii=True, indent=2), encoding="utf-8")
    latest_md.write_text(_to_md(r), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={r.get('ok')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
