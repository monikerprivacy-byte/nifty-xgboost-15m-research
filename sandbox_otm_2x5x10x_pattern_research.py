#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

from sandbox_contract_1p3_1p5_2x_findings_research import (
    DB_PATH,
    _add_breadth,
    _build_day_features,
    _load_contract_panel,
    _load_prev_eod,
    _load_underlying_panel,
)


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"

ENTRY_HHMM_START = 9 * 60 + 30
ENTRY_HHMM_END = 9 * 60 + 32
ENTRY_CLOSE_MIN = 1.0
ENTRY_CLOSE_MAX = 120.0
ENTRY_MIN_VOL = 50.0
DEPTH_MIN = -4.0
DEPTH_MAX = 4.0

TARGETS = [2.0, 5.0, 10.0]
LEAD_TARGETS = [1.2, 1.5]
ALL_TARGETS = LEAD_TARGETS + TARGETS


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
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _front_expiry_per_day(opt: pd.DataFrame) -> pd.DataFrame:
    x = (
        opt.groupby(["symbol", "d"], as_index=False)["expiry_date"]
        .min()
        .rename(columns={"expiry_date": "front_expiry"})
    )
    return x


def _build_entries(front_opt: pd.DataFrame) -> pd.DataFrame:
    x = front_opt.copy()
    hm = x["ts"].dt.hour * 60 + x["ts"].dt.minute
    universe = x.loc[(hm >= ENTRY_HHMM_START) & (hm <= ENTRY_HHMM_END)].copy()
    if universe.empty:
        return universe

    # Build ATM/step map from full universe at each timestamp.
    mkeys = ["symbol", "d", "expiry_date", "option_type", "ts"]
    atm_map: Dict[Tuple[Any, ...], float] = {}
    step_map: Dict[Tuple[Any, ...], float] = {}
    for k, g in universe.groupby(mkeys, sort=False):
        g = g.sort_values("strike")
        ul = float(pd.to_numeric(g["ul_px"], errors="coerce").median())
        s = pd.to_numeric(g["strike"], errors="coerce").dropna().to_numpy()
        if len(s) == 0:
            continue
        atm_idx = int(np.argmin(np.abs(s - ul)))
        atm = float(s[atm_idx])
        us = np.unique(np.sort(s))
        if len(us) >= 2:
            diffs = np.diff(us)
            diffs = diffs[diffs > 0]
            step = float(np.median(diffs)) if len(diffs) else 1.0
        else:
            step = 1.0
        atm_map[k] = atm
        step_map[k] = step if step > 0 else 1.0

    entries = universe.loc[
        universe["close_px"].between(ENTRY_CLOSE_MIN, ENTRY_CLOSE_MAX)
        & (pd.to_numeric(universe["vol"], errors="coerce").fillna(0.0) >= ENTRY_MIN_VOL)
    ].copy()
    if entries.empty:
        return entries

    entries = entries.sort_values("ts").drop_duplicates(
        subset=["symbol", "d", "expiry_date", "option_type", "strike"], keep="first"
    )

    def _map_atm(r: pd.Series) -> Tuple[Optional[float], Optional[float]]:
        k = (r["symbol"], r["d"], r["expiry_date"], r["option_type"], r["ts"])
        return atm_map.get(k), step_map.get(k)

    mapped = entries.apply(_map_atm, axis=1, result_type="expand")
    mapped.columns = ["atm_strike", "strike_step"]
    entries = pd.concat([entries.reset_index(drop=True), mapped.reset_index(drop=True)], axis=1)
    entries["strike_step"] = pd.to_numeric(entries["strike_step"], errors="coerce").fillna(1.0)

    ce_mask = entries["option_type"] == "CE"
    pe_mask = entries["option_type"] == "PE"
    entries["signed_otm_points"] = 0.0
    entries.loc[ce_mask, "signed_otm_points"] = (
        pd.to_numeric(entries.loc[ce_mask, "strike"], errors="coerce")
        - pd.to_numeric(entries.loc[ce_mask, "atm_strike"], errors="coerce")
    )
    entries.loc[pe_mask, "signed_otm_points"] = (
        pd.to_numeric(entries.loc[pe_mask, "atm_strike"], errors="coerce")
        - pd.to_numeric(entries.loc[pe_mask, "strike"], errors="coerce")
    )
    entries["moneyness_depth"] = entries["signed_otm_points"] / entries["strike_step"].replace(0, 1.0)
    entries["abs_moneyness_pct"] = (
        (pd.to_numeric(entries["strike"], errors="coerce") - pd.to_numeric(entries["ul_px"], errors="coerce")).abs()
        / pd.to_numeric(entries["ul_px"], errors="coerce").replace(0, np.nan)
        * 100.0
    )

    def _bucket(depth: float) -> str:
        if pd.isna(depth):
            return "UNK"
        d = float(depth)
        if abs(d) <= 0.5:
            return "ATM"
        if d > 0.5 and d <= 2.5:
            return "OTM_NEAR"
        if d > 2.5:
            return "OTM_DEEP"
        if d < -0.5 and d >= -2.5:
            return "ITM_NEAR"
        return "ITM_DEEP"

    entries["moneyness_bucket"] = entries["moneyness_depth"].apply(_bucket)
    entries["is_otm"] = entries["moneyness_bucket"].isin(["OTM_NEAR", "OTM_DEEP"]).astype(int)
    entries["is_atm"] = (entries["moneyness_bucket"] == "ATM").astype(int)
    entries["is_itm"] = entries["moneyness_bucket"].isin(["ITM_NEAR", "ITM_DEEP"]).astype(int)
    # User-locked run: only ATM +/-4 strike depth band.
    entries = entries.loc[
        pd.to_numeric(entries["moneyness_depth"], errors="coerce").between(DEPTH_MIN, DEPTH_MAX, inclusive="both")
    ].copy()
    return entries.reset_index(drop=True)


def _first_touch(path: pd.DataFrame, entry_ts: pd.Timestamp, target_px: float) -> Tuple[Optional[float], Optional[pd.Timestamp]]:
    p = path.loc[path["ts"] >= entry_ts, ["ts", "high_px"]].copy()
    if p.empty:
        return None, None
    highs = pd.to_numeric(p["high_px"], errors="coerce").to_numpy()
    mask = highs >= float(target_px)
    if not mask.any():
        return None, None
    i = int(np.argmax(mask))
    hit_ts = pd.to_datetime(p.iloc[i]["ts"])
    ttm = float((hit_ts - entry_ts).total_seconds() / 60.0)
    return ttm, hit_ts


def _compute_outcomes(front_opt: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    if entries.empty:
        return entries
    by_key: Dict[Tuple[Any, ...], pd.DataFrame] = {}
    for k, g in front_opt.groupby(["symbol", "d", "expiry_date", "option_type", "strike"], sort=False):
        by_key[k] = g.sort_values("ts")[["ts", "high_px"]].copy()

    rows: List[Dict[str, Any]] = []
    for _, e in entries.iterrows():
        key = (e["symbol"], e["d"], e["expiry_date"], e["option_type"], float(e["strike"]))
        path = by_key.get(key)
        if path is None or path.empty:
            continue
        entry_ts = pd.to_datetime(e["ts"])
        entry_px = float(e["close_px"])
        if entry_px <= 0:
            continue
        p = path.loc[path["ts"] >= entry_ts]
        if p.empty:
            continue
        max_mult = float(pd.to_numeric(p["high_px"], errors="coerce").max() / entry_px)

        out = e.to_dict()
        out["entry_px"] = entry_px
        out["max_mult"] = max_mult
        for t in ALL_TARGETS:
            tag = str(t).replace(".", "p")
            ttm, hit_ts = _first_touch(path, entry_ts, entry_px * float(t))
            out[f"hit_{tag}x"] = int(ttm is not None)
            out[f"ttm_{tag}x_min"] = ttm
            out[f"hit_ts_{tag}x"] = hit_ts
        rows.append(out)

    return pd.DataFrame(rows)


def _add_day_context(outcomes: pd.DataFrame, day_feat: pd.DataFrame) -> pd.DataFrame:
    x = outcomes.merge(day_feat, on=["symbol", "d"], how="left", suffixes=("", "_day"))
    x["break_present"] = (pd.to_numeric(x["break_side"], errors="coerce").fillna(0).astype(int) != 0).astype(int)
    x["same_break_side"] = (
        ((x["option_type"] == "CE") & (pd.to_numeric(x["break_side"], errors="coerce").fillna(0).astype(int) > 0))
        | ((x["option_type"] == "PE") & (pd.to_numeric(x["break_side"], errors="coerce").fillna(0).astype(int) < 0))
    ).astype(int)
    x["opp_break_side"] = (
        ((x["option_type"] == "CE") & (pd.to_numeric(x["break_side"], errors="coerce").fillna(0).astype(int) < 0))
        | ((x["option_type"] == "PE") & (pd.to_numeric(x["break_side"], errors="coerce").fillna(0).astype(int) > 0))
    ).astype(int)
    return x


def _attach_anchor_relations(x: pd.DataFrame) -> pd.DataFrame:
    gk = ["symbol", "d", "expiry_date", "option_type", "ts"]
    y = x.copy()
    y["group_key"] = y[gk].astype(str).agg("|".join, axis=1)

    # ATM anchor: nearest to depth 0.
    atm = y.loc[y["moneyness_bucket"] == "ATM"].copy()
    if not atm.empty:
        atm["abs_depth"] = pd.to_numeric(atm["moneyness_depth"], errors="coerce").abs()
        atm = atm.sort_values(["group_key", "abs_depth"]).drop_duplicates("group_key", keep="first")
        atm = atm[
            [
                "group_key",
                "max_mult",
                "ttm_1p2x_min",
                "ttm_1p5x_min",
                "ttm_2p0x_min",
                "ttm_5p0x_min",
            ]
        ].rename(
            columns={
                "max_mult": "atm_max_mult",
                "ttm_1p2x_min": "atm_ttm_1p2x_min",
                "ttm_1p5x_min": "atm_ttm_1p5x_min",
                "ttm_2p0x_min": "atm_ttm_2p0x_min",
                "ttm_5p0x_min": "atm_ttm_5p0x_min",
            }
        )
        y = y.merge(atm, on="group_key", how="left")

    # ITM-near anchor: closest ITM contract to ATM.
    itm = y.loc[y["moneyness_bucket"] == "ITM_NEAR"].copy()
    if not itm.empty:
        itm["abs_depth"] = pd.to_numeric(itm["moneyness_depth"], errors="coerce").abs()
        itm = itm.sort_values(["group_key", "abs_depth"]).drop_duplicates("group_key", keep="first")
        itm = itm[
            [
                "group_key",
                "max_mult",
                "ttm_1p2x_min",
                "ttm_1p5x_min",
                "ttm_2p0x_min",
            ]
        ].rename(
            columns={
                "max_mult": "itm_near_max_mult",
                "ttm_1p2x_min": "itm_ttm_1p2x_min",
                "ttm_1p5x_min": "itm_ttm_1p5x_min",
                "ttm_2p0x_min": "itm_ttm_2p0x_min",
            }
        )
        y = y.merge(itm, on="group_key", how="left")
    return y


def _rule_lifts(df: pd.DataFrame, target_col: str, min_support: int = 20) -> Dict[str, Any]:
    if df.empty:
        return {"target_col": target_col, "baseline_rate": 0.0, "rules": {}}

    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0.0)
    base = float(y.mean())
    rules = {
        "high_open_abs": pd.to_numeric(df["open_abs_pct"], errors="coerce") >= pd.to_numeric(df["open_abs_q70"], errors="coerce"),
        "high_open_vol": pd.to_numeric(df["open_vol_ratio20"], errors="coerce") >= pd.to_numeric(df["open_vol_ratio_q70"], errors="coerce"),
        "low_open_flip": pd.to_numeric(df["open_flip_rate"], errors="coerce") <= pd.to_numeric(df["open_flip_q30"], errors="coerce"),
        "break_present": pd.to_numeric(df["break_present"], errors="coerce").fillna(0).astype(int) == 1,
        "break_clean": (
            (pd.to_numeric(df["break_present"], errors="coerce").fillna(0).astype(int) == 1)
            & (pd.to_numeric(df["reentry_1015"], errors="coerce").fillna(0).astype(int) == 0)
        ),
        "align_15m": pd.to_numeric(df["post_break_15m_align"], errors="coerce").fillna(0).astype(int) == 1,
        "accel_1h": pd.to_numeric(df["accel_1h"], errors="coerce").fillna(0).astype(int) == 1,
        "same_break_side": pd.to_numeric(df["same_break_side"], errors="coerce").fillna(0).astype(int) == 1,
        "otm_deep": df["moneyness_bucket"] == "OTM_DEEP",
    }
    rules["combo_directional_core"] = rules["same_break_side"] & rules["high_open_vol"] & rules["accel_1h"]
    rules["combo_break_align"] = rules["same_break_side"] & rules["break_clean"] & rules["align_15m"]
    rules["combo_strong_open"] = rules["same_break_side"] & rules["high_open_abs"] & rules["high_open_vol"] & rules["accel_1h"]

    out_rules: Dict[str, Any] = {}
    for rn, rm in rules.items():
        m = rm.fillna(False)
        n = int(m.sum())
        if n < min_support:
            continue
        rate = float(y[m].mean())
        out_rules[rn] = {"signals": n, "rate": rate, "lift": _safe_div(rate, base)}

    return {"target_col": target_col, "baseline_rate": base, "rules": _jsonify(out_rules)}


def _timing_bucket(ts: pd.Timestamp) -> str:
    if pd.isna(ts):
        return "NA"
    hm = int(pd.to_datetime(ts).hour * 60 + pd.to_datetime(ts).minute)
    if hm < 10 * 60:
        return "09:30-10:00"
    if hm < 11 * 60:
        return "10:00-11:00"
    if hm < 12 * 60 + 30:
        return "11:00-12:30"
    if hm < 14 * 60:
        return "12:30-14:00"
    return "14:00-15:30"


def _threshold_block(otm: pd.DataFrame, threshold: float) -> Dict[str, Any]:
    tag = str(threshold).replace(".", "p")
    hit_col = f"hit_{tag}x"
    ttm_col = f"ttm_{tag}x_min"
    ts_col = f"hit_ts_{tag}x"

    y = pd.to_numeric(otm[hit_col], errors="coerce").fillna(0.0)
    hit_df = otm.loc[y == 1].copy()
    miss_df = otm.loc[y == 0].copy()

    by_bucket = {}
    for b, g in otm.groupby("moneyness_bucket", sort=False):
        yy = pd.to_numeric(g[hit_col], errors="coerce").fillna(0.0)
        t = pd.to_numeric(g.loc[yy == 1, ttm_col], errors="coerce").dropna()
        by_bucket[str(b)] = {
            "sample": int(len(g)),
            "hit_rate": float(yy.mean()),
            "median_ttm_min": float(t.median()) if not t.empty else None,
            "p75_ttm_min": float(t.quantile(0.75)) if not t.empty else None,
            "median_max_mult": float(pd.to_numeric(g["max_mult"], errors="coerce").median()),
        }

    timing = {}
    if not hit_df.empty:
        hb = hit_df[ts_col].apply(_timing_bucket).value_counts(normalize=False)
        for k, v in hb.items():
            timing[str(k)] = int(v)

    # ATM/ITM relation checks.
    rel = {}
    if not hit_df.empty:
        atm_lead_1p2 = pd.to_numeric(hit_df["atm_ttm_1p2x_min"], errors="coerce")
        atm_lead_1p5 = pd.to_numeric(hit_df["atm_ttm_1p5x_min"], errors="coerce")
        otm_ttm = pd.to_numeric(hit_df[ttm_col], errors="coerce")
        itm_lead_1p2 = pd.to_numeric(hit_df["itm_ttm_1p2x_min"], errors="coerce")

        rel = {
            "atm_max_mult_hit_median": float(pd.to_numeric(hit_df["atm_max_mult"], errors="coerce").median())
            if pd.to_numeric(hit_df["atm_max_mult"], errors="coerce").notna().any()
            else None,
            "atm_max_mult_miss_median": float(pd.to_numeric(miss_df["atm_max_mult"], errors="coerce").median())
            if not miss_df.empty and pd.to_numeric(miss_df["atm_max_mult"], errors="coerce").notna().any()
            else None,
            "itm_max_mult_hit_median": float(pd.to_numeric(hit_df["itm_near_max_mult"], errors="coerce").median())
            if pd.to_numeric(hit_df["itm_near_max_mult"], errors="coerce").notna().any()
            else None,
            "itm_max_mult_miss_median": float(pd.to_numeric(miss_df["itm_near_max_mult"], errors="coerce").median())
            if not miss_df.empty and pd.to_numeric(miss_df["itm_near_max_mult"], errors="coerce").notna().any()
            else None,
            "atm_1p2_before_otm_hit_rate": float(((atm_lead_1p2.notna()) & (atm_lead_1p2 <= otm_ttm)).mean()),
            "atm_1p5_before_otm_hit_rate": float(((atm_lead_1p5.notna()) & (atm_lead_1p5 <= otm_ttm)).mean()),
            "itm_1p2_before_otm_hit_rate": float(((itm_lead_1p2.notna()) & (itm_lead_1p2 <= otm_ttm)).mean()),
            "median_lead_min_otm_vs_atm1p2": float((otm_ttm - atm_lead_1p2).dropna().median())
            if (otm_ttm - atm_lead_1p2).dropna().shape[0] > 0
            else None,
        }

    # Day-level event vs non-event feature delta.
    cols = [
        "open_abs_pct",
        "open_range_pct",
        "open_flip_rate",
        "open_vol_ratio20",
        "open_imb_abs",
        "break_minute_from_0930",
        "ret_0930_0945_pct",
        "ret_0945_1000_pct",
        "first2h_ret_pct",
    ]
    day = (
        otm.groupby(["symbol", "d"], as_index=False)
        .agg(
            event=(hit_col, "max"),
            open_abs_pct=("open_abs_pct", "first"),
            open_range_pct=("open_range_pct", "first"),
            open_flip_rate=("open_flip_rate", "first"),
            open_vol_ratio20=("open_vol_ratio20", "first"),
            open_imb_abs=("open_imb_abs", "first"),
            break_minute_from_0930=("break_minute_from_0930", "first"),
            ret_0930_0945_pct=("ret_0930_0945_pct", "first"),
            ret_0945_1000_pct=("ret_0945_1000_pct", "first"),
            first2h_ret_pct=("first2h_ret_pct", "first"),
            break_present=("break_present", "first"),
            break_clean=("reentry_1015", "first"),
            align_15m=("post_break_15m_align", "first"),
            accel_1h=("accel_1h", "first"),
            same_side=("same_break_side", "mean"),
        )
        .copy()
    )
    day["break_clean"] = (pd.to_numeric(day["break_clean"], errors="coerce").fillna(1).astype(int) == 0).astype(int)
    evt = day.loc[pd.to_numeric(day["event"], errors="coerce").fillna(0).astype(int) == 1]
    non = day.loc[pd.to_numeric(day["event"], errors="coerce").fillna(0).astype(int) == 0]
    day_delta: Dict[str, Any] = {"event_days": int(len(evt)), "non_event_days": int(len(non))}
    for c in cols:
        ev = pd.to_numeric(evt[c], errors="coerce").dropna()
        nv = pd.to_numeric(non[c], errors="coerce").dropna()
        day_delta[c] = {
            "event_mean": float(ev.mean()) if not ev.empty else None,
            "non_event_mean": float(nv.mean()) if not nv.empty else None,
            "delta": float(ev.mean() - nv.mean()) if (not ev.empty and not nv.empty) else None,
        }
    for c in ["break_present", "break_clean", "align_15m", "accel_1h", "same_side"]:
        ev = pd.to_numeric(evt[c], errors="coerce").dropna()
        nv = pd.to_numeric(non[c], errors="coerce").dropna()
        day_delta[c] = {
            "event_rate": float(ev.mean()) if not ev.empty else None,
            "non_event_rate": float(nv.mean()) if not nv.empty else None,
            "delta": float(ev.mean() - nv.mean()) if (not ev.empty and not nv.empty) else None,
        }

    # Rule lift on OTM contracts.
    rule_lift = _rule_lifts(otm, hit_col, min_support=20 if threshold <= 2.0 else 10)

    return _jsonify(
        {
            "threshold": threshold,
            "otm_sample": int(len(otm)),
            "baseline_hit_rate": float(y.mean()),
            "median_ttm_hit_min": float(pd.to_numeric(hit_df[ttm_col], errors="coerce").median())
            if not hit_df.empty
            else None,
            "by_moneyness_bucket": by_bucket,
            "hit_time_buckets": timing,
            "atm_itm_relation": rel,
            "day_event_vs_non_event": day_delta,
            "rule_lifts": rule_lift,
        }
    )


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        panel = _load_underlying_panel(con)
        opt = _load_contract_panel(con)
        prev_eod = _load_prev_eod(con)
    finally:
        con.close()

    if panel.empty or opt.empty:
        return {"ok": False, "error": "No input data."}

    front = _front_expiry_per_day(opt)
    front_opt = opt.merge(front, on=["symbol", "d"], how="inner")
    front_opt = front_opt.loc[front_opt["expiry_date"] == front_opt["front_expiry"]].copy()

    entries = _build_entries(front_opt)
    if entries.empty:
        return {"ok": False, "error": "No entry universe after filters."}

    outcomes = _compute_outcomes(front_opt, entries)
    if outcomes.empty:
        return {"ok": False, "error": "No outcome rows built."}

    day_feat = _build_day_features(panel)
    day_feat = day_feat.merge(prev_eod, on=["symbol", "d"], how="left")
    day_feat = _add_breadth(day_feat)
    x = _add_day_context(outcomes, day_feat)
    x = _attach_anchor_relations(x)
    x = x.sort_values(["symbol", "d", "ts", "option_type", "strike"]).reset_index(drop=True)

    otm = x.loc[x["is_otm"] == 1].copy()
    if otm.empty:
        return {"ok": False, "error": "No OTM rows in universe."}

    thresholds = {}
    for t in TARGETS:
        thresholds[f"{t}x"] = _threshold_block(otm, t)

    out = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "OTM explosive move research (2x/5x/10x) with ATM/ITM relation + timing",
        "source_1m": "dhan_api_1m_180d",
        "filters": {
            "entry_window": "09:30-09:32",
            "front_expiry_only": True,
            "entry_close_band": [ENTRY_CLOSE_MIN, ENTRY_CLOSE_MAX],
            "entry_min_volume": ENTRY_MIN_VOL,
            "moneyness_depth_band": [DEPTH_MIN, DEPTH_MAX],
        },
        "coverage": {
            "panel_rows": int(len(panel)),
            "contract_rows": int(len(opt)),
            "front_contract_rows": int(len(front_opt)),
            "entry_rows": int(len(entries)),
            "outcome_rows": int(len(x)),
            "otm_rows": int(len(otm)),
            "days": int(x["d"].nunique()),
            "symbols": int(x["symbol"].nunique()),
            "period_start": str(x["d"].min()),
            "period_end": str(x["d"].max()),
        },
        "moneyness_mix": _jsonify(
            (
                x["moneyness_bucket"]
                .value_counts(dropna=False)
                .rename_axis("bucket")
                .reset_index(name="count")
                .to_dict(orient="records")
            )
        ),
        "threshold_results": _jsonify(thresholds),
    }
    return _jsonify(out)


def _to_md(r: Dict[str, Any]) -> str:
    if not r.get("ok"):
        return f"# OTM 2x/5x/10x Research\n\n- Failed\n- error: `{r.get('error')}`\n"
    lines: List[str] = []
    lines.append("# OTM 2x / 5x / 10x Deep Pattern Research")
    lines.append("")
    lines.append(f"- Generated: `{r.get('generated_at')}`")
    lines.append(f"- Source: `{r.get('source_1m')}`")
    lines.append(f"- Filters: `{r.get('filters')}`")
    cov = r.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: panel={cov.get('panel_rows')} | contracts={cov.get('contract_rows')} | "
        f"front={cov.get('front_contract_rows')} | entries={cov.get('entry_rows')} | "
        f"outcomes={cov.get('outcome_rows')} | otm={cov.get('otm_rows')}"
    )
    lines.append(f"- Period: `{cov.get('period_start')} -> {cov.get('period_end')}`")
    lines.append("")
    lines.append(f"- Moneyness mix: `{r.get('moneyness_mix')}`")
    lines.append("")

    for k, v in (r.get("threshold_results") or {}).items():
        lines.append(f"## Target {k}")
        lines.append(
            f"- OTM baseline hit rate: `{_round(v.get('baseline_hit_rate'))}` | "
            f"median TTM (hit): `{_round(v.get('median_ttm_hit_min'))} min`"
        )
        lines.append(f"- By moneyness: `{v.get('by_moneyness_bucket')}`")
        lines.append(f"- Hit time buckets: `{v.get('hit_time_buckets')}`")
        lines.append(f"- ATM/ITM relation: `{v.get('atm_itm_relation')}`")
        lines.append(f"- Day event vs non-event: `{v.get('day_event_vs_non_event')}`")
        rl = ((v.get("rule_lifts") or {}).get("rules") or {})
        if rl:
            top = sorted(rl.items(), key=lambda kv: float((kv[1] or {}).get("lift", 0.0)), reverse=True)[:10]
            lines.append("- Top rule lifts:")
            for rn, rv in top:
                lines.append(
                    f"  - {rn}: signals={rv.get('signals')}, rate={_round(rv.get('rate'))}, lift={_round(rv.get('lift'))}"
                )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    r = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_otm_2x5x10x_pattern_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_otm_2x5x10x_pattern_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_otm_2x5x10x_pattern_research_latest.json"
    latest_md = LOG_DIR / "sandbox_otm_2x5x10x_pattern_research_latest.md"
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
