#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

import sandbox_futures_ma_regime_research as futreg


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
INDEX_SET = {"NIFTY", "BANKNIFTY"}
TARGET_MULTS = (1.3, 1.5, 2.0)
GAP_FLAT_CUTOFF_PCT = 0.15


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return val
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _to_sign(x: Optional[float]) -> int:
    if x is None or pd.isna(x):
        return 0
    if float(x) > 0:
        return 1
    if float(x) < 0:
        return -1
    return 0


def _pct(a: float, b: float) -> Optional[float]:
    if a is None or b is None or pd.isna(a) or pd.isna(b) or abs(float(b)) <= 1e-9:
        return None
    return ((float(a) / float(b)) - 1.0) * 100.0


def _open_flip_rate(open_w: pd.DataFrame) -> float:
    r = (pd.to_numeric(open_w["px"], errors="coerce") / pd.to_numeric(open_w["px"], errors="coerce").shift(1) - 1.0).dropna() * 100.0
    s = r.apply(_to_sign)
    nz = s[s != 0]
    if len(nz) <= 1:
        return 1.0
    flips = int((nz.iloc[1:].to_numpy() != nz.iloc[:-1].to_numpy()).sum())
    return float(flips / max(1, len(nz) - 1))


def _source_rank_expr(column: str = "source") -> str:
    return futreg._source_rank_expr(column)


def load_options_1m() -> pd.DataFrame:
    rank_expr = _source_rank_expr("source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
    symbols_sql = ", ".join([f"'{s}'" for s in SYMBOLS])
    q = f"""
    with ranked as (
      select
        cast(ts as timestamp) as ts,
        cast(date as date) as date,
        symbol,
        option_type,
        cast(strike as double) as strike,
        cast(expiry_date as date) as expiry_date,
        cast(open as double) as open,
        cast(high as double) as high,
        cast(low as double) as low,
        cast(close as double) as close,
        cast(vol as double) as vol,
        cast(oi as double) as oi,
        cast(underlying_price as double) as underlying_price,
        source,
        {rank_expr} as src_rank
      from intraday_options_data
      where symbol in ({symbols_sql})
        and option_type in ('CE', 'PE')
        and lower(source) like '%1m%'
        and strike is not null
        and expiry_date is not null
        and close is not null
        and close > 0
        and high is not null
        and low is not null
        and underlying_price is not null
        and underlying_price > 0
    ),
    dedup as (
      select *
      from (
        select *,
               row_number() over (
                 partition by ts, symbol, option_type, expiry_date, strike
                 order by src_rank asc, source asc
               ) as rn
        from ranked
      )
      where rn = 1
    )
    select *
    from dedup
    order by symbol, ts, option_type, expiry_date, strike
    """
    df = con.execute(q).fetchdf()
    con.close()
    if df.empty:
        raise RuntimeError("No usable 1m option rows found in intraday_options_data.")
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)


def build_underlying_panel(options: pd.DataFrame) -> pd.DataFrame:
    u = (
        options.groupby(["symbol", "date", "ts"], sort=False)
        .agg(
            px=("underlying_price", "median"),
            ce_vol=("vol", lambda s: float(pd.to_numeric(options.loc[s.index, "vol"], errors="coerce").fillna(0.0)[options.loc[s.index, "option_type"].eq("CE")].sum())),
            pe_vol=("vol", lambda s: float(pd.to_numeric(options.loc[s.index, "vol"], errors="coerce").fillna(0.0)[options.loc[s.index, "option_type"].eq("PE")].sum())),
            total_contract_rows=("option_type", "size"),
        )
        .reset_index()
    )
    u["total_vol"] = pd.to_numeric(u["ce_vol"], errors="coerce").fillna(0.0) + pd.to_numeric(u["pe_vol"], errors="coerce").fillna(0.0)
    return u.sort_values(["symbol", "ts"]).reset_index(drop=True)


def _window_last(g: pd.DataFrame, start_hm: int, end_hm: int) -> Optional[float]:
    hm = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    w = g.loc[(hm >= start_hm) & (hm <= end_hm)].sort_values("ts")
    if w.empty:
        return None
    return float(w.iloc[-1]["px"])


def _window_first(g: pd.DataFrame, start_hm: int, end_hm: int) -> Optional[float]:
    hm = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    w = g.loc[(hm >= start_hm) & (hm <= end_hm)].sort_values("ts")
    if w.empty:
        return None
    return float(w.iloc[0]["px"])


def build_day_features(panel: pd.DataFrame) -> pd.DataFrame:
    daily_close = (
        panel.sort_values(["symbol", "ts"])
        .groupby(["symbol", "date"], sort=False)
        .agg(day_close=("px", "last"))
        .reset_index()
    )
    daily_close["prev_close"] = daily_close.groupby("symbol")["day_close"].shift(1)

    rows: List[Dict[str, Any]] = []
    for (sym, d), g in panel.groupby(["symbol", "date"], sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        ow = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(15, 29))].copy()
        cw = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(30, 45))].copy()
        if len(ow) < 10:
            continue

        p_open = float(ow.iloc[0]["px"])
        p_929 = float(ow.iloc[-1]["px"])
        p_931 = _window_last(g, 9 * 60 + 30, 9 * 60 + 32)
        p_945 = _window_last(g, 9 * 60 + 44, 9 * 60 + 46)
        p_1000 = _window_last(g, 9 * 60 + 59, 10 * 60 + 1)
        p_1030 = _window_last(g, 10 * 60 + 29, 10 * 60 + 31)
        p_1130 = _window_last(g, 11 * 60 + 29, 11 * 60 + 31)

        prev_row = daily_close.loc[(daily_close["symbol"] == sym) & (daily_close["date"] == d)]
        prev_close = float(prev_row.iloc[0]["prev_close"]) if (not prev_row.empty and pd.notna(prev_row.iloc[0]["prev_close"])) else None
        gap_pct = _pct(p_open, prev_close)
        gap_regime = "flat_gap"
        if gap_pct is not None and gap_pct >= GAP_FLAT_CUTOFF_PCT:
            gap_regime = "gap_up"
        elif gap_pct is not None and gap_pct <= -GAP_FLAT_CUTOFF_PCT:
            gap_regime = "gap_down"

        open_ret_pct = _pct(p_929, p_open)
        open_sign = _to_sign(open_ret_pct)
        gap_sign = _to_sign(gap_pct)
        open_hi = float(ow["px"].max())
        open_lo = float(ow["px"].min())
        open_range_pct = ((open_hi - open_lo) / p_open) * 100.0 if p_open > 0 else None
        open_flip = _open_flip_rate(ow)
        open_vol = float(pd.to_numeric(ow["total_vol"], errors="coerce").fillna(0.0).sum())
        ce_sum = float(pd.to_numeric(ow["ce_vol"], errors="coerce").fillna(0.0).sum())
        pe_sum = float(pd.to_numeric(ow["pe_vol"], errors="coerce").fillna(0.0).sum())
        open_imb_abs = abs((ce_sum - pe_sum) / (ce_sum + pe_sum + 1.0))

        break_side = 0
        break_ts: Optional[pd.Timestamp] = None
        break_px: Optional[float] = None
        if not cw.empty:
            for _, rr in cw.iterrows():
                px = float(rr["px"])
                if px > open_hi:
                    break_side = 1
                    break_ts = pd.Timestamp(rr["ts"])
                    break_px = px
                    break
                if px < open_lo:
                    break_side = -1
                    break_ts = pd.Timestamp(rr["ts"])
                    break_px = px
                    break

        post_break_15m_align = None
        if break_side != 0 and break_px is not None and p_1000 is not None:
            post_break_15m_align = int(_to_sign(_pct(p_1000, break_px)) == break_side)

        reentry_1015 = None
        if break_side != 0 and break_ts is not None:
            end_ts = pd.Timestamp.combine(pd.Timestamp(d), time(10, 15))
            later = g.loc[(g["ts"] > break_ts) & (g["ts"] <= end_ts)].copy()
            if later.empty:
                reentry_1015 = 0
            elif break_side > 0:
                reentry_1015 = int((later["px"] <= open_hi).any())
            else:
                reentry_1015 = int((later["px"] >= open_lo).any())

        ret_0930_0945_pct = _pct(p_945, p_931) if p_931 is not None and p_945 is not None else None
        first_hour_ret_pct = _pct(p_1030, p_931) if p_931 is not None and p_1030 is not None else None
        second_hour_ret_pct = _pct(p_1130, p_1030) if p_1030 is not None and p_1130 is not None else None

        accel_1h = 0
        if first_hour_ret_pct is not None and second_hour_ret_pct is not None:
            s1 = _to_sign(first_hour_ret_pct)
            s2 = _to_sign(second_hour_ret_pct)
            accel_1h = int((s1 != 0) and (s1 == s2) and (abs(float(second_hour_ret_pct)) >= abs(float(first_hour_ret_pct))))

        rows.append(
            {
                "symbol": sym,
                "date": d,
                "segment": "index" if sym in INDEX_SET else "stocks",
                "prev_close": prev_close,
                "open_px": p_open,
                "entry_underlying": p_931 if p_931 is not None else p_929,
                "gap_pct": gap_pct,
                "gap_sign": gap_sign,
                "gap_regime": gap_regime,
                "open_ret_pct": open_ret_pct,
                "open_sign": open_sign,
                "open_range_pct": open_range_pct,
                "open_flip_rate": open_flip,
                "open_vol": open_vol,
                "open_imb_abs": open_imb_abs,
                "break_side": break_side,
                "break_ts": break_ts,
                "break_px": break_px,
                "post_break_15m_align": post_break_15m_align,
                "reentry_1015": reentry_1015,
                "ret_0930_0945_pct": ret_0930_0945_pct,
                "first_hour_ret_pct": first_hour_ret_pct,
                "second_hour_ret_pct": second_hour_ret_pct,
                "accel_1h": accel_1h,
            }
        )

    x = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
    if x.empty:
        raise RuntimeError("No day features built from underlying panel.")
    for c in ["gap_pct", "open_range_pct", "open_flip_rate", "open_vol", "open_imb_abs"]:
        x[f"{c}_q60"] = x.groupby("symbol")[c].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.60))
        x[f"{c}_q40"] = x.groupby("symbol")[c].transform(lambda s: s.shift(1).rolling(20, min_periods=5).quantile(0.40))
    return x


def _best_front_expiry(df_day: pd.DataFrame, day: date) -> Optional[date]:
    ex = sorted([x for x in df_day["expiry_date"].dropna().unique() if x >= day])
    if not ex:
        return None
    return ex[0]


def _resolve_side_label(side_a: Dict[str, Any], side_b: Dict[str, Any], hit_key: str, ttm_key: str) -> str:
    a_hit = int(side_a.get(hit_key, 0))
    b_hit = int(side_b.get(hit_key, 0))
    if a_hit and not b_hit:
        return "CE"
    if b_hit and not a_hit:
        return "PE"
    if a_hit and b_hit:
        a_t = side_a.get(ttm_key)
        b_t = side_b.get(ttm_key)
        if a_t is not None and b_t is not None:
            if float(a_t) < float(b_t):
                return "CE"
            if float(b_t) < float(a_t):
                return "PE"
        a_max = float(side_a.get("max_multiplier", 0.0) or 0.0)
        b_max = float(side_b.get("max_multiplier", 0.0) or 0.0)
        if a_max > b_max:
            return "CE"
        if b_max > a_max:
            return "PE"
    return "NEUTRAL"


def build_entry_frame(options: pd.DataFrame, day_features: pd.DataFrame) -> pd.DataFrame:
    option_groups: Dict[Tuple[str, date, str, date], pd.DataFrame] = {}
    contract_paths: Dict[Tuple[str, date, str, date, float], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date"], sort=False):
        option_groups[(str(key[0]), key[1], str(key[2]), key[3])] = grp.sort_values("ts").reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date", "strike"], sort=False):
        contract_paths[(str(key[0]), key[1], str(key[2]), key[3], float(key[4]))] = grp.sort_values("ts").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    entry_ts_template = time(9, 31)
    for _, r in day_features.iterrows():
        sym = str(r["symbol"])
        d = r["date"]
        event_ts = pd.Timestamp.combine(pd.Timestamp(d), entry_ts_template)
        ul_px = float(r["entry_underlying"]) if pd.notna(r["entry_underlying"]) else None
        if ul_px is None or not np.isfinite(ul_px):
            continue

        day_all = options.loc[(options["symbol"] == sym) & (options["date"] == d)].copy()
        if day_all.empty:
            continue
        front_expiry = _best_front_expiry(day_all, d)
        if front_expiry is None:
            continue

        side_payload: Dict[str, Dict[str, Any]] = {}
        for side in ("CE", "PE"):
            side_pool = option_groups.get((sym, d, side, front_expiry))
            if side_pool is None or side_pool.empty:
                side_payload[side] = {}
                continue
            filtered = side_pool.loc[
                (side_pool["ts"].dt.hour == 9) &
                (side_pool["ts"].dt.minute.between(30, 32)) &
                (pd.to_numeric(side_pool["close"], errors="coerce").between(3.0, 150.0)) &
                (pd.to_numeric(side_pool["vol"], errors="coerce").fillna(0.0) >= 50.0)
            ].copy()
            if filtered.empty:
                filtered = side_pool
            opt_row = futreg._nearest_atm_row(filtered, event_ts=event_ts, fut_px=ul_px, event_day=d)
            if opt_row is None:
                side_payload[side] = {}
                continue

            key = (sym, d, side, opt_row["expiry_date"], float(opt_row["strike"]))
            path = contract_paths.get(key)
            entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
            if path is None or entry_px <= 0:
                side_payload[side] = {}
                continue
            path_after = path.loc[path["ts"] >= pd.Timestamp(opt_row["ts"])].copy()
            max_mult = float(path_after["high"].max() / entry_px) if not path_after.empty else 0.0
            payload: Dict[str, Any] = {
                "entry_ts": pd.Timestamp(opt_row["ts"]),
                "entry_px": entry_px,
                "strike": float(opt_row["strike"]),
                "expiry_date": opt_row["expiry_date"],
                "max_multiplier": max_mult,
                "vol": float(opt_row["vol"]) if pd.notna(opt_row["vol"]) else np.nan,
                "oi": float(opt_row["oi"]) if pd.notna(opt_row["oi"]) else np.nan,
            }
            for mult in TARGET_MULTS:
                tag = str(mult).replace(".", "p")
                hit, mins, hit_ts = futreg._first_touch(path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, mult=mult)
                payload[f"hit_{tag}x"] = int(hit)
                payload[f"minutes_to_{tag}x"] = mins
                if mult == 1.5:
                    payload["mae_before_1p5x_pct"] = futreg._mae_before(
                        path, entry_ts=pd.Timestamp(opt_row["ts"]), entry_px=entry_px, until_ts=hit_ts
                    )
            side_payload[side] = payload

        if not side_payload.get("CE") or not side_payload.get("PE"):
            continue

        row = r.to_dict()
        row["ce_entry_px"] = side_payload["CE"]["entry_px"]
        row["pe_entry_px"] = side_payload["PE"]["entry_px"]
        row["ce_strike"] = side_payload["CE"]["strike"]
        row["pe_strike"] = side_payload["PE"]["strike"]
        row["ce_expiry_date"] = side_payload["CE"]["expiry_date"]
        row["pe_expiry_date"] = side_payload["PE"]["expiry_date"]
        row["ce_max_multiplier"] = side_payload["CE"]["max_multiplier"]
        row["pe_max_multiplier"] = side_payload["PE"]["max_multiplier"]
        row["ce_mae_before_1p5x_pct"] = side_payload["CE"].get("mae_before_1p5x_pct")
        row["pe_mae_before_1p5x_pct"] = side_payload["PE"].get("mae_before_1p5x_pct")
        for mult in TARGET_MULTS:
            tag = str(mult).replace(".", "p")
            row[f"ce_hit_{tag}x"] = int(side_payload["CE"][f"hit_{tag}x"])
            row[f"pe_hit_{tag}x"] = int(side_payload["PE"][f"hit_{tag}x"])
            row[f"ce_minutes_to_{tag}x"] = side_payload["CE"][f"minutes_to_{tag}x"]
            row[f"pe_minutes_to_{tag}x"] = side_payload["PE"][f"minutes_to_{tag}x"]
            row[f"label_{tag}x"] = _resolve_side_label(
                side_payload["CE"], side_payload["PE"], hit_key=f"hit_{tag}x", ttm_key=f"minutes_to_{tag}x"
            )
        rows.append(row)

    if not rows:
        raise RuntimeError("No CE/PE day-entry rows were built.")
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _choose_policy_side(row: pd.Series, policy: str) -> Optional[str]:
    gap_sign = int(row.get("gap_sign", 0) or 0)
    open_sign = int(row.get("open_sign", 0) or 0)
    break_side = int(row.get("break_side", 0) or 0)
    reentry = row.get("reentry_1015")
    post_align = row.get("post_break_15m_align")
    flip = row.get("open_flip_rate")
    flip_q60 = row.get("open_flip_rate_q60")
    flip_q40 = row.get("open_flip_rate_q40")
    gap_abs = abs(float(row.get("gap_pct") or 0.0))
    gap_abs_q60 = abs(float(row.get("gap_pct_q60") or 0.0)) if pd.notna(row.get("gap_pct_q60")) else None

    if policy == "always_ce":
        return "CE"
    if policy == "always_pe":
        return "PE"
    if policy == "gap_continuation":
        if gap_sign > 0:
            return "CE"
        if gap_sign < 0:
            return "PE"
        return None
    if policy == "gap_mean_reversion":
        if gap_sign > 0:
            return "PE"
        if gap_sign < 0:
            return "CE"
        return None
    if policy == "open_continuation":
        if open_sign > 0:
            return "CE"
        if open_sign < 0:
            return "PE"
        return None
    if policy == "open_mean_reversion":
        if open_sign > 0:
            return "PE"
        if open_sign < 0:
            return "CE"
        return None
    if policy == "clean_break_continuation":
        if break_side > 0 and reentry == 0:
            return "CE"
        if break_side < 0 and reentry == 0:
            return "PE"
        return None
    if policy == "dirty_break_mean_reversion":
        if break_side > 0 and reentry == 1:
            return "PE"
        if break_side < 0 and reentry == 1:
            return "CE"
        return None
    if policy == "gap_down_clean_break_pe":
        if gap_sign < 0 and break_side < 0 and reentry == 0 and post_align == 1:
            if pd.notna(flip_q40) and pd.notna(flip) and float(flip) <= float(flip_q40):
                return "PE"
        return None
    if policy == "gap_up_clean_break_ce":
        if gap_sign > 0 and break_side > 0 and reentry == 0 and post_align == 1:
            if pd.notna(flip_q40) and pd.notna(flip) and float(flip) <= float(flip_q40):
                return "CE"
        return None
    if policy == "gap_down_reversal_ce":
        if gap_sign < 0:
            if reentry == 1:
                return "CE"
            if pd.notna(flip_q60) and pd.notna(flip) and float(flip) >= float(flip_q60):
                return "CE"
        return None
    if policy == "gap_up_reversal_pe":
        if gap_sign > 0:
            if reentry == 1:
                return "PE"
            if pd.notna(flip_q60) and pd.notna(flip) and float(flip) >= float(flip_q60):
                return "PE"
        return None
    if policy == "strong_gap_continuation":
        if gap_sign != 0 and gap_abs_q60 is not None and gap_abs >= abs(float(gap_abs_q60)):
            return "CE" if gap_sign > 0 else "PE"
        return None
    return None


def evaluate_policy(frame: pd.DataFrame, policy: str) -> Dict[str, Any]:
    x = frame.copy()
    x["chosen_side"] = x.apply(lambda r: _choose_policy_side(r, policy), axis=1)
    x = x.loc[x["chosen_side"].notna()].copy().reset_index(drop=True)
    if x.empty:
        return {"sample": 0}

    out: Dict[str, Any] = {
        "sample": int(len(x)),
        "dates": int(x["date"].nunique()),
        "symbols": int(x["symbol"].nunique()),
        "side_counts": {str(k): int(v) for k, v in x["chosen_side"].value_counts().to_dict().items()},
    }
    for mult in TARGET_MULTS:
        tag = str(mult).replace(".", "p")
        hit_col = []
        ttm_col = []
        label_col = []
        for _, row in x.iterrows():
            side = str(row["chosen_side"])
            hit_col.append(int(row[f"{side.lower()}_hit_{tag}x"]))
            ttm_val = row[f"{side.lower()}_minutes_to_{tag}x"]
            if pd.notna(ttm_val):
                ttm_col.append(float(ttm_val))
            label = str(row[f"label_{tag}x"])
            label_col.append(int(label == side))
        out[f"chosen_side_accuracy_{tag}x"] = float(np.mean(np.asarray(label_col, dtype=np.float64))) if label_col else 0.0
        out[f"chosen_side_hit_rate_{tag}x"] = float(np.mean(np.asarray(hit_col, dtype=np.float64))) if hit_col else 0.0
        out[f"chosen_side_median_minutes_to_{tag}x"] = float(np.median(np.asarray(ttm_col, dtype=np.float64))) if ttm_col else None
    mae = []
    for _, row in x.iterrows():
        side = str(row["chosen_side"])
        v = row[f"{side.lower()}_mae_before_1p5x_pct"]
        if pd.notna(v):
            mae.append(float(v))
    out["chosen_side_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae, dtype=np.float64))) if mae else None
    out["segment_split"] = {}
    for seg, g in x.groupby("segment", sort=False):
        sub = {
            "sample": int(len(g)),
            "dates": int(g["date"].nunique()),
        }
        for mult in TARGET_MULTS:
            tag = str(mult).replace(".", "p")
            hits = []
            for _, row in g.iterrows():
                side = str(row["chosen_side"])
                hits.append(int(row[f"{side.lower()}_hit_{tag}x"]))
            sub[f"hit_rate_{tag}x"] = float(np.mean(np.asarray(hits, dtype=np.float64))) if hits else 0.0
        out["segment_split"][str(seg)] = sub
    return _jsonify(out)


def winner_mix(frame: pd.DataFrame, *, tag: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    x = frame.copy()
    cutoff = pd.Timestamp(pd.Series(x["date"]).sort_values().iloc[max(0, len(pd.Series(x["date"]).drop_duplicates()) // 2 - 1)]).date()
    x["time_slice"] = np.where(pd.to_datetime(x["date"]) <= pd.Timestamp(cutoff), "older_half", "recent_half")
    for seg, g1 in x.groupby("segment", sort=False):
        seg_block: Dict[str, Any] = {}
        for regime, g2 in g1.groupby("gap_regime", sort=False):
            reg_block: Dict[str, Any] = {
                "sample": int(len(g2)),
                "winner_counts": {str(k): int(v) for k, v in g2[f"label_{tag}x"].value_counts().to_dict().items()},
                "older_vs_recent": {},
            }
            for tslice, g3 in g2.groupby("time_slice", sort=False):
                reg_block["older_vs_recent"][str(tslice)] = {
                    "sample": int(len(g3)),
                    "winner_counts": {str(k): int(v) for k, v in g3[f"label_{tag}x"].value_counts().to_dict().items()},
                }
            seg_block[str(regime)] = reg_block
        out[str(seg)] = seg_block
    return _jsonify(out)


def issue_summary(frame: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for tag in ("1p3", "1p5", "2p0"):
        wm = winner_mix(frame, tag=tag)
        out[f"winner_mix_{tag}x"] = wm
    return out


def top_policy_candidates(policy_results: Dict[str, Any], *, min_sample: int = 8) -> List[Dict[str, Any]]:
    rows = []
    for name, payload in policy_results.items():
        if int(payload.get("sample", 0)) < int(min_sample):
            continue
        rows.append(
            {
                "policy": name,
                "sample": int(payload.get("sample", 0)),
                "hit_1p3x": float(payload.get("chosen_side_hit_rate_1p3x", 0.0)),
                "hit_1p5x": float(payload.get("chosen_side_hit_rate_1p5x", 0.0)),
                "hit_2p0x": float(payload.get("chosen_side_hit_rate_2p0x", 0.0)),
                "accuracy_1p5x": float(payload.get("chosen_side_accuracy_1p5x", 0.0)),
            }
        )
    rows = sorted(rows, key=lambda r: (r["hit_1p5x"], r["hit_1p3x"], r["accuracy_1p5x"], -r["sample"]), reverse=True)
    return _jsonify(rows[:10])


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CE/PE Open-Bias Issue Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    cov = report.get("coverage", {}) or {}
    lines.append(
        f"- Coverage: events=`{cov.get('events')}` | dates=`{cov.get('date_min')} -> {cov.get('date_max')}` | by_segment=`{cov.get('events_by_segment')}`"
    )
    lines.append(f"- Research issue: `{report.get('issue_statement')}`")
    lines.append("")
    lines.append("## Current winner mix")
    for tag in ("1p3x", "1p5x", "2p0x"):
        lines.append(f"- `{tag}`: `{(report.get('issue_summary') or {}).get(f'winner_mix_{tag}')}`")
    lines.append("")
    lines.append("## Policy benchmarks")
    for name, payload in (report.get("policy_benchmarks") or {}).items():
        if int(payload.get("sample", 0)) <= 0:
            continue
        lines.append(
            f"- `{name}`: sample={payload.get('sample')}, acc_1.5={payload.get('chosen_side_accuracy_1p5x')}, "
            f"hit_1.3={payload.get('chosen_side_hit_rate_1p3x')}, hit_1.5={payload.get('chosen_side_hit_rate_1p5x')}, "
            f"hit_2.0={payload.get('chosen_side_hit_rate_2p0x')}"
        )
    lines.append("")
    lines.append("## Top candidates")
    for row in report.get("top_policy_candidates") or []:
        lines.append(
            f"- `{row.get('policy')}`: sample={row.get('sample')}, hit_1.3={row.get('hit_1p3x')}, hit_1.5={row.get('hit_1p5x')}, hit_2.0={row.get('hit_2p0x')}, acc_1.5={row.get('accuracy_1p5x')}"
        )
    lines.append("")
    lines.append("## Conclusion")
    concl = report.get("conclusion", {}) or {}
    lines.append(f"- Verdict: `{concl.get('verdict')}`")
    lines.append(f"- Note: `{concl.get('note')}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def run() -> Dict[str, Any]:
    options = load_options_1m()
    panel = build_underlying_panel(options)
    day = build_day_features(panel)
    frame = build_entry_frame(options, day)

    coverage = {
        "events": int(len(frame)),
        "date_min": str(frame["date"].min()),
        "date_max": str(frame["date"].max()),
        "events_by_segment": {str(k): int(v) for k, v in frame["segment"].value_counts().to_dict().items()},
        "events_by_symbol": {str(k): int(v) for k, v in frame["symbol"].value_counts().to_dict().items()},
    }

    policies = [
        "always_ce",
        "always_pe",
        "gap_continuation",
        "gap_mean_reversion",
        "open_continuation",
        "open_mean_reversion",
        "clean_break_continuation",
        "dirty_break_mean_reversion",
        "gap_down_clean_break_pe",
        "gap_up_clean_break_ce",
        "gap_down_reversal_ce",
        "gap_up_reversal_pe",
        "strong_gap_continuation",
    ]
    policy_benchmarks = {p: evaluate_policy(frame, p) for p in policies}
    top_candidates = top_policy_candidates(policy_benchmarks, min_sample=8)
    summary = issue_summary(frame)

    gap_down_index = (((summary.get("winner_mix_1p5x") or {}).get("index") or {}).get("gap_down") or {})
    gap_down_stocks = (((summary.get("winner_mix_1p5x") or {}).get("stocks") or {}).get("gap_down") or {})
    index_recent = ((gap_down_index.get("older_vs_recent") or {}).get("recent_half") or {}).get("winner_counts") or {}
    stocks_recent = ((gap_down_stocks.get("older_vs_recent") or {}).get("recent_half") or {}).get("winner_counts") or {}

    note_parts = []
    if int(index_recent.get("PE", 0)) > int(index_recent.get("CE", 0)):
        note_parts.append("recent index gap-down slice favors PE over CE at 1.5x")
    if int(stocks_recent.get("PE", 0)) > int(stocks_recent.get("CE", 0)):
        note_parts.append("recent stock gap-down slice also favors PE over CE at 1.5x")
    top_name = top_candidates[0]["policy"] if top_candidates else None
    verdict = "NO_CLEAR_SPECIALIST"
    if top_name in {"gap_down_clean_break_pe", "clean_break_continuation", "strong_gap_continuation"}:
        verdict = "CONTINUATION_SPECIALIST_PREFERRED"
    elif top_name in {"gap_mean_reversion", "gap_down_reversal_ce", "open_mean_reversion"}:
        verdict = "MEAN_REVERSION_SPECIALIST_PREFERRED"
    note = "; ".join(note_parts) if note_parts else "winner mix is still noisy; no strong universal side policy dominated."

    report = {
        "ok": True,
        "generated_at": datetime.now().isoformat(),
        "task": "Audit CE bias / gap-down mean-reversion issue across index and stock options with buyer-first 1.3x/1.5x/2.0x outcomes.",
        "issue_statement": (
            "Model may be over-shaped toward CE mean reversion on down opens because older market behavior favored that pattern. "
            "This audit benchmarks continuation vs mean-reversion side policies on current local options data."
        ),
        "coverage": coverage,
        "policy_definitions": {
            "gap_continuation": "gap_up -> CE, gap_down -> PE",
            "gap_mean_reversion": "gap_up -> PE, gap_down -> CE",
            "open_continuation": "09:15-09:29 impulse sign continuation",
            "open_mean_reversion": "09:15-09:29 impulse sign reversion",
            "clean_break_continuation": "09:30-09:45 breakout side only when no reentry by 10:15",
            "dirty_break_mean_reversion": "opposite of breakout side only when reentry by 10:15 occurs",
            "gap_down_clean_break_pe": "low-signal PE continuation specialist on down gaps",
            "gap_down_reversal_ce": "low-signal CE reversal specialist on down gaps with dirty/high-flip open",
            "strong_gap_continuation": "only trade larger-than-rolling-q60 gap in gap direction",
        },
        "issue_summary": summary,
        "policy_benchmarks": _jsonify(policy_benchmarks),
        "top_policy_candidates": top_candidates,
        "conclusion": {
            "verdict": verdict,
            "top_policy": top_name,
            "note": note,
        },
    }
    return _jsonify(report)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"cepe_open_bias_issue_research_{ts}.json"
    out_md = LOGS_DIR / f"cepe_open_bias_issue_research_{ts}.md"
    latest_json = LOGS_DIR / "cepe_open_bias_issue_research_latest.json"
    latest_md = LOGS_DIR / "cepe_open_bias_issue_research_latest.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_md.write_text(_markdown(report), encoding="utf-8")
    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"OK={report.get('ok')}")


if __name__ == "__main__":
    main()
