#!/usr/bin/env python3
"""
Deep research: expiry-day signals -> next-expiry close direction and force.

Question answered:
- Kya contract expiry ke din kuch aise signals bante hain jo next expiry
  where-close (direction + force) ka edge de sake?
- Chhote/bade (low/high tail) parameter sweeps per-feature.

Data:
- Spot: NIFTY 50 EQ 15s->1m aggregate from OhlcData parquet.
- Options: NIFTY CE/PE contract-day summaries from OhlcData parquet.

Outputs:
- logs/sandbox_expiry_to_next_expiry_signal_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_expiry_to_next_expiry_signal_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_expiry_to_next_expiry_signal_research_latest.json
- logs/sandbox_expiry_to_next_expiry_signal_research_latest.md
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
    if int(m.sum()) < 10:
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


def _load_option_contract_day(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(CAST(Datetime AS TIMESTAMP) AS DATE) AS trade_date,
            CAST(CAST(Expiry AS DATE) AS DATE) AS expiry_date,
            CAST(Datetime AS TIMESTAMP) AS ts,
            Type AS option_type,
            CAST(Strike AS DOUBLE) AS strike,
            CAST(Open AS DOUBLE) AS open_px,
            CAST(Close AS DOUBLE) AS close_px,
            CAST(Volume AS DOUBLE) AS vol_cum,
            CAST(OI AS DOUBLE) AS oi
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE')
          AND Expiry IS NOT NULL
          AND Strike IS NOT NULL
    )
    SELECT
        trade_date,
        expiry_date,
        option_type,
        strike,
        GREATEST(arg_max(vol_cum, ts) - arg_min(vol_cum, ts), 0.0) AS vol_day,
        arg_max(oi, ts) AS oi_eod,
        arg_max(close_px, ts) AS close_eod,
        arg_min(open_px, ts) AS open_day
    FROM raw
    GROUP BY 1, 2, 3, 4
    ORDER BY 1, 2, 3, 4
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _val_at(g: pd.DataFrame, hhmm: str, col: str) -> Optional[float]:
    s = g.loc[g["hhmm"] == hhmm, col]
    if s.empty:
        return None
    return float(s.iloc[-1])


def _build_spot_daily(spot_1m: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for d, g in spot_1m.groupby("trade_date", sort=True):
        g = g[(g["hhmm"] >= "09:15") & (g["hhmm"] <= "15:29")].sort_values("minute_ts").copy()
        if g.empty:
            continue

        open_915 = _val_at(g, "09:15", "open")
        close_1529 = _val_at(g, "15:29", "close")
        close_0930 = _val_at(g, "09:30", "close")
        close_1500 = _val_at(g, "15:00", "close")
        if open_915 is None or close_1529 is None:
            continue

        day_high = float(g["high"].max())
        day_low = float(g["low"].min())
        day_range_pct = ((day_high - day_low) / open_915) * 100.0 if open_915 > 0 else np.nan
        day_ret_pct = ((close_1529 / open_915) - 1.0) * 100.0 if open_915 > 0 else np.nan
        day_close_loc = (close_1529 - day_low) / ((day_high - day_low) + 1e-9)

        g["ret_1m_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        rv_1m = float(g["ret_1m_pct"].std(ddof=0)) if g["ret_1m_pct"].notna().any() else np.nan
        absret_sum = float(g["ret_1m_pct"].abs().sum()) if g["ret_1m_pct"].notna().any() else np.nan
        up_share = float((g["ret_1m_pct"] > 0).mean()) if g["ret_1m_pct"].notna().any() else np.nan

        morning_ret = ((close_0930 / open_915) - 1.0) * 100.0 if close_0930 and open_915 > 0 else np.nan
        last30_ret = ((close_1529 / close_1500) - 1.0) * 100.0 if close_1500 and close_1500 > 0 else np.nan

        rows.append(
            {
                "trade_date": d,
                "open_915": float(open_915),
                "close_1529": float(close_1529),
                "day_high": day_high,
                "day_low": day_low,
                "exp_day_ret_pct": day_ret_pct,
                "exp_day_abs_ret_pct": abs(day_ret_pct) if pd.notna(day_ret_pct) else np.nan,
                "exp_day_range_pct": day_range_pct,
                "exp_day_close_loc": day_close_loc,
                "exp_day_absret_sum_1m": absret_sum,
                "exp_day_rv_1m": rv_1m,
                "exp_day_up_min_share": up_share,
                "morning_ret_915_930_pct": morning_ret,
                "last30_ret_1500_1529_pct": last30_ret,
            }
        )

    out = pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)
    return out


def _build_day_exp_summary(contract_day: pd.DataFrame) -> pd.DataFrame:
    if contract_day.empty:
        return pd.DataFrame()
    rows: List[Dict[str, Any]] = []
    gcols = ["trade_date", "expiry_date"]
    for (d, e), g in contract_day.groupby(gcols, sort=True):
        ce = g[g["option_type"] == "CE"]
        pe = g[g["option_type"] == "PE"]
        ce_vol = float(ce["vol_day"].sum())
        pe_vol = float(pe["vol_day"].sum())
        ce_oi = float(ce["oi_eod"].sum())
        pe_oi = float(pe["oi_eod"].sum())
        tot_vol = ce_vol + pe_vol
        tot_oi = ce_oi + pe_oi
        rows.append(
            {
                "trade_date": d,
                "expiry_date": e,
                "ce_vol_day": ce_vol,
                "pe_vol_day": pe_vol,
                "total_vol_day": tot_vol,
                "ce_oi_eod": ce_oi,
                "pe_oi_eod": pe_oi,
                "total_oi_eod": tot_oi,
                "ce_contracts": int(ce["strike"].nunique()),
                "pe_contracts": int(pe["strike"].nunique()),
                "total_contracts": int(g["strike"].nunique()),
                "pcr_vol": (pe_vol / (ce_vol + 1e-9)),
                "pcr_oi": (pe_oi / (ce_oi + 1e-9)),
            }
        )
    return pd.DataFrame(rows).sort_values(["trade_date", "expiry_date"]).reset_index(drop=True)


def _pick_atm_pair(sub: pd.DataFrame, spot_px: float) -> Dict[str, Any]:
    if sub.empty or not np.isfinite(spot_px):
        return {}
    ce = sub[sub["option_type"] == "CE"][["strike", "vol_day", "oi_eod", "close_eod", "open_day"]].copy()
    pe = sub[sub["option_type"] == "PE"][["strike", "vol_day", "oi_eod", "close_eod", "open_day"]].copy()
    if ce.empty or pe.empty:
        return {}

    ce_strikes = set(float(x) for x in ce["strike"].dropna().tolist())
    pe_strikes = set(float(x) for x in pe["strike"].dropna().tolist())
    common = sorted(ce_strikes.intersection(pe_strikes))
    if common:
        atm_strike = min(common, key=lambda s: abs(float(s) - float(spot_px)))
        ce_row = ce.loc[ce["strike"] == atm_strike].sort_values("vol_day", ascending=False).head(1)
        pe_row = pe.loc[pe["strike"] == atm_strike].sort_values("vol_day", ascending=False).head(1)
    else:
        ce["dist"] = (ce["strike"] - spot_px).abs()
        pe["dist"] = (pe["strike"] - spot_px).abs()
        ce_row = ce.sort_values(["dist", "vol_day"], ascending=[True, False]).head(1)
        pe_row = pe.sort_values(["dist", "vol_day"], ascending=[True, False]).head(1)
        atm_strike = float(np.mean([float(ce_row["strike"].iloc[0]), float(pe_row["strike"].iloc[0])]))

    if ce_row.empty or pe_row.empty:
        return {}

    ce_close = float(ce_row["close_eod"].iloc[0])
    pe_close = float(pe_row["close_eod"].iloc[0])
    ce_open = float(ce_row["open_day"].iloc[0])
    pe_open = float(pe_row["open_day"].iloc[0])
    ce_vol = float(ce_row["vol_day"].iloc[0])
    pe_vol = float(pe_row["vol_day"].iloc[0])
    ce_oi = float(ce_row["oi_eod"].iloc[0])
    pe_oi = float(pe_row["oi_eod"].iloc[0])

    straddle_close = ce_close + pe_close
    straddle_open = ce_open + pe_open
    straddle_decay = straddle_close / (straddle_open + 1e-9)
    skew_pct = ((ce_close - pe_close) / (straddle_close + 1e-9)) * 100.0

    return {
        "atm_strike": float(atm_strike),
        "atm_ce_close": ce_close,
        "atm_pe_close": pe_close,
        "atm_ce_open": ce_open,
        "atm_pe_open": pe_open,
        "atm_straddle_close": straddle_close,
        "atm_straddle_open": straddle_open,
        "atm_straddle_decay": straddle_decay,
        "atm_premium_pcr": pe_close / (ce_close + 1e-9),
        "atm_skew_pct": skew_pct,
        "atm_total_vol": ce_vol + pe_vol,
        "atm_total_oi": ce_oi + pe_oi,
    }


def _build_expiry_event_panel(spot_daily: pd.DataFrame, contract_day: pd.DataFrame) -> pd.DataFrame:
    if spot_daily.empty or contract_day.empty:
        return pd.DataFrame()

    day_exp = _build_day_exp_summary(contract_day)
    if day_exp.empty:
        return pd.DataFrame()

    # For each expiry, use the last trading day available for that expiry as event day.
    exp_event = (
        contract_day.groupby("expiry_date", as_index=False)["trade_date"]
        .max()
        .rename(columns={"trade_date": "event_trade_date"})
        .sort_values("expiry_date")
        .reset_index(drop=True)
    )
    if len(exp_event) < 2:
        return pd.DataFrame()

    exp_pairs: List[Tuple[date, date, date, date]] = []
    for i in range(len(exp_event) - 1):
        cur_exp = exp_event.loc[i, "expiry_date"]
        cur_trade = exp_event.loc[i, "event_trade_date"]
        nxt_exp = exp_event.loc[i + 1, "expiry_date"]
        nxt_trade = exp_event.loc[i + 1, "event_trade_date"]
        if cur_trade >= nxt_trade:
            continue
        exp_pairs.append((cur_exp, cur_trade, nxt_exp, nxt_trade))

    if not exp_pairs:
        return pd.DataFrame()

    spot_map = {r.trade_date: r for r in spot_daily.itertuples(index=False)}
    sum_map = {
        (r.trade_date, r.expiry_date): r
        for r in day_exp.itertuples(index=False)
    }

    cday_map: Dict[Tuple[date, date], pd.DataFrame] = {}
    for (d, e), g in contract_day.groupby(["trade_date", "expiry_date"], sort=False):
        cday_map[(d, e)] = g.copy()

    rows: List[Dict[str, Any]] = []
    for cur_exp, cur_trade, nxt_exp, nxt_trade in exp_pairs:
        spot_cur = spot_map.get(cur_trade)
        spot_nxt = spot_map.get(nxt_trade)
        if spot_cur is None or spot_nxt is None:
            continue

        cur_sum = sum_map.get((cur_trade, cur_exp))
        nxt_sum = sum_map.get((cur_trade, nxt_exp))
        if cur_sum is None or nxt_sum is None:
            continue

        cur_contracts = cday_map.get((cur_trade, cur_exp))
        nxt_contracts = cday_map.get((cur_trade, nxt_exp))
        if cur_contracts is None or nxt_contracts is None:
            continue

        spot_close_cur = float(spot_cur.close_1529)
        spot_close_nxt = float(spot_nxt.close_1529)
        if spot_close_cur <= 0 or spot_close_nxt <= 0:
            continue

        cur_atm = _pick_atm_pair(cur_contracts, spot_close_cur)
        nxt_atm = _pick_atm_pair(nxt_contracts, spot_close_cur)
        if not cur_atm or not nxt_atm:
            continue

        next_ret_pct = ((spot_close_nxt / spot_close_cur) - 1.0) * 100.0
        align_ret = next_ret_pct * np.sign(float(spot_cur.exp_day_ret_pct))

        row = {
            "current_expiry_date": cur_exp,
            "event_trade_date": cur_trade,
            "next_expiry_date": nxt_exp,
            "next_event_trade_date": nxt_trade,
            "days_to_next_expiry": int((pd.Timestamp(nxt_exp) - pd.Timestamp(cur_exp)).days),
            "days_to_next_event": int((pd.Timestamp(nxt_trade) - pd.Timestamp(cur_trade)).days),
            "spot_close_event": spot_close_cur,
            "spot_close_next_event": spot_close_nxt,
            "next_expiry_ret_pct": next_ret_pct,
            "next_expiry_abs_ret_pct": abs(next_ret_pct),
            "next_expiry_align_ret_pct": align_ret,
            # Spot expiry-day behavior
            "exp_day_ret_pct": float(spot_cur.exp_day_ret_pct),
            "exp_day_abs_ret_pct": float(spot_cur.exp_day_abs_ret_pct),
            "exp_day_range_pct": float(spot_cur.exp_day_range_pct),
            "exp_day_close_loc": float(spot_cur.exp_day_close_loc),
            "exp_day_absret_sum_1m": float(spot_cur.exp_day_absret_sum_1m),
            "exp_day_rv_1m": float(spot_cur.exp_day_rv_1m),
            "exp_day_up_min_share": float(spot_cur.exp_day_up_min_share),
            "morning_ret_915_930_pct": float(spot_cur.morning_ret_915_930_pct),
            "last30_ret_1500_1529_pct": float(spot_cur.last30_ret_1500_1529_pct),
            # Current expiry chain summary
            "cur_total_vol_day": float(cur_sum.total_vol_day),
            "cur_total_oi_eod": float(cur_sum.total_oi_eod),
            "cur_pcr_vol": float(cur_sum.pcr_vol),
            "cur_pcr_oi": float(cur_sum.pcr_oi),
            "cur_total_contracts": float(cur_sum.total_contracts),
            # Next expiry chain snapshot on current expiry event day
            "next_total_vol_day": float(nxt_sum.total_vol_day),
            "next_total_oi_eod": float(nxt_sum.total_oi_eod),
            "next_pcr_vol": float(nxt_sum.pcr_vol),
            "next_pcr_oi": float(nxt_sum.pcr_oi),
            "next_total_contracts": float(nxt_sum.total_contracts),
            # Roll/shift
            "roll_vol_ratio": float(nxt_sum.total_vol_day) / (float(cur_sum.total_vol_day) + 1.0),
            "roll_oi_ratio": float(nxt_sum.total_oi_eod) / (float(cur_sum.total_oi_eod) + 1.0),
            "roll_contract_ratio": float(nxt_sum.total_contracts) / (float(cur_sum.total_contracts) + 1.0),
            "pcr_shift_vol": float(nxt_sum.pcr_vol) - float(cur_sum.pcr_vol),
            "pcr_shift_oi": float(nxt_sum.pcr_oi) - float(cur_sum.pcr_oi),
            # ATM term structure
            "cur_atm_strike": float(cur_atm.get("atm_strike", np.nan)),
            "next_atm_strike": float(nxt_atm.get("atm_strike", np.nan)),
            "cur_atm_straddle_close_pct": (float(cur_atm["atm_straddle_close"]) / spot_close_cur) * 100.0,
            "next_atm_straddle_close_pct": (float(nxt_atm["atm_straddle_close"]) / spot_close_cur) * 100.0,
            "cur_atm_straddle_decay": float(cur_atm["atm_straddle_decay"]),
            "next_atm_straddle_decay": float(nxt_atm["atm_straddle_decay"]),
            "term_straddle_ratio": float(nxt_atm["atm_straddle_close"]) / (float(cur_atm["atm_straddle_close"]) + 1e-9),
            "term_decay_shift": float(nxt_atm["atm_straddle_decay"]) - float(cur_atm["atm_straddle_decay"]),
            "cur_atm_skew_pct": float(cur_atm["atm_skew_pct"]),
            "next_atm_skew_pct": float(nxt_atm["atm_skew_pct"]),
            "term_skew_shift": float(nxt_atm["atm_skew_pct"]) - float(cur_atm["atm_skew_pct"]),
            "atm_roll_vol_ratio": float(nxt_atm["atm_total_vol"]) / (float(cur_atm["atm_total_vol"]) + 1.0),
            "atm_roll_oi_ratio": float(nxt_atm["atm_total_oi"]) / (float(cur_atm["atm_total_oi"]) + 1.0),
        }
        rows.append(row)

    panel = pd.DataFrame(rows).sort_values("event_trade_date").reset_index(drop=True)
    if panel.empty:
        return panel

    panel["next_expiry_up"] = (panel["next_expiry_ret_pct"] > 0.0).astype(float)
    panel["next_expiry_down"] = (panel["next_expiry_ret_pct"] < 0.0).astype(float)
    panel["next_same_dir_as_expday"] = (
        np.sign(panel["next_expiry_ret_pct"]) == np.sign(panel["exp_day_ret_pct"])
    ).astype(float)

    q70 = float(panel["next_expiry_abs_ret_pct"].quantile(0.70))
    q80 = float(panel["next_expiry_abs_ret_pct"].quantile(0.80))
    panel["next_big_move_q70"] = (panel["next_expiry_abs_ret_pct"] >= q70).astype(float)
    panel["next_big_move_q80"] = (panel["next_expiry_abs_ret_pct"] >= q80).astype(float)

    # Relative z/jump features across expiry events.
    for c in [
        "roll_vol_ratio",
        "roll_oi_ratio",
        "term_straddle_ratio",
        "exp_day_absret_sum_1m",
        "exp_day_range_pct",
        "pcr_shift_vol",
        "next_atm_straddle_close_pct",
    ]:
        s = pd.to_numeric(panel[c], errors="coerce")
        m8 = s.shift(1).rolling(8, min_periods=4).mean()
        sd8 = s.shift(1).rolling(8, min_periods=4).std()
        m3 = s.shift(1).rolling(3, min_periods=2).mean()
        panel[f"{c}_z8"] = (s - m8) / (sd8 + 1e-9)
        panel[f"{c}_jump3"] = s / (m3 + 1e-9)

    panel = panel.replace([np.inf, -np.inf], np.nan)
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
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(hit / base) if base > 0 else None,
        "avg_score": _round(df.loc[m, score_col].mean()),
        "days_hit": int(df.loc[m, "event_trade_date"].nunique()),
    }


def _threshold_sweep(
    df: pd.DataFrame,
    feature: str,
    event_col: str,
    score_col: str,
    min_signals: int,
) -> Dict[str, Any]:
    s = pd.to_numeric(df[feature], errors="coerce")
    rows: List[Dict[str, Any]] = []
    for q in [0.55, 0.65, 0.75, 0.85, 0.90]:
        thr = float(s.quantile(q))
        m = s >= thr
        st = _lift(df, m, event_col, score_col)
        st.update({"tail": "high", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)
    for q in [0.45, 0.35, 0.25, 0.15, 0.10]:
        thr = float(s.quantile(q))
        m = s <= thr
        st = _lift(df, m, event_col, score_col)
        st.update({"tail": "low", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)

    ranked = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    robust = [r for r in ranked if int(r.get("signals", 0)) >= min_signals and r.get("lift") is not None]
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
    days = sorted(df["event_trade_date"].dropna().unique().tolist())
    if not days:
        return {}
    cut = max(1, int(len(days) * 0.70))
    first = set(days[:cut])
    last = set(days[cut:])
    first_df = df[df["event_trade_date"].isin(first)]
    last_df = df[df["event_trade_date"].isin(last)]
    out: Dict[str, Any] = {}
    for name, mask in rules.items():
        out[name] = {
            "first_70pct": _lift(first_df, mask.loc[first_df.index], event_col, score_col),
            "last_30pct": _lift(last_df, mask.loc[last_df.index], event_col, score_col),
        }
    return out


def _top_robust(sweeps: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for c, sw in sweeps.items():
        br = sw.get("best_robust")
        if not isinstance(br, dict):
            continue
        row = {"feature": c}
        row.update(br)
        out.append(row)
    return sorted(out, key=lambda r: float(r.get("lift") or 0.0), reverse=True)[:12]


def _study(
    panel: pd.DataFrame,
    event_col: str,
    score_col: str,
    label: str,
    feature_cols: List[str],
) -> Dict[str, Any]:
    x = panel.dropna(subset=feature_cols + [event_col, score_col]).copy()
    if x.empty:
        return {"label": label, "sample_rows": 0}

    min_signals = max(4, int(len(x) * 0.20))
    sweeps = {
        c: _threshold_sweep(
            x, c, event_col=event_col, score_col=score_col, min_signals=min_signals
        )
        for c in feature_cols
    }
    top = _top_robust(sweeps)

    q_roll70 = float(x["roll_vol_ratio"].quantile(0.70))
    q_oi70 = float(x["roll_oi_ratio"].quantile(0.70))
    q_term70 = float(x["term_straddle_ratio"].quantile(0.70))
    q_absret70 = float(x["exp_day_absret_sum_1m"].quantile(0.70))
    q_range70 = float(x["exp_day_range_pct"].quantile(0.70))
    q_pcr_up70 = float(x["pcr_shift_vol"].quantile(0.70))
    q_pcr_dn30 = float(x["pcr_shift_vol"].quantile(0.30))
    q_oi_up70 = float(x["pcr_shift_oi"].quantile(0.70))
    q_oi_dn30 = float(x["pcr_shift_oi"].quantile(0.30))

    combos = {
        "heavy_rollover": (x["roll_vol_ratio"] >= q_roll70) & (x["roll_oi_ratio"] >= q_oi70),
        "premium_loaded_term": (x["term_straddle_ratio"] >= q_term70) & (x["next_atm_straddle_close_pct"] >= x["next_atm_straddle_close_pct"].quantile(0.70)),
        "expiry_impulse": (x["exp_day_absret_sum_1m"] >= q_absret70) & (x["exp_day_range_pct"] >= q_range70),
        "put_side_shift": (x["pcr_shift_vol"] >= q_pcr_up70) & (x["pcr_shift_oi"] >= q_oi_up70),
        "call_side_shift": (x["pcr_shift_vol"] <= q_pcr_dn30) & (x["pcr_shift_oi"] <= q_oi_dn30),
    }
    combo_stats = {k: _lift(x, m, event_col, score_col) for k, m in combos.items()}
    temporal = _temporal_consistency(x, event_col=event_col, score_col=score_col, rules=combos)
    corr = {c: _round(_safe_corr(x[c], x[event_col].astype(float))) for c in feature_cols}

    return {
        "label": label,
        "sample_rows": int(len(x)),
        "sample_expiry_events": int(x["event_trade_date"].nunique()),
        "period_start": str(x["event_trade_date"].min()),
        "period_end": str(x["event_trade_date"].max()),
        "baseline_event_rate": _round(x[event_col].mean()),
        "median_score": _round(x[score_col].median()),
        "feature_event_correlation": corr,
        "parameter_sweeps": sweeps,
        "top_robust_parameters": top,
        "combo_rule_stats": combo_stats,
        "combo_temporal_consistency": temporal,
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Expiry -> Next Expiry Signal Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Expiry events: `{report.get('sample_expiry_events')}`")
    lines.append(f"- Period: `{report.get('period_start')}` -> `{report.get('period_end')}`")
    th = report.get("target_thresholds", {})
    if isinstance(th, dict):
        lines.append(
            f"- Next-expiry abs-ret q70/q80: `{th.get('next_abs_ret_q70')}` / `{th.get('next_abs_ret_q80')}`"
        )
    lines.append("")

    studies = report.get("event_studies", {})
    if isinstance(studies, dict):
        for key in sorted(studies.keys()):
            st = studies.get(key)
            if not isinstance(st, dict):
                continue
            lines.append(f"## {key}")
            lines.append(f"- Sample rows: `{st.get('sample_rows')}`")
            lines.append(
                f"- Baseline event rate: `{st.get('baseline_event_rate')}` | median score: `{st.get('median_score')}`"
            )
            top = st.get("top_robust_parameters") or []
            if isinstance(top, list) and top:
                lines.append("- Top robust parameters:")
                for r in top[:6]:
                    lines.append(
                        f"  - `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')}: "
                        f"lift `{r.get('lift')}`, signals `{r.get('signals')}`, days `{r.get('days_hit')}`"
                    )
            cs = st.get("combo_rule_stats") or {}
            if isinstance(cs, dict):
                for nm in [
                    "heavy_rollover",
                    "premium_loaded_term",
                    "expiry_impulse",
                    "put_side_shift",
                    "call_side_shift",
                ]:
                    rr = cs.get(nm)
                    if isinstance(rr, dict):
                        lines.append(f"- Combo `{nm}`: lift `{rr.get('lift')}`, signals `{rr.get('signals')}`")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect() as con:
        spot_1m = _load_spot_1m(con)
        contract_day = _load_option_contract_day(con)

    if spot_1m.empty or contract_day.empty:
        report = {
            "generated_at": datetime.now().isoformat(),
            "sample_expiry_events": 0,
            "period_start": None,
            "period_end": None,
            "note": "Missing spot/options data in OhlcData.",
            "event_studies": {},
        }
    else:
        spot_daily = _build_spot_daily(spot_1m)
        panel = _build_expiry_event_panel(spot_daily, contract_day)

        if panel.empty:
            report = {
                "generated_at": datetime.now().isoformat(),
                "sample_expiry_events": 0,
                "period_start": None,
                "period_end": None,
                "note": "Expiry event panel could not be built.",
                "event_studies": {},
            }
        else:
            feat_cols = [
                "days_to_next_expiry",
                "days_to_next_event",
                "exp_day_ret_pct",
                "exp_day_abs_ret_pct",
                "exp_day_range_pct",
                "exp_day_close_loc",
                "exp_day_absret_sum_1m",
                "exp_day_rv_1m",
                "exp_day_up_min_share",
                "morning_ret_915_930_pct",
                "last30_ret_1500_1529_pct",
                "cur_total_vol_day",
                "cur_total_oi_eod",
                "cur_pcr_vol",
                "cur_pcr_oi",
                "next_total_vol_day",
                "next_total_oi_eod",
                "next_pcr_vol",
                "next_pcr_oi",
                "roll_vol_ratio",
                "roll_oi_ratio",
                "roll_contract_ratio",
                "pcr_shift_vol",
                "pcr_shift_oi",
                "cur_atm_straddle_close_pct",
                "next_atm_straddle_close_pct",
                "term_straddle_ratio",
                "cur_atm_straddle_decay",
                "next_atm_straddle_decay",
                "term_decay_shift",
                "cur_atm_skew_pct",
                "next_atm_skew_pct",
                "term_skew_shift",
                "atm_roll_vol_ratio",
                "atm_roll_oi_ratio",
                "roll_vol_ratio_z8",
                "roll_vol_ratio_jump3",
                "roll_oi_ratio_z8",
                "roll_oi_ratio_jump3",
                "term_straddle_ratio_z8",
                "term_straddle_ratio_jump3",
                "exp_day_absret_sum_1m_z8",
                "exp_day_absret_sum_1m_jump3",
                "exp_day_range_pct_z8",
                "exp_day_range_pct_jump3",
                "pcr_shift_vol_z8",
                "pcr_shift_vol_jump3",
                "next_atm_straddle_close_pct_z8",
                "next_atm_straddle_close_pct_jump3",
            ]

            studies = {
                "next_expiry_up": _study(
                    panel,
                    event_col="next_expiry_up",
                    score_col="next_expiry_ret_pct",
                    label="next_expiry_up",
                    feature_cols=feat_cols,
                ),
                "next_big_move_q70": _study(
                    panel,
                    event_col="next_big_move_q70",
                    score_col="next_expiry_abs_ret_pct",
                    label="next_big_move_q70",
                    feature_cols=feat_cols,
                ),
                "next_same_dir_as_expday": _study(
                    panel,
                    event_col="next_same_dir_as_expday",
                    score_col="next_expiry_align_ret_pct",
                    label="next_same_dir_as_expday",
                    feature_cols=feat_cols,
                ),
            }

            report = {
                "generated_at": datetime.now().isoformat(),
                "sample_expiry_events": int(len(panel)),
                "period_start": str(panel["event_trade_date"].min()),
                "period_end": str(panel["event_trade_date"].max()),
                "panel_preview": panel[
                    [
                        "current_expiry_date",
                        "event_trade_date",
                        "next_expiry_date",
                        "next_event_trade_date",
                        "next_expiry_ret_pct",
                        "next_expiry_abs_ret_pct",
                        "exp_day_ret_pct",
                        "roll_vol_ratio",
                        "term_straddle_ratio",
                        "pcr_shift_vol",
                    ]
                ].to_dict(orient="records"),
                "target_thresholds": {
                    "next_abs_ret_q70": _round(panel["next_expiry_abs_ret_pct"].quantile(0.70)),
                    "next_abs_ret_q80": _round(panel["next_expiry_abs_ret_pct"].quantile(0.80)),
                    "next_up_rate": _round(panel["next_expiry_up"].mean()),
                    "next_same_dir_rate": _round(panel["next_same_dir_as_expday"].mean()),
                },
                "data_source": {
                    "ohlc_glob": OHLC_GLOB,
                    "spot_name": "NIFTY 50 EQ",
                    "option_name": "NIFTY CE/PE",
                },
                "event_studies": studies,
                "notes": [
                    "Expiry event day is last available trading day for each expiry.",
                    "Next-expiry target is measured at next expiry's event-day close.",
                    "Use as additive evidence only; small expiry sample can overfit quickly.",
                ],
            }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_expiry_to_next_expiry_signal_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_expiry_to_next_expiry_signal_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_expiry_to_next_expiry_signal_research_latest.json"
    latest_md = LOG_DIR / "sandbox_expiry_to_next_expiry_signal_research_latest.md"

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
                "sample_expiry_events": report.get("sample_expiry_events", 0),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
