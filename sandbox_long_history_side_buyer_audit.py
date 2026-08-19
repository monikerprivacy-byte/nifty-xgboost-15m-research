#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd

import sandbox_cepe_open_bias_issue_research as open_bias
import sandbox_full_duckdb_side_buyer_audit as full_audit
import sandbox_futures_ma_regime_research as futreg
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

INDEX_SET = full_audit.INDEX_SET
TARGET_MULTS = full_audit.TARGET_MULTS

PRICE_MIN = 3.0
VOL_MIN_INTRADAY = 10.0
VOL_MIN_DAILY = 50.0
MIN_DATES_INTRADAY = 20
MIN_DATES_DAILY_6M = 80
MIN_DATES_DAILY_1Y = 180

INTRADAY_15M_PRIORITY = {
    "dhan_api_15m_today": 1,
    "dhan_api_15m_360d": 2,
    "dhan_api_15m_180d_refill": 3,
    "safe_recent_15m_20260312_231233": 4,
    "full_gapfill_15m_20260312_162406": 5,
    "upstox_api_15m": 10,
    "upstox_15m_180d_fast": 11,
    "upstox_15m_180d_stable": 12,
    "upstox_15m_90d_index_fast": 13,
    "upstox_15m_90d_stocks_fast": 14,
    "HYBRID_UPSTOX_15M": 20,
    "shadow_autobackfill_15m_start": 21,
    "upstox_15m_backfill_stage2b": 30,
    "upstox_15m_backfill_stage2": 31,
    "upstox_15m_backfill_stage1": 32,
}


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _source_rank_expr(priority: Dict[str, int], column: str = "source") -> str:
    parts = ["CASE"]
    for src, rank in priority.items():
        parts.append(f"WHEN {column} = '{src}' THEN {int(rank)}")
    parts.append("ELSE 99 END")
    return " ".join(parts)


def _gap_regime(gap_pct: Optional[float]) -> str:
    if gap_pct is None or pd.isna(gap_pct):
        return "unknown"
    if float(gap_pct) >= open_bias.GAP_FLAT_CUTOFF_PCT:
        return "gap_up"
    if float(gap_pct) <= -open_bias.GAP_FLAT_CUTOFF_PCT:
        return "gap_down"
    return "flat_gap"


def _date_cut(max_date: date, days: int) -> date:
    return max_date - timedelta(days=int(days))


def load_intraday_15m(start_date: date) -> pd.DataFrame:
    rank_expr = _source_rank_expr(INTRADAY_15M_PRIORITY, "source")
    con = duckdb.connect(str(DB_PATH), read_only=True)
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
      where option_type in ('CE', 'PE')
        and lower(coalesce(source,'')) like '%15m%'
        and cast(date as date) >= ?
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
    df = con.execute(q, [start_date]).fetchdf()
    con.close()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    return df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)


def load_daily_options(start_date: date) -> pd.DataFrame:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    q = """
    select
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
      cast(underlying_price as double) as underlying_price
    from options_data
    where option_type in ('CE', 'PE')
      and cast(date as date) >= ?
      and strike is not null
      and expiry_date is not null
      and open is not null
      and open > 0
      and high is not null
      and low is not null
      and underlying_price is not null
      and underlying_price > 0
    order by symbol, date, option_type, expiry_date, strike
    """
    df = con.execute(q, [start_date]).fetchdf()
    con.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    df["ts"] = pd.to_datetime(pd.Series(df["date"]).astype(str) + " 09:15:00")
    return df.reset_index(drop=True)


def build_intraday_day_meta(options: pd.DataFrame) -> pd.DataFrame:
    if options.empty:
        return pd.DataFrame()
    panel = (
        options.groupby(["symbol", "date", "ts"], sort=False)
        .agg(px=("underlying_price", "median"))
        .reset_index()
        .sort_values(["symbol", "ts"])
        .reset_index(drop=True)
    )
    rows: List[Dict[str, Any]] = []
    for (sym, d), g in panel.groupby(["symbol", "date"], sort=False):
        g = g.sort_values("ts").reset_index(drop=True)
        prev = panel.loc[(panel["symbol"] == sym) & (panel["date"] < d)].sort_values("ts")
        prev_close = float(prev.iloc[-1]["px"]) if not prev.empty else None
        day_open = float(g.iloc[0]["px"])
        entry_w = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(30, 45))].copy()
        if entry_w.empty:
            entry_w = g.loc[(g["ts"].dt.hour == 9) & (g["ts"].dt.minute.between(15, 45))].copy()
        entry_ts = pd.Timestamp(entry_w.iloc[0]["ts"]) if not entry_w.empty else pd.Timestamp(g.iloc[0]["ts"])
        entry_underlying = float(entry_w["px"].median()) if not entry_w.empty else float(g.iloc[0]["px"])
        gap_pct = ((day_open / prev_close) - 1.0) * 100.0 if prev_close and abs(prev_close) > 1e-9 else None
        rows.append(
            {
                "symbol": str(sym),
                "date": d,
                "segment": "index" if str(sym) in INDEX_SET else "stocks",
                "prev_close": prev_close,
                "day_open": day_open,
                "gap_pct": gap_pct,
                "gap_regime": _gap_regime(gap_pct),
                "entry_ts": entry_ts,
                "entry_underlying": entry_underlying,
            }
        )
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _eligible_symbols(options: pd.DataFrame, min_dates: int) -> List[str]:
    if options.empty:
        return []
    eligible = (
        options.groupby("symbol")["date"]
        .nunique()
        .reset_index(name="dates")
        .loc[lambda x: x["dates"] >= int(min_dates), "symbol"]
        .astype(str)
        .tolist()
    )
    return eligible


def build_intraday_15m_frame(options: pd.DataFrame, day_meta: pd.DataFrame) -> pd.DataFrame:
    option_groups: Dict[Tuple[str, date, str, date], pd.DataFrame] = {}
    day_groups: Dict[Tuple[str, date], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date"], sort=False):
        option_groups[(str(key[0]), key[1], str(key[2]), key[3])] = grp.sort_values("ts").reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date"], sort=False):
        day_groups[(str(key[0]), key[1])] = grp.sort_values("ts").reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, meta in day_meta.iterrows():
        sym = str(meta["symbol"])
        d = meta["date"]
        event_ts = pd.Timestamp(meta["entry_ts"])
        ul_px = float(meta["entry_underlying"]) if pd.notna(meta["entry_underlying"]) else None
        if ul_px is None or not np.isfinite(ul_px):
            continue

        day_all = day_groups.get((sym, d))
        if day_all is None or day_all.empty:
            continue
        front_expiry = open_bias._best_front_expiry(day_all, d)
        if front_expiry is None:
            continue

        side_payload: Dict[str, Dict[str, Any]] = {}
        for side in ("CE", "PE"):
            side_pool = option_groups.get((sym, d, side, front_expiry))
            if side_pool is None or side_pool.empty:
                side_payload[side] = {}
                continue
            entry_window = side_pool.loc[
                (side_pool["ts"].dt.hour == 9)
                & (side_pool["ts"].dt.minute.between(30, 45))
                & (pd.to_numeric(side_pool["close"], errors="coerce") >= PRICE_MIN)
                & (pd.to_numeric(side_pool["vol"], errors="coerce").fillna(0.0) >= VOL_MIN_INTRADAY)
            ].copy()
            if entry_window.empty:
                entry_window = side_pool.loc[
                    (side_pool["ts"].dt.hour == 9)
                    & (side_pool["ts"].dt.minute.between(15, 45))
                    & (pd.to_numeric(side_pool["close"], errors="coerce") >= PRICE_MIN)
                ].copy()
            if entry_window.empty:
                side_payload[side] = {}
                continue

            opt_row = futreg._nearest_atm_row(
                entry_window,
                event_ts=event_ts,
                fut_px=ul_px,
                event_day=d,
                max_gap_min=20,
            )
            if opt_row is None:
                side_payload[side] = {}
                continue

            strike = float(opt_row["strike"])
            path = side_pool.loc[pd.to_numeric(side_pool["strike"], errors="coerce") == strike].sort_values("ts").copy()
            entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
            if path.empty or entry_px <= 0:
                side_payload[side] = {}
                continue

            payload: Dict[str, Any] = {
                "entry_ts": pd.Timestamp(opt_row["ts"]),
                "entry_px": entry_px,
                "strike": strike,
                "expiry_date": opt_row["expiry_date"],
                "source": str(opt_row.get("source") or ""),
            }
            for prefix, horizon in (("fast", 30), ("hold", None)):
                for mult in TARGET_MULTS:
                    tag = str(mult).replace(".", "p")
                    hit, mins, hit_ts = full_audit._first_touch_horizon(
                        path,
                        entry_ts=pd.Timestamp(opt_row["ts"]),
                        entry_px=entry_px,
                        mult=mult,
                        horizon_min=horizon,
                    )
                    payload[f"{prefix}_hit_{tag}x"] = int(hit)
                    payload[f"{prefix}_minutes_to_{tag}x"] = mins
                    if mult == 1.5:
                        payload[f"{prefix}_mae_before_1p5x_pct"] = full_audit._mae_before_horizon(
                            path,
                            entry_ts=pd.Timestamp(opt_row["ts"]),
                            entry_px=entry_px,
                            until_ts=hit_ts,
                            horizon_min=horizon,
                        )
            side_payload[side] = payload

        if not side_payload.get("CE") or not side_payload.get("PE"):
            continue

        row = meta.to_dict()
        for side in ("CE", "PE"):
            s = side.lower()
            row[f"{s}_source"] = side_payload[side]["source"]
            row[f"{s}_entry_px"] = side_payload[side]["entry_px"]
            row[f"{s}_strike"] = side_payload[side]["strike"]
            row[f"{s}_expiry_date"] = side_payload[side]["expiry_date"]
            for prefix in ("fast", "hold"):
                for mult in TARGET_MULTS:
                    tag = str(mult).replace(".", "p")
                    row[f"{s}_{prefix}_hit_{tag}x"] = int(side_payload[side][f"{prefix}_hit_{tag}x"])
                    row[f"{s}_{prefix}_minutes_to_{tag}x"] = side_payload[side][f"{prefix}_minutes_to_{tag}x"]
                row[f"{s}_{prefix}_mae_before_1p5x_pct"] = side_payload[side][f"{prefix}_mae_before_1p5x_pct"]
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def build_daily_day_meta(options: pd.DataFrame) -> pd.DataFrame:
    if options.empty:
        return pd.DataFrame()
    daily = (
        options.groupby(["symbol", "date"], sort=False)
        .agg(day_underlying=("underlying_price", "median"))
        .reset_index()
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    daily["prev_close"] = daily.groupby("symbol")["day_underlying"].shift(1)
    daily["gap_pct"] = np.where(
        pd.to_numeric(daily["prev_close"], errors="coerce").abs() > 1e-9,
        ((pd.to_numeric(daily["day_underlying"], errors="coerce") / pd.to_numeric(daily["prev_close"], errors="coerce")) - 1.0) * 100.0,
        np.nan,
    )
    daily["gap_regime"] = daily["gap_pct"].apply(_gap_regime)
    daily["segment"] = np.where(daily["symbol"].isin(INDEX_SET), "index", "stocks")
    return daily.rename(columns={"day_underlying": "entry_underlying"})


def build_daily_frame(options: pd.DataFrame, day_meta: pd.DataFrame) -> pd.DataFrame:
    groups: Dict[Tuple[str, date, str, date], pd.DataFrame] = {}
    day_groups: Dict[Tuple[str, date], pd.DataFrame] = {}
    for key, grp in options.groupby(["symbol", "date", "option_type", "expiry_date"], sort=False):
        groups[(str(key[0]), key[1], str(key[2]), key[3])] = grp.reset_index(drop=True)
    for key, grp in options.groupby(["symbol", "date"], sort=False):
        day_groups[(str(key[0]), key[1])] = grp.reset_index(drop=True)

    rows: List[Dict[str, Any]] = []
    for _, meta in day_meta.iterrows():
        sym = str(meta["symbol"])
        d = meta["date"]
        ul_px = float(meta["entry_underlying"]) if pd.notna(meta["entry_underlying"]) else None
        if ul_px is None or not np.isfinite(ul_px):
            continue
        day_all = day_groups.get((sym, d))
        if day_all is None or day_all.empty:
            continue
        front_expiry = open_bias._best_front_expiry(day_all, d)
        if front_expiry is None:
            continue

        side_payload: Dict[str, Dict[str, Any]] = {}
        for side in ("CE", "PE"):
            side_pool = groups.get((sym, d, side, front_expiry))
            if side_pool is None or side_pool.empty:
                side_payload[side] = {}
                continue
            filtered = side_pool.loc[
                (pd.to_numeric(side_pool["open"], errors="coerce") >= PRICE_MIN)
                & (pd.to_numeric(side_pool["vol"], errors="coerce").fillna(0.0) >= VOL_MIN_DAILY)
            ].copy()
            if filtered.empty:
                filtered = side_pool.loc[pd.to_numeric(side_pool["open"], errors="coerce") >= PRICE_MIN].copy()
            if filtered.empty:
                side_payload[side] = {}
                continue
            opt_row = futreg._nearest_atm_row(
                filtered,
                event_ts=pd.Timestamp(filtered.iloc[0]["ts"]),
                fut_px=ul_px,
                event_day=d,
                max_gap_min=1,
            )
            if opt_row is None:
                side_payload[side] = {}
                continue
            entry_px = float(opt_row["open"])
            if entry_px <= 0:
                side_payload[side] = {}
                continue
            payload: Dict[str, Any] = {
                "entry_px": entry_px,
                "strike": float(opt_row["strike"]),
                "expiry_date": opt_row["expiry_date"],
                "same_day_mae_before_1p5x_pct": ((float(opt_row["low"]) / entry_px) - 1.0) * 100.0,
            }
            for mult in TARGET_MULTS:
                tag = str(mult).replace(".", "p")
                payload[f"same_day_hit_{tag}x"] = int(float(opt_row["high"]) >= entry_px * float(mult))
            side_payload[side] = payload

        if not side_payload.get("CE") or not side_payload.get("PE"):
            continue

        row = meta.to_dict()
        for side in ("CE", "PE"):
            s = side.lower()
            row[f"{s}_entry_px"] = side_payload[side]["entry_px"]
            row[f"{s}_strike"] = side_payload[side]["strike"]
            row[f"{s}_expiry_date"] = side_payload[side]["expiry_date"]
            row[f"{s}_same_day_mae_before_1p5x_pct"] = side_payload[side]["same_day_mae_before_1p5x_pct"]
            for mult in TARGET_MULTS:
                tag = str(mult).replace(".", "p")
                row[f"{s}_same_day_hit_{tag}x"] = int(side_payload[side][f"same_day_hit_{tag}x"])
        rows.append(row)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["date", "symbol"]).reset_index(drop=True)


def _time_split(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    dates_sorted = sorted(pd.Series(out["date"]).drop_duplicates().tolist())
    cutoff = dates_sorted[max(0, len(dates_sorted) // 2 - 1)] if dates_sorted else None
    out["time_slice"] = np.where(pd.to_datetime(out["date"]) <= pd.Timestamp(cutoff), "older_half", "recent_half")
    return out


def analyze_intraday_frame(frame: pd.DataFrame, raw_options: pd.DataFrame, scenario_name: str, note: str) -> Dict[str, Any]:
    if frame.empty:
        return {"scenario": scenario_name, "note": note, "error": "empty frame"}
    frame = _time_split(frame)
    return jsonify(
        {
            "scenario": scenario_name,
            "note": note,
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()),
                "date_max": str(frame["date"].max()),
                "symbols": int(frame["symbol"].nunique()),
                "events_by_segment": {str(k): int(v) for k, v in frame["segment"].value_counts().to_dict().items()},
            },
            "source_mix": {
                "raw_rows_by_source": {str(k): int(v) for k, v in raw_options["source"].value_counts().to_dict().items()},
                "ce_entry_source_mix": {str(k): int(v) for k, v in frame["ce_source"].value_counts().to_dict().items()},
                "pe_entry_source_mix": {str(k): int(v) for k, v in frame["pe_source"].value_counts().to_dict().items()},
            },
            "fast_30m": {
                "overall": {
                    "ce_buyer": full_audit._summarize_side(frame, "CE", "fast"),
                    "pe_buyer": full_audit._summarize_side(frame, "PE", "fast"),
                },
                "by_segment": {
                    str(seg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "fast"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "fast"),
                    }
                    for seg, g in frame.groupby("segment", sort=False)
                },
                "by_gap_regime": {
                    str(reg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "fast"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "fast"),
                    }
                    for reg, g in frame.groupby("gap_regime", sort=False)
                },
            },
            "hold_to_eod": {
                "overall": {
                    "ce_buyer": full_audit._summarize_side(frame, "CE", "hold"),
                    "pe_buyer": full_audit._summarize_side(frame, "PE", "hold"),
                },
                "by_segment": {
                    str(seg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "hold"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "hold"),
                    }
                    for seg, g in frame.groupby("segment", sort=False)
                },
                "by_gap_regime": {
                    str(reg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "hold"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "hold"),
                    }
                    for reg, g in frame.groupby("gap_regime", sort=False)
                },
                "by_time_slice": {
                    str(tslice): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "hold"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "hold"),
                    }
                    for tslice, g in frame.groupby("time_slice", sort=False)
                },
                "top_ce_symbols": full_audit._symbol_rank(frame, "CE", "hold"),
                "top_pe_symbols": full_audit._symbol_rank(frame, "PE", "hold"),
            },
        }
    )


def analyze_daily_frame(frame: pd.DataFrame, scenario_name: str, note: str) -> Dict[str, Any]:
    if frame.empty:
        return {"scenario": scenario_name, "note": note, "error": "empty frame"}
    frame = _time_split(frame)
    return jsonify(
        {
            "scenario": scenario_name,
            "note": note,
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()),
                "date_max": str(frame["date"].max()),
                "symbols": int(frame["symbol"].nunique()),
                "events_by_segment": {str(k): int(v) for k, v in frame["segment"].value_counts().to_dict().items()},
            },
            "same_day_from_open": {
                "overall": {
                    "ce_buyer": full_audit._summarize_side(frame, "CE", "same_day"),
                    "pe_buyer": full_audit._summarize_side(frame, "PE", "same_day"),
                },
                "by_segment": {
                    str(seg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "same_day"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "same_day"),
                    }
                    for seg, g in frame.groupby("segment", sort=False)
                },
                "by_gap_regime": {
                    str(reg): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "same_day"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "same_day"),
                    }
                    for reg, g in frame.groupby("gap_regime", sort=False)
                },
                "by_time_slice": {
                    str(tslice): {
                        "ce_buyer": full_audit._summarize_side(g, "CE", "same_day"),
                        "pe_buyer": full_audit._summarize_side(g, "PE", "same_day"),
                    }
                    for tslice, g in frame.groupby("time_slice", sort=False)
                },
                "top_ce_symbols": full_audit._symbol_rank(frame, "CE", "same_day"),
                "top_pe_symbols": full_audit._symbol_rank(frame, "PE", "same_day"),
            },
        }
    )


def run() -> Dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    max_intraday_15m_date = con.execute(
        "select max(date) from intraday_options_data where option_type in ('CE','PE') and lower(coalesce(source,'')) like '%15m%'"
    ).fetchone()[0]
    max_daily_date = con.execute(
        "select max(date) from options_data where option_type in ('CE','PE')"
    ).fetchone()[0]
    con.close()

    intraday_6m_start = _date_cut(max_intraday_15m_date, 183)
    intraday_full_start = date(2025, 1, 1)
    daily_6m_start = _date_cut(max_daily_date, 183)
    daily_1y_start = _date_cut(max_daily_date, 365)

    intraday_results: Dict[str, Any] = {}
    for name, start_date, note in (
        ("intraday_15m_last_6m", intraday_6m_start, "Comparable longer intraday audit using deduped 15m sources over the last 6 months."),
        ("intraday_15m_max_history", intraday_full_start, "Maximum available comparable intraday audit using deduped 15m sources; full 1y intraday is not available locally."),
    ):
        options = load_intraday_15m(start_date)
        eligible = _eligible_symbols(options, MIN_DATES_INTRADAY)
        options = options.loc[options["symbol"].isin(eligible)].copy().reset_index(drop=True)
        day_meta = build_intraday_day_meta(options)
        day_meta = day_meta.loc[day_meta["symbol"].isin(eligible)].copy().reset_index(drop=True)
        frame = build_intraday_15m_frame(options, day_meta)
        intraday_results[name] = analyze_intraday_frame(frame, options, name, note)
        intraday_results[name]["eligible_symbols"] = eligible

    daily_results: Dict[str, Any] = {}
    for name, start_date, min_dates, note in (
        ("daily_same_day_last_6m", daily_6m_start, MIN_DATES_DAILY_6M, "Daily same-day buyer reference from option open to same-day high over the last 6 months."),
        ("daily_same_day_last_1y", daily_1y_start, MIN_DATES_DAILY_1Y, "Daily same-day buyer reference from option open to same-day high over the last 1 year."),
    ):
        options = load_daily_options(start_date)
        eligible = _eligible_symbols(options, min_dates)
        options = options.loc[options["symbol"].isin(eligible)].copy().reset_index(drop=True)
        day_meta = build_daily_day_meta(options)
        day_meta = day_meta.loc[day_meta["symbol"].isin(eligible)].copy().reset_index(drop=True)
        frame = build_daily_frame(options, day_meta)
        daily_results[name] = analyze_daily_frame(frame, name, note)
        daily_results[name]["eligible_symbols"] = eligible

    return jsonify(
        {
            "generated_at": now_iso(),
            "task": "Long-history side-buyer audit over older 6m and 1y-adjacent local datasets.",
            "coverage_lock": {
                "intraday_1m_limit": "strict usable 1m does not cover a full 6m or 1y locally",
                "intraday_15m_max_date": str(max_intraday_15m_date),
                "intraday_15m_last_6m_start": str(intraday_6m_start),
                "intraday_15m_max_history_start": str(intraday_full_start),
                "daily_last_6m_start": str(daily_6m_start),
                "daily_last_1y_start": str(daily_1y_start),
            },
            "intraday_15m_results": intraday_results,
            "daily_results": daily_results,
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Long-History Side-Buyer Audit")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Coverage lock: `{report.get('coverage_lock')}`")
    lines.append("")

    lines.append("## Intraday 15m")
    for name, block in (report.get("intraday_15m_results") or {}).items():
        lines.append(f"### {name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        fast = ((block.get("fast_30m") or {}).get("overall") or {})
        hold = ((block.get("hold_to_eod") or {}).get("overall") or {})
        lines.append(
            f"- Fast `30m`: CE1.5=`{((fast.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"PE1.5=`{((fast.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        lines.append(
            f"- Hold-to-EOD: CE1.5=`{((hold.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"PE1.5=`{((hold.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        lines.append(f"- Top hold CE symbols: `{((block.get('hold_to_eod') or {}).get('top_ce_symbols'))}`")
        lines.append(f"- Top hold PE symbols: `{((block.get('hold_to_eod') or {}).get('top_pe_symbols'))}`")
        lines.append("")

    lines.append("## Daily Same-Day Reference")
    for name, block in (report.get("daily_results") or {}).items():
        lines.append(f"### {name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        same_day = ((block.get("same_day_from_open") or {}).get("overall") or {})
        lines.append(
            f"- Same-day from open: CE1.5=`{((same_day.get('ce_buyer') or {}).get('hit_rate_1p5x'))}` "
            f"PE1.5=`{((same_day.get('pe_buyer') or {}).get('hit_rate_1p5x'))}`"
        )
        lines.append(f"- Top same-day CE symbols: `{((block.get('same_day_from_open') or {}).get('top_ce_symbols'))}`")
        lines.append(f"- Top same-day PE symbols: `{((block.get('same_day_from_open') or {}).get('top_pe_symbols'))}`")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run()
    ts = now_ts()
    out_json = LOGS_DIR / f"long_history_side_buyer_audit_{ts}.json"
    out_md = LOGS_DIR / f"long_history_side_buyer_audit_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
