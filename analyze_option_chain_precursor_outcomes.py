#!/usr/bin/env python3
"""
Historical calibration for option-chain precursor states and lottery context.

This is offline research only.
It does not change runtime, models, or gates.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd

from analyze_duckdb_stock_index_1m_relations import (
    ARTIFACTS_DIR,
    DB_PATH,
    INDEX_SYMBOLS,
    LOGS_DIR,
    THRESHOLDS,
    _build_contract_groups,
    _eval_window,
    _future_slice_same_day,
    _load_dedup_contract_rows,
    _load_live_stock_symbols,
    _median,
    _one_min_base_sql,
    _pct,
    _round_or_none,
    _safe_float,
)


NEAR_ATM_PCT = 0.005
FAR_OTM_PCT = 0.01
LOTTERY_PRICE_MAX = 10.0
LOTTERY_DIST_MIN = 0.01
LOTTERY_10X = 10.0
LOTTERY_20X = 20.0
CORE_INDEX_SYMBOLS = ("NIFTY", "BANKNIFTY", "SENSEX")


@dataclass
class DailyContractGroup:
    trade_dates: np.ndarray
    high: np.ndarray


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _finite(value: Any) -> Optional[float]:
    out = _safe_float(value)
    if out is None:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return float(out)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate historical option-chain precursor states.")
    parser.add_argument("--db-path", default=str(DB_PATH), help="DuckDB path with options_data + intraday_options_data.")
    parser.add_argument("--max-expiry-rank", type=int, default=2, help="How many expiry ranks to keep.")
    parser.add_argument("--min-rows", type=int, default=20, help="Minimum rows for grouped rollups.")
    parser.add_argument("--symbols", default="", help="Comma-separated symbol override.")
    return parser.parse_args()


def _load_scope_symbols(symbols_arg: str) -> List[str]:
    if str(symbols_arg or "").strip():
        out = [str(part).strip().upper() for part in str(symbols_arg).split(",") if str(part).strip()]
        return sorted(dict.fromkeys(out))
    stock_symbols = _load_live_stock_symbols()
    scope = list(CORE_INDEX_SYMBOLS) + stock_symbols
    return sorted(dict.fromkeys(scope))


def _expiry_nearness_bucket(dte: Optional[float]) -> str:
    value = _finite(dte)
    if value is None:
        return "NA"
    if value <= 1.0:
        return "dte_0_1"
    if value <= 3.0:
        return "dte_2_3"
    if value <= 7.0:
        return "dte_4_7"
    return "dte_8p"


def _universe(symbol: str) -> str:
    return "INDEX" if str(symbol).upper() in INDEX_SYMBOLS else "STOCK"


def _load_daily_chain_rows(
    con: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    max_expiry_rank: int,
) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    sql = f"""
    with base as (
        select
            cast(date as date) as trade_date,
            upper(symbol) as symbol,
            cast(expiry_date as date) as expiry_date,
            cast(strike as double) as strike,
            upper(option_type) as option_type,
            cast(close as double) as close,
            cast(high as double) as high,
            cast(oi as double) as oi,
            cast(oi_change as double) as oi_change,
            cast(underlying_price as double) as underlying_price
        from options_data
        where upper(symbol) in ({slots})
          and close is not null
          and high is not null
          and underlying_price is not null
          and strike is not null
          and option_type in ('CE', 'PE')
          and expiry_date is not null
    ),
    ranked as (
        select
            *,
            dense_rank() over (
                partition by trade_date, symbol
                order by expiry_date asc
            ) as expiry_rank
        from base
    )
    select *
    from ranked
    where expiry_rank <= ?
    order by symbol, trade_date, expiry_date, strike, option_type
    """
    df = con.execute(sql, list(symbols) + [max_expiry_rank]).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _load_daily_underlying(con: duckdb.DuckDBPyConnection, symbols: Sequence[str]) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    sql = f"""
    select
        cast(date as date) as trade_date,
        upper(symbol) as symbol,
        avg(cast(underlying_price as double)) as underlying_close
    from options_data
    where upper(symbol) in ({slots})
      and underlying_price is not null
    group by 1,2
    order by symbol, trade_date
    """
    df = con.execute(sql, list(symbols)).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["next_trade_date"] = df.groupby("symbol", sort=True)["trade_date"].shift(-1)
    df["next_underlying_close"] = df.groupby("symbol", sort=True)["underlying_close"].shift(-1)
    df["next_day_abs_move_pct"] = np.where(
        df["underlying_close"].notna() & (df["underlying_close"] > 0.0) & df["next_underlying_close"].notna(),
        (df["next_underlying_close"] / df["underlying_close"] - 1.0).abs() * 100.0,
        np.nan,
    )
    df["universe"] = df["symbol"].map(_universe)
    return df


def _daily_big_move_thresholds(daily_underlying: pd.DataFrame) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for universe, g in daily_underlying.groupby("universe", dropna=False):
        vals = pd.to_numeric(g["next_day_abs_move_pct"], errors="coerce").dropna()
        if vals.empty:
            continue
        out[str(universe)] = float(np.nanpercentile(vals.to_numpy(dtype=float), 90))
    return out


def _precursor_state(near_pos: float, far_pos: float) -> str:
    if near_pos > 0.0 and far_pos > 0.0:
        return "NEAR_AND_FAR_BUILD"
    if near_pos > 0.0:
        return "NEAR_BUILD_ONLY"
    if far_pos > 0.0:
        return "FAR_BUILD_ONLY"
    return "NO_POSITIVE_BUILD"


def _lottery_meta_from_precursor(row: Dict[str, Any]) -> Dict[str, Any]:
    dte = int(row.get("dte") or 0) if row.get("dte") is not None else None
    near_build = max(0.0, float(_finite(row.get("near_atm_pos_oi_change")) or 0.0))
    far_build = max(0.0, float(_finite(row.get("far_otm_pos_oi_change")) or 0.0))
    concentration = _finite(row.get("far_otm_concentration"))
    precursor_state = str(row.get("precursor_state") or "").strip().upper()
    front_near = dte is not None and dte <= 7
    near_live = near_build > 0.0
    far_live = far_build > 0.0
    concentration_score = 0.0
    if concentration is not None:
        concentration_score = float(max(0.0, min(1.0, (float(concentration) - 0.08) / 0.05)))
    front_bonus = 0.25 if front_near else 0.0
    near_bonus = 0.25 if near_live else 0.0
    far_bonus = 0.20 if far_live else 0.0
    state_bonus = 0.20 if precursor_state == "NEAR_AND_FAR_BUILD" else (0.08 if precursor_state == "FAR_BUILD_ONLY" else 0.0)
    lottery_heat = round(
        100.0 * max(0.0, min(1.0, front_bonus + near_bonus + far_bonus + state_bonus + (0.10 * concentration_score))),
        2,
    )
    if front_near and near_live and far_live and precursor_state == "NEAR_AND_FAR_BUILD":
        if concentration is not None and float(concentration) >= 0.09:
            return {
                "lottery_lane_label": "CONVEXITY LIVE",
                "lottery_lane_tone": "ok",
                "lottery_lane_note": "Front expiry plus near-ATM build and far OTM crowding are both active.",
                "lottery_heat_pct": lottery_heat,
            }
        return {
            "lottery_lane_label": "CONVEXITY WATCH",
            "lottery_lane_tone": "warn",
            "lottery_lane_note": "Front expiry has both near-ATM and far OTM build, but concentration is not ideal yet.",
            "lottery_heat_pct": lottery_heat,
        }
    if front_near and far_live:
        return {
            "lottery_lane_label": "SPEC ONLY",
            "lottery_lane_tone": "warn",
            "lottery_lane_note": "Far OTM build exists without enough near-ATM confirmation.",
            "lottery_heat_pct": lottery_heat,
        }
    return {
        "lottery_lane_label": "NO LOTTERY EDGE",
        "lottery_lane_tone": "bad",
        "lottery_lane_note": "Chain does not show the front-expiry near-and-far build mix.",
        "lottery_heat_pct": lottery_heat,
    }


def _build_precursor_rows(daily_rows: pd.DataFrame) -> pd.DataFrame:
    out_rows: List[Dict[str, Any]] = []
    grouped = daily_rows.groupby(["trade_date", "symbol", "expiry_date", "expiry_rank"], sort=True, dropna=False)
    for (trade_date, symbol, expiry_date, expiry_rank), g in grouped:
        underlying_price = _median(g["underlying_price"])
        if underlying_price is None or underlying_price <= 0.0:
            continue
        strikes = sorted({float(v) for v in g["strike"].dropna().tolist()})
        strike_step = None
        if len(strikes) >= 2:
            diffs = [round(abs(b - a), 6) for a, b in zip(strikes[:-1], strikes[1:]) if abs(b - a) > 0.0]
            if diffs:
                strike_step = min(diffs)

        near_ce_pos = near_pe_pos = 0.0
        near_ce_abs = near_pe_abs = 0.0
        far_ce_pos = far_pe_pos = 0.0
        far_ce_abs = far_pe_abs = 0.0
        far_max_pos = 0.0

        for row in g.itertuples(index=False):
            strike = _finite(row.strike)
            if strike is None:
                continue
            side = str(row.option_type or "").upper().strip()
            oi_change = _finite(row.oi_change) or 0.0
            dist_pct = abs(strike - float(underlying_price)) / float(underlying_price)
            is_otm = (side == "CE" and strike > float(underlying_price)) or (side == "PE" and strike < float(underlying_price))
            if dist_pct <= NEAR_ATM_PCT:
                if side == "CE":
                    near_ce_abs += abs(oi_change)
                    if oi_change > 0:
                        near_ce_pos += oi_change
                elif side == "PE":
                    near_pe_abs += abs(oi_change)
                    if oi_change > 0:
                        near_pe_pos += oi_change
            if is_otm and dist_pct > FAR_OTM_PCT:
                if side == "CE":
                    far_ce_abs += abs(oi_change)
                    if oi_change > 0:
                        far_ce_pos += oi_change
                        far_max_pos = max(far_max_pos, oi_change)
                elif side == "PE":
                    far_pe_abs += abs(oi_change)
                    if oi_change > 0:
                        far_pe_pos += oi_change
                        far_max_pos = max(far_max_pos, oi_change)

        near_abs = near_ce_abs + near_pe_abs
        near_pos = near_ce_pos + near_pe_pos
        far_abs = far_ce_abs + far_pe_abs
        far_pos = far_ce_pos + far_pe_pos
        near_balance = min(near_ce_pos, near_pe_pos) / max(near_ce_pos, near_pe_pos) if max(near_ce_pos, near_pe_pos) > 0 else 0.0
        far_concentration = (far_max_pos / far_pos) if far_pos > 0 else 0.0
        dte = (expiry_date - trade_date).days
        base = {
            "trade_date": trade_date,
            "symbol": str(symbol),
            "universe": _universe(str(symbol)),
            "expiry_date": expiry_date,
            "expiry_rank": int(expiry_rank),
            "expiry_bucket": "front" if int(expiry_rank) == 1 else ("next" if int(expiry_rank) == 2 else f"rank_{int(expiry_rank)}"),
            "underlying_price": _round_or_none(underlying_price),
            "dte": int(dte),
            "expiry_nearness_bucket": _expiry_nearness_bucket(dte),
            "strike_step": _round_or_none(strike_step),
            "strike_count": int(len(strikes)),
            "contract_count": int(len(g)),
            "near_atm_abs_oi_change": _round_or_none(near_abs),
            "near_atm_pos_oi_change": _round_or_none(near_pos),
            "near_atm_ce_pos_oi_change": _round_or_none(near_ce_pos),
            "near_atm_pe_pos_oi_change": _round_or_none(near_pe_pos),
            "near_atm_two_sided_balance": _round_or_none(near_balance, 6),
            "far_otm_abs_oi_change": _round_or_none(far_abs),
            "far_otm_pos_oi_change": _round_or_none(far_pos),
            "far_otm_ce_pos_oi_change": _round_or_none(far_ce_pos),
            "far_otm_pe_pos_oi_change": _round_or_none(far_pe_pos),
            "far_otm_concentration": _round_or_none(far_concentration, 6),
            "precursor_state": _precursor_state(near_pos, far_pos),
        }
        base.update(_lottery_meta_from_precursor(base))
        out_rows.append(base)
    return pd.DataFrame(out_rows)


def _load_next_session_open_pairs(
    con: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    max_expiry_rank: int,
) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    base_sql = _one_min_base_sql(slots)
    sql = f"""
    with dedup as (
        {base_sql}
    ),
    pair_candidates as (
        select
            ts,
            trade_date,
            symbol,
            expiry_date,
            strike,
            avg(underlying_price) as underlying_price,
            sum(case when option_type='CE' then 1 else 0 end) as ce_count,
            sum(case when option_type='PE' then 1 else 0 end) as pe_count,
            max(case when option_type='CE' then close end) as ce_close,
            max(case when option_type='PE' then close end) as pe_close
        from dedup
        where cast(ts as time) >= time '09:15:00'
          and cast(ts as time) <= time '09:25:00'
        group by 1,2,3,4,5
        having sum(case when option_type='CE' then 1 else 0 end) > 0
           and sum(case when option_type='PE' then 1 else 0 end) > 0
    ),
    ranked as (
        select
            *,
            dense_rank() over (
                partition by trade_date, symbol
                order by expiry_date asc
            ) as expiry_rank,
            row_number() over (
                partition by trade_date, symbol, expiry_date, ts
                order by abs(strike - underlying_price) asc, strike asc
            ) - 1 as atm_steps_expiry,
            row_number() over (
                partition by trade_date, symbol, expiry_date
                order by ts asc, abs(strike - underlying_price) asc, strike asc
            ) as open_rank
        from pair_candidates
    )
    select *
    from ranked
    where expiry_rank <= ?
      and atm_steps_expiry = 0
      and open_rank = 1
    order by symbol, trade_date, expiry_rank
    """
    df = con.execute(sql, list(symbols) + [max_expiry_rank]).fetchdf()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _build_daily_contract_groups(daily_rows: pd.DataFrame) -> Dict[Tuple[str, Any, float, str], DailyContractGroup]:
    groups: Dict[Tuple[str, Any, float, str], DailyContractGroup] = {}
    work = daily_rows.sort_values(["symbol", "expiry_date", "strike", "option_type", "trade_date"]).copy()
    for key, g in work.groupby(["symbol", "expiry_date", "strike", "option_type"], sort=False):
        groups[key] = DailyContractGroup(
            trade_dates=g["trade_date"].to_numpy(),
            high=g["high"].to_numpy(dtype=float),
        )
    return groups


def _future_life_multiplier(
    group: DailyContractGroup,
    trade_date: Any,
    entry_price: float,
) -> Optional[float]:
    if entry_price <= 0.0:
        return None
    dates = group.trade_dates
    idx = int(np.searchsorted(dates, trade_date, side="left"))
    if idx >= len(dates) or dates[idx] != trade_date:
        return None
    start = idx + 1
    if start >= len(dates):
        return None
    future_high = float(np.nanmax(group.high[start:]))
    if future_high <= 0.0:
        return None
    return future_high / entry_price


def _build_next_session_outcomes(
    precursors: pd.DataFrame,
    open_pairs: pd.DataFrame,
    contract_groups: Dict[Tuple[str, Any, float, str], Any],
) -> pd.DataFrame:
    if precursors.empty or open_pairs.empty:
        return pd.DataFrame()
    open_map = {
        (str(row.symbol), row.trade_date, row.expiry_date): row
        for row in open_pairs.itertuples(index=False)
    }
    out_rows: List[Dict[str, Any]] = []
    for row in precursors.itertuples(index=False):
        next_trade_date = getattr(row, "next_trade_date", None)
        if next_trade_date is None:
            continue
        entry = open_map.get((str(row.symbol), next_trade_date, row.expiry_date))
        if entry is None:
            continue
        for side in ("CE", "PE"):
            entry_price = _finite(getattr(entry, f"{side.lower()}_close"))
            if entry_price is None or entry_price <= 0.0:
                continue
            contract_key = (str(row.symbol), row.expiry_date, float(entry.strike), side)
            group = contract_groups.get(contract_key)
            if group is None:
                continue
            idx = int(np.searchsorted(group.ts, np.datetime64(entry.ts), side="left"))
            if idx >= len(group.ts) or group.ts[idx] != np.datetime64(entry.ts):
                continue
            same_day = _eval_window(group, idx, entry_price, *_future_slice_same_day(group, idx))
            item = {
                "trade_date": row.trade_date,
                "next_trade_date": next_trade_date,
                "symbol": str(row.symbol),
                "universe": str(row.universe),
                "expiry_date": row.expiry_date,
                "expiry_rank": int(row.expiry_rank),
                "expiry_bucket": str(row.expiry_bucket),
                "dte": int(row.dte),
                "expiry_nearness_bucket": str(row.expiry_nearness_bucket),
                "precursor_state": str(row.precursor_state),
                "lottery_lane_label": str(row.lottery_lane_label),
                "lottery_heat_pct": _finite(row.lottery_heat_pct),
                "side": side,
                "entry_ts": pd.Timestamp(entry.ts).isoformat(),
                "entry_strike": float(entry.strike),
                "entry_price": _round_or_none(entry_price),
                "same_day_rows": int(same_day["rows"]),
                "same_day_hit_1p5": bool(same_day["hit_1p5"]),
                "same_day_hit_2p0": bool(same_day["hit_2p0"]),
                "same_day_time_to_1p5_min": _round_or_none(same_day["time_to_1p5_min"]),
                "same_day_time_to_2p0_min": _round_or_none(same_day["time_to_2p0_min"]),
                "same_day_mae_before_1p5_pct": _round_or_none(same_day["mae_before_1p5_pct"]),
                "same_day_mae_before_2p0_pct": _round_or_none(same_day["mae_before_2p0_pct"]),
                "same_day_mae_full_pct": _round_or_none(same_day["mae_full_pct"]),
                "same_day_max_return_pct": _round_or_none(same_day["max_return_pct"]),
            }
            out_rows.append(item)
    return pd.DataFrame(out_rows)


def _build_lottery_outcomes(
    precursors: pd.DataFrame,
    daily_rows: pd.DataFrame,
    daily_contract_groups: Dict[Tuple[str, Any, float, str], DailyContractGroup],
) -> pd.DataFrame:
    if precursors.empty or daily_rows.empty:
        return pd.DataFrame()
    chain_groups = {
        (trade_date, symbol, expiry_date): g.copy()
        for (trade_date, symbol, expiry_date), g in daily_rows.groupby(["trade_date", "symbol", "expiry_date"], sort=False)
    }
    out_rows: List[Dict[str, Any]] = []
    for row in precursors.itertuples(index=False):
        chain = chain_groups.get((row.trade_date, str(row.symbol), row.expiry_date))
        if chain is None or chain.empty:
            continue
        eligible = chain.copy()
        underlying_price = _finite(row.underlying_price)
        if underlying_price is None or underlying_price <= 0.0:
            continue
        eligible["dist_pct"] = (eligible["strike"].astype(float) - float(underlying_price)).abs() / float(underlying_price)
        eligible["is_otm"] = np.where(
            eligible["option_type"] == "CE",
            eligible["strike"].astype(float) > float(underlying_price),
            eligible["strike"].astype(float) < float(underlying_price),
        )
        eligible = eligible[
            (eligible["is_otm"])
            & (eligible["dist_pct"] > LOTTERY_DIST_MIN)
            & (eligible["close"] < LOTTERY_PRICE_MAX)
            & (eligible["close"] > 0.0)
            & (eligible["oi_change"].fillna(0.0) > 0.0)
            & (int(row.dte) <= 7)
        ].copy()
        if eligible.empty:
            out_rows.append(
                {
                    "trade_date": row.trade_date,
                    "symbol": str(row.symbol),
                    "universe": str(row.universe),
                    "expiry_date": row.expiry_date,
                    "expiry_rank": int(row.expiry_rank),
                    "expiry_bucket": str(row.expiry_bucket),
                    "precursor_state": str(row.precursor_state),
                    "lottery_lane_label": str(row.lottery_lane_label),
                    "lottery_heat_pct": _finite(row.lottery_heat_pct),
                    "eligible_contracts": 0,
                    "lottery_any_10x": False,
                    "lottery_any_20x": False,
                    "lottery_best_multiplier": None,
                    "lottery_best_side": "",
                    "lottery_best_strike": None,
                }
            )
            continue
        best_mult = None
        best_side = ""
        best_strike = None
        any_10x = False
        any_20x = False
        for leg in eligible.itertuples(index=False):
            key = (str(leg.symbol), leg.expiry_date, float(leg.strike), str(leg.option_type))
            group = daily_contract_groups.get(key)
            if group is None:
                continue
            mult = _future_life_multiplier(group, row.trade_date, float(leg.close))
            if mult is None:
                continue
            if best_mult is None or mult > best_mult:
                best_mult = mult
                best_side = str(leg.option_type)
                best_strike = float(leg.strike)
            if mult >= LOTTERY_10X:
                any_10x = True
            if mult >= LOTTERY_20X:
                any_20x = True
        out_rows.append(
            {
                "trade_date": row.trade_date,
                "symbol": str(row.symbol),
                "universe": str(row.universe),
                "expiry_date": row.expiry_date,
                "expiry_rank": int(row.expiry_rank),
                "expiry_bucket": str(row.expiry_bucket),
                "precursor_state": str(row.precursor_state),
                "lottery_lane_label": str(row.lottery_lane_label),
                "lottery_heat_pct": _finite(row.lottery_heat_pct),
                "eligible_contracts": int(len(eligible)),
                "lottery_any_10x": bool(any_10x),
                "lottery_any_20x": bool(any_20x),
                "lottery_best_multiplier": _round_or_none(best_mult),
                "lottery_best_side": best_side,
                "lottery_best_strike": _round_or_none(best_strike),
            }
        )
    return pd.DataFrame(out_rows)


def _rollup_outcome_rows(rows: pd.DataFrame) -> Dict[str, Any]:
    total = int(len(rows))
    if total <= 0:
        return {
            "n": 0,
            "hit_rate_1p5x": None,
            "hit_rate_2p0x": None,
            "median_minutes_to_1p5x": None,
            "median_minutes_to_2p0x": None,
            "median_mae_before_1p5x": None,
            "median_max_return_pct": None,
            "median_entry_price": None,
        }
    hit_15 = int(rows["same_day_hit_1p5"].sum())
    hit_20 = int(rows["same_day_hit_2p0"].sum())
    return {
        "n": total,
        "hit_rate_1p5x": _round_or_none(_pct(hit_15, total)),
        "hit_rate_2p0x": _round_or_none(_pct(hit_20, total)),
        "median_minutes_to_1p5x": _round_or_none(_median(rows["same_day_time_to_1p5_min"])),
        "median_minutes_to_2p0x": _round_or_none(_median(rows["same_day_time_to_2p0_min"])),
        "median_mae_before_1p5x": _round_or_none(_median(rows["same_day_mae_before_1p5_pct"])),
        "median_max_return_pct": _round_or_none(_median(rows["same_day_max_return_pct"])),
        "median_entry_price": _round_or_none(_median(rows["entry_price"])),
    }


def _group_outcome_rollups(rows: pd.DataFrame, group_cols: Sequence[str], min_rows: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if rows.empty:
        return out
    for keys, g in rows.groupby(list(group_cols), dropna=False, sort=True):
        if len(g) < min_rows:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[i] for i, col in enumerate(group_cols)}
        row.update(_rollup_outcome_rows(g))
        out.append(row)
    return out


def _rollup_lottery_rows(rows: pd.DataFrame) -> Dict[str, Any]:
    total = int(len(rows))
    if total <= 0:
        return {
            "n": 0,
            "hit_rate_10x": None,
            "hit_rate_20x": None,
            "eligible_share_pct": None,
            "median_best_multiplier": None,
        }
    hit_10x = int(rows["lottery_any_10x"].sum())
    hit_20x = int(rows["lottery_any_20x"].sum())
    elig = int((rows["eligible_contracts"] > 0).sum())
    return {
        "n": total,
        "hit_rate_10x": _round_or_none(_pct(hit_10x, total)),
        "hit_rate_20x": _round_or_none(_pct(hit_20x, total)),
        "eligible_share_pct": _round_or_none(_pct(elig, total)),
        "median_best_multiplier": _round_or_none(_median(rows["lottery_best_multiplier"])),
    }


def _group_lottery_rollups(rows: pd.DataFrame, group_cols: Sequence[str], min_rows: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if rows.empty:
        return out
    for keys, g in rows.groupby(list(group_cols), dropna=False, sort=True):
        if len(g) < min_rows:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[i] for i, col in enumerate(group_cols)}
        row.update(_rollup_lottery_rows(g))
        out.append(row)
    return out


def _top_rows(rows: List[Dict[str, Any]], metric: str, n: int = 12) -> List[Dict[str, Any]]:
    filtered = [dict(item) for item in rows if _finite(item.get(metric)) is not None]
    filtered.sort(key=lambda item: (_finite(item.get(metric)) or -1.0, int(item.get("n") or 0)), reverse=True)
    return filtered[:n]


def _render_table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> List[str]:
    if not rows:
        return ["- none"]
    out: List[str] = []
    for row in rows:
        parts = [f"{col}=`{row.get(col)}`" for col in columns]
        out.append("- " + " ".join(parts))
    return out


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Option-Chain Precursor Historical Calibration")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- DB: `{report['db_path']}`")
    lines.append(f"- Scope symbols: `{', '.join(report['scope_symbols'])}`")
    lines.append(f"- Daily precursor rows: `{report['coverage']['precursor_rows']}`")
    lines.append(f"- Next-session ATM outcome rows: `{report['coverage']['outcome_rows']}`")
    lines.append(f"- Lottery calibration rows: `{report['coverage']['lottery_rows']}`")
    lines.append("")
    lines.append("## Main Verdict")
    for item in report["verdict_lines"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Big-Move Thresholds")
    for key, value in report["thresholds"]["next_day_big_move_p90_pct"].items():
        lines.append(f"- `{key}`: `{value}%`")
    lines.append("")
    lines.append("## Outcome Rollups By Precursor State")
    lines.extend(
        _render_table(
            report["tables"]["outcomes_by_precursor"],
            [
                "universe",
                "expiry_bucket",
                "side",
                "precursor_state",
                "n",
                "hit_rate_1p5x",
                "hit_rate_2p0x",
                "median_minutes_to_1p5x",
                "median_mae_before_1p5x",
                "median_max_return_pct",
            ],
        )
    )
    lines.append("")
    lines.append("## Outcome Rollups By Lottery Lane")
    lines.extend(
        _render_table(
            report["tables"]["outcomes_by_lottery"],
            [
                "universe",
                "expiry_bucket",
                "side",
                "lottery_lane_label",
                "n",
                "hit_rate_1p5x",
                "hit_rate_2p0x",
                "median_minutes_to_1p5x",
                "median_mae_before_1p5x",
                "median_max_return_pct",
            ],
        )
    )
    lines.append("")
    lines.append("## Lottery Calibration")
    lines.extend(
        _render_table(
            report["tables"]["lottery_by_lane"],
            [
                "universe",
                "expiry_bucket",
                "lottery_lane_label",
                "n",
                "eligible_share_pct",
                "hit_rate_10x",
                "hit_rate_20x",
                "median_best_multiplier",
            ],
        )
    )
    lines.append("")
    lines.append("## Top 1.5x Pockets")
    lines.extend(
        _render_table(
            report["tables"]["top_1p5x_pockets"],
            [
                "universe",
                "expiry_bucket",
                "side",
                "precursor_state",
                "n",
                "hit_rate_1p5x",
                "median_mae_before_1p5x",
            ],
        )
    )
    lines.append("")
    lines.append("## Top Lottery Pockets")
    lines.extend(
        _render_table(
            report["tables"]["top_lottery_pockets"],
            [
                "universe",
                "expiry_bucket",
                "lottery_lane_label",
                "n",
                "hit_rate_10x",
                "hit_rate_20x",
                "eligible_share_pct",
                "median_best_multiplier",
            ],
        )
    )
    lines.append("")
    lines.append("## Honest Boundary")
    lines.append("- This is historical calibration, not a live trigger.")
    lines.append("- ATM buyer outcomes use next-session earliest near-ATM pair for the same expiry.")
    lines.append("- Lottery calibration uses remaining-life daily max-high on low-premium far OTM contracts with positive OI change.")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = _parse_args()
    db_path = Path(args.db_path).expanduser().resolve()
    symbols = _load_scope_symbols(args.symbols)
    con = duckdb.connect(str(db_path), read_only=True)

    daily_rows = _load_daily_chain_rows(con, symbols, args.max_expiry_rank)
    if daily_rows.empty:
        raise RuntimeError("No daily chain rows found for precursor calibration.")
    daily_underlying = _load_daily_underlying(con, symbols)
    thresholds = _daily_big_move_thresholds(daily_underlying)

    precursors = _build_precursor_rows(daily_rows)
    daily_ctx = daily_underlying[["trade_date", "symbol", "next_trade_date", "next_day_abs_move_pct"]].copy()
    precursors = precursors.merge(daily_ctx, on=["trade_date", "symbol"], how="left")
    precursors["next_day_big_move_threshold_pct"] = precursors["universe"].map(thresholds)
    precursors["next_day_big_move"] = np.where(
        precursors["next_day_abs_move_pct"].notna() & precursors["next_day_big_move_threshold_pct"].notna(),
        precursors["next_day_abs_move_pct"] >= precursors["next_day_big_move_threshold_pct"],
        False,
    )

    dedup_df = _load_dedup_contract_rows(con, symbols)
    contract_groups = _build_contract_groups(dedup_df)
    open_pairs = _load_next_session_open_pairs(con, symbols, args.max_expiry_rank)
    outcome_rows = _build_next_session_outcomes(precursors, open_pairs, contract_groups)

    daily_contract_groups = _build_daily_contract_groups(daily_rows)
    lottery_rows = _build_lottery_outcomes(precursors, daily_rows, daily_contract_groups)

    outcome_precursor_rollups = _group_outcome_rollups(
        outcome_rows,
        ["universe", "expiry_bucket", "side", "precursor_state"],
        args.min_rows,
    )
    outcome_lottery_rollups = _group_outcome_rollups(
        outcome_rows,
        ["universe", "expiry_bucket", "side", "lottery_lane_label"],
        args.min_rows,
    )
    lottery_rollups = _group_lottery_rollups(
        lottery_rows,
        ["universe", "expiry_bucket", "lottery_lane_label"],
        args.min_rows,
    )

    big_move_by_precursor: List[Dict[str, Any]] = []
    for keys, g in precursors.groupby(["universe", "expiry_bucket", "precursor_state"], dropna=False, sort=True):
        if len(g) < args.min_rows:
            continue
        row = {
            "universe": keys[0],
            "expiry_bucket": keys[1],
            "precursor_state": keys[2],
            "n": int(len(g)),
            "next_day_big_move_rate": _round_or_none(_pct(int(g["next_day_big_move"].sum()), len(g))),
        }
        big_move_by_precursor.append(row)

    top_1p5x = _top_rows(outcome_precursor_rollups, "hit_rate_1p5x")
    top_lottery = _top_rows(lottery_rollups, "hit_rate_10x")

    verdict_lines = []
    if top_1p5x:
        best = top_1p5x[0]
        verdict_lines.append(
            f"Best next-session ATM 1.5x pocket in current scope was {best.get('universe')} {best.get('side')} {best.get('expiry_bucket')} {best.get('precursor_state')} with hit-rate {best.get('hit_rate_1p5x')}% on n={best.get('n')}."
        )
    if top_lottery:
        best_lottery = top_lottery[0]
        verdict_lines.append(
            f"Best lottery pocket in current scope was {best_lottery.get('universe')} {best_lottery.get('expiry_bucket')} {best_lottery.get('lottery_lane_label')} with 10x rate {best_lottery.get('hit_rate_10x')}% on n={best_lottery.get('n')}."
        )
    front_big = [
        row for row in big_move_by_precursor
        if row.get("universe") == "INDEX" and row.get("expiry_bucket") == "front"
    ]
    if front_big:
        front_big.sort(key=lambda item: (_finite(item.get("next_day_big_move_rate")) or -1.0, int(item.get("n") or 0)), reverse=True)
        best_big = front_big[0]
        verdict_lines.append(
            f"Front-expiry index precursor state {best_big.get('precursor_state')} had next-day big-move rate {best_big.get('next_day_big_move_rate')}% on n={best_big.get('n')}."
        )

    report = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(db_path),
        "scope_symbols": symbols,
        "params": {
            "max_expiry_rank": int(args.max_expiry_rank),
            "min_rows": int(args.min_rows),
            "near_atm_pct": NEAR_ATM_PCT,
            "far_otm_pct": FAR_OTM_PCT,
            "lottery_price_max": LOTTERY_PRICE_MAX,
        },
        "coverage": {
            "daily_rows": int(len(daily_rows)),
            "precursor_rows": int(len(precursors)),
            "open_pair_rows": int(len(open_pairs)),
            "outcome_rows": int(len(outcome_rows)),
            "lottery_rows": int(len(lottery_rows)),
        },
        "thresholds": {
            "next_day_big_move_p90_pct": {k: _round_or_none(v) for k, v in thresholds.items()},
        },
        "verdict_lines": verdict_lines,
        "tables": {
            "big_move_by_precursor": big_move_by_precursor,
            "outcomes_by_precursor": outcome_precursor_rollups,
            "outcomes_by_lottery": outcome_lottery_rollups,
            "lottery_by_lane": lottery_rollups,
            "top_1p5x_pockets": top_1p5x,
            "top_lottery_pockets": top_lottery,
        },
    }

    ts = _now_ts()
    json_path = ARTIFACTS_DIR / f"option_chain_precursor_outcomes_{ts}.json"
    md_path = LOGS_DIR / f"option_chain_precursor_outcomes_{ts}.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    md_path.write_text(_build_markdown(report), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "coverage": report["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
