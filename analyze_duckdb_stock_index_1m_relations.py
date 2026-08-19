#!/usr/bin/env python3
"""
Deep DuckDB study for 1m stock/index option behavior.

Goals:
- use full historical 1m intraday option data from DuckDB
- inspect whether pooled PE strength survives after source/backfill merge
- find where CE actually works
- measure stock-vs-NIFTY relation with buyer-first exact-contract outcomes

This is an offline research analyzer, not a runtime/live gate.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
CFG_PATH = ROOT / "data" / "live_gateway_config.json"
LOGS_DIR = ROOT / "logs"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
IST_OFFSET = "+05:30"

INDEX_SYMBOL = "NIFTY"
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY", "BANKEX"}
GAP_FLAT_THRESHOLD_PCT = 0.75
GAP_STRONG_THRESHOLD_PCT = 1.50
NEXT_DAY_FIRST_HOUR_LIMIT = timedelta(minutes=60)
THRESHOLDS = (1.5, 2.0)


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return float(out)


def _round_or_none(value: Any, digits: int = 4) -> Optional[float]:
    out = _safe_float(value)
    if out is None:
        return None
    return round(out, digits)


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = []
    for v in values:
        out = _safe_float(v)
        if out is not None:
            nums.append(float(out))
    if not nums:
        return None
    return float(sum(nums) / len(nums))


def _median(values: Iterable[Optional[float]]) -> Optional[float]:
    nums = []
    for v in values:
        out = _safe_float(v)
        if out is not None:
            nums.append(float(out))
    nums = sorted(nums)
    if not nums:
        return None
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return float(nums[mid])
    return float((nums[mid - 1] + nums[mid]) / 2.0)


def _pct(numer: float, denom: float) -> Optional[float]:
    if denom <= 0:
        return None
    return float(numer) / float(denom) * 100.0


def _time_to_minutes(delta_ns: np.timedelta64) -> Optional[float]:
    try:
        minutes = float(delta_ns / np.timedelta64(1, "m"))
    except Exception:
        return None
    if math.isnan(minutes) or math.isinf(minutes):
        return None
    return float(minutes)


def _gap_regime(gap_pct: Optional[float]) -> str:
    if gap_pct is None:
        return "gap_unknown"
    if gap_pct >= GAP_FLAT_THRESHOLD_PCT:
        return "gap_up"
    if gap_pct <= -GAP_FLAT_THRESHOLD_PCT:
        return "gap_down"
    return "flat_gap"


def _gap_strength(gap_pct: Optional[float]) -> str:
    if gap_pct is None:
        return "unknown"
    mag = abs(float(gap_pct))
    if mag < GAP_FLAT_THRESHOLD_PCT:
        return "flat"
    if mag < GAP_STRONG_THRESHOLD_PCT:
        return "mild"
    return "strong"


def _distance_bucket(steps: Optional[float]) -> str:
    if steps is None:
        return "NA"
    if steps <= 0.0:
        return "ATM_0"
    if steps <= 1.0:
        return "STEP_1"
    if steps <= 3.0:
        return "STEP_2_3"
    return "STEP_4_PLUS"


def _price_bucket(price: Optional[float]) -> str:
    if price is None:
        return "NA"
    if price < 10.0:
        return "LT_10"
    if price < 20.0:
        return "10_20"
    if price < 50.0:
        return "20_50"
    return "GE_50"


def _source_family(source: str) -> str:
    s = str(source or "").strip().lower()
    if s.startswith("dhan_api_1m"):
        return "dhan_1m"
    if s.startswith("upstox_api_1m"):
        return "upstox_1m"
    if "hybrid_upstox_1m" in s:
        return "hybrid_upstox_1m"
    if "hybrid_mstock_1m" in s:
        return "hybrid_mstock_1m"
    if "shadow_autobackfill_1m" in s:
        return "shadow_backfill_1m"
    return "other_1m"


def _source_rank(source: str) -> int:
    s = str(source or "").strip().lower()
    if s == "dhan_api_1m_360d":
        return 1
    if s == "dhan_api_1m_180d":
        return 2
    if s == "upstox_api_1m":
        return 3
    if s.startswith("upstox_api_1m_backfill"):
        return 4
    if "hybrid_upstox_1m" in s:
        return 5
    if "hybrid_mstock_1m" in s:
        return 6
    if "shadow_autobackfill_1m" in s:
        return 7
    return 99


def _relation_bucket(stock_ret_30m_pct: Optional[float], nifty_ret_30m_pct: Optional[float]) -> str:
    if stock_ret_30m_pct is None or nifty_ret_30m_pct is None:
        return "NA"
    stock_sign = 1 if stock_ret_30m_pct > 0.05 else (-1 if stock_ret_30m_pct < -0.05 else 0)
    nifty_sign = 1 if nifty_ret_30m_pct > 0.05 else (-1 if nifty_ret_30m_pct < -0.05 else 0)
    if stock_sign == 1 and nifty_sign == 1:
        return "both_up"
    if stock_sign == -1 and nifty_sign == -1:
        return "both_down"
    if stock_sign == 1 and nifty_sign == -1:
        return "stock_up_nifty_down"
    if stock_sign == -1 and nifty_sign == 1:
        return "stock_down_nifty_up"
    return "flat_or_mixed"


def _nifty_alignment(side: str, nifty_ret_30m_pct: Optional[float]) -> str:
    if nifty_ret_30m_pct is None:
        return "NA"
    nifty_side = "CE" if nifty_ret_30m_pct > 0.05 else ("PE" if nifty_ret_30m_pct < -0.05 else "FLAT")
    if nifty_side == "FLAT":
        return "nifty_flat"
    return "aligned_nifty" if side == nifty_side else "counter_nifty"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (pd.Timedelta, np.timedelta64)):
        return str(value)
    raise TypeError(f"Unsupported type: {type(value)}")


def _load_live_stock_symbols() -> List[str]:
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    symbols = [str(x).strip().upper() for x in (cfg.get("symbols") or []) if str(x).strip()]
    return [x for x in symbols if x not in INDEX_SYMBOLS]


def _query_df(con: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any]) -> pd.DataFrame:
    return con.execute(sql, list(params)).fetchdf()


def _one_min_base_sql(symbol_slots: str) -> str:
    return f"""
    with base as (
        select
            cast(ts as timestamp) as ts,
            cast(date as date) as trade_date,
            upper(symbol) as symbol,
            cast(strike as double) as strike,
            upper(option_type) as option_type,
            cast(expiry_date as date) as expiry_date,
            cast(open as double) as open,
            cast(high as double) as high,
            cast(low as double) as low,
            cast(close as double) as close,
            cast(vol as double) as vol,
            cast(underlying_price as double) as underlying_price,
            source
        from intraday_options_data
        where upper(symbol) in ({symbol_slots})
          and (upper(coalesce(source, '')) like '%1M%' or upper(coalesce(source, '')) like '%1MIN%')
          and cast(ts as time) >= time '09:15:00'
          and cast(ts as time) <= time '15:25:00'
          and close is not null
          and high is not null
          and low is not null
          and underlying_price is not null
    ),
    ranked as (
        select
            *,
            case
                when lower(source) = 'dhan_api_1m_360d' then 1
                when lower(source) = 'dhan_api_1m_180d' then 2
                when lower(source) = 'upstox_api_1m' then 3
                when lower(source) like 'upstox_api_1m_backfill%' then 4
                when lower(source) like '%hybrid_upstox_1m%' then 5
                when lower(source) like '%hybrid_mstock_1m%' then 6
                when lower(source) like '%shadow_autobackfill_1m%' then 7
                else 99
            end as src_rank,
            row_number() over (
                partition by ts, symbol, strike, option_type, expiry_date
                order by
                    case
                        when lower(source) = 'dhan_api_1m_360d' then 1
                        when lower(source) = 'dhan_api_1m_180d' then 2
                        when lower(source) = 'upstox_api_1m' then 3
                        when lower(source) like 'upstox_api_1m_backfill%' then 4
                        when lower(source) like '%hybrid_upstox_1m%' then 5
                        when lower(source) like '%hybrid_mstock_1m%' then 6
                        when lower(source) like '%shadow_autobackfill_1m%' then 7
                        else 99
                    end,
                    source
            ) as rn
        from base
    )
    select
        ts,
        trade_date,
        symbol,
        strike,
        option_type,
        expiry_date,
        open,
        high,
        low,
        close,
        vol,
        underlying_price,
        source
    from ranked
    where rn = 1
    """


def _load_dedup_contract_rows(con: duckdb.DuckDBPyConnection, symbols: Sequence[str]) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    sql = _one_min_base_sql(slots) + " order by symbol, expiry_date, strike, option_type, ts"
    df = _query_df(con, sql, symbols)
    df["ts"] = pd.to_datetime(df["ts"])
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    return df


def _load_pair_rows(con: duckdb.DuckDBPyConnection, symbols: Sequence[str], max_rank: int) -> pd.DataFrame:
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
            max(case when option_type='CE' then high end) as ce_high,
            max(case when option_type='CE' then low end) as ce_low,
            max(case when option_type='CE' then source end) as ce_source,
            max(case when option_type='PE' then close end) as pe_close,
            max(case when option_type='PE' then high end) as pe_high,
            max(case when option_type='PE' then low end) as pe_low,
            max(case when option_type='PE' then source end) as pe_source
        from dedup
        group by 1,2,3,4,5
        having sum(case when option_type='CE' then 1 else 0 end) > 0
           and sum(case when option_type='PE' then 1 else 0 end) > 0
    ),
    ranked_pairs as (
        select
            *,
            row_number() over (
                partition by ts, symbol
                order by expiry_date asc, abs(strike - underlying_price) asc, strike asc
            ) as pair_rank,
            row_number() over (
                partition by ts, symbol, expiry_date
                order by abs(strike - underlying_price) asc, strike asc
            ) - 1 as atm_steps
        from pair_candidates
    )
    select *
    from ranked_pairs
    where pair_rank <= ?
    order by symbol, trade_date, ts, pair_rank
    """
    df = _query_df(con, sql, list(symbols) + [max_rank])
    df["ts"] = pd.to_datetime(df["ts"])
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    df["ce_source_family"] = df["ce_source"].map(_source_family)
    df["pe_source_family"] = df["pe_source"].map(_source_family)
    df["pair_source_family"] = np.where(
        df["ce_source_family"] == df["pe_source_family"],
        df["ce_source_family"],
        "mixed_1m",
    )
    return df


def _load_symbol_daily_context(
    con: duckdb.DuckDBPyConnection,
    symbols: Sequence[str],
    dedup_df: pd.DataFrame,
) -> pd.DataFrame:
    slots = ",".join(["?"] * len(symbols))
    sql = f"""
    with daily_close as (
        select
            upper(symbol) as symbol,
            cast(date as date) as trade_date,
            avg(cast(underlying_price as double)) as daily_underlying
        from options_data
        where upper(symbol) in ({slots})
          and underlying_price is not null
        group by 1,2
    )
    select
        symbol,
        trade_date,
        daily_underlying
    from daily_close
    order by symbol, trade_date
    """
    daily = _query_df(con, sql, symbols)
    daily["trade_date"] = pd.to_datetime(daily["trade_date"]).dt.date
    daily["prev_close"] = daily.groupby("symbol", sort=True)["daily_underlying"].shift(1)

    underlying = (
        dedup_df.sort_values(["symbol", "trade_date", "ts"])
        .groupby(["symbol", "trade_date"], as_index=False)
        .agg(
            open_price=("underlying_price", "first"),
            close_price=("underlying_price", "last"),
        )
    )
    merged = daily.merge(underlying, on=["symbol", "trade_date"], how="left")
    merged["gap_pct"] = np.where(
        merged["prev_close"].notna() & (merged["prev_close"] > 0) & merged["open_price"].notna(),
        (merged["open_price"] / merged["prev_close"] - 1.0) * 100.0,
        np.nan,
    )
    merged["session_ret_pct"] = np.where(
        merged["open_price"].notna() & (merged["open_price"] > 0) & merged["close_price"].notna(),
        (merged["close_price"] / merged["open_price"] - 1.0) * 100.0,
        np.nan,
    )
    merged["gap_regime"] = merged["gap_pct"].apply(lambda x: _gap_regime(_safe_float(x)))
    merged["gap_strength"] = merged["gap_pct"].apply(lambda x: _gap_strength(_safe_float(x)))
    return merged


def _build_coverage_summary(dedup_df: pd.DataFrame, pair_df: pd.DataFrame) -> pd.DataFrame:
    minute_base = (
        dedup_df.groupby("symbol", as_index=False)
        .agg(
            n_days=("trade_date", "nunique"),
            option_minutes=("ts", "nunique"),
            ce_contract_rows=("option_type", lambda s: int((s == "CE").sum())),
            pe_contract_rows=("option_type", lambda s: int((s == "PE").sum())),
            min_date=("trade_date", "min"),
            max_date=("trade_date", "max"),
        )
    )
    pair_minutes = (
        pair_df.groupby("symbol", as_index=False)
        .agg(
            paired_minutes=("ts", "nunique"),
            pair_rows=("ts", "size"),
        )
    )
    out = minute_base.merge(pair_minutes, on="symbol", how="left").fillna({"paired_minutes": 0, "pair_rows": 0})
    out["paired_minute_share_pct"] = np.where(
        out["option_minutes"] > 0,
        out["paired_minutes"] / out["option_minutes"] * 100.0,
        np.nan,
    )
    out["ce_row_share_pct"] = np.where(
        (out["ce_contract_rows"] + out["pe_contract_rows"]) > 0,
        out["ce_contract_rows"] / (out["ce_contract_rows"] + out["pe_contract_rows"]) * 100.0,
        np.nan,
    )
    out["pe_row_share_pct"] = np.where(
        (out["ce_contract_rows"] + out["pe_contract_rows"]) > 0,
        out["pe_contract_rows"] / (out["ce_contract_rows"] + out["pe_contract_rows"]) * 100.0,
        np.nan,
    )
    return out.sort_values(["symbol"]).reset_index(drop=True)


@dataclass
class SeriesGroup:
    ts: np.ndarray
    trade_dates: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    first_index_by_date: Dict[Any, int]
    last_index_by_date: Dict[Any, int]


def _build_contract_groups(dedup_df: pd.DataFrame) -> Dict[Tuple[str, Any, float, str], SeriesGroup]:
    groups: Dict[Tuple[str, Any, float, str], SeriesGroup] = {}
    work = dedup_df.sort_values(["symbol", "expiry_date", "strike", "option_type", "ts"]).copy()
    for key, g in work.groupby(["symbol", "expiry_date", "strike", "option_type"], sort=False):
        ts = g["ts"].to_numpy(dtype="datetime64[ns]")
        trade_dates = g["trade_date"].to_numpy()
        high = g["high"].to_numpy(dtype=float)
        low = g["low"].to_numpy(dtype=float)
        close = g["close"].to_numpy(dtype=float)
        first_index: Dict[Any, int] = {}
        last_index: Dict[Any, int] = {}
        for i, d in enumerate(trade_dates):
            if d not in first_index:
                first_index[d] = i
            last_index[d] = i + 1
        groups[key] = SeriesGroup(
            ts=ts,
            trade_dates=trade_dates,
            high=high,
            low=low,
            close=close,
            first_index_by_date=first_index,
            last_index_by_date=last_index,
        )
    return groups


@dataclass
class UnderlyingGroup:
    ts: np.ndarray
    prices: np.ndarray
    first_index_by_date: Dict[Any, int]
    last_index_by_date: Dict[Any, int]


def _build_underlying_groups(pair_df: pd.DataFrame) -> Dict[str, UnderlyingGroup]:
    top = (
        pair_df[pair_df["pair_rank"] == 1][["symbol", "trade_date", "ts", "underlying_price"]]
        .drop_duplicates(subset=["symbol", "trade_date", "ts"])
        .sort_values(["symbol", "trade_date", "ts"])
    )
    out: Dict[str, UnderlyingGroup] = {}
    for symbol, g in top.groupby("symbol", sort=False):
        ts = g["ts"].to_numpy(dtype="datetime64[ns]")
        prices = g["underlying_price"].to_numpy(dtype=float)
        trade_dates = g["trade_date"].to_numpy()
        first_index: Dict[Any, int] = {}
        last_index: Dict[Any, int] = {}
        for i, d in enumerate(trade_dates):
            if d not in first_index:
                first_index[d] = i
            last_index[d] = i + 1
        out[str(symbol)] = UnderlyingGroup(
            ts=ts,
            prices=prices,
            first_index_by_date=first_index,
            last_index_by_date=last_index,
        )
    return out


def _future_slice_for_minutes(group: SeriesGroup, idx: int, minutes: int) -> Tuple[int, int]:
    current_date = group.trade_dates[idx]
    day_end = group.last_index_by_date[current_date]
    start = idx + 1
    if start >= day_end:
        return start, start
    horizon_ts = group.ts[idx] + np.timedelta64(minutes, "m")
    end = int(np.searchsorted(group.ts, horizon_ts, side="right"))
    end = min(end, day_end)
    return start, end


def _future_slice_same_day(group: SeriesGroup, idx: int) -> Tuple[int, int]:
    current_date = group.trade_dates[idx]
    day_end = group.last_index_by_date[current_date]
    start = idx + 1
    return start, day_end


def _future_slice_next_day(group: SeriesGroup, idx: int, first_hour_only: bool) -> Tuple[int, int]:
    current_date = group.trade_dates[idx]
    dates = sorted(group.first_index_by_date.keys())
    try:
        pos = dates.index(current_date)
    except ValueError:
        return idx + 1, idx + 1
    if pos + 1 >= len(dates):
        return idx + 1, idx + 1
    next_date = dates[pos + 1]
    start = group.first_index_by_date[next_date]
    end = group.last_index_by_date[next_date]
    if not first_hour_only:
        return start, end
    limit_ts = group.ts[start] + np.timedelta64(int(NEXT_DAY_FIRST_HOUR_LIMIT.total_seconds() // 60), "m")
    end = int(np.searchsorted(group.ts, limit_ts, side="right"))
    end = min(end, group.last_index_by_date[next_date])
    return start, end


def _eval_window(
    group: SeriesGroup,
    idx: int,
    entry_price: float,
    start: int,
    end: int,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "rows": max(0, end - start),
        "max_return_pct": None,
        "mae_full_pct": None,
    }
    if start >= end or entry_price <= 0.0:
        for threshold in THRESHOLDS:
            key = str(threshold).replace(".", "p")
            out[f"hit_{key}"] = False
            out[f"time_to_{key}_min"] = None
            out[f"mae_before_{key}_pct"] = None
        return out

    highs = group.high[start:end]
    lows = group.low[start:end]
    future_ts = group.ts[start:end]
    max_ret = float(np.nanmax(highs) / entry_price - 1.0) * 100.0
    mae_full = float(np.nanmin(lows) / entry_price - 1.0) * 100.0
    out["max_return_pct"] = max_ret
    out["mae_full_pct"] = mae_full

    for threshold in THRESHOLDS:
        key = str(threshold).replace(".", "p")
        threshold_px = entry_price * threshold
        hit_indices = np.where(highs >= threshold_px)[0]
        if hit_indices.size <= 0:
            out[f"hit_{key}"] = False
            out[f"time_to_{key}_min"] = None
            out[f"mae_before_{key}_pct"] = mae_full
            continue
        first_hit = int(hit_indices[0])
        out[f"hit_{key}"] = True
        out[f"time_to_{key}_min"] = _time_to_minutes(future_ts[first_hit] - group.ts[idx])
        mae_slice = lows[: first_hit + 1]
        out[f"mae_before_{key}_pct"] = float(np.nanmin(mae_slice) / entry_price - 1.0) * 100.0
    return out


def _future_underlying_return_pct(group: UnderlyingGroup, ts: pd.Timestamp, trade_date: Any, minutes: int) -> Optional[float]:
    start = group.first_index_by_date.get(trade_date)
    end = group.last_index_by_date.get(trade_date)
    if start is None or end is None:
        return None
    idx = int(np.searchsorted(group.ts, np.datetime64(ts), side="left"))
    if idx >= end or idx < start or group.ts[idx] != np.datetime64(ts):
        return None
    target_ts = group.ts[idx] + np.timedelta64(minutes, "m")
    end_idx = int(np.searchsorted(group.ts, target_ts, side="left"))
    end_idx = min(max(end_idx, idx + 1), end - 1)
    entry = float(group.prices[idx])
    exit_px = float(group.prices[end_idx])
    if entry <= 0.0:
        return None
    return (exit_px / entry - 1.0) * 100.0


def _session_trading_dates(dedup_df: pd.DataFrame) -> List[Any]:
    return sorted(pd.unique(dedup_df["trade_date"]))


def _build_next_date_map(trading_dates: Sequence[Any]) -> Dict[Any, Any]:
    out: Dict[Any, Any] = {}
    vals = list(trading_dates)
    for left, right in zip(vals[:-1], vals[1:]):
        out[left] = right
    return out


def _build_side_rows(
    pair_df: pd.DataFrame,
    contract_groups: Dict[Tuple[str, Any, float, str], SeriesGroup],
    underlying_groups: Dict[str, UnderlyingGroup],
    daily_context: pd.DataFrame,
    tracked_stock_symbols: Sequence[str],
) -> pd.DataFrame:
    tracked_set = set(tracked_stock_symbols)
    ctx_map = {
        (str(row.symbol), row.trade_date): {
            "gap_pct": _safe_float(row.gap_pct),
            "gap_regime": str(row.gap_regime),
            "gap_strength": str(row.gap_strength),
            "session_ret_pct": _safe_float(row.session_ret_pct),
        }
        for row in daily_context.itertuples(index=False)
    }
    next_date_map = _build_next_date_map(_session_trading_dates(pair_df))
    pair_work = pair_df.sort_values(["symbol", "trade_date", "atm_steps", "ts"]).copy()
    pair_work["anchor_idx"] = pair_work.groupby(["symbol", "trade_date", "atm_steps"]).cumcount()
    anchor = pair_work[pair_work["anchor_idx"] % 5 == 0].copy()

    out_rows: List[Dict[str, Any]] = []
    for row in anchor.itertuples(index=False):
        base = {
            "ts": row.ts,
            "trade_date": row.trade_date,
            "symbol": str(row.symbol),
            "expiry_date": row.expiry_date,
            "strike": float(row.strike),
            "pair_rank": int(row.pair_rank),
            "atm_steps": float(row.atm_steps),
            "distance_bucket": _distance_bucket(_safe_float(row.atm_steps)),
            "underlying_price": _safe_float(row.underlying_price),
            "pair_source_family": str(row.pair_source_family),
            "ce_source_family": str(row.ce_source_family),
            "pe_source_family": str(row.pe_source_family),
            "universe": (
                "tracked_stock"
                if str(row.symbol) in tracked_set
                else ("index" if str(row.symbol) in INDEX_SYMBOLS else "broad_stock")
            ),
        }

        stock_ctx = ctx_map.get((str(row.symbol), row.trade_date), {})
        nifty_ctx = ctx_map.get((INDEX_SYMBOL, row.trade_date), {})
        stock_group = underlying_groups.get(str(row.symbol))
        nifty_group = underlying_groups.get(INDEX_SYMBOL)
        stock_ret_30m = _future_underlying_return_pct(stock_group, row.ts, row.trade_date, 30) if stock_group else None
        nifty_ret_30m = _future_underlying_return_pct(nifty_group, row.ts, row.trade_date, 30) if nifty_group else None

        for side in ("CE", "PE"):
            entry_price = _safe_float(getattr(row, f"{side.lower()}_close"))
            source_family = str(getattr(row, f"{side.lower()}_source_family"))
            contract_key = (str(row.symbol), row.expiry_date, float(row.strike), side)
            group = contract_groups.get(contract_key)
            if entry_price is None or entry_price <= 0.0 or group is None:
                continue
            idx = int(np.searchsorted(group.ts, np.datetime64(row.ts), side="left"))
            if idx >= len(group.ts) or group.ts[idx] != np.datetime64(row.ts):
                continue

            day_30 = _eval_window(group, idx, entry_price, *_future_slice_for_minutes(group, idx, 30))
            day_full = _eval_window(group, idx, entry_price, *_future_slice_same_day(group, idx))
            next_hour = _eval_window(group, idx, entry_price, *_future_slice_next_day(group, idx, first_hour_only=True))
            next_full = _eval_window(group, idx, entry_price, *_future_slice_next_day(group, idx, first_hour_only=False))

            row_out = dict(base)
            row_out.update(
                {
                    "side": side,
                    "entry_price": entry_price,
                    "entry_price_bucket": _price_bucket(entry_price),
                    "source_family": source_family,
                    "stock_gap_pct": stock_ctx.get("gap_pct"),
                    "stock_gap_regime": stock_ctx.get("gap_regime"),
                    "stock_gap_strength": stock_ctx.get("gap_strength"),
                    "stock_session_ret_pct": stock_ctx.get("session_ret_pct"),
                    "nifty_gap_pct": nifty_ctx.get("gap_pct"),
                    "nifty_gap_regime": nifty_ctx.get("gap_regime"),
                    "nifty_gap_strength": nifty_ctx.get("gap_strength"),
                    "nifty_session_ret_pct": nifty_ctx.get("session_ret_pct"),
                    "stock_ret_30m_pct": stock_ret_30m,
                    "nifty_ret_30m_pct": nifty_ret_30m,
                    "relation_bucket_30m": _relation_bucket(stock_ret_30m, nifty_ret_30m),
                    "nifty_alignment_30m": _nifty_alignment(side, nifty_ret_30m),
                }
            )

            for prefix, stats in (
                ("win30", day_30),
                ("same_day", day_full),
                ("next_hour", next_hour),
                ("next_day", next_full),
            ):
                row_out[f"{prefix}_rows"] = int(stats["rows"])
                row_out[f"{prefix}_max_return_pct"] = _round_or_none(stats["max_return_pct"])
                row_out[f"{prefix}_mae_full_pct"] = _round_or_none(stats["mae_full_pct"])
                for threshold in THRESHOLDS:
                    key = str(threshold).replace(".", "p")
                    row_out[f"{prefix}_hit_{key}"] = bool(stats[f"hit_{key}"])
                    row_out[f"{prefix}_time_to_{key}_min"] = _round_or_none(stats[f"time_to_{key}_min"])
                    row_out[f"{prefix}_mae_before_{key}_pct"] = _round_or_none(stats[f"mae_before_{key}_pct"])
            row_out["next_trade_date"] = next_date_map.get(row.trade_date)
            out_rows.append(row_out)
    return pd.DataFrame(out_rows)


def _rollup(rows: pd.DataFrame, prefix: str) -> Dict[str, Any]:
    total = int(len(rows))
    if total <= 0:
        return {
            "n": 0,
            "hit_rate_1p5x": None,
            "hit_rate_2p0x": None,
            "median_minutes_to_1p5x": None,
            "median_minutes_to_2p0x": None,
            "max_adverse_excursion_before_1p5x": None,
            "median_adverse_excursion_before_1p5x": None,
            "median_max_return_pct": None,
            "median_entry_price": None,
        }
    hit_15 = int(rows[f"{prefix}_hit_1p5"].sum())
    hit_20 = int(rows[f"{prefix}_hit_2p0"].sum())
    return {
        "n": total,
        "hit_rate_1p5x": _round_or_none(_pct(hit_15, total)),
        "hit_rate_2p0x": _round_or_none(_pct(hit_20, total)),
        "median_minutes_to_1p5x": _round_or_none(_median(rows[f"{prefix}_time_to_1p5_min"])),
        "median_minutes_to_2p0x": _round_or_none(_median(rows[f"{prefix}_time_to_2p0_min"])),
        "max_adverse_excursion_before_1p5x": _round_or_none(min(rows[f"{prefix}_mae_before_1p5_pct"].dropna()), 4) if rows[f"{prefix}_mae_before_1p5_pct"].dropna().size else None,
        "median_adverse_excursion_before_1p5x": _round_or_none(_median(rows[f"{prefix}_mae_before_1p5_pct"])),
        "median_max_return_pct": _round_or_none(_median(rows[f"{prefix}_max_return_pct"])),
        "median_entry_price": _round_or_none(_median(rows["entry_price"])),
    }


def _group_rollups(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    prefixes: Sequence[str],
    min_rows: int = 20,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if df.empty:
        return out
    for keys, g in df.groupby(list(group_cols), dropna=False, sort=True):
        if len(g) < min_rows:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[i] for i, col in enumerate(group_cols)}
        row["n"] = int(len(g))
        for prefix in prefixes:
            summary = _rollup(g, prefix)
            for k, v in summary.items():
                if k == "n":
                    continue
                row[f"{prefix}_{k}"] = v
        out.append(row)
    return out


def _top_side_edges(
    grouped: List[Dict[str, Any]],
    bucket_cols: Sequence[str],
    prefix: str,
) -> Dict[str, List[Dict[str, Any]]]:
    by_bucket: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in grouped:
        bucket = tuple(row[col] for col in bucket_cols)
        side = str(row.get("side") or "")
        by_bucket[bucket][side] = row

    ce_best: List[Dict[str, Any]] = []
    pe_best: List[Dict[str, Any]] = []
    metric = f"{prefix}_hit_rate_1p5x"
    for bucket, sides in by_bucket.items():
        ce = sides.get("CE")
        pe = sides.get("PE")
        if not ce or not pe:
            continue
        ce_hit = _safe_float(ce.get(metric))
        pe_hit = _safe_float(pe.get(metric))
        if ce_hit is None or pe_hit is None:
            continue
        delta = ce_hit - pe_hit
        base = {bucket_cols[i]: bucket[i] for i in range(len(bucket_cols))}
        if delta > 0:
            item = dict(base)
            item.update({
                "edge_vs_other_side": _round_or_none(delta),
                "ce_hit_rate_1p5x": ce_hit,
                "pe_hit_rate_1p5x": pe_hit,
                "ce_n": ce.get("n"),
                "pe_n": pe.get("n"),
            })
            ce_best.append(item)
        elif delta < 0:
            item = dict(base)
            item.update({
                "edge_vs_other_side": _round_or_none(-delta),
                "pe_hit_rate_1p5x": pe_hit,
                "ce_hit_rate_1p5x": ce_hit,
                "pe_n": pe.get("n"),
                "ce_n": ce.get("n"),
            })
            pe_best.append(item)
    ce_best.sort(key=lambda x: (x["edge_vs_other_side"], x.get("ce_n", 0)), reverse=True)
    pe_best.sort(key=lambda x: (x["edge_vs_other_side"], x.get("pe_n", 0)), reverse=True)
    return {
        "ce_best": ce_best[:12],
        "pe_best": pe_best[:12],
    }


def _render_table(rows: List[Dict[str, Any]], columns: Sequence[str]) -> List[str]:
    lines: List[str] = []
    if not rows:
        return ["- none"]
    for row in rows:
        parts = []
        for col in columns:
            val = row.get(col)
            parts.append(f"{col}=`{val}`")
        lines.append("- " + " ".join(parts))
    return lines


def _build_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# DuckDB 1m Stock-Index Relation Deep Study")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- DB: `{report['db_path']}`")
    lines.append(f"- Study window: `{report['study_window']['min_date']}` -> `{report['study_window']['max_date']}`")
    lines.append(f"- 1m source rows after dedupe: `{report['coverage']['dedup_rows']}`")
    lines.append(f"- Pair rows kept (`pair_rank <= {report['params']['max_pair_rank']}`): `{report['coverage']['pair_rows']}`")
    lines.append(f"- 5m anchor side rows: `{report['coverage']['anchor_side_rows']}`")
    lines.append("")
    lines.append("## Main Verdict")
    for item in report["verdict_lines"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Coverage")
    lines.extend(_render_table(
        report["coverage"]["symbol_table"],
        ["symbol", "n_days", "min_date", "max_date", "paired_minute_share_pct", "ce_row_share_pct", "pe_row_share_pct"],
    ))
    lines.append("")
    lines.append("## NIFTY Sample Bias")
    for item in report["nifty_sample_bias"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## Overall Side Rollups")
    for scope_name, rows in report["overall_rollups"].items():
        lines.append(f"### {scope_name}")
        lines.extend(_render_table(
            rows,
            [
                "side",
                "n",
                "same_day_hit_rate_1p5x",
                "same_day_hit_rate_2p0x",
                "same_day_median_minutes_to_1p5x",
                "same_day_median_adverse_excursion_before_1p5x",
                "next_day_hit_rate_1p5x",
                "next_day_hit_rate_2p0x",
            ],
        ))
        lines.append("")
    lines.append("## Source / Backfill Family")
    lines.extend(_render_table(
        report["source_family_rollups"],
        ["side", "pair_source_family", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Distance Split")
    lines.extend(_render_table(
        report["distance_rollups"],
        ["side", "distance_bucket", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x", "same_day_median_entry_price"],
    ))
    lines.append("")
    lines.append("## Entry Price Split")
    lines.extend(_render_table(
        report["price_bucket_rollups"],
        ["side", "entry_price_bucket", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x", "same_day_median_entry_price"],
    ))
    lines.append("")
    lines.append("## NIFTY Relation Split")
    lines.extend(_render_table(
        report["relation_rollups"],
        ["side", "relation_bucket_30m", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Gap Split")
    lines.append("### Stock Gap")
    lines.extend(_render_table(
        report["stock_gap_rollups"],
        ["side", "stock_gap_regime", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("### NIFTY Gap")
    lines.extend(_render_table(
        report["nifty_gap_rollups"],
        ["side", "nifty_gap_regime", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Where CE Wins")
    lines.extend(_render_table(
        report["top_edges"]["ce_best"],
        ["relation_bucket_30m", "edge_vs_other_side", "ce_hit_rate_1p5x", "pe_hit_rate_1p5x", "ce_n", "pe_n"],
    ))
    lines.append("")
    lines.append("## Where PE Wins")
    lines.extend(_render_table(
        report["top_edges"]["pe_best"],
        ["relation_bucket_30m", "edge_vs_other_side", "pe_hit_rate_1p5x", "ce_hit_rate_1p5x", "pe_n", "ce_n"],
    ))
    lines.append("")
    lines.append("## Symbol Side Leaders")
    lines.extend(_render_table(
        report["symbol_rollups"],
        ["symbol", "side", "n", "same_day_hit_rate_1p5x", "next_day_hit_rate_1p5x"],
    ))
    lines.append("")
    lines.append("## Research Fit")
    for item in report["research_fit"]:
        lines.append(f"- {item}")
    return "\n".join(lines).strip() + "\n"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deep 1m DuckDB stock-index relation study.")
    p.add_argument("--max-pair-rank", type=int, default=3, help="How many paired ATM-nearby strikes to keep per symbol-minute.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    con = duckdb.connect(str(DB_PATH), read_only=True)

    live_stocks = _load_live_stock_symbols()
    raw_symbols = con.execute(
        """
        select distinct upper(symbol) as symbol
        from intraday_options_data
        where (upper(coalesce(source, '')) like '%1M%' or upper(coalesce(source, '')) like '%1MIN%')
        order by 1
        """
    ).fetchdf()["symbol"].tolist()
    broad_stocks = [s for s in raw_symbols if s not in INDEX_SYMBOLS]
    study_symbols = sorted(set(broad_stocks + [INDEX_SYMBOL]))

    dedup_df = _load_dedup_contract_rows(con, study_symbols)
    pair_df = _load_pair_rows(con, study_symbols, max_rank=max(1, int(args.max_pair_rank)))
    daily_ctx = _load_symbol_daily_context(con, study_symbols, dedup_df)
    coverage_df = _build_coverage_summary(dedup_df, pair_df)
    contract_groups = _build_contract_groups(dedup_df)
    underlying_groups = _build_underlying_groups(pair_df)
    side_rows = _build_side_rows(pair_df, contract_groups, underlying_groups, daily_ctx, live_stocks)

    tracked_stock_rows = side_rows[(side_rows["universe"] == "tracked_stock") & (side_rows["distance_bucket"].isin(["ATM_0", "STEP_1"]))]
    broad_stock_rows = side_rows[(side_rows["universe"].isin(["tracked_stock", "broad_stock"])) & (side_rows["distance_bucket"].isin(["ATM_0", "STEP_1"]))]
    nifty_rows = side_rows[(side_rows["symbol"] == INDEX_SYMBOL) & (side_rows["distance_bucket"].isin(["ATM_0", "STEP_1"]))]

    prefixes = ["win30", "same_day", "next_hour", "next_day"]
    tracked_rollups = _group_rollups(tracked_stock_rows, ["side"], prefixes, min_rows=1)
    broad_rollups = _group_rollups(broad_stock_rows, ["side"], prefixes, min_rows=1)
    nifty_rollups = _group_rollups(nifty_rows, ["side"], prefixes, min_rows=1)
    source_rollups = _group_rollups(tracked_stock_rows, ["side", "pair_source_family"], ["same_day", "next_day"], min_rows=30)
    distance_rollups = _group_rollups(tracked_stock_rows, ["side", "distance_bucket"], ["same_day", "next_day"], min_rows=30)
    price_bucket_rollups = _group_rollups(tracked_stock_rows, ["side", "entry_price_bucket"], ["same_day", "next_day"], min_rows=30)
    relation_rollups = _group_rollups(tracked_stock_rows, ["side", "relation_bucket_30m"], ["same_day", "next_day"], min_rows=30)
    stock_gap_rollups = _group_rollups(tracked_stock_rows, ["side", "stock_gap_regime"], ["same_day", "next_day"], min_rows=30)
    nifty_gap_rollups = _group_rollups(tracked_stock_rows, ["side", "nifty_gap_regime"], ["same_day", "next_day"], min_rows=30)
    symbol_rollups = _group_rollups(tracked_stock_rows, ["symbol", "side"], ["same_day", "next_day"], min_rows=30)
    top_edges = _top_side_edges(relation_rollups, ["relation_bucket_30m"], "same_day")

    coverage_rows = []
    for row in coverage_df[coverage_df["symbol"].isin(sorted(set(live_stocks + [INDEX_SYMBOL])))].itertuples(index=False):
        coverage_rows.append({
            "symbol": row.symbol,
            "n_days": int(row.n_days),
            "min_date": str(row.min_date),
            "max_date": str(row.max_date),
            "paired_minute_share_pct": _round_or_none(row.paired_minute_share_pct),
            "ce_row_share_pct": _round_or_none(row.ce_row_share_pct),
            "pe_row_share_pct": _round_or_none(row.pe_row_share_pct),
        })

    nifty_daily = daily_ctx[daily_ctx["symbol"] == INDEX_SYMBOL].copy()
    gap_counts = nifty_daily["gap_regime"].value_counts().to_dict()
    ret_counts = {
        "up_days": int((nifty_daily["session_ret_pct"] > 0.05).sum()),
        "down_days": int((nifty_daily["session_ret_pct"] < -0.05).sum()),
        "flat_days": int(((nifty_daily["session_ret_pct"] >= -0.05) & (nifty_daily["session_ret_pct"] <= 0.05)).sum()),
    }

    tracked_ce = next((r for r in tracked_rollups if r["side"] == "CE"), {})
    tracked_pe = next((r for r in tracked_rollups if r["side"] == "PE"), {})
    broad_ce = next((r for r in broad_rollups if r["side"] == "CE"), {})
    broad_pe = next((r for r in broad_rollups if r["side"] == "PE"), {})
    nifty_ce = next((r for r in nifty_rollups if r["side"] == "CE"), {})
    nifty_pe = next((r for r in nifty_rollups if r["side"] == "PE"), {})

    verdict_lines = [
        f"Tracked-stock 1m pooled same-day `1.5x`: `CE {tracked_ce.get('same_day_hit_rate_1p5x')}` vs `PE {tracked_pe.get('same_day_hit_rate_1p5x')}`.",
        f"Tracked-stock next-day `1.5x`: `CE {tracked_ce.get('next_day_hit_rate_1p5x')}` vs `PE {tracked_pe.get('next_day_hit_rate_1p5x')}`.",
        f"Broad-stock pooled same-day `1.5x`: `CE {broad_ce.get('same_day_hit_rate_1p5x')}` vs `PE {broad_pe.get('same_day_hit_rate_1p5x')}`.",
        f"NIFTY same-day `1.5x`: `CE {nifty_ce.get('same_day_hit_rate_1p5x')}` vs `PE {nifty_pe.get('same_day_hit_rate_1p5x')}`.",
        "If PE stays stronger after source/backfill merge but CE wins in specific relation/gap buckets, that means pooled PE dominance is regime composition, not a universal CE failure.",
    ]

    research_fit = [
        "Option volume/information literature says option activity predicts future stock moves, but the strongest component need not always be puts; call-side leverage information can dominate in some states ([Pan & Poteshman 2006](https://www.nber.org/papers/w10925), [Ge, Lin & Pearson 2015](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2329714)).",
        "Equity downside asymmetry literature says market covariance and downside risk intensify after negative market news, so pooled PE strength can be a market-state effect rather than a permanent side truth ([Bekaert & Wu 1997/2000](https://www.nber.org/papers/w6022), [Ang, Chen & Xing 2005/2006](https://www.nber.org/papers/w11824)).",
        "Lead-lag and contrarian literature also supports the idea that stock-vs-index divergence buckets can create edge outside the pooled market direction, which matches the stock/NIFTY counter buckets tested here ([Lo & MacKinlay 1989/1990](https://www.nber.org/papers/w2977)).",
    ]

    report = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "params": {
            "max_pair_rank": int(args.max_pair_rank),
            "anchor_rule": "every_5th_pair_row_per_symbol_date_atm_step",
            "primary_scope": "tracked_stock near-ATM (ATM_0 + STEP_1)",
        },
        "study_window": {
            "min_date": str(dedup_df["trade_date"].min()),
            "max_date": str(dedup_df["trade_date"].max()),
        },
        "coverage": {
            "dedup_rows": int(len(dedup_df)),
            "pair_rows": int(len(pair_df)),
            "anchor_side_rows": int(len(side_rows)),
            "symbol_table": coverage_rows,
        },
        "nifty_sample_bias": [
            f"NIFTY 1m sample gap counts: `gap_down={gap_counts.get('gap_down', 0)}` `flat_gap={gap_counts.get('flat_gap', 0)}` `gap_up={gap_counts.get('gap_up', 0)}`.",
            f"NIFTY 1m sample session-return counts: `down={ret_counts['down_days']}` `flat={ret_counts['flat_days']}` `up={ret_counts['up_days']}`.",
            "If down/gap-down days dominate the 1m sample, pooled PE edge should not be interpreted as universal side superiority.",
        ],
        "overall_rollups": {
            "tracked_stock_near_atm": tracked_rollups,
            "broad_stock_near_atm": broad_rollups,
            "nifty_near_atm": nifty_rollups,
        },
        "source_family_rollups": source_rollups,
        "distance_rollups": distance_rollups,
        "price_bucket_rollups": price_bucket_rollups,
        "relation_rollups": relation_rollups,
        "stock_gap_rollups": stock_gap_rollups,
        "nifty_gap_rollups": nifty_gap_rollups,
        "symbol_rollups": symbol_rollups,
        "top_edges": top_edges,
        "verdict_lines": verdict_lines,
        "research_fit": research_fit,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _now_ts()
    json_path = LOGS_DIR / f"duckdb_stock_index_1m_relations_{stamp}.json"
    md_path = LOGS_DIR / f"duckdb_stock_index_1m_relations_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "duckdb_stock_index_1m_relations_latest.json"
    latest_md = LOGS_DIR / "duckdb_stock_index_1m_relations_latest.md"

    json_path.write_text(json.dumps(report, ensure_ascii=True, indent=2, default=_json_default), encoding="utf-8")
    latest_json.write_text(json.dumps(report, ensure_ascii=True, indent=2, default=_json_default), encoding="utf-8")
    markdown = _build_markdown(report)
    md_path.write_text(markdown, encoding="utf-8")
    latest_md.write_text(markdown, encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "tracked_rollups": tracked_rollups,
        "nifty_rollups": nifty_rollups,
        "study_window": report["study_window"],
    }, ensure_ascii=True, indent=2, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
