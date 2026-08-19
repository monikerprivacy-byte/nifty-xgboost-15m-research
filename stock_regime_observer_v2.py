#!/usr/bin/env python3
"""
Build a trend-conditioned stock regime observer desk.

This extends stock_regime_observer_v1 with one new layer:
- recent NIFTY trend context from DuckDB daily close series

Important posture:
- observer-only
- no runtime wiring
- no base-model retrain
- trend is a conditioner, not a universal CE/PE override
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import duckdb
from utils.duckdb_readonly import open_read_connection

from analyze_stock_gap_hit_density_regimes import (
    ARTIFACTS_DIR,
    DB_PATH,
    DEFAULT_SNAPSHOT_PATHS,
    INDEX_SYMBOL,
    LOGS_DIR,
    _augment_rows,
    _load_gap_context,
    _normalize_paths,
    _now_ist,
)
from analyze_stock_intent_gap_long_horizon import (
    _build_rows,
    _build_snapshot_state,
    _next_trading_day_map,
    _wanted_dates,
)
from analyze_next_expiry_trend_context import (
    _add_moneyness_bucket,
    _aggregate_expiry_features,
    _attach_forward_returns,
    _attach_front_next_context,
    _load_daily_option_rows,
)
from stock_regime_observer_v1 import (
    AVOID_SYMBOLS,
    BASE_FLAT_CARRY,
    FLAT_GAP_THRESHOLD_PCT,
    GUARDED_SYMBOLS,
    INDEX_POSTURE,
    PRIMARY_INDEX_GAP_PE,
    STRESS_REBOUND_GUARDED,
    STRONG_GAP_THRESHOLD_PCT,
    WATCH_INDEX_GAP_PE,
    _buyer_flow_daily_payload,
    _classify_row as _classify_row_v1,
    _derive_symbol_buyer_flow_metrics,
    _enrich_rows_with_snapshot_and_buyer_flow,
    _format_num,
    _format_pct,
    _pick_asof_rows,
    _pre_open_checklist,
    _research_references,
    _route_reason as _route_reason_v1,
    _safe_float,
)


TREND_FLAT_THRESHOLD_PCT = {
    5: 1.0,
    10: 2.0,
    20: 3.0,
}
NEXT_EXPIRY_FEATURE_KEYS = (
    "next_front_total_vol_ratio",
    "next_front_total_oi_ratio",
    "next_pcr_oi",
    "next_front_atm_pcr_oi_shift",
    "next_oi_chg_bias",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a trend-conditioned stock regime observer desk.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument("--as-of-date", default="", help="Optional as-of session date (YYYY-MM-DD). Defaults to latest captured date.")
    return parser.parse_args()


def _trend_bucket(ret_pct: Optional[float], window: int) -> str:
    value = _safe_float(ret_pct)
    if value is None:
        return "NA"
    threshold = float(TREND_FLAT_THRESHOLD_PCT[int(window)])
    if value >= threshold:
        return "uptrend"
    if value <= -threshold:
        return "downtrend"
    return "flat"


def _round_or_none(value: Any, digits: int = 4) -> Optional[float]:
    out = _safe_float(value)
    if out is None:
        return None
    return round(out, digits)


def _append_sentence(base: str, extra: str) -> str:
    left = str(base or "").strip()
    right = str(extra or "").strip()
    if not left:
        return right
    if not right:
        return left
    if left.endswith("."):
        return f"{left} {right}"
    return f"{left}. {right}"


def _load_nifty_trend_context(as_of_date: str) -> Dict[str, Any]:
    if not DB_PATH.exists():
        return {
            "as_of_date": as_of_date,
            "trend_trade_date": None,
            "source": None,
            "close_px": None,
            "ret_5d_pct": None,
            "ret_10d_pct": None,
            "ret_20d_pct": None,
            "bucket_5d": "NA",
            "bucket_10d": "NA",
            "bucket_20d": "NA",
            "primary_side_bias": "NEUTRAL",
            "bias_confidence": "low",
            "ce_reopen_allowed": False,
            "pe_carry_bias_active": False,
            "note": "DuckDB not present; trend context unavailable.",
        }

    with open_read_connection(DB_PATH, context="stock_regime_observer_v2._load_nifty_trend_context") as con:
        rows = con.execute(
            """
            with daily_options as (
                select
                    cast(date as date) as trade_date,
                    avg(cast(underlying_price as double)) as close_px
                from options_data
                where upper(symbol) = 'NIFTY'
                  and underlying_price is not null
                group by 1
            ),
            daily_intraday as (
                select
                    cast(date as date) as trade_date,
                    arg_max(cast(underlying_price as double), cast(ts as timestamp)) as close_px
                from intraday_options_data
                where upper(symbol) = 'NIFTY'
                  and underlying_price is not null
                group by 1
            ),
            merged as (
                select
                    coalesce(o.trade_date, i.trade_date) as trade_date,
                    coalesce(o.close_px, i.close_px) as close_px,
                    case
                        when o.close_px is not null then 'options_data'
                        when i.close_px is not null then 'intraday_last'
                        else 'unknown'
                    end as source
                from daily_options o
                full outer join daily_intraday i
                    on o.trade_date = i.trade_date
            )
            select trade_date, close_px, source
            from merged
            where trade_date <= cast(? as date)
              and close_px is not null
            order by trade_date
            """,
            [as_of_date],
        ).fetchall()

    series: List[Dict[str, Any]] = [
        {
            "trade_date": str(row[0]),
            "close_px": _safe_float(row[1]),
            "source": str(row[2] or ""),
        }
        for row in rows
        if row and row[0] is not None and _safe_float(row[1]) is not None
    ]
    if not series:
        return {
            "as_of_date": as_of_date,
            "trend_trade_date": None,
            "source": None,
            "close_px": None,
            "ret_5d_pct": None,
            "ret_10d_pct": None,
            "ret_20d_pct": None,
            "bucket_5d": "NA",
            "bucket_10d": "NA",
            "bucket_20d": "NA",
            "primary_side_bias": "NEUTRAL",
            "bias_confidence": "low",
            "ce_reopen_allowed": False,
            "pe_carry_bias_active": False,
            "note": "No NIFTY daily close series available before as-of date.",
        }

    idx = len(series) - 1
    current = dict(series[idx])

    def _ret(window: int) -> Optional[float]:
        left = idx - int(window)
        if left < 0:
            return None
        base = _safe_float(series[left]["close_px"])
        cur = _safe_float(current["close_px"])
        if base is None or cur is None or base <= 0.0:
            return None
        return ((cur / base) - 1.0) * 100.0

    ret_5d = _round_or_none(_ret(5))
    ret_10d = _round_or_none(_ret(10))
    ret_20d = _round_or_none(_ret(20))
    bucket_5d = _trend_bucket(ret_5d, 5)
    bucket_10d = _trend_bucket(ret_10d, 10)
    bucket_20d = _trend_bucket(ret_20d, 20)

    primary_side_bias = "NEUTRAL"
    bias_confidence = "low"
    if bucket_10d == "uptrend":
        primary_side_bias = "CE"
        bias_confidence = "high" if bucket_20d != "downtrend" else "medium"
    elif bucket_10d == "downtrend":
        primary_side_bias = "PE"
        bias_confidence = "high" if bucket_20d == "downtrend" else "medium"

    if primary_side_bias == "CE":
        note = "10d NIFTY uptrend is the main CE-favoring context; use it only as a guarded intraday CE conditioner."
    elif primary_side_bias == "PE":
        note = "10d NIFTY downtrend keeps PE carry bias active; CE stays rebound-only unless fresh divergence appears."
    else:
        note = "Trend context is mixed/flat; keep gap and quality logic ahead of side bias."

    return {
        "as_of_date": as_of_date,
        "trend_trade_date": str(current.get("trade_date") or ""),
        "source": current.get("source"),
        "close_px": _round_or_none(current.get("close_px"), 2),
        "ret_5d_pct": ret_5d,
        "ret_10d_pct": ret_10d,
        "ret_20d_pct": ret_20d,
        "bucket_5d": bucket_5d,
        "bucket_10d": bucket_10d,
        "bucket_20d": bucket_20d,
        "primary_side_bias": primary_side_bias,
        "bias_confidence": bias_confidence,
        "ce_reopen_allowed": bool(primary_side_bias == "CE"),
        "pe_carry_bias_active": bool(primary_side_bias == "PE"),
        "note": note,
    }


def _attach_trend_context(rows: List[Dict[str, Any]], trend_context: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for base in rows:
        row = dict(base)
        side = str(row.get("selected_side") or "")
        primary_side_bias = str(trend_context.get("primary_side_bias") or "NEUTRAL")
        row.update(
            {
                "nifty_trend_trade_date": trend_context.get("trend_trade_date"),
                "nifty_trend_source": trend_context.get("source"),
                "nifty_trend_close_px": trend_context.get("close_px"),
                "nifty_trend_5d_ret_pct": trend_context.get("ret_5d_pct"),
                "nifty_trend_10d_ret_pct": trend_context.get("ret_10d_pct"),
                "nifty_trend_20d_ret_pct": trend_context.get("ret_20d_pct"),
                "nifty_trend_5d_bucket": trend_context.get("bucket_5d"),
                "nifty_trend_10d_bucket": trend_context.get("bucket_10d"),
                "nifty_trend_20d_bucket": trend_context.get("bucket_20d"),
                "nifty_trend_primary_bias": primary_side_bias,
                "nifty_trend_bias_confidence": trend_context.get("bias_confidence"),
                "selected_side_matches_trend_bias": bool(primary_side_bias in {"CE", "PE"} and side == primary_side_bias),
                "selected_side_conflicts_trend_bias": bool(primary_side_bias in {"CE", "PE"} and side != primary_side_bias),
            }
        )
        out.append(row)
    return out


def _term_bucket(value: Optional[float], low_thr: Optional[float], high_thr: Optional[float]) -> str:
    x = _safe_float(value)
    low = _safe_float(low_thr)
    high = _safe_float(high_thr)
    if x is None or low is None or high is None:
        return "NA"
    if x >= high:
        return "high"
    if x <= low:
        return "low"
    return "mid"


def _load_next_expiry_context(symbols: Sequence[str], as_of_date: str) -> Dict[str, Any]:
    universe = sorted({str(sym or "").strip().upper() for sym in symbols if str(sym or "").strip()})
    if "NIFTY" not in universe:
        universe.insert(0, "NIFTY")
    if not DB_PATH.exists():
        return {
            "as_of_date": as_of_date,
            "latest_context_date": None,
            "symbols_covered": 0,
            "thresholds": {},
            "current_by_symbol": {},
            "note": "DuckDB not present; next-expiry context unavailable.",
        }

    with open_read_connection(DB_PATH, context="stock_regime_observer_v2._load_next_expiry_context") as con:
        base = _load_daily_option_rows(con, universe)

    if base.empty:
        return {
            "as_of_date": as_of_date,
            "latest_context_date": None,
            "symbols_covered": 0,
            "thresholds": {},
            "current_by_symbol": {},
            "note": "No paired front+next daily context available for requested symbols.",
        }

    base = _add_moneyness_bucket(base)
    agg = _aggregate_expiry_features(base)
    merged = _attach_forward_returns(agg)
    paired = _attach_front_next_context(merged)
    if paired.empty:
        return {
            "as_of_date": as_of_date,
            "latest_context_date": None,
            "symbols_covered": 0,
            "thresholds": {},
            "current_by_symbol": {},
            "note": "No paired front+next daily context survived after aggregation.",
        }

    paired = paired[paired["trade_date"].astype(str) <= str(as_of_date)].copy()
    if paired.empty:
        return {
            "as_of_date": as_of_date,
            "latest_context_date": None,
            "symbols_covered": 0,
            "thresholds": {},
            "current_by_symbol": {},
            "note": "No paired next-expiry context exists on or before the as-of date.",
        }

    paired = paired.sort_values(["symbol", "trade_date"]).reset_index(drop=True)

    nifty_hist = paired[paired["symbol"] == "NIFTY"].copy()
    stocks_after15 = paired[(paired["universe"] == "tracked_stock") & (paired["month_half"] == "AFTER_15")].copy()

    thresholds = {
        "nifty_next_front_total_vol_ratio": {
            "q25": _round_or_none(nifty_hist["next_front_total_vol_ratio"].quantile(0.25)) if not nifty_hist.empty else None,
            "q75": _round_or_none(nifty_hist["next_front_total_vol_ratio"].quantile(0.75)) if not nifty_hist.empty else None,
        },
        "stocks_after15_next_front_total_oi_ratio": {
            "q25": _round_or_none(stocks_after15["next_front_total_oi_ratio"].quantile(0.25)) if not stocks_after15.empty else None,
            "q75": _round_or_none(stocks_after15["next_front_total_oi_ratio"].quantile(0.75)) if not stocks_after15.empty else None,
        },
    }

    current_by_symbol: Dict[str, Dict[str, Any]] = {}
    for symbol, group in paired.groupby("symbol", sort=True):
        row = group.iloc[-1]
        current: Dict[str, Any] = {
            "symbol": str(symbol),
            "trade_date": str(row.get("trade_date") or ""),
            "universe": str(row.get("universe") or ""),
            "month_half": str(row.get("month_half") or ""),
            "front_dte_bucket": str(row.get("front_dte_bucket") or ""),
        }
        for key in NEXT_EXPIRY_FEATURE_KEYS:
            current[key] = _round_or_none(row.get(key))

        current["nifty_term_participation_bucket"] = _term_bucket(
            current.get("next_front_total_vol_ratio"),
            (thresholds.get("nifty_next_front_total_vol_ratio") or {}).get("q25"),
            (thresholds.get("nifty_next_front_total_vol_ratio") or {}).get("q75"),
        )
        current["stock_after15_carry_bucket"] = _term_bucket(
            current.get("next_front_total_oi_ratio"),
            (thresholds.get("stocks_after15_next_front_total_oi_ratio") or {}).get("q25"),
            (thresholds.get("stocks_after15_next_front_total_oi_ratio") or {}).get("q75"),
        )

        if current["symbol"] == "NIFTY":
            if current["nifty_term_participation_bucket"] == "high":
                current["term_context_note"] = "Next-expiry participation is elevated versus NIFTY front history; treat this as modest multi-day context support, not a trade switch."
            elif current["nifty_term_participation_bucket"] == "low":
                current["term_context_note"] = "Next-expiry participation is light versus NIFTY front history; do not read strong multi-day conviction from term structure."
            else:
                current["term_context_note"] = "NIFTY next-expiry participation is mid-range; keep trend and gap ahead of term structure."
        else:
            if current["month_half"] == "AFTER_15" and current["stock_after15_carry_bucket"] == "high":
                current["term_context_note"] = "After mid-month, next-expiry OI participation is elevated for this stock; use only as a weak carry confirmer."
            elif current["month_half"] == "AFTER_15" and current["stock_after15_carry_bucket"] == "low":
                current["term_context_note"] = "After mid-month, next-expiry OI participation is light for this stock; carry confirmation from term structure is weak."
            else:
                current["term_context_note"] = "Stock next-expiry totals remain weak pooled predictors; use only as secondary context."
        current_by_symbol[str(symbol)] = current

    latest_context_date = max(str(row.get("trade_date") or "") for row in current_by_symbol.values()) if current_by_symbol else None
    return {
        "as_of_date": as_of_date,
        "latest_context_date": latest_context_date,
        "symbols_covered": int(len(current_by_symbol)),
        "thresholds": thresholds,
        "current_by_symbol": current_by_symbol,
        "note": "Next-expiry structure is additive context only; strongest current trust is NIFTY, while pooled stock direction stays weak.",
    }


def _attach_next_expiry_context(rows: List[Dict[str, Any]], term_context: Dict[str, Any]) -> List[Dict[str, Any]]:
    current_by_symbol = term_context.get("current_by_symbol") or {}
    global_nifty = current_by_symbol.get("NIFTY") or {}
    out: List[Dict[str, Any]] = []
    for base in rows:
        row = dict(base)
        symbol_ctx = current_by_symbol.get(str(row.get("symbol") or "")) or {}
        row.update(
            {
                "next_expiry_trade_date": symbol_ctx.get("trade_date"),
                "next_expiry_month_half": symbol_ctx.get("month_half"),
                "next_expiry_front_dte_bucket": symbol_ctx.get("front_dte_bucket"),
                "next_expiry_total_vol_ratio": symbol_ctx.get("next_front_total_vol_ratio"),
                "next_expiry_total_oi_ratio": symbol_ctx.get("next_front_total_oi_ratio"),
                "next_expiry_pcr_oi": symbol_ctx.get("next_pcr_oi"),
                "next_expiry_atm_pcr_oi_shift": symbol_ctx.get("next_front_atm_pcr_oi_shift"),
                "next_expiry_oi_chg_bias": symbol_ctx.get("next_oi_chg_bias"),
                "next_expiry_stock_carry_bucket": symbol_ctx.get("stock_after15_carry_bucket"),
                "next_expiry_stock_note": symbol_ctx.get("term_context_note"),
                "nifty_next_expiry_trade_date": global_nifty.get("trade_date"),
                "nifty_next_expiry_total_vol_ratio": global_nifty.get("next_front_total_vol_ratio"),
                "nifty_next_expiry_pcr_oi": global_nifty.get("next_pcr_oi"),
                "nifty_next_expiry_atm_pcr_oi_shift": global_nifty.get("next_front_atm_pcr_oi_shift"),
                "nifty_next_expiry_oi_chg_bias": global_nifty.get("next_oi_chg_bias"),
                "nifty_next_expiry_participation_bucket": global_nifty.get("nifty_term_participation_bucket"),
                "nifty_next_expiry_note": global_nifty.get("term_context_note"),
            }
        )
        out.append(row)
    return out


def _trend_conditioned_classify(
    row: Dict[str, Any],
    refs: Dict[str, Optional[Dict[str, Any]]],
) -> Tuple[str, str, str, str]:
    classification, lane, confidence, note = _classify_row_v1(row, refs)

    side = str(row.get("selected_side") or "")
    stock_gap_regime = str(row.get("stock_gap_regime") or "")
    quality = bool(row.get("auto_quality_pass"))
    abs_steps = row.get("abs_steps_from_atm")
    step_ok = abs_steps is not None and float(abs_steps) <= 1.0
    trend_bias = str(row.get("nifty_trend_primary_bias") or "NEUTRAL")
    trend_confidence = str(row.get("nifty_trend_bias_confidence") or "low")
    stock_term_bucket = str(row.get("next_expiry_stock_carry_bucket") or "NA")
    month_half = str(row.get("next_expiry_month_half") or "")

    def _with_term_context(base_note: str) -> str:
        if month_half == "AFTER_15" and stock_term_bucket == "high":
            return _append_sentence(base_note, "After mid-month, next-expiry OI participation is also elevated; treat that only as a weak carry confirmer.")
        if month_half == "AFTER_15" and stock_term_bucket == "low":
            return _append_sentence(base_note, "After mid-month, next-expiry OI participation is still light, so term structure should not add carry conviction.")
        return base_note

    if trend_bias == "CE":
        if (
            side == "CE"
            and quality
            and step_ok
            and stock_gap_regime in {"gap_down", "flat_gap"}
            and classification in {"observe_only", "intraday_only"}
            and str(row.get("symbol") or "") not in AVOID_SYMBOLS
        ):
            return (
                "intraday_only",
                "trend_conditioned_ce_rebound",
                "medium" if stock_gap_regime == "gap_down" else "low",
                _with_term_context("10d NIFTY uptrend reopens a guarded CE intraday lane; keep it rebound-only, not carry."),
            )
        if side == "PE" and classification == "hold_watch_next_session":
            return (
                "same_day_carry_watch",
                "trend_conflicted_pe_carry",
                "medium",
                _with_term_context("10d NIFTY uptrend weakens flat-gap PE next-session carry; keep PE same-day only unless downside re-accelerates."),
            )
        return classification, lane, confidence, _with_term_context(note)

    if trend_bias == "PE":
        if side == "PE" and classification in {"hold_watch_next_session", "same_day_carry_watch"} and quality and step_ok:
            boosted = "high" if trend_confidence == "high" else confidence
            return (
                classification,
                lane,
                boosted,
                _with_term_context(_append_sentence(note, "NIFTY 10d/20d trend context also supports PE carry.")),
            )
        if side == "CE" and classification in {"intraday_only", "observe_only"}:
            return (
                classification,
                lane,
                "experimental" if classification == "intraday_only" else confidence,
                _with_term_context(_append_sentence(note, "NIFTY 10d/20d trend still conflicts with CE carry, so CE stays rebound-only.")),
            )

    return classification, lane, confidence, _with_term_context(note)


def _route_reason_v2(
    row: Dict[str, Any],
    *,
    classification: str,
    lane: str,
    note: str,
) -> Dict[str, Any]:
    route_reason = _route_reason_v1(row, classification=classification, lane=lane, note=note)
    code = str(route_reason.get("route_reason_code") or "")
    trigger = str(route_reason.get("route_trigger") or note)
    facts = list(route_reason.get("route_support_facts") or [])

    trend_bias = str(row.get("nifty_trend_primary_bias") or "NEUTRAL")
    trend_confidence = str(row.get("nifty_trend_bias_confidence") or "low")

    if lane == "trend_conditioned_ce_rebound":
        code = "trend10_up_ce_rebound"
        trigger = "10d NIFTY uptrend is active and reopens a guarded intraday CE rebound lane."
    elif lane == "trend_conflicted_pe_carry":
        code = "trend10_up_pe_hold_downgrade"
        trigger = "10d NIFTY uptrend is active, so PE hold logic is downgraded to same-day carry only."
    elif trend_bias == "PE" and str(row.get("selected_side") or "") == "PE" and classification in {"hold_watch_next_session", "same_day_carry_watch"}:
        code = f"{code}_trend_confirmed" if code else "trend10_down_pe_confirmed"
        trigger = _append_sentence(trigger, "NIFTY 10d/20d trend also supports PE carry.")
    elif trend_bias == "PE" and str(row.get("selected_side") or "") == "CE":
        code = f"{code}_trend_conflicted" if code else "trend10_down_ce_conflicted"
        trigger = _append_sentence(trigger, "NIFTY 10d/20d trend still conflicts with CE carry.")

    facts.append(f"nifty_trend_bias={trend_bias}({trend_confidence})")
    if row.get("nifty_trend_trade_date"):
        facts.append(f"nifty_trend_date={row.get('nifty_trend_trade_date')}")
    if row.get("nifty_trend_source"):
        facts.append(f"nifty_trend_source={row.get('nifty_trend_source')}")
    if row.get("nifty_trend_5d_ret_pct") is not None:
        facts.append(f"nifty_ret_5d={_format_pct(row.get('nifty_trend_5d_ret_pct'))} ({row.get('nifty_trend_5d_bucket')})")
    if row.get("nifty_trend_10d_ret_pct") is not None:
        facts.append(f"nifty_ret_10d={_format_pct(row.get('nifty_trend_10d_ret_pct'))} ({row.get('nifty_trend_10d_bucket')})")
    if row.get("nifty_trend_20d_ret_pct") is not None:
        facts.append(f"nifty_ret_20d={_format_pct(row.get('nifty_trend_20d_ret_pct'))} ({row.get('nifty_trend_20d_bucket')})")
    if row.get("nifty_next_expiry_trade_date"):
        facts.append(f"nifty_next_expiry_date={row.get('nifty_next_expiry_trade_date')}")
    if row.get("nifty_next_expiry_total_vol_ratio") is not None:
        facts.append(
            f"nifty_next_front_vol_ratio={_format_num(row.get('nifty_next_expiry_total_vol_ratio'))} "
            f"({row.get('nifty_next_expiry_participation_bucket')})"
        )
    if row.get("nifty_next_expiry_pcr_oi") is not None:
        facts.append(f"nifty_next_pcr_oi={_format_num(row.get('nifty_next_expiry_pcr_oi'))}")
    if row.get("next_expiry_trade_date"):
        facts.append(f"stock_next_expiry_date={row.get('next_expiry_trade_date')}")
    if row.get("next_expiry_total_oi_ratio") is not None:
        facts.append(
            f"stock_next_front_oi_ratio={_format_num(row.get('next_expiry_total_oi_ratio'))} "
            f"({row.get('next_expiry_stock_carry_bucket')})"
        )
    if row.get("next_expiry_month_half"):
        facts.append(f"next_expiry_month_half={row.get('next_expiry_month_half')}")

    return {
        "route_reason_code": code,
        "route_trigger": trigger,
        "route_support_facts": facts,
    }


def _desk_row(row: Dict[str, Any], refs: Dict[str, Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    classification, lane, confidence, note = _trend_conditioned_classify(row, refs)
    route_reason = _route_reason_v2(row, classification=classification, lane=lane, note=note)
    ref_key = {
        "index_gap_continuation": "nifty_gap_match_side_all",
        "flat_gap_carry": "flat_gap_carry_base",
        "stock_gap_stress_split": None,
        "trend_conditioned_ce_rebound": None,
        "trend_conflicted_pe_carry": "flat_gap_carry_base",
    }.get(lane)
    ref = refs.get(ref_key or "")
    return {
        "symbol": row.get("symbol"),
        "selected_side": row.get("selected_side"),
        "classification": classification,
        "lane": lane,
        "confidence": confidence,
        "note": note,
        "nifty_gap_regime": row.get("nifty_gap_regime"),
        "nifty_gap_pct": row.get("nifty_gap_pct"),
        "stock_gap_regime": row.get("stock_gap_regime"),
        "stock_gap_pct": row.get("stock_gap_pct"),
        "against_nifty": bool(row.get("against_nifty")),
        "auto_quality_pass": bool(row.get("auto_quality_pass")),
        "abs_steps_from_atm": row.get("abs_steps_from_atm"),
        "selection_confidence_pct": row.get("selection_confidence_pct"),
        "selected_raw_edge_change": row.get("selected_raw_edge_change"),
        "route_reason_code": route_reason["route_reason_code"],
        "route_trigger": route_reason["route_trigger"],
        "route_support_facts": route_reason["route_support_facts"],
        "trend_context": {
            "trend_trade_date": row.get("nifty_trend_trade_date"),
            "trend_source": row.get("nifty_trend_source"),
            "close_px": row.get("nifty_trend_close_px"),
            "ret_5d_pct": row.get("nifty_trend_5d_ret_pct"),
            "ret_10d_pct": row.get("nifty_trend_10d_ret_pct"),
            "ret_20d_pct": row.get("nifty_trend_20d_ret_pct"),
            "bucket_5d": row.get("nifty_trend_5d_bucket"),
            "bucket_10d": row.get("nifty_trend_10d_bucket"),
            "bucket_20d": row.get("nifty_trend_20d_bucket"),
            "primary_side_bias": row.get("nifty_trend_primary_bias"),
            "bias_confidence": row.get("nifty_trend_bias_confidence"),
            "selected_side_matches_trend_bias": bool(row.get("selected_side_matches_trend_bias")),
            "selected_side_conflicts_trend_bias": bool(row.get("selected_side_conflicts_trend_bias")),
        },
        "next_expiry_context": {
            "trade_date": row.get("next_expiry_trade_date"),
            "month_half": row.get("next_expiry_month_half"),
            "front_dte_bucket": row.get("next_expiry_front_dte_bucket"),
            "total_vol_ratio": row.get("next_expiry_total_vol_ratio"),
            "total_oi_ratio": row.get("next_expiry_total_oi_ratio"),
            "pcr_oi": row.get("next_expiry_pcr_oi"),
            "atm_pcr_oi_shift_vs_front": row.get("next_expiry_atm_pcr_oi_shift"),
            "oi_chg_bias": row.get("next_expiry_oi_chg_bias"),
            "stock_after15_carry_bucket": row.get("next_expiry_stock_carry_bucket"),
            "note": row.get("next_expiry_stock_note"),
        },
        "buyer_flow_proxies": {
            "daily_tick_buying_per_hit": row.get("buyer_flow_tick_buying_per_hit"),
            "daily_tick_hit_rate_pct": row.get("buyer_flow_tick_hit_rate_pct"),
            "daily_fresh_dhan_depth_share": row.get("buyer_flow_fresh_dhan_depth_share"),
            "daily_real_share_pct": row.get("buyer_flow_real_share_pct"),
            "daily_selected_side_buying_share_pct": row.get("buyer_flow_selected_side_buying_share_pct"),
            "daily_new_money_share_pct": row.get("buyer_flow_new_money_share_pct"),
            "daily_fallback_positive_rate_pct": row.get("buyer_flow_fallback_positive_rate_pct"),
            "snapshot_tick_volume_edge": row.get("selected_tick_volume_edge"),
            "snapshot_tick_oi_edge": row.get("selected_tick_oi_edge"),
            "snapshot_selected_buy_gap": row.get("selected_buy_gap"),
            "snapshot_selected_sell_gap": row.get("selected_sell_gap"),
            "snapshot_tick_flow_source": row.get("selected_tick_flow_source"),
            "snapshot_contract_source": row.get("selected_contract_source"),
            "snapshot_feed_quality_grade": row.get("selected_feed_quality_grade"),
            "snapshot_signal_refresh_age_sec": row.get("selected_signal_refresh_age_sec"),
            "snapshot_contract_reality_grade": row.get("selected_contract_reality_grade"),
            "snapshot_stock_pressure_weighted_spread_pct": row.get("selected_stock_pressure_weighted_spread_pct"),
        },
        "historical_reference": {
            "rows": (ref or {}).get("rows"),
            "hit_rate_1p5x_30m": (ref or {}).get("hit_rate_1p5x_30m"),
            "hit_rate_1p5x_post30_same_day": (ref or {}).get("hit_rate_1p5x_post30_same_day"),
            "hit_rate_1p5x_next_day_full": (ref or {}).get("hit_rate_1p5x_next_day_full"),
        } if ref else None,
    }


def _trend_operator_posture(trend_context: Dict[str, Any]) -> Dict[str, Any]:
    bias = str(trend_context.get("primary_side_bias") or "NEUTRAL")
    confidence = str(trend_context.get("bias_confidence") or "low")
    if bias == "CE":
        posture = "guarded_ce_intraday"
        action = "Allow guarded intraday CE rebound experiments when the selected row is near-ATM and quality-passed."
    elif bias == "PE":
        posture = "pe_carry_bias"
        action = "Keep PE as the default carry side while treating CE as rebound-only."
    else:
        posture = "neutral"
        action = "Keep gap and quality logic ahead of side bias until a cleaner 10d trend appears."
    return {
        "posture": posture,
        "primary_side_bias": bias,
        "confidence": confidence,
        "action": action,
        "note": trend_context.get("note"),
    }


def _next_expiry_operator_posture(term_context: Dict[str, Any]) -> Dict[str, Any]:
    current_by_symbol = term_context.get("current_by_symbol") or {}
    nifty = current_by_symbol.get("NIFTY") or {}
    bucket = str(nifty.get("nifty_term_participation_bucket") or "NA")
    if bucket == "high":
        posture = "nifty_term_supportive"
        action = "Use elevated next-expiry NIFTY participation as modest 3-5d context only; do not switch execution away from front expiry."
    elif bucket == "low":
        posture = "nifty_term_light"
        action = "Treat next-expiry term structure as weak for current NIFTY multi-day context."
    else:
        posture = "nifty_term_neutral"
        action = "Keep trend and gap ahead of next-expiry structure."
    return {
        "posture": posture,
        "nifty_participation_bucket": bucket,
        "nifty_trade_date": nifty.get("trade_date"),
        "action": action,
        "note": term_context.get("note"),
    }


def _open_hour_routes(trend_context: Dict[str, Any]) -> List[Dict[str, Any]]:
    routes: List[Dict[str, Any]] = [
        {
            "route": "index_gap_continuation",
            "trigger": f"NIFTY opening gap magnitude >= {STRONG_GAP_THRESHOLD_PCT:.2f}% and market side is clear.",
            "action": "Prefer stock PE continuation on the currently proven gap-down regime.",
            "primary_symbols": sorted(PRIMARY_INDEX_GAP_PE),
            "watch_symbols": sorted(WATCH_INDEX_GAP_PE),
            "notes": [
                "Use this first for same-day post-30m carry and next-session watchlist updates.",
                "Do not generalize gap-up symmetry until more real gap-up sessions are captured.",
            ],
        },
        {
            "route": "stock_gap_stress_split",
            "trigger": f"NIFTY is effectively flat (< {FLAT_GAP_THRESHOLD_PCT:.2f}%) but the stock itself gaps materially.",
            "action": "Split fast rebound CE scout from later PE carry scout; do not force one side.",
            "primary_symbols": ["SBIN", "HDFCBANK", "BHARTIARTL"],
            "watch_symbols": sorted(STRESS_REBOUND_GUARDED),
            "notes": [
                "Current best carry subset is stock gap-down + PE + against NIFTY allowed + ATM/1-step.",
                "A guarded CE branch is only allowed when trend context stops fighting it.",
            ],
        },
        {
            "route": "flat_gap_carry",
            "trigger": f"Both NIFTY and stock gaps stay inside the flat regime (< {FLAT_GAP_THRESHOLD_PCT:.2f}%).",
            "action": "Use the base PE carry cohort with quality pass and near-ATM preference.",
            "primary_symbols": sorted(BASE_FLAT_CARRY),
            "watch_symbols": [],
            "notes": [
                "Counter-index stock lanes are still allowed.",
                "Raw CE/PE edge helps only as a secondary overlay, not as the router.",
            ],
        },
    ]
    if trend_context.get("primary_side_bias") == "CE":
        routes.append(
            {
                "route": "trend_conditioned_ce_rebound",
                "trigger": "10d NIFTY trend is up and the selected CE row is quality-passed and near-ATM.",
                "action": "Allow guarded intraday CE rebound compare; do not promote CE carry from this alone.",
                "primary_symbols": ["SBIN"],
                "watch_symbols": ["AXISBANK", "HDFCBANK"],
                "notes": [
                    "This is the only place where trend can reopen CE beyond observe-only.",
                    "If PE was a hold candidate on flat-gap, downgrade it to same-day only while the 10d trend stays up.",
                ],
            }
        )
    return routes


def _change_backlog() -> List[Dict[str, str]]:
    return [
        {
            "change": "Promote NIFTY 5d/10d/20d trend tags into the UI analysis desk",
            "why": "The new observer v2 now conditions side posture on trend, but the operator surface still lacks those fields.",
        },
        {
            "change": "Extend the trend-conditioned split to post-2026-03-10 15m/live continuity",
            "why": "Current strongest CE trend proof is from DuckDB 1m history; live/15m continuity still needs its own validation.",
        },
        {
            "change": "Archive stable buyer-flow daily files for replay parity",
            "why": "Observer trend routing is more useful when historical buyer-flow context can be joined session by session.",
        },
        {
            "change": "Collect more bullish gap sessions before any CE promotion",
            "why": "Current local snapshot dates are all bearish or flat-to-down trend context, so CE promotion remains underpowered.",
        },
        {
            "change": "Separate next-day first-hour PE carry from full next-day carry",
            "why": "Trend-aware carry logic is promising, but the opening hour should be judged separately before any runtime wiring.",
        },
        {
            "change": "Promote next-expiry term-structure tags into the observer desk",
            "why": "Next-expiry totals are not strong enough for routing by themselves, but they do add modest NIFTY-first carry context.",
        },
    ]


def run_analysis(snapshot_paths: Sequence[Path], as_of_date: str) -> Dict[str, Any]:
    target_dates = _wanted_dates(snapshot_paths, [], "", "")
    if not target_dates:
        raise RuntimeError("No snapshot dates found.")
    if not as_of_date:
        as_of_date = max(target_dates)
    if as_of_date not in target_dates:
        raise RuntimeError(f"Requested as-of date {as_of_date} not found in snapshots.")

    minute_state, contract_paths = _build_snapshot_state(snapshot_paths, target_dates)
    next_day_map = _next_trading_day_map(target_dates)
    rows = _build_rows(minute_state, contract_paths, next_day_map)
    gap_context = _load_gap_context(target_dates, sorted({str(row.get("symbol") or "") for row in rows} | {INDEX_SYMBOL}))
    aug_rows, density_meta = _augment_rows(rows, gap_context)

    hist_rows = [row for row in aug_rows if str(row.get("session_date") or "") < as_of_date]
    latest_aug = _pick_asof_rows(aug_rows, as_of_date)

    buyer_flow_payload = _buyer_flow_daily_payload(as_of_date)
    buyer_flow_metrics = _derive_symbol_buyer_flow_metrics(buyer_flow_payload)
    latest_aug = _enrich_rows_with_snapshot_and_buyer_flow(latest_aug, minute_state, buyer_flow_metrics)

    trend_context = _load_nifty_trend_context(as_of_date)
    latest_aug = _attach_trend_context(latest_aug, trend_context)
    term_context = _load_next_expiry_context(sorted({str(row.get("symbol") or "") for row in latest_aug} | {"NIFTY"}), as_of_date)
    latest_aug = _attach_next_expiry_context(latest_aug, term_context)

    refs = _research_references(hist_rows)
    desk_rows = [_desk_row(row, refs) for row in latest_aug]

    hold_watch = [row for row in desk_rows if row["classification"] == "hold_watch_next_session"]
    same_day_carry = [row for row in desk_rows if row["classification"] == "same_day_carry_watch"]
    intraday_only = [row for row in desk_rows if row["classification"] == "intraday_only"]
    observe_only = [row for row in desk_rows if row["classification"] == "observe_only"]
    avoid = [row for row in desk_rows if row["classification"] == "avoid"]

    payload: Dict[str, Any] = {
        "generated_at": _now_ist().isoformat(),
        "snapshot_paths": [str(path.resolve()) for path in snapshot_paths if path.exists()],
        "as_of_date": as_of_date,
        "latest_snapshot_date": max(target_dates),
        "data_limits": {
            "latest_snapshot_ts": max(str(row.get("minute_bucket") or "") for row in aug_rows if row.get("session_date") == as_of_date),
            "latest_intraday_options_date": "2026-03-30",
            "latest_options_data_date": "2026-03-27",
            "note": "Desk is honest only as-of the latest captured local session; trend uses the latest NIFTY daily close available on or before the as-of date.",
        },
        "density_meta": density_meta,
        "trend_context": trend_context,
        "trend_operator_posture": _trend_operator_posture(trend_context),
        "next_expiry_context": term_context,
        "next_expiry_operator_posture": _next_expiry_operator_posture(term_context),
        "research_references": refs,
        "buyer_flow_daily_source": {
            "session_date": buyer_flow_payload.get("session_date"),
            "path": buyer_flow_payload.get("_resolved_path"),
            "symbols_covered": int(len(buyer_flow_metrics)),
            "matched_as_of_session": bool(buyer_flow_payload),
        },
        "desk": {
            "hold_watch_next_session": hold_watch,
            "same_day_carry_watch": same_day_carry,
            "intraday_only": intraday_only,
            "observe_only": observe_only,
            "avoid": avoid,
            "index_posture": INDEX_POSTURE,
        },
        "operator_guide": {
            "pre_open_checklist": _pre_open_checklist(hold_watch, same_day_carry),
            "open_hour_routes": _open_hour_routes(trend_context),
            "change_backlog": _change_backlog(),
        },
        "model_update_plan": {
            "base_model_retrain_now": False,
            "reason": "Current safest upgrade path is still observer/meta routing. Trend is now a conditioner, not a blind model-refresh trigger.",
            "next_safe_updates": [
                "Promote NIFTY trend tags into the UI analysis desk",
                "Promote next-expiry term-structure tags into the UI analysis desk",
                "Collect more bullish gap and trend-up sessions",
                "Extend this split to post-2026-03-10 15m/live continuity",
                "Only then evaluate any stock-side runtime meta layer",
            ],
        },
    }
    return payload


def _markdown(payload: Dict[str, Any]) -> str:
    desk = payload.get("desk") or {}
    trend_context = payload.get("trend_context") or {}
    trend_posture = payload.get("trend_operator_posture") or {}
    term_context = payload.get("next_expiry_context") or {}
    term_posture = payload.get("next_expiry_operator_posture") or {}
    buyer_flow_source = payload.get("buyer_flow_daily_source") or {}

    lines: List[str] = []
    lines.append("# Stock Regime Observer V2")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- As-of session: `{payload.get('as_of_date')}`")
    lines.append(f"- Latest captured snapshot date: `{payload.get('latest_snapshot_date')}`")
    lines.append(f"- Data note: `{((payload.get('data_limits') or {}).get('note'))}`")
    lines.append(
        f"- Buyer-flow source: `session={buyer_flow_source.get('session_date')}` "
        f"`matched_as_of_session={str(bool(buyer_flow_source.get('matched_as_of_session'))).lower()}` "
        f"`symbols={buyer_flow_source.get('symbols_covered')}`"
    )
    lines.append("")
    lines.append("## Trend Context")
    lines.append("")
    lines.append(
        f"- `trade_date={trend_context.get('trend_trade_date')}` `source={trend_context.get('source')}` "
        f"`close={trend_context.get('close_px')}`"
    )
    lines.append(
        f"- `5d={_format_pct(trend_context.get('ret_5d_pct')) or 'NA'} ({trend_context.get('bucket_5d')})` "
        f"`10d={_format_pct(trend_context.get('ret_10d_pct')) or 'NA'} ({trend_context.get('bucket_10d')})` "
        f"`20d={_format_pct(trend_context.get('ret_20d_pct')) or 'NA'} ({trend_context.get('bucket_20d')})`"
    )
    lines.append(
        f"- `primary_side_bias={trend_posture.get('primary_side_bias')}` "
        f"`confidence={trend_posture.get('confidence')}` "
        f"`posture={trend_posture.get('posture')}`"
    )
    lines.append(f"- note: `{trend_posture.get('note')}`")
    lines.append("")
    lines.append("## Next Expiry Context")
    lines.append("")
    lines.append(
        f"- `nifty_trade_date={term_posture.get('nifty_trade_date')}` "
        f"`nifty_participation_bucket={term_posture.get('nifty_participation_bucket')}` "
        f"`posture={term_posture.get('posture')}`"
    )
    lines.append(f"- note: `{term_posture.get('note')}`")
    thresholds = term_context.get("thresholds") or {}
    nifty_thr = thresholds.get("nifty_next_front_total_vol_ratio") or {}
    stock_thr = thresholds.get("stocks_after15_next_front_total_oi_ratio") or {}
    lines.append(
        f"- thresholds: `nifty_next_front_total_vol_ratio q25={_format_num(nifty_thr.get('q25')) or 'NA'} q75={_format_num(nifty_thr.get('q75')) or 'NA'}` "
        f"`stocks_after15_next_front_total_oi_ratio q25={_format_num(stock_thr.get('q25')) or 'NA'} q75={_format_num(stock_thr.get('q75')) or 'NA'}`"
    )
    lines.append("")
    lines.append("## Hold Watch")
    lines.append("")
    for row in desk.get("hold_watch_next_session") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(
            f"  gap=`stock {(_format_pct(row.get('stock_gap_pct')) or 'NA')} | nifty {(_format_pct(row.get('nifty_gap_pct')) or 'NA')}` "
            f"quality=`{str(bool(row.get('auto_quality_pass'))).lower()}` steps=`{row.get('abs_steps_from_atm')}` "
            f"trend_bias=`{(row.get('trend_context') or {}).get('primary_side_bias')}` "
            f"term_bucket=`{(row.get('next_expiry_context') or {}).get('stock_after15_carry_bucket')}`"
        )
    lines.append("")
    lines.append("## Same-Day Carry")
    lines.append("")
    for row in desk.get("same_day_carry_watch") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(
            f"  gap=`stock {(_format_pct(row.get('stock_gap_pct')) or 'NA')} | nifty {(_format_pct(row.get('nifty_gap_pct')) or 'NA')}` "
            f"quality=`{str(bool(row.get('auto_quality_pass'))).lower()}` steps=`{row.get('abs_steps_from_atm')}` "
            f"trend_bias=`{(row.get('trend_context') or {}).get('primary_side_bias')}` "
            f"term_bucket=`{(row.get('next_expiry_context') or {}).get('stock_after15_carry_bucket')}`"
        )
    lines.append("")
    lines.append("## Intraday Only")
    lines.append("")
    for row in desk.get("intraday_only") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
    lines.append("")
    lines.append("## Observe Only")
    lines.append("")
    for row in desk.get("observe_only") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(f"  trigger=`{row.get('route_trigger')}`")
    lines.append("")
    lines.append("## Avoid")
    lines.append("")
    for row in desk.get("avoid") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
    lines.append("")
    lines.append("## Route Facts")
    lines.append("")
    for bucket in ("hold_watch_next_session", "same_day_carry_watch", "intraday_only", "observe_only", "avoid"):
        for row in desk.get(bucket) or []:
            facts = ", ".join(f"`{fact}`" for fact in (row.get("route_support_facts") or []))
            lines.append(f"- `{row['symbol']} {row['selected_side']}`: {facts}")
    lines.append("")
    lines.append("## Index Posture")
    lines.append("")
    for symbol, row in (desk.get("index_posture") or {}).items():
        lines.append(f"- `{symbol}`: `{row.get('classification')}` - {row.get('note')}")
    lines.append("")
    lines.append("## Pre-Open Checklist")
    lines.append("")
    for row in (payload.get("operator_guide") or {}).get("pre_open_checklist") or []:
        lines.append(f"- `{row['status']}` `{row['check']}`: {row['note']}")
    lines.append("")
    lines.append("## Open-Hour Routing")
    lines.append("")
    for row in (payload.get("operator_guide") or {}).get("open_hour_routes") or []:
        primary = ", ".join(f"`{symbol}`" for symbol in row.get("primary_symbols") or []) or "`none`"
        watch = ", ".join(f"`{symbol}`" for symbol in row.get("watch_symbols") or []) or "`none`"
        lines.append(f"- `{row['route']}`: trigger=`{row['trigger']}` action=`{row['action']}` primary={primary} watch={watch}")
        for note in row.get("notes") or []:
            lines.append(f"  - {note}")
    lines.append("")
    lines.append("## Change Backlog")
    lines.append("")
    for row in (payload.get("operator_guide") or {}).get("change_backlog") or []:
        lines.append(f"- `{row['change']}`: {row['why']}")
    lines.append("")
    lines.append("## Model Update Plan")
    lines.append("")
    model_update = payload.get("model_update_plan") or {}
    lines.append(f"- `base_model_retrain_now = {str(model_update.get('base_model_retrain_now')).lower()}`")
    lines.append(f"- reason: `{model_update.get('reason')}`")
    for row in model_update.get("next_safe_updates") or []:
        lines.append(f"- next: `{row}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    args = _parse_args()
    snapshot_paths = _normalize_paths(args.snapshot_paths)
    payload = run_analysis(snapshot_paths, str(args.as_of_date or "").strip())

    stamp = _now_ist().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"stock_regime_observer_v2_{stamp}.json"
    md_path = LOGS_DIR / f"stock_regime_observer_v2_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "stock_regime_observer_v2_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
