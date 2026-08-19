#!/usr/bin/env python3
"""
Build an as-of-date stock regime observer desk.

This is intentionally observer-only:
- it does not change runtime
- it does not fit a new model
- it classifies the latest captured stock rows into:
  - next-session hold watch
  - same-day intraday only
  - observe / avoid

The desk uses fixed, research-backed regime rules rather than
optimizing on the current session.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from analyze_stock_gap_hit_density_regimes import (
    ARTIFACTS_DIR,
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
    _rollup,
    _selected_from_state,
    _wanted_dates,
)


PRIMARY_INDEX_GAP_PE = {"ICICIBANK", "SBIN"}
WATCH_INDEX_GAP_PE = {"BHARTIARTL", "BAJFINANCE"}
BASE_FLAT_CARRY = {"SBIN", "BHARTIARTL", "ICICIBANK", "HDFCBANK"}
STRESS_REBOUND_GUARDED = {"AXISBANK"}
GUARDED_SYMBOLS = {"KOTAKBANK"}
AVOID_SYMBOLS = {"RELIANCE"}
FLAT_GAP_THRESHOLD_PCT = 0.75
STRONG_GAP_THRESHOLD_PCT = 1.50
BUYER_FLOW_DAILY_LATEST_PATH = LOGS_DIR / "buyer_flow_daily_latest.json"
INDEX_POSTURE = {
    "NIFTY": {
        "classification": "intraday_only",
        "note": "Index research is strongest intraday, but current live gate family is still observer/paper only.",
    },
    "BANKNIFTY": {
        "classification": "avoid_hold",
        "note": "Current repo memory still treats BANKNIFTY contract/pair quality as too unstable for hold logic.",
    },
}


def _format_pct(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    return f"{float(value):.4f}%"


def _format_num(value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    return f"{float(value):.4f}"


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if out != out:
        return None
    return float(out)


def _ratio_pct(numerator: Optional[float], denominator: Optional[float]) -> Optional[float]:
    num = _safe_float(numerator)
    den = _safe_float(denominator)
    if num is None or den is None or den <= 0.0:
        return None
    return round((float(num) / float(den)) * 100.0, 4)


def _buyer_flow_daily_payload(as_of_date: str) -> Dict[str, Any]:
    archive_path = LOGS_DIR / f"buyer_flow_daily_{str(as_of_date).replace('-', '')}.json"
    candidates = [archive_path, BUYER_FLOW_DAILY_LATEST_PATH]
    for path in candidates:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        payload_date = str(payload.get("session_date") or "").strip()
        if payload_date == as_of_date:
            payload["_resolved_path"] = str(path.resolve())
            return payload
    return {}


def _derive_symbol_buyer_flow_metrics(payload: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for symbol, base in ((payload.get("symbols") or {}).items()):
        samples = _safe_float(base.get("samples")) or 0.0
        live_samples = _safe_float(base.get("live_samples")) or samples
        tick_positive = _safe_float(base.get("tick_positive_count")) or 0.0
        tick_buying_total = _safe_float(base.get("tick_buying_total")) or 0.0
        ce_buying_total = _safe_float(base.get("ce_tick_buying_total")) or 0.0
        pe_buying_total = _safe_float(base.get("pe_tick_buying_total")) or 0.0
        fresh_depth_rows = _safe_float(base.get("fresh_dhan_depth_rows")) or 0.0
        out[str(symbol)] = {
            **dict(base),
            "tick_buying_per_hit": round((tick_buying_total / tick_positive), 4) if tick_positive > 0.0 else None,
            "tick_hit_rate_pct": _ratio_pct(tick_positive, live_samples or samples),
            "fresh_dhan_depth_share": _ratio_pct(fresh_depth_rows, live_samples or samples),
            "real_share_pct": _ratio_pct(live_samples, samples),
            "ce_buying_share_pct": _ratio_pct(ce_buying_total, tick_buying_total),
            "pe_buying_share_pct": _ratio_pct(pe_buying_total, tick_buying_total),
            "new_money_share_pct": _ratio_pct(base.get("new_money_tick_buying_total"), tick_buying_total),
            "fallback_positive_rate_pct": _ratio_pct(base.get("fallback_positive_count"), live_samples or samples),
        }
    return out


def _enrich_rows_with_snapshot_and_buyer_flow(
    rows: List[Dict[str, Any]],
    minute_state: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]],
    buyer_flow_metrics: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    enriched: List[Dict[str, Any]] = []
    for base in rows:
        row = dict(base)
        key = (str(row.get("session_date") or ""), str(row.get("minute_bucket") or ""), str(row.get("symbol") or ""))
        state = minute_state.get(key) or {}
        chosen = _selected_from_state(state) or {}
        buyer_flow = buyer_flow_metrics.get(str(row.get("symbol") or ""), {})
        selected_side = str(row.get("selected_side") or "")
        selected_side_tick_buying_total = buyer_flow.get(
            "ce_tick_buying_total" if selected_side == "CE" else "pe_tick_buying_total"
        )

        row.update(
            {
                "selected_tick_volume_delta": _safe_float(chosen.get("tick_volume_delta")),
                "selected_tick_oi_delta": _safe_float(chosen.get("tick_oi_delta")),
                "selected_contract_total_buy_qty": _safe_float(chosen.get("contract_total_buy_qty")),
                "selected_contract_total_sell_qty": _safe_float(chosen.get("contract_total_sell_qty")),
                "selected_contract_depth_support_qty": _safe_float(chosen.get("contract_depth_support_qty")),
                "selected_tick_flow_source": chosen.get("tick_flow_source"),
                "selected_contract_source": chosen.get("contract_source"),
                "selected_feed_quality_grade": chosen.get("feed_quality_grade"),
                "selected_live_side_balance_issue": bool(chosen.get("live_side_balance_issue")),
                "selected_same_contract_refresh_count": chosen.get("same_contract_refresh_count"),
                "selected_signal_refresh_age_sec": _safe_float(chosen.get("signal_refresh_age_sec")),
                "selected_contract_reality_grade": chosen.get("contract_reality_grade"),
                "selected_stock_pressure_weighted_spread_pct": _safe_float(chosen.get("stock_pressure_weighted_spread_pct")),
                "buyer_flow_tick_buying_per_hit": buyer_flow.get("tick_buying_per_hit"),
                "buyer_flow_tick_hit_rate_pct": buyer_flow.get("tick_hit_rate_pct"),
                "buyer_flow_fresh_dhan_depth_share": buyer_flow.get("fresh_dhan_depth_share"),
                "buyer_flow_real_share_pct": buyer_flow.get("real_share_pct"),
                "buyer_flow_selected_side_buying_share_pct": _ratio_pct(selected_side_tick_buying_total, buyer_flow.get("tick_buying_total")),
                "buyer_flow_new_money_share_pct": buyer_flow.get("new_money_share_pct"),
                "buyer_flow_fallback_positive_rate_pct": buyer_flow.get("fallback_positive_rate_pct"),
                "buyer_flow_available": bool(buyer_flow),
            }
        )
        enriched.append(row)
    return enriched


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a stock regime observer desk.")
    parser.add_argument(
        "--snapshot-paths",
        default=",".join(str(p) for p in DEFAULT_SNAPSHOT_PATHS),
        help="Comma-separated snapshot JSONL paths.",
    )
    parser.add_argument("--as-of-date", default="", help="Optional as-of session date (YYYY-MM-DD). Defaults to latest captured date.")
    return parser.parse_args()


def _pick_asof_rows(rows: List[Dict[str, Any]], as_of_date: str) -> List[Dict[str, Any]]:
    by_symbol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row.get("session_date") or "") != as_of_date:
            continue
        symbol = str(row.get("symbol") or "")
        if not symbol or symbol == INDEX_SYMBOL:
            continue
        by_symbol[symbol].append(row)

    picked: List[Dict[str, Any]] = []
    for symbol in sorted(by_symbol):
        bucket = sorted(by_symbol[symbol], key=lambda row: str(row.get("minute_bucket") or ""))
        near_quality = [
            row for row in bucket
            if bool(row.get("auto_quality_pass"))
            and row.get("abs_steps_from_atm") is not None
            and float(row["abs_steps_from_atm"]) <= 1.0
        ]
        quality = [row for row in bucket if bool(row.get("auto_quality_pass"))]
        picked.append((near_quality or quality or bucket)[-1])
    return picked


def _roll(subset: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not subset:
        return None
    return _rollup(subset)


def _research_references(hist_rows: List[Dict[str, Any]]) -> Dict[str, Optional[Dict[str, Any]]]:
    return {
        "index_gap_down_pe_primary": _roll(
            [row for row in hist_rows if row.get("nifty_gap_regime") == "gap_down" and row.get("selected_side") == "PE" and row.get("symbol") in PRIMARY_INDEX_GAP_PE]
        ),
        "index_gap_down_pe_watch": _roll(
            [row for row in hist_rows if row.get("nifty_gap_regime") == "gap_down" and row.get("selected_side") == "PE" and row.get("symbol") in WATCH_INDEX_GAP_PE]
        ),
        "flat_gap_carry_base": _roll(
            [
                row for row in hist_rows
                if row.get("stock_gap_regime") == "flat_gap"
                and row.get("selected_side") == "PE"
                and row.get("symbol") in BASE_FLAT_CARRY
                and row.get("abs_steps_from_atm") is not None
                and float(row["abs_steps_from_atm"]) <= 1.0
            ]
        ),
        "nifty_gap_match_side_all": _roll(
            [row for row in hist_rows if bool(row.get("selected_side_matches_nifty_gap"))]
        ),
    }


def _classify_row(row: Dict[str, Any], refs: Dict[str, Optional[Dict[str, Any]]]) -> Tuple[str, str, str, str]:
    symbol = str(row.get("symbol") or "")
    side = str(row.get("selected_side") or "")
    stock_gap_regime = str(row.get("stock_gap_regime") or "")
    nifty_gap_regime = str(row.get("nifty_gap_regime") or "")
    abs_steps = row.get("abs_steps_from_atm")
    step_ok = abs_steps is not None and float(abs_steps) <= 1.0
    quality = bool(row.get("auto_quality_pass"))
    against_nifty = bool(row.get("against_nifty"))
    raw_gap_up = row.get("selected_raw_edge_change") is not None and float(row["selected_raw_edge_change"]) > 0.0

    if symbol in AVOID_SYMBOLS:
        return "avoid", "none", "low", "Symbol is structurally weak in current stock research."

    if symbol in GUARDED_SYMBOLS and not quality:
        return "observe_only", "none", "low", "Guarded symbol without current quality pass."

    if nifty_gap_regime == "gap_down":
        if side == "PE" and symbol in PRIMARY_INDEX_GAP_PE:
            return "hold_watch_next_session", "index_gap_continuation", "high", "Primary PE continuation cohort on NIFTY gap-down regime."
        if side == "PE" and symbol in WATCH_INDEX_GAP_PE:
            return "hold_watch_next_session", "index_gap_continuation", "medium", "Secondary PE carry/watch cohort on NIFTY gap-down regime."
        return "intraday_only", "index_gap_continuation", "low", "Gap-day side does not sit in the current continuation cohort."

    if stock_gap_regime == "gap_down" and nifty_gap_regime == "flat_gap":
        if side == "PE" and symbol in BASE_FLAT_CARRY and step_ok and quality:
            if against_nifty:
                return "same_day_carry_watch", "stock_gap_stress_split", "medium", "Gap-stress PE carry candidate with quality and counter-index support; same-day carry evidence exists, next-session hold proof is still limited."
            return "same_day_carry_watch", "stock_gap_stress_split", "low", "Gap-stress PE carry candidate; symbol-side carry evidence exists but index confirmation is weaker."
        if side == "CE" and symbol in STRESS_REBOUND_GUARDED and step_ok:
            return "intraday_only", "stock_gap_stress_split", "experimental", "Guarded CE rebound lane from the current stock-gap stress research."
        return "observe_only", "stock_gap_stress_split", "low", "Gap-stress day but this symbol-side is not in the first research cohort."

    if stock_gap_regime == "flat_gap":
        if side == "PE" and symbol in BASE_FLAT_CARRY and step_ok and (quality or raw_gap_up):
            return "hold_watch_next_session", "flat_gap_carry", "medium", "Base flat-gap carry cohort from the long-horizon stock research."
        return "intraday_only", "flat_gap_carry", "low", "Flat-gap day without the current carry conditions."

    return "observe_only", "none", "low", "No strong regime match from current fixed stock rules."


def _route_reason(
    row: Dict[str, Any],
    *,
    classification: str,
    lane: str,
    note: str,
) -> Dict[str, Any]:
    symbol = str(row.get("symbol") or "")
    side = str(row.get("selected_side") or "")
    stock_gap_pct = _format_pct(_safe_float(row.get("stock_gap_pct")))
    nifty_gap_pct = _format_pct(_safe_float(row.get("nifty_gap_pct")))
    quality = bool(row.get("auto_quality_pass"))
    steps = row.get("abs_steps_from_atm")
    against_nifty = bool(row.get("against_nifty"))
    code = "no_regime_match"
    trigger = note
    facts: List[str] = []

    if classification == "avoid":
        code = "avoid_symbol_weak"
        trigger = f"{symbol} remains structurally weak in the current stock research."
    elif lane == "index_gap_continuation" and classification == "hold_watch_next_session":
        code = "index_gap_primary_pe" if symbol in PRIMARY_INDEX_GAP_PE else "index_gap_watch_pe"
        trigger = "Large NIFTY gap regime with PE continuation cohort support."
    elif lane == "index_gap_continuation":
        code = "index_gap_noncohort"
        trigger = "Large NIFTY gap regime is active, but this symbol-side is outside the current continuation cohort."
    elif lane == "stock_gap_stress_split" and classification == "same_day_carry_watch":
        code = "stress_pe_counterindex_carry" if against_nifty else "stress_pe_carry"
        trigger = "Flat-index stock-gap stress day with PE carry setup."
    elif lane == "stock_gap_stress_split" and side == "CE":
        code = "stress_ce_guarded_rebound"
        trigger = "Flat-index stock-gap stress day with guarded CE rebound setup."
    elif lane == "stock_gap_stress_split":
        code = "stress_noncohort"
        trigger = "Stock-gap stress is active, but this symbol-side is not promoted beyond observe-only."
    elif lane == "flat_gap_carry" and classification == "hold_watch_next_session":
        code = "flat_gap_base_pe_carry"
        trigger = "Flat-gap base carry lane with PE and near-ATM support."
    elif lane == "flat_gap_carry":
        code = "flat_gap_noncarry"
        trigger = "Flat-gap regime without enough carry support for promotion."
    elif classification == "observe_only" and not quality:
        code = "observe_quality_missing"
        trigger = "Current selected row does not meet the quality bar for action."

    if nifty_gap_pct is not None:
        facts.append(f"NIFTY gap={nifty_gap_pct} ({row.get('nifty_gap_regime')})")
    if stock_gap_pct is not None:
        facts.append(f"stock gap={stock_gap_pct} ({row.get('stock_gap_regime')})")
    facts.append(f"quality={'pass' if quality else 'fail'}")
    if steps is not None:
        facts.append(f"steps_from_atm={steps}")
    facts.append(f"against_nifty={str(against_nifty).lower()}")
    if row.get("buyer_flow_tick_hit_rate_pct") is not None:
        facts.append(f"tick_hit_rate_pct={_format_pct(row.get('buyer_flow_tick_hit_rate_pct'))}")
    if row.get("buyer_flow_selected_side_buying_share_pct") is not None:
        facts.append(f"selected_side_buying_share_pct={_format_pct(row.get('buyer_flow_selected_side_buying_share_pct'))}")
    if row.get("selected_tick_volume_edge") is not None:
        facts.append(f"pair_tick_volume_edge={_format_num(row.get('selected_tick_volume_edge'))}")
    if row.get("selected_buy_gap") is not None:
        facts.append(f"pair_buy_gap={_format_num(row.get('selected_buy_gap'))}")
    if row.get("selected_tick_flow_source"):
        facts.append(f"tick_source={row.get('selected_tick_flow_source')}")

    return {
        "route_reason_code": code,
        "route_trigger": trigger,
        "route_support_facts": facts,
    }


def _desk_row(row: Dict[str, Any], refs: Dict[str, Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    classification, lane, confidence, note = _classify_row(row, refs)
    route_reason = _route_reason(row, classification=classification, lane=lane, note=note)
    ref = refs.get(
        {
            "index_gap_continuation": "nifty_gap_match_side_all",
            "flat_gap_carry": "flat_gap_carry_base",
            "stock_gap_stress_split": None,
        }.get(lane) or "",
    )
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


def _pre_open_checklist(hold_watch: List[Dict[str, Any]], same_day: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = [
        {
            "status": "pass" if hold_watch else "watch",
            "check": "Next-session hold lane is narrow and explicit",
            "note": "Only the listed hold-watch names should survive into the next session plan.",
        },
        {
            "status": "pass" if (hold_watch or same_day) else "watch",
            "check": "Only quality-passed near-ATM names are actionable",
            "note": "Reject fresh opens if the selected row loses auto-quality pass or drifts beyond 1 ATM step.",
        },
        {
            "status": "block",
            "check": "Do not treat 09:00-09:15 as option execution time",
            "note": "NSE derivatives pre-open is not an option fill window; allow queued intent, not option fills, before 09:15.",
        },
        {
            "status": "pass",
            "check": "Index posture remains conservative",
            "note": "Keep NIFTY intraday-only and BANKNIFTY avoid-hold until observer evidence improves.",
        },
    ]
    return checks


def _open_hour_routes() -> List[Dict[str, Any]]:
    return [
        {
            "route": "index_gap_continuation",
            "trigger": f"NIFTY opening gap magnitude >= {STRONG_GAP_THRESHOLD_PCT:.2f}% and market side is clear.",
            "action": "Prefer stock PE continuation on current proven gap-down regime.",
            "primary_symbols": ["ICICIBANK", "SBIN"],
            "watch_symbols": ["BHARTIARTL", "BAJFINANCE"],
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
            "watch_symbols": ["AXISBANK"],
            "notes": [
                "Current best carry subset is stock gap-down + PE + against NIFTY allowed + ATM/1-step.",
                "AXISBANK CE stays guarded as a rebound-only observer branch.",
            ],
        },
        {
            "route": "flat_gap_carry",
            "trigger": f"Both NIFTY and stock gaps stay inside the flat regime (< {FLAT_GAP_THRESHOLD_PCT:.2f}%).",
            "action": "Use the base PE carry cohort with quality pass and near-ATM preference.",
            "primary_symbols": ["BHARTIARTL", "SBIN", "ICICIBANK", "HDFCBANK"],
            "watch_symbols": [],
            "notes": [
                "Counter-index stock lanes are still allowed.",
                "Raw CE/PE edge helps only as a secondary overlay, not as the router.",
            ],
        },
    ]


def _change_backlog() -> List[Dict[str, str]]:
    return [
        {
            "change": "Persist archive-backed buyer-flow daily metrics for historical observer replays",
            "why": "Current observer can join exact symbol-level buyer-flow metrics for the as-of session, but older replay sessions still need stable archived daily flow files.",
        },
        {
            "change": "Persist next-day first-hour outcomes separately",
            "why": "Current carry evidence is strong beyond 30m, but next-day first-hour needs its own acceptance lane before any model promotion.",
        },
        {
            "change": "Promote route reasons into the UI analysis desk",
            "why": "The CLI/report now shows why a symbol landed in a lane; the panel should expose the same operator context.",
        },
        {
            "change": "Collect more real NIFTY gap-up sessions",
            "why": "Current strong index-gap proof is mostly from gap-down; CE symmetry is not evidenced enough.",
        },
        {
            "change": "Add per-symbol rebound vs carry cohort tags",
            "why": "Symbols like AXISBANK and HDFCBANK do not behave the same on stock-gap stress days.",
        },
    ]


def run_analysis(snapshot_paths: List[Path], as_of_date: str) -> Dict[str, Any]:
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
            "note": "Desk is honest only as-of the latest captured local session, not a missing future session.",
        },
        "density_meta": density_meta,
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
            "open_hour_routes": _open_hour_routes(),
            "change_backlog": _change_backlog(),
        },
        "model_update_plan": {
            "base_model_retrain_now": False,
            "reason": "Current best upgrade path is observer/meta routing, not a blind base-model refresh.",
            "next_safe_updates": [
                "Persist archive-backed buyer_flow_daily files for historical replay parity",
                "Promote route reasons into the UI analysis desk",
                "Collect more NIFTY gap-up and stock-gap-stress sessions",
                "Only then evaluate a stock-side regime meta layer",
            ],
        },
    }
    return payload


def _markdown(payload: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Stock Regime Observer V1")
    lines.append("")
    lines.append(f"- Generated: `{payload.get('generated_at')}`")
    lines.append(f"- As-of session: `{payload.get('as_of_date')}`")
    lines.append(f"- Latest captured snapshot date: `{payload.get('latest_snapshot_date')}`")
    lines.append(f"- Data note: `{((payload.get('data_limits') or {}).get('note'))}`")
    buyer_flow_source = payload.get("buyer_flow_daily_source") or {}
    lines.append(
        f"- Buyer-flow source: `session={buyer_flow_source.get('session_date')}` "
        f"`matched_as_of_session={str(bool(buyer_flow_source.get('matched_as_of_session'))).lower()}` "
        f"`symbols={buyer_flow_source.get('symbols_covered')}`"
    )
    lines.append("")
    lines.append("## Hold Watch")
    lines.append("")
    for row in (payload.get("desk") or {}).get("hold_watch_next_session") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(
            f"  gap=`stock {(_format_pct(row.get('stock_gap_pct')) or 'NA')} | nifty {(_format_pct(row.get('nifty_gap_pct')) or 'NA')}` "
            f"quality=`{str(bool(row.get('auto_quality_pass'))).lower()}` steps=`{row.get('abs_steps_from_atm')}`"
        )
        lines.append(
            f"  buyer_flow=`tick_hit_rate {(_format_pct((row.get('buyer_flow_proxies') or {}).get('daily_tick_hit_rate_pct')) or 'NA')} | "
            f"tick_buying_per_hit {(_format_num((row.get('buyer_flow_proxies') or {}).get('daily_tick_buying_per_hit')) or 'NA')} | "
            f"fresh_depth_share {(_format_pct((row.get('buyer_flow_proxies') or {}).get('daily_fresh_dhan_depth_share')) or 'NA')} | "
            f"selected_side_buying_share {(_format_pct((row.get('buyer_flow_proxies') or {}).get('daily_selected_side_buying_share_pct')) or 'NA')}`"
        )
    lines.append("")
    lines.append("## Same-Day Carry")
    lines.append("")
    for row in (payload.get("desk") or {}).get("same_day_carry_watch") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(
            f"  trigger=`{row.get('route_trigger')}`"
        )
        lines.append(
            f"  buyer_flow=`tick_hit_rate {(_format_pct((row.get('buyer_flow_proxies') or {}).get('daily_tick_hit_rate_pct')) or 'NA')} | "
            f"tick_buying_per_hit {(_format_num((row.get('buyer_flow_proxies') or {}).get('daily_tick_buying_per_hit')) or 'NA')} | "
            f"pair_tick_volume_edge {(_format_num((row.get('buyer_flow_proxies') or {}).get('snapshot_tick_volume_edge')) or 'NA')} | "
            f"pair_buy_gap {(_format_num((row.get('buyer_flow_proxies') or {}).get('snapshot_selected_buy_gap')) or 'NA')}`"
        )
    lines.append("")
    lines.append("## Intraday Only")
    lines.append("")
    for row in (payload.get("desk") or {}).get("intraday_only") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
    lines.append("")
    lines.append("## Observe Only")
    lines.append("")
    for row in (payload.get("desk") or {}).get("observe_only") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: lane=`{row['lane']}` confidence=`{row['confidence']}` route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
        lines.append(
            f"  trigger=`{row.get('route_trigger')}`"
        )
    lines.append("")
    lines.append("## Avoid")
    lines.append("")
    for row in (payload.get("desk") or {}).get("avoid") or []:
        lines.append(f"- `{row['symbol']} {row['selected_side']}`: route_reason=`{row['route_reason_code']}` note=`{row['note']}`")
    lines.append("")
    lines.append("## Route Facts")
    lines.append("")
    for bucket in ("hold_watch_next_session", "same_day_carry_watch", "intraday_only", "observe_only", "avoid"):
        for row in (payload.get("desk") or {}).get(bucket) or []:
            facts = ", ".join(f"`{fact}`" for fact in (row.get("route_support_facts") or []))
            lines.append(f"- `{row['symbol']} {row['selected_side']}`: {facts}")
    lines.append("")
    lines.append("## Index Posture")
    lines.append("")
    for symbol, row in ((payload.get("desk") or {}).get("index_posture") or {}).items():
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
    json_path = LOGS_DIR / f"stock_regime_observer_v1_{stamp}.json"
    md_path = LOGS_DIR / f"stock_regime_observer_v1_{stamp}.md"
    latest_json = ARTIFACTS_DIR / "stock_regime_observer_v1_latest.json"

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")
    latest_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps({"json": str(json_path), "md": str(md_path), "latest_json": str(latest_json)}, indent=2))


if __name__ == "__main__":
    main()
