#!/usr/bin/env python3
"""
Research-only dump replay for the deployed live index model.

Purpose:
- isolate actual live selected index rows from archived market dumps
- compare current live behavior vs side-router counterfactual policies
- report option-buyer outcomes on modern windows using contract truth

No runtime, manifest, or live config changes are made here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import analyze_shadow_ultra_past_compare as past_compare
import sandbox_cepe_specialist_dump_router_compare as dump_compare
from analyze_session_normal_shadow_performance import (
    ContractEvent,
    INDEX_SYMBOLS,
    _floor_15m,
    _in_session,
    _load_contract_maps_with_fallback,
    _parse_ist_dt,
    _safe_float,
)
from side_buyer_eval_utils import jsonify, roundish


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
ARTIFACT_DIR = ROOT / "artifacts" / "research"
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
SHADOW_DB_PATH = ROOT / "data" / "shadow_db_runtime" / "nifty_options_master.shadow.duckdb"

MODERN_START_DATE = "2026-03-17"
LATE_START_DATE = "2026-03-23"
LATEST_SESSION_COUNT = 5


def _now_iso() -> str:
    return datetime.now().isoformat()


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _median(values: Sequence[Any]) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not nums:
        return None
    return float(nums[len(nums) // 2])


def _quantile(values: Sequence[Any], q: float) -> Optional[float]:
    nums = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not nums:
        return None
    if len(nums) == 1:
        return float(nums[0])
    pos = max(0.0, min(float(len(nums) - 1), float(q) * float(len(nums) - 1)))
    lo = int(pos)
    hi = min(lo + 1, len(nums) - 1)
    frac = float(pos - lo)
    return float(nums[lo] * (1.0 - frac) + nums[hi] * frac)


def _record_key(
    symbol: str,
    option_type: str,
    strike: float,
    expiry_date: str,
    entry_dt: datetime,
) -> Tuple[str, str, float, str, datetime]:
    return (
        str(symbol).upper().strip(),
        str(option_type).upper().strip(),
        float(strike),
        str(expiry_date).strip(),
        _floor_15m(entry_dt),
    )


@dataclass(frozen=True)
class HybridPolicy:
    name: str
    delta_pts: float = 0.0
    min_ce_conf_pct: Optional[float] = None


POLICIES: List[HybridPolicy] = [
    HybridPolicy(name="argmax_side_thresholds"),
    HybridPolicy(name="ce_priority_thresholds"),
    HybridPolicy(name="ce_dual_pass_rescue"),
    HybridPolicy(name="ce_dual_pass_rescue_floor90", min_ce_conf_pct=90.0),
    HybridPolicy(name="ce_dual_pass_rescue_floor95", min_ce_conf_pct=95.0),
    HybridPolicy(name="ce_dual_pass_rescue_delta5", delta_pts=5.0),
    HybridPolicy(name="ce_dual_pass_rescue_delta10", delta_pts=10.0),
    HybridPolicy(name="ce_dual_pass_rescue_floor90_delta5", delta_pts=5.0, min_ce_conf_pct=90.0),
]


def _evaluate_event_rich(
    contract_map: Dict[Tuple[str, str, str, float], List[Tuple[datetime, float, float, float]]],
    event: ContractEvent,
) -> Optional[Dict[str, Any]]:
    pts = contract_map.get((event.symbol, event.option_type, event.expiry_date, event.strike))
    if not pts or event.entry_price <= 0:
        return None
    entry_naive = event.entry_dt.replace(tzinfo=None)
    future = [pt for pt in pts if pt[0] >= entry_naive]
    if not future:
        return None

    target_15 = float(event.entry_price) * 1.5
    target_20 = float(event.entry_price) * 2.0
    hit_15 = next((pt[0] for pt in future if float(pt[1]) >= target_15), None)
    hit_20 = next((pt[0] for pt in future if float(pt[1]) >= target_20), None)

    lows_until_15 = [float(pt[2]) for pt in future if hit_15 is None or pt[0] <= hit_15]
    lows_until_20 = [float(pt[2]) for pt in future if hit_20 is None or pt[0] <= hit_20]
    min_low_until_15 = min(lows_until_15) if lows_until_15 else None
    min_low_until_20 = min(lows_until_20) if lows_until_20 else None
    max_high = max(float(pt[1]) for pt in future)
    last_close = float(future[-1][3])

    return {
        "symbol": event.symbol,
        "option_type": event.option_type,
        "expiry_date": event.expiry_date,
        "strike": float(event.strike),
        "entry_dt": event.entry_dt.isoformat(),
        "entry_price": float(event.entry_price),
        "confidence_pct": float(event.confidence_pct),
        "is_allowed": bool(event.is_allowed),
        "hit_1p5x": bool(hit_15),
        "hit_2p0x": bool(hit_20),
        "hit_1p5x_at": hit_15.isoformat(sep=" ") if hit_15 else None,
        "hit_2p0x_at": hit_20.isoformat(sep=" ") if hit_20 else None,
        "minutes_to_1p5x": roundish((hit_15 - entry_naive).total_seconds() / 60.0) if hit_15 else None,
        "minutes_to_2p0x": roundish((hit_20 - entry_naive).total_seconds() / 60.0) if hit_20 else None,
        "max_ret_pct": roundish((max_high / float(event.entry_price) - 1.0) * 100.0),
        "close_ret_pct": roundish((last_close / float(event.entry_price) - 1.0) * 100.0),
        "mae_pct": roundish((min(float(pt[2]) for pt in future) / float(event.entry_price) - 1.0) * 100.0),
        "mae_before_1p5x_pct": roundish((min_low_until_15 / float(event.entry_price) - 1.0) * 100.0)
        if min_low_until_15 is not None
        else None,
        "mae_before_2p0x_pct": roundish((min_low_until_20 / float(event.entry_price) - 1.0) * 100.0)
        if min_low_until_20 is not None
        else None,
    }


def _evaluate_model_events_rich(
    contract_map: Dict[Tuple[str, str, str, float], List[Tuple[datetime, float, float, float]]],
    events: Iterable[ContractEvent],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for event in events:
        row = _evaluate_event_rich(contract_map, event)
        if row is not None:
            out.append(row)
    return out


def _scan_index_dump_rows(
    files: Iterable[Path],
    session_date: str,
) -> Tuple[
    Dict[Any, ContractEvent],
    Dict[Any, Dict[str, Any]],
    Dict[Any, ContractEvent],
    Dict[Any, Dict[str, Any]],
]:
    actual_events: Dict[Any, ContractEvent] = {}
    actual_meta: Dict[Any, Dict[str, Any]] = {}
    router_events: Dict[Any, ContractEvent] = {}
    router_meta: Dict[Any, Dict[str, Any]] = {}
    for path in files:
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if not isinstance(row, dict):
                    continue
                dt = _parse_ist_dt(row.get("ts_iso"))
                if not _in_session(dt, session_date):
                    continue
                symbol = str(row.get("symbol") or "").upper().strip()
                if symbol not in INDEX_SYMBOLS:
                    continue
                option_type = str(row.get("option_type") or row.get("side") or "").upper().strip()
                if option_type not in {"CE", "PE"}:
                    continue
                expiry_date = str(row.get("expiry_date") or "").strip()
                strike = _safe_float(row.get("strike"))
                price = _safe_float(row.get("contract_ltp") or row.get("current_price"))
                final_conf = _safe_float(row.get("confidence_pct"))
                router_conf = _safe_float(row.get("selection_confidence_pct"))
                if router_conf is None:
                    router_conf = final_conf
                if not expiry_date or strike is None or price is None or price <= 0:
                    continue
                dedupe_key = (symbol, option_type, float(strike), expiry_date, _floor_15m(dt))
                if router_conf is not None and dedupe_key not in router_events:
                    router_events[dedupe_key] = ContractEvent(
                        symbol=symbol,
                        option_type=option_type,
                        expiry_date=expiry_date,
                        strike=float(strike),
                        entry_dt=dt,
                        entry_price=float(price),
                        confidence_pct=float(router_conf),
                        is_allowed=bool(row.get("is_allowed", False)),
                    )
                    router_meta[dedupe_key] = {
                        "router_confidence_pct": float(router_conf),
                        "final_confidence_pct": float(final_conf) if final_conf is not None else None,
                        "selection_status": row.get("selection_status"),
                        "selected_side": row.get("selected_side"),
                        "trade": row.get("trade"),
                        "is_allowed": bool(row.get("is_allowed", False)),
                        "ts_iso": row.get("ts_iso"),
                    }

                selected_side = str(row.get("selected_side") or "").upper().strip()
                if final_conf is None or selected_side not in {"CE", "PE"} or option_type != selected_side:
                    continue
                if dedupe_key in actual_events:
                    continue
                actual_events[dedupe_key] = ContractEvent(
                    symbol=symbol,
                    option_type=option_type,
                    expiry_date=expiry_date,
                    strike=float(strike),
                    entry_dt=dt,
                    entry_price=float(price),
                    confidence_pct=float(final_conf),
                    is_allowed=bool(row.get("is_allowed", False)),
                )
                actual_meta[dedupe_key] = {
                    "selection_confidence_pct": router_conf,
                    "selected_prob_pct": _safe_float(row.get("selected_prob_pct")),
                    "selected_side": selected_side,
                    "selection_status": row.get("selection_status"),
                    "switch_reason": row.get("switch_reason"),
                    "trade": row.get("trade"),
                    "block_reason": row.get("block_reason"),
                    "entry_block_reason": row.get("entry_block_reason"),
                    "signal_age_sec": _safe_float(row.get("signal_age_sec")),
                    "signal_refresh_age_sec": _safe_float(row.get("signal_refresh_age_sec")),
                    "signal_origin_age_sec": _safe_float(row.get("signal_origin_age_sec")),
                    "signal_anchor_age_sec": _safe_float(row.get("signal_anchor_age_sec")),
                    "feed_quality_grade": row.get("feed_quality_grade"),
                    "auto_quality_pass": row.get("auto_quality_pass"),
                    "contract_reality_grade": row.get("contract_reality_grade"),
                    "contract_mark_mode": row.get("contract_mark_mode"),
                    "contract_wide_spread": row.get("contract_wide_spread"),
                    "contract_thin_depth": row.get("contract_thin_depth"),
                    "contract_source": row.get("contract_source"),
                    "underlying_source": row.get("underlying_source"),
                    "moneyness_label": row.get("moneyness_label"),
                    "same_contract_refresh_count": row.get("same_contract_refresh_count"),
                    "contract_backfill_pending": row.get("contract_backfill_pending"),
                    "contract_buyer_cost_tone": row.get("contract_buyer_cost_tone"),
                    "ts_iso": row.get("ts_iso"),
                }
    return actual_events, actual_meta, router_events, router_meta


def _records_with_actual_meta(
    records: List[Dict[str, Any]],
    meta: Dict[Any, Dict[str, Any]],
    *,
    session_date: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in records:
        entry_dt = _parse_ist_dt(row.get("entry_dt"))
        strike = _safe_float(row.get("strike"))
        if entry_dt is None or strike is None:
            continue
        key = _record_key(
            str(row.get("symbol") or ""),
            str(row.get("option_type") or ""),
            float(strike),
            str(row.get("expiry_date") or ""),
            entry_dt,
        )
        extra = meta.get(key) or {}
        item = dict(row)
        item["session_date"] = session_date
        item["selection_confidence_pct"] = extra.get("selection_confidence_pct")
        item["selected_prob_pct"] = extra.get("selected_prob_pct")
        item["selected_side"] = extra.get("selected_side")
        item["selection_status"] = extra.get("selection_status")
        item["switch_reason"] = extra.get("switch_reason")
        item["trade"] = extra.get("trade")
        item["block_reason"] = extra.get("block_reason")
        item["entry_block_reason"] = extra.get("entry_block_reason")
        item["signal_age_sec"] = extra.get("signal_age_sec")
        item["signal_refresh_age_sec"] = extra.get("signal_refresh_age_sec")
        item["signal_origin_age_sec"] = extra.get("signal_origin_age_sec")
        item["signal_anchor_age_sec"] = extra.get("signal_anchor_age_sec")
        item["feed_quality_grade"] = extra.get("feed_quality_grade")
        item["auto_quality_pass"] = extra.get("auto_quality_pass")
        item["contract_reality_grade"] = extra.get("contract_reality_grade")
        item["contract_mark_mode"] = extra.get("contract_mark_mode")
        item["contract_wide_spread"] = extra.get("contract_wide_spread")
        item["contract_thin_depth"] = extra.get("contract_thin_depth")
        item["contract_source"] = extra.get("contract_source")
        item["underlying_source"] = extra.get("underlying_source")
        item["moneyness_label"] = extra.get("moneyness_label")
        item["same_contract_refresh_count"] = extra.get("same_contract_refresh_count")
        item["contract_backfill_pending"] = extra.get("contract_backfill_pending")
        item["contract_buyer_cost_tone"] = extra.get("contract_buyer_cost_tone")
        item["ts_iso"] = extra.get("ts_iso")
        item["time_bucket"] = past_compare._time_bucket_label(entry_dt)
        out.append(item)
    return out


def _records_with_router_meta_and_session(
    records: List[Dict[str, Any]],
    meta: Dict[Any, Dict[str, Any]],
    *,
    session_date: str,
) -> List[Dict[str, Any]]:
    base = dump_compare._records_with_router_meta(records, meta)
    out: List[Dict[str, Any]] = []
    for row in past_compare._dump_records_with_time(base):
        item = dict(row)
        item["session_date"] = session_date
        out.append(item)
    return out


def _metric_block(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, name in (
        ("minutes_to_1p5x", "median_minutes_to_1p5x"),
        ("minutes_to_2p0x", "median_minutes_to_2p0x"),
        ("mae_before_1p5x_pct", "mae_before_1p5x_median_pct"),
        ("mae_before_2p0x_pct", "mae_before_2p0x_median_pct"),
        ("max_ret_pct", "median_max_ret_pct"),
        ("close_ret_pct", "median_close_ret_pct"),
        ("confidence_pct", "median_confidence_pct"),
        ("selection_confidence_pct", "median_selection_confidence_pct"),
        ("selected_prob_pct", "median_selected_prob_pct"),
        ("router_confidence_pct", "median_router_confidence_pct"),
        ("final_confidence_pct", "median_final_confidence_pct"),
    ):
        vals = [float(row[key]) for row in records if row.get(key) is not None]
        med = _median(vals)
        if med is not None:
            out[name] = roundish(med)
    hit15_times = [float(row["minutes_to_1p5x"]) for row in records if row.get("hit_1p5x") and row.get("minutes_to_1p5x") is not None]
    if hit15_times:
        out["p75_minutes_to_1p5x"] = roundish(_quantile(hit15_times, 0.75))
    hit20_times = [float(row["minutes_to_2p0x"]) for row in records if row.get("hit_2p0x") and row.get("minutes_to_2p0x") is not None]
    if hit20_times:
        out["p75_minutes_to_2p0x"] = roundish(_quantile(hit20_times, 0.75))
    return jsonify(out)


def _summarize_selected(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = int(len(records))
    out: Dict[str, Any] = {
        "trades": total,
        "allowed_trades": int(sum(1 for row in records if bool(row.get("is_allowed")))),
        "success_1p5x": int(sum(1 for row in records if bool(row.get("hit_1p5x")))),
        "success_2p0x": int(sum(1 for row in records if bool(row.get("hit_2p0x")))),
    }
    if total > 0:
        out["success_rate_1p5x"] = roundish(out["success_1p5x"] / total)
        out["success_rate_2p0x"] = roundish(out["success_2p0x"] / total)
    out.update(_metric_block(records))
    per_side: Dict[str, Any] = {}
    for side in ("CE", "PE"):
        sub = [row for row in records if str(row.get("option_type") or "").upper() == side]
        side_out: Dict[str, Any] = {"trades": int(len(sub))}
        if sub:
            side_out["success_1p5x"] = int(sum(1 for row in sub if bool(row.get("hit_1p5x"))))
            side_out["success_2p0x"] = int(sum(1 for row in sub if bool(row.get("hit_2p0x"))))
            side_out["success_rate_1p5x"] = roundish(side_out["success_1p5x"] / len(sub))
            side_out["success_rate_2p0x"] = roundish(side_out["success_2p0x"] / len(sub))
            side_out.update(_metric_block(sub))
        per_side[side] = jsonify(side_out)
    out["per_side"] = per_side
    return jsonify(out)


def _baseline_threshold_rows(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in past_compare.CONF_THRESHOLDS:
        sub = [row for row in records if float(row.get("confidence_pct") or 0.0) >= float(thr)]
        summary = _summarize_selected(sub)
        rows.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": int(summary.get("trades", 0) or 0),
                "allowed_trades": int(summary.get("allowed_trades", 0) or 0),
                "success_1p5x": int(summary.get("success_1p5x", 0) or 0),
                "success_2p0x": int(summary.get("success_2p0x", 0) or 0),
                "success_rate_1p5x": summary.get("success_rate_1p5x"),
                "success_rate_2p0x": summary.get("success_rate_2p0x"),
                "median_minutes_to_1p5x": summary.get("median_minutes_to_1p5x"),
                "mae_before_1p5x_median_pct": summary.get("mae_before_1p5x_median_pct"),
            }
        )
    return jsonify(rows)


def _side_threshold_rows_rich(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in past_compare.CONF_THRESHOLDS:
        sub = [row for row in records if float(row.get("router_confidence_pct") or 0.0) >= float(thr)]
        summary = _summarize_selected(sub)
        rows.append(
            {
                "threshold_conf_pct": int(thr),
                "trades": int(summary.get("trades", 0) or 0),
                "success_1p5x": int(summary.get("success_1p5x", 0) or 0),
                "success_2p0x": int(summary.get("success_2p0x", 0) or 0),
                "success_rate_1p5x": summary.get("success_rate_1p5x"),
                "success_rate_2p0x": summary.get("success_rate_2p0x"),
            }
        )
    return jsonify(rows)


def _policy_apply(
    groups: List[Dict[str, Any]],
    policy: HybridPolicy,
    *,
    ce_thr: Optional[float],
    pe_thr: Optional[float],
) -> List[Dict[str, Any]]:
    if policy.name == "argmax_side_thresholds":
        return dump_compare._policy_argmax(groups, ce_thr=ce_thr, pe_thr=pe_thr)
    if policy.name == "ce_priority_thresholds":
        return dump_compare._policy_ce_priority(groups, ce_thr=ce_thr, pe_thr=pe_thr)

    selected: List[Dict[str, Any]] = []
    for group in groups:
        ce = group.get("CE")
        pe = group.get("PE")
        if ce is None and pe is None:
            continue
        if ce is None or pe is None:
            chosen = ce if pe is None else pe
            side = str(chosen.get("option_type") or "").upper()
            conf = float(chosen.get("router_confidence_pct") or 0.0)
            thr = ce_thr if side == "CE" else pe_thr
            if thr is not None and conf >= float(thr):
                selected.append(chosen)
            continue

        ce_conf = float(ce.get("router_confidence_pct") or 0.0)
        pe_conf = float(pe.get("router_confidence_pct") or 0.0)
        ce_pass = ce_thr is not None and ce_conf >= float(ce_thr)
        pe_pass = pe_thr is not None and pe_conf >= float(pe_thr)

        rescue = bool(ce_pass and pe_pass)
        if rescue and policy.min_ce_conf_pct is not None:
            rescue = ce_conf >= float(policy.min_ce_conf_pct)
        if rescue and policy.delta_pts > 0.0 and ce_thr is not None:
            rescue = ce_conf >= (float(ce_thr) + float(policy.delta_pts))
        if rescue:
            selected.append(ce)
            continue

        chosen = ce if ce_conf >= pe_conf else pe
        side = str(chosen.get("option_type") or "").upper()
        conf = float(chosen.get("router_confidence_pct") or 0.0)
        thr = ce_thr if side == "CE" else pe_thr
        if thr is None or conf < float(thr):
            continue
        selected.append(chosen)
    return selected


def _rank_policy_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def _sort_key(item: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
        summary = item.get("summary") or {}
        return (
            -(float(summary.get("success_rate_1p5x") or -1.0)),
            -(float(summary.get("success_rate_2p0x") or -1.0)),
            float(summary.get("median_minutes_to_1p5x") or 10**9),
            -(float(summary.get("mae_before_1p5x_median_pct") or -10**9)),
            -int(summary.get("trades") or 0),
        )

    return sorted(rows, key=_sort_key)


def _adaptive_min_trades(total: int, *, floor: int, cap: int, frac: float) -> int:
    return max(int(floor), min(int(cap), max(int(floor), int(round(float(total) * float(frac))))))


def _window_payload(
    *,
    window_name: str,
    dates: List[str],
    actual_records: List[Dict[str, Any]],
    router_records: List[Dict[str, Any]],
    date_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    actual_records = [row for row in actual_records if str(row.get("session_date")) in dates]
    router_records = [row for row in router_records if str(row.get("session_date")) in dates]
    actual_dates = sorted({str(row.get("session_date")) for row in actual_records})
    router_dates = sorted({str(row.get("session_date")) for row in router_records})

    actual_min_trades = _adaptive_min_trades(len(actual_records), floor=5, cap=15, frac=0.10)
    baseline_sweep = _baseline_threshold_rows(actual_records)
    baseline_best = past_compare._pick_best_threshold(
        baseline_sweep,
        success_key="success_rate_1p5x",
        min_trades=int(actual_min_trades),
    )
    baseline_best_thr = baseline_best.get("threshold_conf_pct")
    baseline_selected = [
        row
        for row in actual_records
        if baseline_best_thr is not None and float(row.get("confidence_pct") or 0.0) >= float(baseline_best_thr)
    ]

    groups = dump_compare._pair_groups(router_records)
    ce_rows = [g["CE"] for g in groups if g.get("CE") is not None]
    pe_rows = [g["PE"] for g in groups if g.get("PE") is not None]
    ce_min_trades = _adaptive_min_trades(len(ce_rows), floor=3, cap=8, frac=0.10)
    pe_min_trades = _adaptive_min_trades(len(pe_rows), floor=3, cap=8, frac=0.10)
    ce_sweep = _side_threshold_rows_rich(ce_rows)
    pe_sweep = _side_threshold_rows_rich(pe_rows)
    ce_best = past_compare._pick_best_threshold(ce_sweep, success_key="success_rate_1p5x", min_trades=int(ce_min_trades))
    pe_best = past_compare._pick_best_threshold(pe_sweep, success_key="success_rate_1p5x", min_trades=int(pe_min_trades))
    ce_thr = ce_best.get("threshold_conf_pct")
    pe_thr = pe_best.get("threshold_conf_pct")

    policy_rows: List[Dict[str, Any]] = []
    for policy in POLICIES:
        selected = _policy_apply(groups, policy, ce_thr=ce_thr, pe_thr=pe_thr)
        summary = _summarize_selected(selected)
        policy_rows.append(
            jsonify(
                {
                    "policy": policy.name,
                    "delta_pts": float(policy.delta_pts),
                    "min_ce_conf_pct": policy.min_ce_conf_pct,
                    "score": roundish(dump_compare._policy_score(summary)),
                    "summary": summary,
                }
            )
        )
    ranked = _rank_policy_rows(policy_rows)
    best_policy = ranked[0] if ranked else None

    return jsonify(
        {
            "window_name": window_name,
            "coverage": {
                "requested_dates": dates,
                "date_meta": {date: date_meta.get(date) for date in dates},
                "actual_live_dates": actual_dates,
                "router_dates": router_dates,
                "actual_live_records": int(len(actual_records)),
                "router_records": int(len(router_records)),
                "router_groups": int(len(groups)),
                "router_group_coverage": dump_compare._coverage(groups),
            },
            "actual_live_selected": {
                "selection_rule": "index dump rows where option_type == selected_side, earliest row per symbol/side/strike/expiry/floored-15m bucket",
                "min_trades_for_best_threshold": int(actual_min_trades),
                "threshold_sweep": baseline_sweep,
                "best_threshold": baseline_best,
                "best_threshold_summary": _summarize_selected(baseline_selected),
            },
            "router_counterfactual": {
                "selection_rule": "highest router-confidence CE and PE candidate per symbol/floored-15m bucket using archived side rows",
                "min_side_trades": {
                    "CE": int(ce_min_trades),
                    "PE": int(pe_min_trades),
                },
                "side_thresholds": {
                    "CE": ce_best,
                    "PE": pe_best,
                },
                "side_sweeps": {
                    "CE": ce_sweep,
                    "PE": pe_sweep,
                },
                "ranked_policies": ranked,
                "best_policy": best_policy,
            },
        }
    )


def build_report() -> Dict[str, Any]:
    grouped = {d: files for d, files in past_compare._iter_dump_files().items() if d >= MODERN_START_DATE}
    actual_records_all: List[Dict[str, Any]] = []
    router_records_all: List[Dict[str, Any]] = []
    date_meta: Dict[str, Dict[str, Any]] = {}

    for session_date, files in sorted(grouped.items()):
        day_meta: Dict[str, Any] = {
            "dump_files": int(len(files)),
            "db_source": None,
            "contract_map_rows": 0,
            "actual_live_records": 0,
            "router_records": 0,
            "status": "unknown",
        }
        try:
            contract_map, _by_sem, db_source = _load_contract_maps_with_fallback(DB_PATH, session_date, SHADOW_DB_PATH)
        except Exception as exc:
            day_meta["status"] = "db_load_failed"
            day_meta["error"] = f"{type(exc).__name__}: {exc}"
            date_meta[session_date] = jsonify(day_meta)
            continue

        day_meta["db_source"] = db_source
        day_meta["contract_map_rows"] = int(len(contract_map))
        if not contract_map:
            day_meta["status"] = "empty_contract_map"
            date_meta[session_date] = jsonify(day_meta)
            continue

        actual_events, actual_meta, router_events, router_meta = _scan_index_dump_rows(files, session_date)
        if actual_events:
            actual_records = _evaluate_model_events_rich(contract_map, actual_events.values())
            actual_records_all.extend(
                _records_with_actual_meta(actual_records, actual_meta, session_date=session_date)
            )
            day_meta["actual_live_records"] = int(len(actual_records))

        if router_events:
            router_records = _evaluate_model_events_rich(contract_map, router_events.values())
            router_records_all.extend(
                _records_with_router_meta_and_session(router_records, router_meta, session_date=session_date)
            )
            day_meta["router_records"] = int(len(router_records))

        if day_meta["actual_live_records"] > 0 or day_meta["router_records"] > 0:
            day_meta["status"] = "covered"
        else:
            day_meta["status"] = "no_index_rows_after_eval"
        date_meta[session_date] = jsonify(day_meta)

    covered_actual_dates = sorted({str(row.get("session_date")) for row in actual_records_all})
    latest_sessions = covered_actual_dates[-LATEST_SESSION_COUNT:] if covered_actual_dates else []
    windows = {
        "all_covered": covered_actual_dates,
        f"modern_since_{MODERN_START_DATE}": [d for d in covered_actual_dates if d >= MODERN_START_DATE],
        f"late_since_{LATE_START_DATE}": [d for d in covered_actual_dates if d >= LATE_START_DATE],
        f"latest_{LATEST_SESSION_COUNT}_sessions": latest_sessions,
    }

    window_payloads = {
        name: _window_payload(
            window_name=name,
            dates=dates,
            actual_records=actual_records_all,
            router_records=router_records_all,
            date_meta=date_meta,
        )
        for name, dates in windows.items()
        if dates
    }

    return jsonify(
        {
            "generated_at": _now_iso(),
            "task": "Research-only modern dump replay for the deployed live index model using buyer-side contract truth.",
            "scope_notes": [
                "Actual live lane uses archived dump rows where the row side matches `selected_side`.",
                "Counterfactual router lane uses side-level dump rows and does not change live runtime.",
                "Windows are derived only from dates with evaluable actual live index rows.",
                "Buyer metrics include `1.5x/2.0x` hit rates, median time-to-hit, and MAE before target.",
            ],
            "date_meta": date_meta,
            "window_order": list(window_payloads.keys()),
            "windows": window_payloads,
        }
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Live Index Modern Dump Replay")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Task: `{report.get('task')}`")
    lines.append("")
    lines.append("## Coverage")
    for session_date, meta in sorted((report.get("date_meta") or {}).items()):
        lines.append(
            f"- `{session_date}`: status=`{meta.get('status')}` actual=`{meta.get('actual_live_records')}` "
            f"router=`{meta.get('router_records')}` contract_map=`{meta.get('contract_map_rows')}` "
            f"db=`{meta.get('db_source')}`"
        )
    lines.append("")

    for window_name in report.get("window_order") or []:
        window = ((report.get("windows") or {}).get(window_name)) or {}
        lines.append(f"## {window_name}")
        cov = window.get("coverage") or {}
        actual = window.get("actual_live_selected") or {}
        actual_best = actual.get("best_threshold_summary") or {}
        router = window.get("router_counterfactual") or {}
        router_best = router.get("best_policy") or {}
        router_best_summary = router_best.get("summary") or {}
        lines.append(
            f"- Dates: `{cov.get('actual_live_dates')}` | actual_records=`{cov.get('actual_live_records')}` "
            f"router_groups=`{cov.get('router_groups')}`"
        )
        lines.append(
            f"- Actual live best threshold: `{(actual.get('best_threshold') or {}).get('threshold_conf_pct')}` "
            f"trades=`{actual_best.get('trades')}` 1.5x=`{actual_best.get('success_rate_1p5x')}` "
            f"2.0x=`{actual_best.get('success_rate_2p0x')}` mins1.5=`{actual_best.get('median_minutes_to_1p5x')}` "
            f"mae1.5=`{actual_best.get('mae_before_1p5x_median_pct')}`"
        )
        lines.append(
            f"- Best router policy: `{router_best.get('policy')}` score=`{router_best.get('score')}` "
            f"trades=`{router_best_summary.get('trades')}` 1.5x=`{router_best_summary.get('success_rate_1p5x')}` "
            f"2.0x=`{router_best_summary.get('success_rate_2p0x')}` mins1.5=`{router_best_summary.get('median_minutes_to_1p5x')}` "
            f"mae1.5=`{router_best_summary.get('mae_before_1p5x_median_pct')}`"
        )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    ts = _now_ts()
    out_json = LOGS_DIR / f"live_index_modern_dump_replay_{ts}.json"
    out_md = LOGS_DIR / f"live_index_modern_dump_replay_{ts}.md"
    latest_json = ARTIFACT_DIR / "live_index_modern_dump_replay_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
