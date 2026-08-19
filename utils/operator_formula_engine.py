from __future__ import annotations

import math
from typing import Any, Mapping

from utils.operator_contract import GATE_ALLOW, GATE_BLOCK, clamp, score_band


def _float(payload: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = payload.get(key, default)
        if value is None:
            return float(default)
        out = float(value)
    except Exception:
        return float(default)
    if math.isnan(out) or math.isinf(out):
        return float(default)
    return float(out)


def _side_sign(side: str) -> float:
    txt = str(side or "").upper().strip()
    if txt == "CE":
        return 1.0
    if txt == "PE":
        return -1.0
    raise ValueError(f"unsupported side: {side!r}")


def _derive_entry_mode(payload: Mapping[str, Any]) -> str:
    explicit = str(payload.get("entry_mode") or "").strip()
    if explicit:
        return explicit
    setup = str(payload.get("anchor_15m_setup_label") or payload.get("setup_label") or "").upper().strip()
    if setup == "RECLAIM":
        return "reclaim_entry"
    if setup in {"CONTINUATION_BASE", "PULLBACK", "CONTINUATION"}:
        return "pullback_entry"
    if setup == "BREAK_ACCEPT":
        return "break_accept_entry"
    return "no_trade"


def _min_t1_multiple(speed_bucket: str) -> float:
    bucket = str(speed_bucket or "").lower().strip()
    if bucket == "burst":
        return 1.30
    if bucket == "steady":
        return 1.20
    if bucket == "grind":
        return 1.15
    return math.inf


def _iv_penalty(iv_state: str) -> float:
    state = str(iv_state or "UNKNOWN").upper().strip()
    if state == "RICH":
        return 0.06
    if state == "SLIGHTLY_RICH":
        return 0.03
    return 0.0


def _trade_grade(t2_multiple: float, eta_to_t1_p50: float, contract_quality_score: float) -> str:
    if t2_multiple >= 1.80 and eta_to_t1_p50 <= 15.0 and contract_quality_score >= 60.0:
        return "A+"
    if t2_multiple >= 1.50 and eta_to_t1_p50 <= 20.0:
        return "A"
    if t2_multiple >= 1.30 and eta_to_t1_p50 <= 30.0:
        return "B"
    return "C"


def build_trade_plan(side: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    side_txt = str(side or "").upper().strip()
    sign = _side_sign(side_txt)
    entry_mode = _derive_entry_mode(payload)

    underlying_ltp = _float(payload, "underlying_ltp", 0.0)
    accept_zone_low = _float(payload, "accept_zone_low", underlying_ltp)
    accept_zone_high = _float(payload, "accept_zone_high", underlying_ltp)
    break_level = _float(payload, "break_level", underlying_ltp)
    pullback_ref = _float(payload, "pullback_ref", underlying_ltp)
    atr_15m = max(_float(payload, "atr_15m", max(underlying_ltp * 0.0025, 1.0)), 0.01)
    atr_1m = max(_float(payload, "atr_1m", atr_15m / 5.0), 0.01)
    delta_live = abs(_float(payload, "delta_live", 0.35))
    theta_per_min = abs(_float(payload, "theta_per_min", 0.0))
    mid_price = max(_float(payload, "mid_price", _float(payload, "live_option_last", 0.0)), 0.01)
    live_option_last = max(_float(payload, "live_option_last", mid_price), 0.01)
    spread_pct = clamp(_float(payload, "spread_pct", 0.01), 0.0, 0.10)
    dte_days = max(_float(payload, "dte_days", 3.0), 0.0)
    contract_quality_score = clamp(_float(payload, "contract_quality_score", 50.0), 0.0, 100.0)
    iv_state = str(payload.get("iv_state") or "UNKNOWN")
    moneyness_bucket = str(payload.get("moneyness_bucket") or "ATM").upper().strip()

    zone_mid = (accept_zone_low + accept_zone_high) / 2.0
    zone_width = max(abs(accept_zone_high - accept_zone_low), 0.01)
    trigger_buffer = max(0.08 * atr_15m, 0.75 * atr_1m)
    entry_band_halfwidth = min(0.18 * atr_15m, max(0.60 * atr_1m, 0.25 * zone_width))
    invalidation_buffer = max(0.12 * atr_15m, 1.00 * atr_1m)

    if entry_mode == "reclaim_entry":
        entry_underlying_trigger = break_level + sign * trigger_buffer
        entry_underlying_ideal = zone_mid + sign * (0.50 * trigger_buffer)
        invalidation_underlying = accept_zone_low - invalidation_buffer if side_txt == "CE" else accept_zone_high + invalidation_buffer
    elif entry_mode == "pullback_entry":
        entry_underlying_trigger = pullback_ref + sign * (0.50 * trigger_buffer)
        entry_underlying_ideal = pullback_ref + sign * (0.25 * trigger_buffer)
        invalidation_underlying = accept_zone_low - invalidation_buffer if side_txt == "CE" else accept_zone_high + invalidation_buffer
    elif entry_mode == "break_accept_entry":
        entry_underlying_trigger = break_level + sign * trigger_buffer
        entry_underlying_ideal = break_level + sign * max(0.10 * atr_15m, 1.25 * atr_1m)
        invalidation_underlying = break_level - invalidation_buffer if side_txt == "CE" else break_level + invalidation_buffer
    else:
        entry_underlying_trigger = underlying_ltp
        entry_underlying_ideal = underlying_ltp
        invalidation_underlying = underlying_ltp - sign * invalidation_buffer

    entry_underlying_band_low = entry_underlying_ideal - entry_band_halfwidth
    entry_underlying_band_high = entry_underlying_ideal + entry_band_halfwidth

    nearest_liquidity_above = _float(payload, "nearest_liquidity_above", entry_underlying_ideal + 1.50 * atr_15m)
    nearest_liquidity_below = _float(payload, "nearest_liquidity_below", entry_underlying_ideal - 1.50 * atr_15m)
    next_liquidity_above = _float(payload, "next_liquidity_above", nearest_liquidity_above + atr_15m)
    next_liquidity_below = _float(payload, "next_liquidity_below", nearest_liquidity_below - atr_15m)

    if side_txt == "CE":
        t1_underlying_points = nearest_liquidity_above - entry_underlying_ideal
        t2_underlying_points = next_liquidity_above - entry_underlying_ideal
    else:
        t1_underlying_points = entry_underlying_ideal - nearest_liquidity_below
        t2_underlying_points = entry_underlying_ideal - next_liquidity_below

    min_clean_pool_distance = max(0.35 * atr_15m, 2.00 * atr_1m)
    if t1_underlying_points < min_clean_pool_distance:
        t1_underlying_points = max(t2_underlying_points, min_clean_pool_distance)
    if t2_underlying_points <= t1_underlying_points:
        t2_underlying_points = t1_underlying_points + max(min_clean_pool_distance, 0.50 * atr_15m)

    velocity_15m_norm = clamp(_float(payload, "velocity_15m_norm", 0.50), 0.0, 1.0)
    flow_persistence_norm = clamp(_float(payload, "flow_persistence_norm", 0.50), 0.0, 1.0)
    agreement_norm = clamp(_float(payload, "agreement_norm", 0.50), 0.0, 1.0)
    regime_norm = clamp(_float(payload, "regime_norm", 0.50), 0.0, 1.0)
    vacuum_norm = clamp(_float(payload, "vacuum_norm", 0.50), 0.0, 1.0)
    friction_norm = clamp(_float(payload, "friction_norm", 1.0 - contract_quality_score / 100.0), 0.0, 1.0)

    base_speed_pts_per_min = max(atr_15m / 15.0, 0.01)
    speed_multiplier = clamp(
        0.55
        + 0.20 * velocity_15m_norm
        + 0.15 * flow_persistence_norm
        + 0.15 * agreement_norm
        + 0.10 * regime_norm
        + 0.10 * vacuum_norm
        - 0.15 * friction_norm,
        0.40,
        1.60,
    )
    effective_speed_pts_per_min = max(0.01, base_speed_pts_per_min * speed_multiplier)
    eta_to_t1_p50 = t1_underlying_points / effective_speed_pts_per_min
    eta_to_t1_p75 = eta_to_t1_p50 * 1.35
    eta_to_t2_p50 = t2_underlying_points / max(0.01, effective_speed_pts_per_min * 0.90)

    if eta_to_t1_p50 <= 8.0:
        speed_bucket = "burst"
    elif eta_to_t1_p50 <= 20.0:
        speed_bucket = "steady"
    elif eta_to_t1_p50 <= 45.0:
        speed_bucket = "grind"
    else:
        speed_bucket = "late"

    spread_pts = mid_price * spread_pct
    entry_option_fair_price = mid_price + min(0.35 * spread_pts, 0.08 * mid_price)
    execution_budget = min(0.75 * spread_pts, 0.10 * mid_price)
    gamma_boost = 0.10 if moneyness_bucket in {"ATM", "NEAR_ATM"} and dte_days <= 3.0 else 0.0
    iv_penalty = _iv_penalty(iv_state)
    delta_eff = clamp(delta_live * (1.0 + gamma_boost - iv_penalty), 0.12, 0.90)
    spread_haircut_pts = 0.60 * spread_pts

    def _target_translate(target_points: float, eta_minutes: float) -> tuple[float, float]:
        option_move_pts_pre_haircut = target_points * delta_eff
        theta_haircut_pts = theta_per_min * eta_minutes
        iv_haircut_pts = mid_price * iv_penalty
        option_move_pts_net = max(0.0, option_move_pts_pre_haircut - spread_haircut_pts - theta_haircut_pts - iv_haircut_pts)
        target_option_price = entry_option_fair_price + option_move_pts_net
        target_option_pct = (target_option_price / entry_option_fair_price) - 1.0 if entry_option_fair_price > 0 else 0.0
        return target_option_price, target_option_pct

    t1_option_price, t1_option_pct = _target_translate(t1_underlying_points, eta_to_t1_p50)
    t2_option_price, t2_option_pct = _target_translate(t2_underlying_points, eta_to_t2_p50)

    min_t1_multiple = _min_t1_multiple(speed_bucket)
    if math.isfinite(min_t1_multiple):
        entry_option_max_pay = min(entry_option_fair_price + execution_budget, t1_option_price / min_t1_multiple)
    else:
        entry_option_max_pay = 0.0

    gate_state = GATE_ALLOW
    gate_reason = ""
    no_trade_reason = ""
    t2_multiple = t2_option_price / entry_option_fair_price if entry_option_fair_price > 0 else 0.0
    trade_grade = _trade_grade(t2_multiple, eta_to_t1_p50, contract_quality_score)

    if speed_bucket == "late":
        gate_state = GATE_BLOCK
        gate_reason = "late_setup"
        no_trade_reason = "late_setup"
    elif live_option_last > entry_option_max_pay > 0.0:
        gate_state = GATE_BLOCK
        gate_reason = "max_pay_violated"
        no_trade_reason = "max_pay_violated"
    elif t2_multiple < 1.30:
        gate_state = GATE_BLOCK
        gate_reason = "target_too_small"
        no_trade_reason = "target_too_small"
    elif contract_quality_score < 45.0:
        gate_state = GATE_BLOCK
        gate_reason = "contract_quality_bad"
        no_trade_reason = "contract_quality_bad"
    elif trade_grade == "C":
        gate_state = GATE_BLOCK
        gate_reason = "trade_grade_too_low"
        no_trade_reason = "trade_grade_too_low"

    return {
        "side": side_txt,
        "entry_mode": entry_mode,
        "entry_underlying_trigger": round(entry_underlying_trigger, 4),
        "entry_underlying_ideal": round(entry_underlying_ideal, 4),
        "entry_underlying_band_low": round(entry_underlying_band_low, 4),
        "entry_underlying_band_high": round(entry_underlying_band_high, 4),
        "entry_option_fair_price": round(entry_option_fair_price, 4),
        "entry_option_max_pay": round(entry_option_max_pay, 4),
        "invalidation_underlying": round(invalidation_underlying, 4),
        "t1_underlying_points": round(t1_underlying_points, 4),
        "t2_underlying_points": round(t2_underlying_points, 4),
        "t1_option_price": round(t1_option_price, 4),
        "t2_option_price": round(t2_option_price, 4),
        "t1_option_pct": round(t1_option_pct, 6),
        "t2_option_pct": round(t2_option_pct, 6),
        "eta_to_t1_p50": round(eta_to_t1_p50, 4),
        "eta_to_t1_p75": round(eta_to_t1_p75, 4),
        "eta_to_t2_p50": round(eta_to_t2_p50, 4),
        "speed_bucket": speed_bucket,
        "trade_grade": trade_grade,
        "contract_quality_band": score_band(contract_quality_score),
        "gate_state": gate_state,
        "gate_reason": gate_reason,
        "no_trade_reason": no_trade_reason,
    }
