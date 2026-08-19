from __future__ import annotations

import math
from typing import Any, Mapping


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    if math.isnan(out) or math.isinf(out):
        return float(default)
    return float(out)


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return float(low)
    if value > high:
        return float(high)
    return float(value)


def _clip01(value: float) -> float:
    return _clamp(float(value), 0.0, 1.0)


def _pos(value: float) -> float:
    return _clip01(max(0.0, float(value)))


def _neg(value: float) -> float:
    return _clip01(max(0.0, -float(value)))


def compute_market_mechanics_surface(payload: Mapping[str, Any]) -> dict[str, Any]:
    side = str(payload.get("side") or "").strip().upper()
    price = _safe_float(payload.get("price"), 0.0)
    accept_low = _safe_float(payload.get("accept_zone_low"), price)
    accept_high = _safe_float(payload.get("accept_zone_high"), price)
    nearest_above = _safe_float(payload.get("nearest_liquidity_above"), max(price, accept_high))
    nearest_below = _safe_float(payload.get("nearest_liquidity_below"), min(price, accept_low))
    next_above = _safe_float(payload.get("next_liquidity_above"), nearest_above + max(abs(price) * 0.001, 1e-6))
    next_below = _safe_float(payload.get("next_liquidity_below"), nearest_below - max(abs(price) * 0.001, 1e-6))

    zone_width = max(abs(accept_high - accept_low), max(abs(price) * 0.001, 1e-6))
    zone_loc = _clamp((price - accept_low) / zone_width, -1.5, 2.5)
    zone_in_accept_band = accept_low <= price <= accept_high

    demand_core = _clip01(1.0 - abs(zone_loc - 0.15) / 0.85)
    supply_core = _clip01(1.0 - abs(zone_loc - 0.85) / 0.85)
    lower_liq_distance = max(price - nearest_below, 0.0) / zone_width
    upper_liq_distance = max(nearest_above - price, 0.0) / zone_width
    lower_liq_proximity = _clip01(1.0 - lower_liq_distance)
    upper_liq_proximity = _clip01(1.0 - upper_liq_distance)
    support_anchor_price = max(min(accept_low, price), min(nearest_below, price))
    resistance_anchor_price = min(max(accept_high, price), max(nearest_above, price))
    support_anchor_gap = max(price - support_anchor_price, 0.0) / zone_width
    resistance_anchor_gap = max(resistance_anchor_price - price, 0.0) / zone_width
    support_anchor_distance_norm = _clip01(1.0 - min(support_anchor_gap, 1.0))
    resistance_anchor_distance_norm = _clip01(1.0 - min(resistance_anchor_gap, 1.0))
    room_above_support_norm = _clip01(upper_liq_distance)
    room_below_resistance_norm = _clip01(lower_liq_distance)
    support_to_first_wall_span_norm = _clip01(max(nearest_above - support_anchor_price, 0.0) / (2.50 * zone_width))
    support_to_next_wall_range_norm = _clip01(max(next_above - support_anchor_price, 0.0) / (3.50 * zone_width))
    resistance_to_first_wall_span_norm = _clip01(max(resistance_anchor_price - nearest_below, 0.0) / (2.50 * zone_width))
    resistance_to_next_wall_range_norm = _clip01(max(resistance_anchor_price - next_below, 0.0) / (3.50 * zone_width))

    absorption = _clip01(_safe_float(payload.get("absorption_support_norm"), 0.5))
    accept_state = _clip01(_safe_float(payload.get("anchor_accept_state_norm"), 0.5))
    effort_sync = _clip01(_safe_float(payload.get("effort_velocity_sync_norm"), 0.5))
    flow_persistence = _clip01(_safe_float(payload.get("flow_persistence_norm"), 0.5))
    vacuum_norm = _clip01(_safe_float(payload.get("vacuum_norm"), 0.5))
    flow_toxicity = _clip01(_safe_float(payload.get("flow_toxicity_norm"), 0.5))
    execution_friction = _clip01(_safe_float(payload.get("execution_friction_norm"), 0.5))
    fragility = _clip01(_safe_float(payload.get("fragility_norm"), 0.5))
    stale_quote_risk = _clip01(_safe_float(payload.get("stale_quote_risk_norm"), 0.0))
    one_side_thin_risk = _clip01(_safe_float(payload.get("one_side_thin_risk_norm"), 0.0))

    net_power = _clamp(_safe_float(payload.get("net_power_mtf_signed"), 0.0), -1.0, 1.0)
    impact_flow = _clamp(_safe_float(payload.get("impact_flow_signed"), 0.0), -1.0, 1.0)
    money_flow = _clamp(_safe_float(payload.get("money_flow_stack_signed"), 0.0), -1.0, 1.0)
    inventory = _clamp(_safe_float(payload.get("inventory_pressure_signed"), 0.0), -1.0, 1.0)
    liquidity_gap = _clamp(_safe_float(payload.get("liquidity_gap_signed"), 0.0), -1.0, 1.0)
    htf_gap = _clamp(_safe_float(payload.get("htf_gap_signed"), 0.0), -1.0, 1.0)
    ltf_gap = _clamp(_safe_float(payload.get("ltf_gap_signed"), 0.0), -1.0, 1.0)
    dir_er_15m = _clamp(_safe_float(payload.get("dir_er_15m_signed"), 0.0), -1.0, 1.0)
    dir_er_1h = _clamp(_safe_float(payload.get("dir_er_1h_signed"), 0.0), -1.0, 1.0)
    dir_er_4h = _clamp(_safe_float(payload.get("dir_er_4h_signed"), 0.0), -1.0, 1.0)
    trap = max(
        _clip01(_safe_float(payload.get("trap_15m_norm"), 0.0)),
        _clip01(_safe_float(payload.get("trap_1h_norm"), 0.0)),
        _clip01(_safe_float(payload.get("trap_4h_norm"), 0.0)),
    )
    setup_failed_auction = _clip01(_safe_float(payload.get("setup_failed_auction_flag"), 0.0))
    ce_contract_quality = _clip01(_safe_float(payload.get("ce_contract_quality_norm"), 0.5))
    pe_contract_quality = _clip01(_safe_float(payload.get("pe_contract_quality_norm"), 0.5))
    ce_trade_score = _clip01(_safe_float(payload.get("ce_trade_score_raw_norm"), 0.5))
    pe_trade_score = _clip01(_safe_float(payload.get("pe_trade_score_raw_norm"), 0.5))
    put_bid_expansion_raw = _clip01(_safe_float(payload.get("put_bid_expansion_score"), -1.0))

    demand_zone_score = _clip01(
        0.40 * demand_core
        + 0.30 * lower_liq_proximity
        + 0.20 * absorption
        + 0.10 * accept_state
    )
    supply_zone_score = _clip01(
        0.40 * supply_core
        + 0.30 * upper_liq_proximity
        + 0.20 * absorption
        + 0.10 * (1.0 - accept_state)
    )

    buying_power_score = _clip01(
        0.24 * _pos(net_power)
        + 0.18 * _pos(impact_flow)
        + 0.14 * _pos(money_flow)
        + 0.10 * _pos(inventory)
        + 0.09 * _pos(liquidity_gap)
        + 0.10 * effort_sync
        + 0.08 * flow_persistence
        + 0.07 * absorption
        - 0.13 * trap
        - 0.08 * execution_friction
        - 0.06 * one_side_thin_risk
        - 0.05 * stale_quote_risk
    )
    selling_power_score = _clip01(
        0.24 * _neg(net_power)
        + 0.18 * _neg(impact_flow)
        + 0.14 * _neg(money_flow)
        + 0.10 * _neg(inventory)
        + 0.09 * _neg(liquidity_gap)
        + 0.10 * effort_sync
        + 0.08 * flow_persistence
        + 0.07 * absorption
        - 0.13 * trap
        - 0.08 * execution_friction
        - 0.06 * one_side_thin_risk
        - 0.05 * stale_quote_risk
    )

    vacuum_clean_score = _clip01(
        0.55 * vacuum_norm
        + 0.25 * (1.0 - flow_toxicity)
        + 0.20 * (1.0 - execution_friction)
    )
    support_anchor_below_score = _clip01(
        0.32 * demand_zone_score
        + 0.20 * lower_liq_proximity
        + 0.18 * support_anchor_distance_norm
        + 0.16 * absorption
        + 0.14 * accept_state
    )
    vacuum_above_support_score = _clip01(
        0.30 * vacuum_clean_score
        + 0.22 * support_to_first_wall_span_norm
        + 0.18 * support_to_next_wall_range_norm
        + 0.16 * room_above_support_norm
        + 0.08 * (1.0 - execution_friction)
        + 0.06 * (1.0 - flow_toxicity)
    )

    ce_demand_bounce_score = _clip01(
        0.42 * demand_zone_score
        + 0.34 * buying_power_score
        + 0.14 * vacuum_clean_score
        + 0.10 * (1.0 - trap)
    )
    support_reclaim_advantage_score = _clip01(
        0.24 * support_anchor_below_score
        + 0.22 * vacuum_above_support_score
        + 0.20 * buying_power_score
        + 0.12 * demand_zone_score
        + 0.08 * effort_sync
        + 0.07 * flow_persistence
        + 0.07 * accept_state
        - 0.12 * trap
        - 0.08 * execution_friction
        - 0.04 * stale_quote_risk
        - 0.04 * one_side_thin_risk
    )

    breakdown_acceptance_score = _clip01(
        0.36 * (1.0 - accept_state)
        + 0.24 * _neg(htf_gap)
        + 0.18 * _neg(ltf_gap)
        + 0.12 * _neg(net_power)
        + 0.10 * upper_liq_proximity
    )
    lower_liquidity_magnet_score = _clip01(
        0.60 * lower_liq_proximity
        + 0.25 * demand_core
        + 0.15 * (1.0 - execution_friction)
    )
    downside_toxic_flow_score = _clip01(
        0.28 * _neg(money_flow)
        + 0.24 * _neg(impact_flow)
        + 0.16 * _neg(inventory)
        + 0.16 * flow_toxicity
        + 0.16 * _neg(liquidity_gap)
    )
    panic_velocity_score = _clip01(
        0.40 * _neg(dir_er_15m)
        + 0.30 * _neg(dir_er_1h)
        + 0.15 * _neg(dir_er_4h)
        + 0.15 * _neg(net_power)
    )
    put_bid_expansion_score = _clip01(
        max(
            put_bid_expansion_raw,
            0.36 * pe_contract_quality
            + 0.26 * pe_trade_score
            + 0.22 * selling_power_score
            + 0.16 * (1.0 - execution_friction),
        )
    )
    failed_bounce_context_score = _clip01(
        0.36 * setup_failed_auction
        + 0.24 * supply_zone_score
        + 0.20 * _neg(htf_gap)
        + 0.10 * _neg(ltf_gap)
        + 0.10 * (1.0 - demand_zone_score)
    )
    pe_breakdown_pressure_score = _clip01(
        0.24 * breakdown_acceptance_score
        + 0.20 * lower_liquidity_magnet_score
        + 0.18 * downside_toxic_flow_score
        + 0.14 * panic_velocity_score
        + 0.12 * put_bid_expansion_score
        + 0.12 * failed_bounce_context_score
        - 0.10 * trap
        - 0.08 * execution_friction
        - 0.06 * one_side_thin_risk
        - 0.05 * stale_quote_risk
    )
    support_break_risk_norm = _clip01(
        0.26 * selling_power_score
        + 0.20 * breakdown_acceptance_score
        + 0.14 * fragility
        + 0.12 * flow_toxicity
        + 0.10 * trap
        + 0.08 * one_side_thin_risk
        + 0.05 * stale_quote_risk
        + 0.05 * execution_friction
        - 0.18 * support_anchor_below_score
        - 0.08 * buying_power_score
    )

    vacuum_zone_edge_score = _clip01(
        0.52 * vacuum_clean_score
        + 0.23 * (1.0 - trap)
        + 0.15 * flow_persistence
        + 0.10 * (1.0 - execution_friction)
    )

    side_zone_power_score = ce_demand_bounce_score if side == "CE" else pe_breakdown_pressure_score
    opposite_zone_power_score = pe_breakdown_pressure_score if side == "CE" else ce_demand_bounce_score
    zone_no_power_risk_norm = _clip01(
        0.44 * (1.0 - max(ce_demand_bounce_score, pe_breakdown_pressure_score))
        + 0.16 * trap
        + 0.14 * execution_friction
        + 0.10 * flow_toxicity
        + 0.08 * stale_quote_risk
        + 0.08 * one_side_thin_risk
    )

    if side == "CE" and support_reclaim_advantage_score >= 0.64 and support_break_risk_norm <= 0.42:
        zone_action_label = "SUPPORT_BELOW_VACUUM"
    elif side == "PE" and pe_breakdown_pressure_score >= 0.62:
        zone_action_label = "PE_BREAKDOWN_PRESSURE"
    elif side == "CE" and ce_demand_bounce_score >= 0.62:
        zone_action_label = "DEMAND_BOUNCE_POWER"
    elif zone_no_power_risk_norm >= 0.58:
        zone_action_label = "ZONE_NO_POWER"
    elif vacuum_zone_edge_score >= 0.60:
        zone_action_label = "VACUUM_ZONE_EDGE"
    else:
        zone_action_label = "ZONE_NEUTRAL"

    return {
        "zone_location_norm": float(zone_loc),
        "zone_in_accept_band_flag": 1.0 if zone_in_accept_band else 0.0,
        "demand_zone_score": float(demand_zone_score),
        "supply_zone_score": float(supply_zone_score),
        "buying_power_score": float(buying_power_score),
        "selling_power_score": float(selling_power_score),
        "vacuum_clean_score": float(vacuum_clean_score),
        "support_anchor_price": float(support_anchor_price),
        "resistance_anchor_price": float(resistance_anchor_price),
        "support_anchor_distance_norm": float(support_anchor_distance_norm),
        "resistance_anchor_distance_norm": float(resistance_anchor_distance_norm),
        "support_anchor_below_score": float(support_anchor_below_score),
        "vacuum_above_support_score": float(vacuum_above_support_score),
        "support_to_first_wall_span_norm": float(support_to_first_wall_span_norm),
        "support_to_next_wall_range_norm": float(support_to_next_wall_range_norm),
        "resistance_to_first_wall_span_norm": float(resistance_to_first_wall_span_norm),
        "resistance_to_next_wall_range_norm": float(resistance_to_next_wall_range_norm),
        "support_reclaim_advantage_score": float(support_reclaim_advantage_score),
        "support_break_risk_norm": float(support_break_risk_norm),
        "ce_demand_bounce_score": float(ce_demand_bounce_score),
        "breakdown_acceptance_score": float(breakdown_acceptance_score),
        "lower_liquidity_magnet_score": float(lower_liquidity_magnet_score),
        "downside_toxic_flow_score": float(downside_toxic_flow_score),
        "panic_velocity_score": float(panic_velocity_score),
        "put_bid_expansion_score": float(put_bid_expansion_score),
        "failed_bounce_context_score": float(failed_bounce_context_score),
        "pe_breakdown_pressure_score": float(pe_breakdown_pressure_score),
        "vacuum_zone_edge_score": float(vacuum_zone_edge_score),
        "side_zone_power_score": float(side_zone_power_score),
        "opposite_zone_power_score": float(opposite_zone_power_score),
        "zone_no_power_risk_norm": float(zone_no_power_risk_norm),
        "zone_action_label": zone_action_label,
        "one_side_thin_risk_norm": float(one_side_thin_risk),
        "stale_quote_risk_norm": float(stale_quote_risk),
        "ce_formula_verified": True,
        "pe_formula_proven": False,
    }
