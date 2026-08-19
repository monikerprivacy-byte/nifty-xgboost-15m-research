from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import pandas as pd

from operator_clean.mtf_rvol_mechanics import MTF_RVOL_FEATURE_COLUMNS
from utils.market_mechanics_surface import compute_market_mechanics_surface


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    if out != out or out in (float("inf"), float("-inf")):
        return float(default)
    return float(out)


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return float(low)
    if value > high:
        return float(high)
    return float(value)


def _score_norm(value: Any) -> float:
    return _clamp(_safe_float(value, 50.0) / 100.0, 0.0, 1.0)


def _state_norm(value: Any) -> float:
    # Map canonical side code [-2, 2] to [0, 1]
    return _clamp((_safe_float(value, 0.0) + 2.0) / 4.0, 0.0, 1.0)


def _state_signed(value: Any) -> float:
    # Map canonical side code [-2, 2] to signed [-1, 1]
    return _clamp(_safe_float(value, 0.0) / 2.0, -1.0, 1.0)


def _signed_score_norm(value: Any) -> float:
    # Map score [0, 100] to signed [-1, 1] around neutral 50.
    return _clamp((_safe_float(value, 50.0) - 50.0) / 50.0, -1.0, 1.0)


def _moneyness_pin_risk(bucket: Any) -> float:
    txt = str(bucket or "").upper().strip()
    if txt == "ATM":
        return 1.0
    if txt == "NEAR_ATM":
        return 0.70
    if txt == "OTM":
        return 0.40
    return 0.55


def _session_drive_flags(event_ts: Any) -> tuple[float, float, float]:
    ts = pd.to_datetime(event_ts, errors="coerce")
    if pd.isna(ts):
        return 0.0, 1.0, 0.0
    mins = int(ts.hour) * 60 + int(ts.minute)
    # NSE 09:15 -> 15:30. Open-drive is first 45 mins, close-drive is final 75 mins.
    if mins <= (10 * 60):
        return 1.0, 0.0, 0.0
    if mins >= (14 * 60 + 15):
        return 0.0, 0.0, 1.0
    return 0.0, 1.0, 0.0


def _agreement_norm(*values: float) -> float:
    signed = []
    for value in values:
        out = float(value)
        if abs(out) < 0.08:
            continue
        signed.append(1 if out > 0 else -1)
    if not signed:
        return 0.5
    pos = sum(1 for x in signed if x > 0)
    neg = sum(1 for x in signed if x < 0)
    dom = max(pos, neg)
    return _clamp((float(dom) / float(len(signed)) - 0.5) / 0.5, 0.0, 1.0)


def _setup_flag(label: str, target: str) -> float:
    return 1.0 if str(label or "").upper().strip() == target else 0.0


FEATURE_COLUMNS: list[str] = [
    "alignment_norm",
    "active_gap_norm",
    "regime_strength_norm",
    "sponsor_strength_norm",
    "htf_ce_core",
    "htf_pe_core",
    "htf_gap_signed",
    "htf_strength_stack",
    "ltf_ce_core",
    "ltf_pe_core",
    "ltf_gap_signed",
    "liquidity_gap_signed",
    "contract_quality_gap_signed",
    "ce_contract_quality_norm",
    "pe_contract_quality_norm",
    "regime_structure_state_norm",
    "sponsor_structure_state_norm",
    "anchor_structure_state_norm",
    "trigger_flow_state_norm",
    "structure_stack_agreement",
    "regime_accept_state_norm",
    "sponsor_accept_state_norm",
    "anchor_accept_state_norm",
    "regime_effort_state_norm",
    "sponsor_effort_state_norm",
    "anchor_effort_state_norm",
    "trigger_effort_state_norm",
    "regime_velocity_state_norm",
    "sponsor_velocity_state_norm",
    "anchor_velocity_state_norm",
    "trigger_velocity_state_norm",
    "htf_effort_stack_norm",
    "ltf_effort_stack_norm",
    "htf_velocity_stack_norm",
    "ltf_velocity_stack_norm",
    "htf_volatility_state_norm",
    "ltf_volatility_state_norm",
    "effort_result_liquidity_agreement_norm",
    "setup_reclaim_flag",
    "setup_continuation_flag",
    "setup_break_accept_flag",
    "setup_failed_auction_flag",
    "flow_persistence_norm",
    "vacuum_norm",
    "flow_toxicity_norm",
    "money_flow_stack_signed",
    "effort_velocity_sync_norm",
    "absorption_support_norm",
    "vacuum_fragility_risk_norm",
    "impact_flow_signed",
    "impact_depth_stress_norm",
    "replenishment_norm",
    "fragility_norm",
    "inventory_pressure_signed",
    "demand_zone_score",
    "supply_zone_score",
    "buying_power_score",
    "selling_power_score",
    "support_anchor_distance_norm",
    "support_anchor_below_score",
    "vacuum_above_support_score",
    "support_to_next_wall_range_norm",
    "support_reclaim_advantage_score",
    "support_break_risk_norm",
    "ce_demand_bounce_score",
    "breakdown_acceptance_score",
    "lower_liquidity_magnet_score",
    "downside_toxic_flow_score",
    "panic_velocity_score",
    "put_bid_expansion_score",
    "failed_bounce_context_score",
    "pe_breakdown_pressure_score",
    "vacuum_zone_edge_score",
    "zone_no_power_risk_norm",
    "one_side_thin_risk_norm",
    "stale_quote_risk_norm",
    "zone_in_accept_band_flag",
    "zone_location_norm",
    "execution_friction_norm",
    "pin_risk_norm",
    "cross_asset_agreement_norm",
    "session_open_drive_flag",
    "session_midday_flag",
    "session_close_drive_flag",
    "ce_trade_score_raw_norm",
    "pe_trade_score_raw_norm",
    *MTF_RVOL_FEATURE_COLUMNS,
]


INTERACTION_GROUPS_BY_NAME: list[list[str]] = [
    [
        "alignment_norm",
        "active_gap_norm",
        "regime_strength_norm",
        "sponsor_strength_norm",
        "htf_ce_core",
        "htf_pe_core",
        "htf_gap_signed",
        "htf_strength_stack",
        "regime_effort_state_norm",
        "sponsor_effort_state_norm",
        "htf_effort_stack_norm",
        "regime_velocity_state_norm",
        "sponsor_velocity_state_norm",
        "htf_velocity_stack_norm",
        "htf_volatility_state_norm",
    ],
    [
        "ltf_ce_core",
        "ltf_pe_core",
        "ltf_gap_signed",
        "anchor_structure_state_norm",
        "trigger_flow_state_norm",
        "anchor_effort_state_norm",
        "trigger_effort_state_norm",
        "ltf_effort_stack_norm",
        "anchor_velocity_state_norm",
        "trigger_velocity_state_norm",
        "ltf_velocity_stack_norm",
        "ltf_volatility_state_norm",
        "effort_result_liquidity_agreement_norm",
        "setup_reclaim_flag",
        "setup_continuation_flag",
        "setup_break_accept_flag",
        "setup_failed_auction_flag",
    ],
    [
        "liquidity_gap_signed",
        "contract_quality_gap_signed",
        "ce_contract_quality_norm",
        "pe_contract_quality_norm",
        "flow_persistence_norm",
        "vacuum_norm",
        "flow_toxicity_norm",
        "money_flow_stack_signed",
        "effort_velocity_sync_norm",
        "absorption_support_norm",
        "vacuum_fragility_risk_norm",
        "impact_flow_signed",
        "impact_depth_stress_norm",
        "replenishment_norm",
        "fragility_norm",
        "inventory_pressure_signed",
        "demand_zone_score",
        "supply_zone_score",
        "buying_power_score",
        "selling_power_score",
        "support_anchor_distance_norm",
        "support_anchor_below_score",
        "vacuum_above_support_score",
        "support_to_next_wall_range_norm",
        "support_reclaim_advantage_score",
        "support_break_risk_norm",
        "ce_demand_bounce_score",
        "breakdown_acceptance_score",
        "lower_liquidity_magnet_score",
        "downside_toxic_flow_score",
        "panic_velocity_score",
        "put_bid_expansion_score",
        "failed_bounce_context_score",
        "pe_breakdown_pressure_score",
        "vacuum_zone_edge_score",
        "zone_no_power_risk_norm",
        "one_side_thin_risk_norm",
        "stale_quote_risk_norm",
        "zone_in_accept_band_flag",
        "zone_location_norm",
        "execution_friction_norm",
        "pin_risk_norm",
        "cross_asset_agreement_norm",
    ],
    [
        "regime_structure_state_norm",
        "sponsor_structure_state_norm",
        "structure_stack_agreement",
        "regime_accept_state_norm",
        "sponsor_accept_state_norm",
        "anchor_accept_state_norm",
        "ce_trade_score_raw_norm",
        "pe_trade_score_raw_norm",
        "session_open_drive_flag",
        "session_midday_flag",
        "session_close_drive_flag",
    ],
    [
        "mtf_confirmed_share",
        "mtf_developing_share",
        "same_time_rvol_15m_norm",
        "volume_clock_15m_norm",
        "effort_15m_signed",
        "result_15m_norm",
        "dir_er_15m_signed",
        "trap_15m_norm",
        "power_15m_signed",
        "same_time_rvol_1h_norm",
        "volume_clock_1h_norm",
        "effort_1h_signed",
        "result_1h_norm",
        "dir_er_1h_signed",
        "trap_1h_norm",
        "power_1h_signed",
    ],
    [
        "same_time_rvol_4h_norm",
        "effort_4h_signed",
        "result_4h_norm",
        "dir_er_4h_signed",
        "trap_4h_norm",
        "power_4h_signed",
        "net_power_mtf_signed",
        "net_over_trap_mtf_signed",
        "power_alignment_mtf_norm",
        "power_conflict_flag",
        "high_power_high_trap_flag",
    ],
]


@dataclass(frozen=True)
class SideConstraintContract:
    monotonic_by_name: dict[str, int]


def _ce_constraint_contract() -> SideConstraintContract:
    # CE probability should rise with CE-favoring HTF/LTF gaps and fall with toxicity.
    return SideConstraintContract(
        monotonic_by_name={
            "alignment_norm": 1,
            "active_gap_norm": 1,
            "htf_ce_core": 1,
            "htf_pe_core": -1,
            "htf_gap_signed": 1,
            "htf_strength_stack": 1,
            "ltf_ce_core": 1,
            "ltf_pe_core": -1,
            "ltf_gap_signed": 1,
            "liquidity_gap_signed": 1,
            "contract_quality_gap_signed": 1,
            "ce_contract_quality_norm": 1,
            "pe_contract_quality_norm": -1,
            "structure_stack_agreement": 1,
            "flow_toxicity_norm": -1,
            "money_flow_stack_signed": 1,
            "effort_velocity_sync_norm": 1,
            "vacuum_fragility_risk_norm": -1,
            "htf_effort_stack_norm": 1,
            "ltf_effort_stack_norm": 1,
            "htf_velocity_stack_norm": 1,
            "ltf_velocity_stack_norm": 1,
            "effort_result_liquidity_agreement_norm": 1,
            "impact_flow_signed": 1,
            "impact_depth_stress_norm": -1,
            "replenishment_norm": 1,
            "fragility_norm": -1,
            "inventory_pressure_signed": 1,
            "demand_zone_score": 1,
            "supply_zone_score": -1,
            "buying_power_score": 1,
            "selling_power_score": -1,
            "support_anchor_distance_norm": 1,
            "support_anchor_below_score": 1,
            "vacuum_above_support_score": 1,
            "support_to_next_wall_range_norm": 1,
            "support_reclaim_advantage_score": 1,
            "support_break_risk_norm": -1,
            "ce_demand_bounce_score": 1,
            "breakdown_acceptance_score": -1,
            "lower_liquidity_magnet_score": -1,
            "downside_toxic_flow_score": -1,
            "panic_velocity_score": -1,
            "put_bid_expansion_score": -1,
            "failed_bounce_context_score": -1,
            "pe_breakdown_pressure_score": -1,
            "vacuum_zone_edge_score": 1,
            "zone_no_power_risk_norm": -1,
            "one_side_thin_risk_norm": -1,
            "stale_quote_risk_norm": -1,
            "execution_friction_norm": -1,
            "pin_risk_norm": -1,
            "cross_asset_agreement_norm": 1,
            "ce_trade_score_raw_norm": 1,
            "pe_trade_score_raw_norm": -1,
            "setup_failed_auction_flag": -1,
            "mtf_confirmed_share": 1,
            "mtf_developing_share": -1,
            "same_time_rvol_15m_norm": 1,
            "volume_clock_15m_norm": 1,
            "effort_15m_signed": 1,
            "result_15m_norm": 1,
            "dir_er_15m_signed": 1,
            "trap_15m_norm": -1,
            "power_15m_signed": 1,
            "same_time_rvol_1h_norm": 1,
            "volume_clock_1h_norm": 1,
            "effort_1h_signed": 1,
            "result_1h_norm": 1,
            "dir_er_1h_signed": 1,
            "trap_1h_norm": -1,
            "power_1h_signed": 1,
            "same_time_rvol_4h_norm": 1,
            "effort_4h_signed": 1,
            "result_4h_norm": 1,
            "dir_er_4h_signed": 1,
            "trap_4h_norm": -1,
            "power_4h_signed": 1,
            "net_power_mtf_signed": 1,
            "net_over_trap_mtf_signed": 1,
            "power_alignment_mtf_norm": 1,
            "power_conflict_flag": -1,
            "high_power_high_trap_flag": -1,
        }
    )


def _pe_constraint_contract() -> SideConstraintContract:
    # Mirror CE constraints for PE model.
    return SideConstraintContract(
        monotonic_by_name={
            "alignment_norm": 1,
            "active_gap_norm": 1,
            "htf_ce_core": -1,
            "htf_pe_core": 1,
            "htf_gap_signed": -1,
            "htf_strength_stack": 1,
            "ltf_ce_core": -1,
            "ltf_pe_core": 1,
            "ltf_gap_signed": -1,
            "liquidity_gap_signed": -1,
            "contract_quality_gap_signed": -1,
            "ce_contract_quality_norm": -1,
            "pe_contract_quality_norm": 1,
            "structure_stack_agreement": 1,
            "flow_toxicity_norm": -1,
            "money_flow_stack_signed": -1,
            "effort_velocity_sync_norm": -1,
            "vacuum_fragility_risk_norm": -1,
            "htf_effort_stack_norm": -1,
            "ltf_effort_stack_norm": -1,
            "htf_velocity_stack_norm": -1,
            "ltf_velocity_stack_norm": -1,
            "effort_result_liquidity_agreement_norm": -1,
            "impact_flow_signed": -1,
            "impact_depth_stress_norm": -1,
            "replenishment_norm": 1,
            "fragility_norm": -1,
            "inventory_pressure_signed": -1,
            "demand_zone_score": -1,
            "supply_zone_score": 0,
            "buying_power_score": -1,
            "selling_power_score": 1,
            "support_anchor_distance_norm": -1,
            "support_anchor_below_score": -1,
            "vacuum_above_support_score": -1,
            "support_to_next_wall_range_norm": -1,
            "support_reclaim_advantage_score": -1,
            "support_break_risk_norm": 1,
            "ce_demand_bounce_score": -1,
            "breakdown_acceptance_score": 1,
            "lower_liquidity_magnet_score": 1,
            "downside_toxic_flow_score": 1,
            "panic_velocity_score": 1,
            "put_bid_expansion_score": 1,
            "failed_bounce_context_score": 1,
            "pe_breakdown_pressure_score": 1,
            "vacuum_zone_edge_score": 1,
            "zone_no_power_risk_norm": -1,
            "one_side_thin_risk_norm": -1,
            "stale_quote_risk_norm": -1,
            "execution_friction_norm": -1,
            "pin_risk_norm": -1,
            "cross_asset_agreement_norm": 1,
            "ce_trade_score_raw_norm": -1,
            "pe_trade_score_raw_norm": 1,
            "setup_failed_auction_flag": -1,
            "mtf_confirmed_share": 1,
            "mtf_developing_share": -1,
            "same_time_rvol_15m_norm": 1,
            "volume_clock_15m_norm": 1,
            "effort_15m_signed": -1,
            "result_15m_norm": 1,
            "dir_er_15m_signed": -1,
            "trap_15m_norm": -1,
            "power_15m_signed": -1,
            "same_time_rvol_1h_norm": 1,
            "volume_clock_1h_norm": 1,
            "effort_1h_signed": -1,
            "result_1h_norm": 1,
            "dir_er_1h_signed": -1,
            "trap_1h_norm": -1,
            "power_1h_signed": -1,
            "same_time_rvol_4h_norm": 1,
            "effort_4h_signed": -1,
            "result_4h_norm": 1,
            "dir_er_4h_signed": -1,
            "trap_4h_norm": -1,
            "power_4h_signed": -1,
            "net_power_mtf_signed": -1,
            "net_over_trap_mtf_signed": -1,
            "power_alignment_mtf_norm": 1,
            "power_conflict_flag": -1,
            "high_power_high_trap_flag": -1,
        }
    )


def side_constraint_contract(side: str) -> SideConstraintContract:
    side_txt = str(side or "").upper().strip()
    if side_txt == "CE":
        return _ce_constraint_contract()
    if side_txt == "PE":
        return _pe_constraint_contract()
    raise ValueError(f"unsupported side: {side!r}")


def monotone_constraints_tuple(feature_columns: Iterable[str], side: str) -> tuple[int, ...]:
    by_name = side_constraint_contract(side).monotonic_by_name
    return tuple(int(by_name.get(str(col), 0)) for col in feature_columns)


def resolve_interaction_constraints(feature_columns: Iterable[str]) -> list[list[str]]:
    names = [str(col) for col in feature_columns]
    present = set(names)
    out: list[list[str]] = []
    for group in INTERACTION_GROUPS_BY_NAME:
        cols = [name for name in group if name in present]
        if len(cols) >= 2:
            out.append(cols)
    return out


def operator_row_to_feature_dict(row: Mapping[str, Any]) -> dict[str, float]:
    setup_label = str(row.get("setup_label") or row.get("anchor_15m_setup_label") or "").upper().strip()

    regime_ce = _score_norm(row.get("regime_4h_bias_score_ce", 50.0))
    regime_pe = _score_norm(row.get("regime_4h_bias_score_pe", 50.0))
    sponsor_ce = _score_norm(row.get("sponsor_1h_score_ce", 50.0))
    sponsor_pe = _score_norm(row.get("sponsor_1h_score_pe", 50.0))
    anchor_ce = _score_norm(row.get("anchor_15m_score_ce", 50.0))
    anchor_pe = _score_norm(row.get("anchor_15m_score_pe", 50.0))
    trigger_ce = _score_norm(row.get("trigger_1m_score_ce", 50.0))
    trigger_pe = _score_norm(row.get("trigger_1m_score_pe", 50.0))
    liq_ce = _score_norm(row.get("liquidity_score_ce", 50.0))
    liq_pe = _score_norm(row.get("liquidity_score_pe", 50.0))
    cq_ce = _score_norm(row.get("ce_contract_quality_score", 50.0))
    cq_pe = _score_norm(row.get("pe_contract_quality_score", 50.0))
    tick_signed = _signed_score_norm(row.get("tick_signed_volume_score", 50.0))
    bvc_signed = _signed_score_norm(row.get("bvc_signed_flow_score", 50.0))
    option_flow_signed = _signed_score_norm(row.get("delta_weighted_option_flow_score", 50.0))
    flow_now_signed = _signed_score_norm(row.get("flow_now_score", 50.0))
    flow_accel_signed = _signed_score_norm(row.get("flow_accel_score", 50.0))
    depth_norm = _score_norm(row.get("depth_pressure_score", 50.0))
    absorption_norm = _score_norm(row.get("absorption_score", 50.0))
    exhaustion_norm = _score_norm(row.get("flow_exhaustion_score", 50.0))
    vacuum_norm = _score_norm(row.get("vacuum_score", 50.0))
    toxicity_norm = _score_norm(row.get("flow_toxicity_score", 50.0))

    htf_ce = (0.62 * regime_ce) + (0.38 * sponsor_ce)
    htf_pe = (0.62 * regime_pe) + (0.38 * sponsor_pe)
    ltf_ce = (0.72 * anchor_ce) + (0.28 * trigger_ce)
    ltf_pe = (0.72 * anchor_pe) + (0.28 * trigger_pe)

    regime_state = _state_norm(row.get("regime_4h_structure_state_code", 0))
    sponsor_state = _state_norm(row.get("sponsor_1h_structure_state_code", 0))
    anchor_state = _state_norm(row.get("anchor_15m_structure_state_code", 0))
    trigger_flow_state = _state_norm(row.get("trigger_1m_flow_state_code", 0))
    regime_effort_state = _state_norm(row.get("regime_4h_effort_result_state_code", 0))
    sponsor_effort_state = _state_norm(row.get("sponsor_1h_effort_result_state_code", 0))
    anchor_effort_state = _state_norm(row.get("anchor_15m_effort_result_state_code", 0))
    trigger_effort_state = _state_norm(row.get("trigger_1m_effort_result_state_code", 0))
    regime_velocity_state = _state_norm(row.get("regime_4h_velocity_state_code", 0))
    sponsor_velocity_state = _state_norm(row.get("sponsor_1h_velocity_state_code", 0))
    anchor_velocity_state = _state_norm(row.get("anchor_15m_velocity_state_code", 0))
    trigger_velocity_state = _state_norm(row.get("trigger_1m_velocity_state_code", 0))
    regime_volatility_state = _state_norm(row.get("regime_4h_volatility_norm_state_code", 0))
    sponsor_volatility_state = _state_norm(row.get("sponsor_1h_volatility_norm_state_code", 0))
    anchor_volatility_state = _state_norm(row.get("anchor_15m_volatility_norm_state_code", 0))
    trigger_vacuum_state = _state_norm(row.get("trigger_1m_vacuum_state_code", 0))

    structure_agreement = 1.0 - (
        (abs(regime_state - sponsor_state) + abs(sponsor_state - anchor_state)) / 2.0
    )

    regime_strength = _score_norm(row.get("regime_4h_strength_score", 50.0))
    sponsor_strength = _score_norm(row.get("sponsor_1h_strength_score", 50.0))
    htf_strength_stack = _clamp((0.60 * regime_strength) + (0.40 * sponsor_strength), 0.0, 1.0)
    htf_gap_signed = _clamp(htf_ce - htf_pe, -1.0, 1.0)
    ltf_gap_signed = _clamp(ltf_ce - ltf_pe, -1.0, 1.0)
    htf_effort_stack = _clamp((0.60 * regime_effort_state) + (0.40 * sponsor_effort_state), 0.0, 1.0)
    ltf_effort_stack = _clamp((0.68 * anchor_effort_state) + (0.32 * trigger_effort_state), 0.0, 1.0)
    htf_velocity_stack = _clamp((0.58 * regime_velocity_state) + (0.42 * sponsor_velocity_state), 0.0, 1.0)
    ltf_velocity_stack = _clamp((0.66 * anchor_velocity_state) + (0.34 * trigger_velocity_state), 0.0, 1.0)
    htf_volatility_state = _clamp((0.60 * regime_volatility_state) + (0.40 * sponsor_volatility_state), 0.0, 1.0)
    ltf_volatility_state = _clamp((0.74 * anchor_volatility_state) + (0.26 * trigger_vacuum_state), 0.0, 1.0)

    impact_flow_signed = _clamp(
        (0.46 * bvc_signed) + (0.34 * tick_signed) + (0.12 * option_flow_signed) + (0.08 * flow_accel_signed),
        -1.0,
        1.0,
    )
    money_flow_stack_signed = _clamp(
        (0.34 * bvc_signed)
        + (0.26 * tick_signed)
        + (0.20 * option_flow_signed)
        + (0.12 * flow_now_signed)
        + (0.08 * flow_accel_signed),
        -1.0,
        1.0,
    )
    effort_velocity_sync_norm = _clamp(
        0.25 * htf_effort_stack
        + 0.25 * ltf_effort_stack
        + 0.25 * htf_velocity_stack
        + 0.25 * ltf_velocity_stack,
        0.0,
        1.0,
    )
    flow_mag = abs(impact_flow_signed)
    impact_depth_stress_norm = _clamp((flow_mag * 0.70) + ((1.0 - depth_norm) * 0.30), 0.0, 1.0)
    replenishment_norm = _clamp((0.52 * absorption_norm) + (0.34 * _score_norm(row.get("flow_persistence_score", 50.0)) + 0.14 * (1.0 - exhaustion_norm)), 0.0, 1.0)
    fragility_norm = _clamp(
        (0.38 * vacuum_norm)
        + (0.30 * toxicity_norm)
        + (0.20 * exhaustion_norm)
        + (0.12 * impact_depth_stress_norm),
        0.0,
        1.0,
    )
    absorption_support_norm = _clamp(
        (0.48 * absorption_norm) + (0.34 * replenishment_norm) + (0.18 * (1.0 - exhaustion_norm)),
        0.0,
        1.0,
    )
    vacuum_fragility_risk_norm = _clamp((0.60 * fragility_norm) + (0.40 * vacuum_norm), 0.0, 1.0)
    inventory_pressure_signed = _clamp(
        (0.58 * option_flow_signed) + (0.24 * flow_now_signed) + (0.18 * bvc_signed),
        -1.0,
        1.0,
    )

    ce_spread = max(0.0, _safe_float(row.get("ce_spread_pct", 0.02), 0.02))
    pe_spread = max(0.0, _safe_float(row.get("pe_spread_pct", 0.02), 0.02))
    ce_slip = max(0.0, _safe_float(row.get("ce_slippage_budget_pct", 0.01), 0.01))
    pe_slip = max(0.0, _safe_float(row.get("pe_slippage_budget_pct", 0.01), 0.01))
    spread_risk = _clamp(max(ce_spread, pe_spread) / 0.03, 0.0, 1.0)
    slip_risk = _clamp(max(ce_slip, pe_slip) / 0.02, 0.0, 1.0)
    execution_friction_norm = _clamp((0.64 * spread_risk) + (0.36 * slip_risk), 0.0, 1.0)

    ce_dte = max(0.0, _safe_float(row.get("ce_dte_days", 7.0), 7.0))
    pe_dte = max(0.0, _safe_float(row.get("pe_dte_days", 7.0), 7.0))
    dte_min = min(ce_dte, pe_dte)
    dte_pin_risk = _clamp((5.0 - dte_min) / 5.0, 0.0, 1.0)
    ce_pin = _moneyness_pin_risk(row.get("ce_moneyness_bucket"))
    pe_pin = _moneyness_pin_risk(row.get("pe_moneyness_bucket"))
    pin_risk_norm = _clamp((0.58 * dte_pin_risk) + (0.42 * max(ce_pin, pe_pin)), 0.0, 1.0)

    cross_asset_agreement_norm = _agreement_norm(
        htf_gap_signed,
        ltf_gap_signed,
        impact_flow_signed,
        inventory_pressure_signed,
    )
    effort_result_liquidity_agreement_norm = _agreement_norm(
        _state_signed(row.get("regime_4h_effort_result_state_code", 0)),
        _state_signed(row.get("sponsor_1h_effort_result_state_code", 0)),
        _state_signed(row.get("anchor_15m_effort_result_state_code", 0)),
        _signed_score_norm(row.get("effort_result_score", 50.0)),
        impact_flow_signed,
    )
    ce_vol = max(0.0, _safe_float(row.get("ce_option_volume", 0.0), 0.0))
    pe_vol = max(0.0, _safe_float(row.get("pe_option_volume", 0.0), 0.0))
    volume_sum = max(1.0, ce_vol + pe_vol)
    volume_imbalance = _clamp(abs(ce_vol - pe_vol) / volume_sum, 0.0, 1.0)
    pair_truth_txt = str(row.get("pair_truth_state") or "").upper().strip()
    freshness_txt = str(row.get("freshness_class") or "").upper().strip()
    pair_one_side = (
        1.0
        if pair_truth_txt in {"PAIR_ONE_SIDED", "ONE_SIDED", "1SIDE", "THIN", "PAIR_ISSUE"}
        else 0.55
        if pair_truth_txt in {"MIXED", "PARTIAL"}
        else 0.0
    )
    stale_state = (
        0.95
        if freshness_txt in {"STALE", "OLD", "DB_FALLBACK"}
        else 0.55
        if freshness_txt in {"AGING", "WARM"}
        else 0.10
        if freshness_txt in {"UNKNOWN", ""}
        else 0.0
    )
    completeness_pct = _clamp(_safe_float(row.get("data_completeness_pct", 100.0), 100.0) / 100.0, 0.0, 1.0)
    is_partial_flag = 1.0 if bool(row.get("is_partial", False)) else 0.0
    one_side_thin_risk_norm = _clamp(
        0.45 * pair_one_side
        + 0.30 * abs(cq_ce - cq_pe)
        + 0.25 * volume_imbalance,
        0.0,
        1.0,
    )
    stale_quote_risk_norm = _clamp(
        0.55 * stale_state
        + 0.30 * (1.0 - completeness_pct)
        + 0.15 * is_partial_flag,
        0.0,
        1.0,
    )
    surface = compute_market_mechanics_surface(
        {
            "side": "CE",
            "price": row.get("underlying_close", row.get("underlying_price", 0.0)),
            "accept_zone_low": row.get("accept_zone_low"),
            "accept_zone_high": row.get("accept_zone_high"),
            "nearest_liquidity_above": row.get("nearest_liquidity_above"),
            "nearest_liquidity_below": row.get("nearest_liquidity_below"),
            "next_liquidity_above": row.get("next_liquidity_above"),
            "next_liquidity_below": row.get("next_liquidity_below"),
            "absorption_support_norm": absorption_support_norm,
            "anchor_accept_state_norm": _state_norm(row.get("anchor_15m_accept_reject_state_code", 0)),
            "effort_velocity_sync_norm": effort_velocity_sync_norm,
            "flow_persistence_norm": _score_norm(row.get("flow_persistence_score", 50.0)),
            "vacuum_norm": vacuum_norm,
            "flow_toxicity_norm": toxicity_norm,
            "execution_friction_norm": execution_friction_norm,
            "fragility_norm": fragility_norm,
            "stale_quote_risk_norm": stale_quote_risk_norm,
            "one_side_thin_risk_norm": one_side_thin_risk_norm,
            "net_power_mtf_signed": row.get("net_power_mtf_signed", 0.0),
            "impact_flow_signed": impact_flow_signed,
            "money_flow_stack_signed": money_flow_stack_signed,
            "inventory_pressure_signed": inventory_pressure_signed,
            "liquidity_gap_signed": _clamp(liq_ce - liq_pe, -1.0, 1.0),
            "htf_gap_signed": htf_gap_signed,
            "ltf_gap_signed": ltf_gap_signed,
            "dir_er_15m_signed": row.get("dir_er_15m_signed", 0.0),
            "dir_er_1h_signed": row.get("dir_er_1h_signed", 0.0),
            "dir_er_4h_signed": row.get("dir_er_4h_signed", 0.0),
            "trap_15m_norm": row.get("trap_15m_norm", 0.0),
            "trap_1h_norm": row.get("trap_1h_norm", 0.0),
            "trap_4h_norm": row.get("trap_4h_norm", 0.0),
            "setup_failed_auction_flag": _setup_flag(setup_label, "FAILED_AUCTION"),
            "ce_contract_quality_norm": cq_ce,
            "pe_contract_quality_norm": cq_pe,
            "ce_trade_score_raw_norm": _score_norm(row.get("ce_trade_score_raw", 50.0)),
            "pe_trade_score_raw_norm": _score_norm(row.get("pe_trade_score_raw", 50.0)),
        }
    )
    session_open, session_midday, session_close = _session_drive_flags(row.get("event_ts"))

    return {
        "alignment_norm": _score_norm(row.get("alignment_score", 50.0)),
        "active_gap_norm": _clamp(_safe_float(row.get("active_side_gap", 0.0)) / 100.0, 0.0, 1.0),
        "regime_strength_norm": regime_strength,
        "sponsor_strength_norm": sponsor_strength,
        "htf_ce_core": _clamp(htf_ce, 0.0, 1.0),
        "htf_pe_core": _clamp(htf_pe, 0.0, 1.0),
        "htf_gap_signed": htf_gap_signed,
        "htf_strength_stack": htf_strength_stack,
        "ltf_ce_core": _clamp(ltf_ce, 0.0, 1.0),
        "ltf_pe_core": _clamp(ltf_pe, 0.0, 1.0),
        "ltf_gap_signed": ltf_gap_signed,
        "liquidity_gap_signed": _clamp(liq_ce - liq_pe, -1.0, 1.0),
        "contract_quality_gap_signed": _clamp(cq_ce - cq_pe, -1.0, 1.0),
        "ce_contract_quality_norm": cq_ce,
        "pe_contract_quality_norm": cq_pe,
        "regime_structure_state_norm": regime_state,
        "sponsor_structure_state_norm": sponsor_state,
        "anchor_structure_state_norm": anchor_state,
        "trigger_flow_state_norm": trigger_flow_state,
        "structure_stack_agreement": _clamp(structure_agreement, 0.0, 1.0),
        "regime_accept_state_norm": _state_norm(row.get("regime_4h_accept_reject_state_code", 0)),
        "sponsor_accept_state_norm": _state_norm(row.get("sponsor_1h_accept_reject_state_code", 0)),
        "anchor_accept_state_norm": _state_norm(row.get("anchor_15m_accept_reject_state_code", 0)),
        "regime_effort_state_norm": regime_effort_state,
        "sponsor_effort_state_norm": sponsor_effort_state,
        "anchor_effort_state_norm": anchor_effort_state,
        "trigger_effort_state_norm": trigger_effort_state,
        "regime_velocity_state_norm": regime_velocity_state,
        "sponsor_velocity_state_norm": sponsor_velocity_state,
        "anchor_velocity_state_norm": anchor_velocity_state,
        "trigger_velocity_state_norm": trigger_velocity_state,
        "htf_effort_stack_norm": htf_effort_stack,
        "ltf_effort_stack_norm": ltf_effort_stack,
        "htf_velocity_stack_norm": htf_velocity_stack,
        "ltf_velocity_stack_norm": ltf_velocity_stack,
        "htf_volatility_state_norm": htf_volatility_state,
        "ltf_volatility_state_norm": ltf_volatility_state,
        "effort_result_liquidity_agreement_norm": effort_result_liquidity_agreement_norm,
        "setup_reclaim_flag": _setup_flag(setup_label, "RECLAIM"),
        "setup_continuation_flag": _setup_flag(setup_label, "CONTINUATION_BASE"),
        "setup_break_accept_flag": _setup_flag(setup_label, "BREAK_ACCEPT"),
        "setup_failed_auction_flag": _setup_flag(setup_label, "FAILED_AUCTION"),
        "flow_persistence_norm": _score_norm(row.get("flow_persistence_score", 50.0)),
        "vacuum_norm": vacuum_norm,
        "flow_toxicity_norm": toxicity_norm,
        "money_flow_stack_signed": money_flow_stack_signed,
        "effort_velocity_sync_norm": effort_velocity_sync_norm,
        "absorption_support_norm": absorption_support_norm,
        "vacuum_fragility_risk_norm": vacuum_fragility_risk_norm,
        "impact_flow_signed": impact_flow_signed,
        "impact_depth_stress_norm": impact_depth_stress_norm,
        "replenishment_norm": replenishment_norm,
        "fragility_norm": fragility_norm,
        "inventory_pressure_signed": inventory_pressure_signed,
        "demand_zone_score": _clamp(_safe_float(surface.get("demand_zone_score", 0.5), 0.5), 0.0, 1.0),
        "supply_zone_score": _clamp(_safe_float(surface.get("supply_zone_score", 0.5), 0.5), 0.0, 1.0),
        "buying_power_score": _clamp(_safe_float(surface.get("buying_power_score", 0.5), 0.5), 0.0, 1.0),
        "selling_power_score": _clamp(_safe_float(surface.get("selling_power_score", 0.5), 0.5), 0.0, 1.0),
        "support_anchor_distance_norm": _clamp(_safe_float(surface.get("support_anchor_distance_norm", 0.5), 0.5), 0.0, 1.0),
        "support_anchor_below_score": _clamp(_safe_float(surface.get("support_anchor_below_score", 0.5), 0.5), 0.0, 1.0),
        "vacuum_above_support_score": _clamp(_safe_float(surface.get("vacuum_above_support_score", 0.5), 0.5), 0.0, 1.0),
        "support_to_next_wall_range_norm": _clamp(_safe_float(surface.get("support_to_next_wall_range_norm", 0.5), 0.5), 0.0, 1.0),
        "support_reclaim_advantage_score": _clamp(_safe_float(surface.get("support_reclaim_advantage_score", 0.5), 0.5), 0.0, 1.0),
        "support_break_risk_norm": _clamp(_safe_float(surface.get("support_break_risk_norm", 0.5), 0.5), 0.0, 1.0),
        "ce_demand_bounce_score": _clamp(_safe_float(surface.get("ce_demand_bounce_score", 0.5), 0.5), 0.0, 1.0),
        "breakdown_acceptance_score": _clamp(_safe_float(surface.get("breakdown_acceptance_score", 0.5), 0.5), 0.0, 1.0),
        "lower_liquidity_magnet_score": _clamp(_safe_float(surface.get("lower_liquidity_magnet_score", 0.5), 0.5), 0.0, 1.0),
        "downside_toxic_flow_score": _clamp(_safe_float(surface.get("downside_toxic_flow_score", 0.5), 0.5), 0.0, 1.0),
        "panic_velocity_score": _clamp(_safe_float(surface.get("panic_velocity_score", 0.5), 0.5), 0.0, 1.0),
        "put_bid_expansion_score": _clamp(_safe_float(surface.get("put_bid_expansion_score", 0.5), 0.5), 0.0, 1.0),
        "failed_bounce_context_score": _clamp(_safe_float(surface.get("failed_bounce_context_score", 0.5), 0.5), 0.0, 1.0),
        "pe_breakdown_pressure_score": _clamp(_safe_float(surface.get("pe_breakdown_pressure_score", 0.5), 0.5), 0.0, 1.0),
        "vacuum_zone_edge_score": _clamp(_safe_float(surface.get("vacuum_zone_edge_score", 0.5), 0.5), 0.0, 1.0),
        "zone_no_power_risk_norm": _clamp(_safe_float(surface.get("zone_no_power_risk_norm", 0.5), 0.5), 0.0, 1.0),
        "one_side_thin_risk_norm": _clamp(one_side_thin_risk_norm, 0.0, 1.0),
        "stale_quote_risk_norm": _clamp(stale_quote_risk_norm, 0.0, 1.0),
        "zone_in_accept_band_flag": _clamp(_safe_float(surface.get("zone_in_accept_band_flag", 0.0), 0.0), 0.0, 1.0),
        "zone_location_norm": _clamp((_safe_float(surface.get("zone_location_norm", 0.0), 0.0) + 1.5) / 4.0, 0.0, 1.0),
        "execution_friction_norm": execution_friction_norm,
        "pin_risk_norm": pin_risk_norm,
        "cross_asset_agreement_norm": cross_asset_agreement_norm,
        "session_open_drive_flag": session_open,
        "session_midday_flag": session_midday,
        "session_close_drive_flag": session_close,
        "ce_trade_score_raw_norm": _score_norm(row.get("ce_trade_score_raw", 50.0)),
        "pe_trade_score_raw_norm": _score_norm(row.get("pe_trade_score_raw", 50.0)),
        "mtf_confirmed_share": _clamp(_safe_float(row.get("mtf_confirmed_share", 1.0), 1.0), 0.0, 1.0),
        "mtf_developing_share": _clamp(_safe_float(row.get("mtf_developing_share", 0.0), 0.0), 0.0, 1.0),
        "same_time_rvol_15m_norm": _clamp(_safe_float(row.get("same_time_rvol_15m_norm", 0.5), 0.5), 0.0, 1.0),
        "volume_clock_15m_norm": _clamp(_safe_float(row.get("volume_clock_15m_norm", 0.5), 0.5), 0.0, 1.0),
        "effort_15m_signed": _clamp(_safe_float(row.get("effort_15m_signed", 0.0), 0.0), -1.0, 1.0),
        "result_15m_norm": _clamp(_safe_float(row.get("result_15m_norm", 0.5), 0.5), 0.0, 1.0),
        "dir_er_15m_signed": _clamp(_safe_float(row.get("dir_er_15m_signed", 0.0), 0.0), -1.0, 1.0),
        "trap_15m_norm": _clamp(_safe_float(row.get("trap_15m_norm", 0.5), 0.5), 0.0, 1.0),
        "power_15m_signed": _clamp(_safe_float(row.get("power_15m_signed", 0.0), 0.0), -1.0, 1.0),
        "same_time_rvol_1h_norm": _clamp(_safe_float(row.get("same_time_rvol_1h_norm", 0.5), 0.5), 0.0, 1.0),
        "volume_clock_1h_norm": _clamp(_safe_float(row.get("volume_clock_1h_norm", 0.5), 0.5), 0.0, 1.0),
        "effort_1h_signed": _clamp(_safe_float(row.get("effort_1h_signed", 0.0), 0.0), -1.0, 1.0),
        "result_1h_norm": _clamp(_safe_float(row.get("result_1h_norm", 0.5), 0.5), 0.0, 1.0),
        "dir_er_1h_signed": _clamp(_safe_float(row.get("dir_er_1h_signed", 0.0), 0.0), -1.0, 1.0),
        "trap_1h_norm": _clamp(_safe_float(row.get("trap_1h_norm", 0.5), 0.5), 0.0, 1.0),
        "power_1h_signed": _clamp(_safe_float(row.get("power_1h_signed", 0.0), 0.0), -1.0, 1.0),
        "same_time_rvol_4h_norm": _clamp(_safe_float(row.get("same_time_rvol_4h_norm", 0.5), 0.5), 0.0, 1.0),
        "effort_4h_signed": _clamp(_safe_float(row.get("effort_4h_signed", 0.0), 0.0), -1.0, 1.0),
        "result_4h_norm": _clamp(_safe_float(row.get("result_4h_norm", 0.5), 0.5), 0.0, 1.0),
        "dir_er_4h_signed": _clamp(_safe_float(row.get("dir_er_4h_signed", 0.0), 0.0), -1.0, 1.0),
        "trap_4h_norm": _clamp(_safe_float(row.get("trap_4h_norm", 0.5), 0.5), 0.0, 1.0),
        "power_4h_signed": _clamp(_safe_float(row.get("power_4h_signed", 0.0), 0.0), -1.0, 1.0),
        "net_power_mtf_signed": _clamp(_safe_float(row.get("net_power_mtf_signed", 0.0), 0.0), -1.0, 1.0),
        "net_over_trap_mtf_signed": _clamp(_safe_float(row.get("net_over_trap_mtf_signed", 0.0), 0.0), -1.0, 1.0),
        "power_alignment_mtf_norm": _clamp(_safe_float(row.get("power_alignment_mtf_norm", 0.5), 0.5), 0.0, 1.0),
        "power_conflict_flag": _clamp(_safe_float(row.get("power_conflict_flag", 0.0), 0.0), 0.0, 1.0),
        "high_power_high_trap_flag": _clamp(_safe_float(row.get("high_power_high_trap_flag", 0.0), 0.0), 0.0, 1.0),
    }


def build_feature_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    records = [operator_row_to_feature_dict(row) for row in rows]
    if not records:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    frame = pd.DataFrame.from_records(records)
    for col in FEATURE_COLUMNS:
        if col not in frame.columns:
            frame[col] = 0.0
    return frame[FEATURE_COLUMNS].astype(float)
