from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Mapping

from utils.operator_contract import GATE_ALLOW, clamp
from utils.market_mechanics_surface import compute_market_mechanics_surface


SOFT_RISK_PROFILE_NAME = "graded_aplus_focus_no_zero"
SOFT_RISK_SIZE_BY_TIER = {
    "A_PLUS": 1.10,
    "A": 0.90,
    "NORMAL": 0.65,
    "CAUTION": 0.35,
    "DANGER": 0.15,
}
SOFT_RISK_ACTION_BY_TIER = {
    "A_PLUS": "focus_size_when_execution_clean",
    "A": "normal_quality_advisory",
    "NORMAL": "baseline_reduced_context",
    "CAUTION": "reduced_size_require_confirmation",
    "DANGER": "micro_or_manual_confirm_only",
}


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


def _round_or_none(value: Any, digits: int = 4) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return round(float(out), int(digits))


def _int_or_zero(value: Any) -> int:
    try:
        if value is None:
            return 0
        out = int(float(value))
    except Exception:
        return 0
    return max(0, int(out))


def _score_mean(*values: Any) -> float:
    clean: list[float] = []
    for value in values:
        try:
            if value is None:
                continue
            out = float(value)
        except Exception:
            continue
        if math.isnan(out) or math.isinf(out):
            continue
        clean.append(clamp(out, 0.0, 100.0))
    if not clean:
        return 0.0
    return clamp(sum(clean) / float(len(clean)), 0.0, 100.0)


def _score_norm(value: Any, default: float = 50.0) -> float:
    return clamp(_float({"x": value}, "x", default) / 100.0, 0.0, 1.0)


def _signed_score(value: Any, default: float = 50.0) -> float:
    return clamp((_float({"x": value}, "x", default) - 50.0) / 50.0, -1.0, 1.0)


def _moneyness_pin_risk(bucket: Any) -> float:
    txt = str(bucket or "").strip().upper()
    if txt == "ATM":
        return 1.0
    if txt == "NEAR_ATM":
        return 0.70
    if txt == "OTM":
        return 0.40
    return 0.55


def _agreement_norm(*values: float) -> float:
    signed: list[int] = []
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
    return clamp((float(dom) / float(len(signed)) - 0.5) / 0.5, 0.0, 1.0)


def _merge_reason_token(reason: Any, token: str) -> str:
    token_s = str(token or "").strip()
    if not token_s:
        return str(reason or "").strip()
    reason_s = str(reason or "").strip()
    if not reason_s:
        return token_s
    parts = [p.strip() for p in reason_s.replace(",", "|").split("|") if p.strip()]
    lowered = {p.lower() for p in parts}
    if token_s.lower() in lowered:
        return reason_s
    return f"{token_s}|{reason_s}"


def _dow_primary_state(primary_signed: float) -> str:
    if primary_signed >= 0.08:
        return "UP"
    if primary_signed <= -0.08:
        return "DOWN"
    return "RANGE"


def _dow_secondary_state(primary_state: str, secondary_signed: float) -> str:
    if primary_state == "UP" and secondary_signed <= -0.08:
        return "COUNTERTREND"
    if primary_state == "DOWN" and secondary_signed >= 0.08:
        return "COUNTERTREND"
    return "NORMAL"


def _dow_confirmation_state(
    *,
    primary_signed: float,
    cross_asset_agreement: float,
    ltf_gap: float,
    impact_flow_signed: float,
    inventory_pressure_signed: float,
) -> str:
    if abs(primary_signed) < 0.08:
        return "NON_CONFIRMED"
    sign = 1.0 if primary_signed > 0 else -1.0
    votes = 0
    total = 0
    for value in (ltf_gap, impact_flow_signed, inventory_pressure_signed):
        if abs(float(value)) < 0.08:
            continue
        total += 1
        if float(value) * sign > 0:
            votes += 1
    if total <= 0:
        return "NON_CONFIRMED"
    vote_ratio = float(votes) / float(total)
    confirm_score = 0.55 * vote_ratio + 0.45 * clamp(float(cross_asset_agreement), 0.0, 1.0)
    if votes >= max(1, total - 1) and confirm_score >= 0.58:
        return "CONFIRMED"
    return "NON_CONFIRMED"


def _dow_volume_confirm_state(
    *,
    primary_state: str,
    persistence_norm: float,
    replenishment_norm: float,
    fragility_norm: float,
    impact_flow_signed: float,
    inventory_pressure_signed: float,
) -> str:
    if primary_state == "UP":
        ok = (
            float(persistence_norm) >= 0.50
            and float(replenishment_norm) >= 0.52
            and float(fragility_norm) <= 0.66
            and float(impact_flow_signed) > 0.0
        )
        return "CONFIRM" if ok else "FADE"
    if primary_state == "DOWN":
        ok = (
            float(persistence_norm) >= 0.50
            and float(fragility_norm) <= 0.70
            and float(impact_flow_signed) < 0.0
            and float(inventory_pressure_signed) < 0.0
        )
        return "CONFIRM" if ok else "FADE"
    return "FADE"


def _dow_reversal_state(
    *,
    primary_state: str,
    secondary_state: str,
    confirmation_state: str,
    fragility_norm: float,
    impact_flow_signed: float,
    inventory_pressure_signed: float,
) -> str:
    if primary_state == "RANGE":
        return "REVERSAL_CANDIDATE"
    if secondary_state == "COUNTERTREND" and (
        float(fragility_norm) >= 0.68 or confirmation_state != "CONFIRMED"
    ):
        return "REVERSAL_CANDIDATE"
    if primary_state == "UP":
        if float(fragility_norm) >= 0.62 and float(impact_flow_signed) < 0.0 and float(inventory_pressure_signed) < 0.0:
            return "REVERSAL_CANDIDATE"
    if primary_state == "DOWN":
        if float(fragility_norm) >= 0.62 and float(impact_flow_signed) > 0.0 and float(inventory_pressure_signed) > 0.0:
            return "REVERSAL_CANDIDATE"
    return "INTACT"


def _session_regime_from_signal(signal: Mapping[str, Any]) -> str:
    for key in ("signal_selected_at", "signal_updated_at", "contract_updated_at"):
        raw = str(signal.get(key) or "").strip()
        if not raw:
            continue
        with_errors = raw.replace("Z", "+00:00")
        try:
            ts = datetime.fromisoformat(with_errors)
        except Exception:
            continue
        mins = int(ts.hour) * 60 + int(ts.minute)
        if mins <= (10 * 60):
            return "OPEN_DRIVE"
        if mins >= (14 * 60 + 15):
            return "CLOSE_DRIVE"
        return "MIDDAY"
    return "MIDDAY"


def _truth_score(signal: Mapping[str, Any]) -> float:
    truth_tier = str(signal.get("source_alignment_truth_tier") or "").strip().upper()
    if truth_tier == "PAIR_FULL":
        return 88.0
    if truth_tier in {"HOLD_PAIR", "LTP_ONLY"}:
        return 58.0
    if truth_tier in {"MIXED_PAIR", "NO_TRUTH"}:
        return 24.0
    return 70.0


def _feed_score(signal: Mapping[str, Any]) -> float:
    grade = str(signal.get("feed_quality_grade") or "").strip().upper()
    if grade == "GREEN":
        return 86.0
    if grade == "AMBER":
        return 64.0
    if grade == "RED":
        return 22.0
    return 55.0


def _speed_score(speed_bucket: str) -> float:
    bucket = str(speed_bucket or "").strip().lower()
    if bucket == "burst":
        return 88.0
    if bucket == "steady":
        return 74.0
    if bucket == "grind":
        return 58.0
    if bucket == "late":
        return 28.0
    return 52.0


def _grade_score(trade_grade: str) -> float:
    grade = str(trade_grade or "").strip().upper()
    if grade == "A+":
        return 92.0
    if grade == "A":
        return 84.0
    if grade == "B":
        return 68.0
    if grade == "C":
        return 34.0
    return 52.0


def _probability_bonus_for_reach(target_pct: float, t1_pct: float, t2_pct: float) -> float:
    target = max(0.0, float(target_pct))
    reach_1 = max(0.0, float(t1_pct))
    reach_2 = max(reach_1, float(t2_pct))
    if reach_2 <= 0.0:
        return -32.0
    if reach_1 >= target:
        excess = clamp((reach_1 - target) * 100.0, 0.0, 20.0)
        return 14.0 + float(excess) * 0.25
    if reach_2 >= target:
        excess = clamp((reach_2 - target) * 100.0, 0.0, 20.0)
        return 5.0 + float(excess) * 0.20
    gap = clamp((target - reach_2) * 100.0, 0.0, 40.0)
    return -6.0 - float(gap) * 0.55


def _eta_for_target(
    *,
    target_pct: float,
    t1_pct: float,
    t2_pct: float,
    eta1_p50: float | None,
    eta1_p75: float | None,
    eta2_p50: float | None,
) -> dict[str, float | bool | None]:
    target = max(0.0, float(target_pct))
    reach_1 = max(0.0, float(t1_pct))
    reach_2 = max(reach_1, float(t2_pct))
    if reach_2 <= 0.0:
        return {"p50": None, "p75": None, "reachable": False}
    if eta1_p50 is not None and target <= reach_1 and reach_1 > 0.0:
        scale = clamp(target / reach_1, 0.45, 1.0)
        p50 = float(eta1_p50) * float(scale)
        p75_seed = eta1_p75 if eta1_p75 is not None else float(eta1_p50) * 1.35
        p75 = float(p75_seed) * float(scale)
        return {"p50": round(p50, 4), "p75": round(p75, 4), "reachable": True}
    if eta2_p50 is not None and target <= reach_2 and reach_2 > 0.0:
        start_eta = float(eta1_p50) if eta1_p50 is not None else float(eta2_p50) * 0.65
        start_pct = min(reach_1, target)
        denom = max(1e-9, reach_2 - start_pct)
        frac = clamp((target - start_pct) / denom, 0.0, 1.0)
        p50 = float(start_eta) + (float(eta2_p50) - float(start_eta)) * float(frac)
        p75 = float(p50) * 1.35
        return {"p50": round(p50, 4), "p75": round(p75, 4), "reachable": True}
    return {"p50": None, "p75": None, "reachable": False}


def _publish_grade(score: float) -> str:
    s = clamp(float(score), 0.0, 100.0)
    if s >= 82.0:
        return "A+"
    if s >= 72.0:
        return "A"
    if s >= 60.0:
        return "B"
    return "C"


def _soft_risk_advisory(
    *,
    publish_score: float,
    publish_grade: str,
    gate_state: str,
    gate_reason: str,
    mechanics_stress_pct: float,
    mechanics_side_alignment: float,
    replenishment_pct: float,
    fragility_pct: float,
    execution_friction_pct: float,
    pin_risk_pct: float,
    cross_asset_agreement_pct: float,
) -> dict[str, Any]:
    """Observer-only graded sizing profile from Phase 8F research."""

    score = clamp(float(publish_score), 0.0, 100.0)
    grade = str(publish_grade or "").strip().upper()
    gate = str(gate_state or "").strip().upper()
    reason = str(gate_reason or "").strip().lower()
    stress = clamp(float(mechanics_stress_pct), 0.0, 100.0)
    side_alignment = clamp(float(mechanics_side_alignment), -1.0, 1.0)
    replenishment = clamp(float(replenishment_pct), 0.0, 100.0)
    fragility = clamp(float(fragility_pct), 0.0, 100.0)
    friction = clamp(float(execution_friction_pct), 0.0, 100.0)
    pin_risk = clamp(float(pin_risk_pct), 0.0, 100.0)
    cross_asset = clamp(float(cross_asset_agreement_pct), 0.0, 100.0)

    contra_pressure = clamp(max(0.0, -side_alignment) * 100.0, 0.0, 100.0)
    weak_publish = clamp(65.0 - score, 0.0, 100.0)
    gate_penalty = 18.0 if gate != GATE_ALLOW else 0.0
    if "mechanics_stress_block" in reason:
        gate_penalty = 28.0
    elif "max_pay" in reason or "no_safe_contract" in reason:
        gate_penalty = max(gate_penalty, 22.0)

    risk_score = clamp(
        0.20 * stress
        + 0.18 * fragility
        + 0.16 * friction
        + 0.12 * pin_risk
        + 0.12 * (100.0 - replenishment)
        + 0.10 * (100.0 - cross_asset)
        + 0.12 * contra_pressure
        + 0.12 * weak_publish
        + gate_penalty,
        0.0,
        100.0,
    )

    if (
        gate != GATE_ALLOW
        or "mechanics_stress_block" in reason
        or risk_score >= 78.0
        or (stress >= 82.0 and fragility >= 70.0 and replenishment <= 42.0)
    ):
        tier = "DANGER"
    elif risk_score >= 62.0 or side_alignment <= -0.20 or friction >= 72.0 or fragility >= 72.0:
        tier = "CAUTION"
    elif (
        grade == "A+"
        and score >= 82.0
        and risk_score <= 32.0
        and side_alignment >= 0.24
        and friction <= 42.0
        and replenishment >= 56.0
        and cross_asset >= 52.0
    ):
        tier = "A_PLUS"
    elif (
        grade in {"A+", "A"}
        and score >= 72.0
        and risk_score <= 46.0
        and side_alignment >= 0.08
        and friction <= 58.0
    ):
        tier = "A"
    else:
        tier = "NORMAL"

    return {
        "tier": tier,
        "risk_score_pct": round(float(risk_score), 2),
        "suggested_size_mult": float(SOFT_RISK_SIZE_BY_TIER[tier]),
        "action_note": SOFT_RISK_ACTION_BY_TIER[tier],
        "profile_name": SOFT_RISK_PROFILE_NAME,
        "observer_only": True,
    }


def build_prediction_contract(
    signal: Mapping[str, Any],
    *,
    trade_plan: Mapping[str, Any] | None = None,
    bottom_profile: Mapping[str, Any] | None = None,
    runtime_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    sig = signal if isinstance(signal, Mapping) else {}
    plan = trade_plan if isinstance(trade_plan, Mapping) else {}
    bottom = bottom_profile if isinstance(bottom_profile, Mapping) else {}
    runtime_cfg = runtime_config if isinstance(runtime_config, Mapping) else {}

    side = str(sig.get("option_type") or "").strip().upper()
    selection_conf = clamp(
        _float(sig, "selection_confidence_pct", _float(sig, "entry_confidence_pct", 0.0)),
        0.0,
        100.0,
    )
    composite_conf = clamp(
        _float(sig, "composite_confidence_pct", selection_conf),
        0.0,
        100.0,
    )
    tradeability_score = clamp(
        _float(sig, "contract_tradeability_score", composite_conf),
        0.0,
        100.0,
    )
    bottom_state_score = clamp(
        _float(bottom, "state_score", composite_conf),
        0.0,
        100.0,
    )
    entry_price = max(
        _float(sig, "current_price", _float(sig, "contract_ltp", _float(plan, "entry_option_fair_price", 0.0))),
        0.0,
    )
    fair_price = max(_float(plan, "entry_option_fair_price", entry_price), 0.0)
    max_pay = max(_float(plan, "entry_option_max_pay", fair_price), 0.0)
    speed_bucket = str(plan.get("speed_bucket") or "").strip().lower()
    trade_grade = str(plan.get("trade_grade") or "").strip().upper()
    gate_state = str(plan.get("gate_state") or (GATE_ALLOW if bool(sig.get("is_trade_allowed", False)) else "BLOCK")).strip().upper()
    gate_reason = str(plan.get("gate_reason") or sig.get("entry_block_reason") or "").strip()
    simple_conf_allow = bool(runtime_cfg.get("simple_confidence_allow_enabled", False)) and bool(
        sig.get("simple_confidence_allow_applied", False)
    )
    max_pay_ok = bool(entry_price <= max_pay) if max_pay > 0.0 and entry_price > 0.0 else bool(sig.get("is_trade_allowed", False))
    allowed = bool(sig.get("is_trade_allowed", False)) and bool(max_pay_ok) and gate_state == GATE_ALLOW
    if simple_conf_allow:
        gate_state = GATE_ALLOW
        gate_reason = ""
        max_pay_ok = True
        allowed = True

    spread_pct_raw = _float(sig, "contract_spread_pct", _float(sig, "spread_gate_pct", 0.4))
    spread_pct = float(spread_pct_raw)
    # Accept both unit styles:
    # - percent points (0.4 means 0.4%)
    # - decimal fraction (0.004 means 0.4%)
    if spread_pct <= 0.10:
        spread_pct *= 100.0
    spread_frac = spread_pct / 100.0
    spread_penalty_score = clamp(100.0 - min(70.0, max(0.0, spread_pct) * 18.0), 0.0, 100.0)
    truth_score = _truth_score(sig)
    feed_score = _feed_score(sig)
    speed_score = _speed_score(speed_bucket)
    grade_score = _grade_score(trade_grade)

    side_confidence = _score_mean(selection_conf * 0.70 + composite_conf * 0.30, grade_score * 0.20 + 80.0)
    path_confidence = _score_mean(composite_conf, bottom_state_score, speed_score, grade_score)
    execution_confidence = _score_mean(
        tradeability_score,
        100.0 if max_pay_ok else 18.0,
        100.0 if allowed else 34.0,
        spread_penalty_score,
        feed_score,
    )
    risk_confidence = _score_mean(
        tradeability_score,
        truth_score,
        spread_penalty_score,
        100.0 if gate_reason == "" else 42.0,
    )
    timing_confidence = _score_mean(speed_score, feed_score, 100.0 if allowed else 36.0)

    t1_option_pct = max(0.0, _float(plan, "t1_option_pct", 0.0))
    t2_option_pct = max(t1_option_pct, _float(plan, "t2_option_pct", t1_option_pct))
    eta1_p50 = _round_or_none(plan.get("eta_to_t1_p50"))
    eta1_p75 = _round_or_none(plan.get("eta_to_t1_p75"))
    eta2_p50 = _round_or_none(plan.get("eta_to_t2_p50"))

    base_barrier_score = _score_mean(side_confidence, path_confidence, execution_confidence, risk_confidence)
    speed_bonus = 0.0
    if speed_bucket == "burst":
        speed_bonus = 8.0
    elif speed_bucket == "steady":
        speed_bonus = 4.0
    elif speed_bucket == "late":
        speed_bonus = -18.0
    grade_bonus = 8.0 if trade_grade == "A+" else 5.0 if trade_grade == "A" else 1.5 if trade_grade == "B" else -14.0 if trade_grade == "C" else 0.0
    allow_penalty = 0.0 if allowed else -28.0

    p_hit_1p3x = clamp(
        base_barrier_score
        + _probability_bonus_for_reach(0.30, t1_option_pct, t2_option_pct)
        + speed_bonus
        + grade_bonus
        + allow_penalty,
        0.0,
        99.0,
    )
    p_hit_1p5x = clamp(
        base_barrier_score
        + _probability_bonus_for_reach(0.50, t1_option_pct, t2_option_pct)
        + speed_bonus
        + grade_bonus
        + allow_penalty
        - 6.0,
        0.0,
        99.0,
    )
    p_hit_2p0x = clamp(
        base_barrier_score
        + _probability_bonus_for_reach(1.00, t1_option_pct, t2_option_pct)
        + speed_bonus
        + grade_bonus
        + allow_penalty
        - 16.0,
        0.0,
        99.0,
    )
    p_hit_1p5x = min(p_hit_1p3x, p_hit_1p5x)
    p_hit_2p0x = min(p_hit_1p5x, p_hit_2p0x)
    p_fail_before_1p3x = clamp(100.0 - p_hit_1p3x + (100.0 - risk_confidence) * 0.18, 1.0, 99.0)
    p_fail_after_1p3_before_1p5 = clamp(max(0.0, p_hit_1p3x - p_hit_1p5x), 0.0, 99.0)

    eta_1p3x = _eta_for_target(
        target_pct=0.30,
        t1_pct=t1_option_pct,
        t2_pct=t2_option_pct,
        eta1_p50=eta1_p50,
        eta1_p75=eta1_p75,
        eta2_p50=eta2_p50,
    )
    eta_1p5x = _eta_for_target(
        target_pct=0.50,
        t1_pct=t1_option_pct,
        t2_pct=t2_option_pct,
        eta1_p50=eta1_p50,
        eta1_p75=eta1_p75,
        eta2_p50=eta2_p50,
    )
    eta_2p0x = _eta_for_target(
        target_pct=1.00,
        t1_pct=t1_option_pct,
        t2_pct=t2_option_pct,
        eta1_p50=eta1_p50,
        eta1_p75=eta1_p75,
        eta2_p50=eta2_p50,
    )

    adverse_excursion_pct_q50 = clamp(
        7.0
        + max(0.0, spread_pct) * 1.4
        + max(0.0, (100.0 - tradeability_score)) * 0.14,
        5.0,
        35.0,
    )
    adverse_excursion_pct_q90 = clamp(adverse_excursion_pct_q50 * 1.55, 8.0, 55.0)
    mfe_q50_pct = clamp(max(0.0, t1_option_pct * 100.0 * 0.72), 0.0, 300.0)
    mfe_q90_pct = clamp(max(mfe_q50_pct, t2_option_pct * 100.0), 0.0, 400.0)

    tick_signed = _signed_score(sig.get("tick_signed_volume_score"), 50.0)
    bvc_signed = _signed_score(sig.get("bvc_signed_flow_score"), 50.0)
    option_flow_signed = _signed_score(sig.get("delta_weighted_option_flow_score"), 50.0)
    flow_now_signed = _signed_score(sig.get("flow_now_score"), 50.0)
    flow_accel_signed = _signed_score(sig.get("flow_accel_score"), 50.0)
    depth_norm = _score_norm(sig.get("depth_pressure_score"), 50.0)
    absorption_norm = _score_norm(sig.get("absorption_score"), 50.0)
    exhaustion_norm = _score_norm(sig.get("flow_exhaustion_score"), 50.0)
    vacuum_norm = _score_norm(sig.get("vacuum_score"), 50.0)
    toxicity_norm = _score_norm(sig.get("flow_toxicity_score"), 50.0)
    persistence_norm = _score_norm(
        sig.get("flow_persistence_score"),
        _float(plan, "flow_persistence_norm", 0.5) * 100.0,
    )
    if "flow_persistence_score" not in sig:
        persistence_norm = clamp(_float(plan, "flow_persistence_norm", persistence_norm), 0.0, 1.0)

    impact_flow_signed = clamp(
        (0.46 * bvc_signed) + (0.34 * tick_signed) + (0.12 * option_flow_signed) + (0.08 * flow_accel_signed),
        -1.0,
        1.0,
    )
    money_flow_stack_signed = clamp(
        (0.34 * bvc_signed)
        + (0.26 * tick_signed)
        + (0.20 * option_flow_signed)
        + (0.12 * flow_now_signed)
        + (0.08 * flow_accel_signed),
        -1.0,
        1.0,
    )
    impact_depth_stress = clamp((abs(impact_flow_signed) * 0.70) + ((1.0 - depth_norm) * 0.30), 0.0, 1.0)
    replenishment_norm = clamp((0.52 * absorption_norm) + (0.34 * persistence_norm) + (0.14 * (1.0 - exhaustion_norm)), 0.0, 1.0)
    fragility_norm = clamp(
        (0.38 * vacuum_norm) + (0.30 * toxicity_norm) + (0.20 * exhaustion_norm) + (0.12 * impact_depth_stress),
        0.0,
        1.0,
    )
    inventory_pressure_signed = clamp((0.58 * option_flow_signed) + (0.24 * flow_now_signed) + (0.18 * bvc_signed), -1.0, 1.0)

    spread = max(0.0, float(spread_frac))
    slip_raw = _float(sig, "slippage_budget_pct", _float(plan, "slippage_budget_pct", 0.01))
    slip = max(0.0, float(slip_raw))
    if slip > 0.10:
        slip = slip / 100.0
    spread_risk = clamp(spread / 0.03, 0.0, 1.0)
    slip_risk = clamp(slip / 0.02, 0.0, 1.0)
    execution_friction = clamp((0.64 * spread_risk) + (0.36 * slip_risk), 0.0, 1.0)

    dte = max(0.0, _float(plan, "dte_days", _float(sig, "dte_days", 7.0)))
    dte_pin_risk = clamp((5.0 - dte) / 5.0, 0.0, 1.0)
    moneyness_bucket = str(plan.get("moneyness_bucket") or sig.get("moneyness_bucket") or sig.get("moneyness_label") or "").strip().upper()
    pin_risk = clamp((0.58 * dte_pin_risk) + (0.42 * _moneyness_pin_risk(moneyness_bucket)), 0.0, 1.0)

    htf_gap = _float(sig, "htf_gap_signed", 0.0)
    ltf_gap = _float(sig, "ltf_gap_signed", 0.0)
    if abs(htf_gap) < 1e-6:
        htf_gap = (_float(sig, "ce_confidence_selection", 0.0) - _float(sig, "pe_confidence_selection", 0.0)) / 100.0
    if abs(ltf_gap) < 1e-6:
        ltf_gap = (_float(sig, "ce_trade_score_raw", 50.0) - _float(sig, "pe_trade_score_raw", 50.0)) / 100.0
    cross_asset_agreement = _agreement_norm(htf_gap, ltf_gap, impact_flow_signed, inventory_pressure_signed)
    session_regime = _session_regime_from_signal(sig)
    side_sign = 1.0 if side == "CE" else -1.0 if side == "PE" else 0.0
    current_underlying = _float(plan, "entry_underlying_ideal", _float(sig, "underlying", _float(sig, "underlying_price", 0.0)))
    live_balance_txt = str(sig.get("live_side_balance_class") or sig.get("pair_state_issue_class") or "").strip().upper()
    pair_truth_txt = str(sig.get("pair_truth_state") or "").strip().upper()
    one_side_thin_risk = 0.0
    if live_balance_txt in {"THIN", "ONE_SIDED", "1SIDE", "MIXED", "PAIR_ISSUE"} or pair_truth_txt in {
        "PAIR_ONE_SIDED",
        "ONE_SIDED",
        "PAIR_ISSUE",
        "THIN",
    }:
        one_side_thin_risk = 0.88 if live_balance_txt in {"THIN", "ONE_SIDED", "1SIDE"} or pair_truth_txt in {"PAIR_ONE_SIDED", "ONE_SIDED"} else 0.58
    truth_tier_txt = str(sig.get("source_alignment_truth_tier") or "").strip().upper()
    stale_quote_risk = 0.0
    if truth_tier_txt in {"NO_TRUTH", "MIXED_PAIR"}:
        stale_quote_risk = 0.85
    elif truth_tier_txt in {"HOLD_PAIR", "LTP_ONLY"}:
        stale_quote_risk = 0.52
    opposite_selection_conf = _float(
        sig,
        "pe_selection_confidence" if side == "CE" else "ce_selection_confidence",
        50.0,
    )

    selected_quality_norm = clamp(tradeability_score / 100.0, 0.0, 1.0)
    opposite_quality_norm = clamp(
        (float(opposite_selection_conf) if opposite_selection_conf is not None else 50.0) / 100.0,
        0.0,
        1.0,
    )
    ce_quality_norm = selected_quality_norm if side == "CE" else opposite_quality_norm
    pe_quality_norm = selected_quality_norm if side == "PE" else opposite_quality_norm
    ce_trade_score_norm = clamp(_float(sig, "ce_trade_score_raw", 50.0) / 100.0, 0.0, 1.0)
    pe_trade_score_norm = clamp(_float(sig, "pe_trade_score_raw", 50.0) / 100.0, 0.0, 1.0)
    net_power_signed = clamp(
        0.45 * htf_gap
        + 0.25 * ltf_gap
        + 0.20 * impact_flow_signed
        + 0.10 * inventory_pressure_signed,
        -1.0,
        1.0,
    )
    dir_er_15m_signed = _float(sig, "dir_er_15m_signed", side_sign * max(0.0, abs(impact_flow_signed)))
    dir_er_1h_signed = _float(sig, "dir_er_1h_signed", htf_gap)
    dir_er_4h_signed = _float(sig, "dir_er_4h_signed", htf_gap)
    observer_surface = compute_market_mechanics_surface(
        {
            "side": side,
            "price": current_underlying,
            "accept_zone_low": _float(plan, "accept_zone_low", _float(sig, "accept_zone_low", current_underlying)),
            "accept_zone_high": _float(plan, "accept_zone_high", _float(sig, "accept_zone_high", current_underlying)),
            "nearest_liquidity_above": _float(plan, "nearest_liquidity_above", _float(sig, "nearest_liquidity_above", current_underlying)),
            "nearest_liquidity_below": _float(plan, "nearest_liquidity_below", _float(sig, "nearest_liquidity_below", current_underlying)),
            "next_liquidity_above": _float(plan, "next_liquidity_above", _float(sig, "next_liquidity_above", current_underlying)),
            "next_liquidity_below": _float(plan, "next_liquidity_below", _float(sig, "next_liquidity_below", current_underlying)),
            "absorption_support_norm": absorption_norm,
            "anchor_accept_state_norm": clamp(_float(sig, "anchor_accept_state_norm", 50.0) / 100.0, 0.0, 1.0)
            if "anchor_accept_state_norm" in sig
            else clamp(_float(sig, "anchor_15m_accept_reject_state_code", 0.0) / 4.0 + 0.5, 0.0, 1.0),
            "effort_velocity_sync_norm": _score_mean(
                _float(sig, "effort_velocity_sync_norm", 50.0) * 100.0 if "effort_velocity_sync_norm" in sig else 100.0 * clamp((abs(htf_gap) + abs(ltf_gap)) / 2.0, 0.0, 1.0),
                100.0 * clamp((abs(impact_flow_signed) + abs(inventory_pressure_signed)) / 2.0, 0.0, 1.0),
            )
            / 100.0,
            "flow_persistence_norm": persistence_norm,
            "vacuum_norm": vacuum_norm,
            "flow_toxicity_norm": toxicity_norm,
            "execution_friction_norm": execution_friction,
            "fragility_norm": fragility_norm,
            "stale_quote_risk_norm": stale_quote_risk,
            "one_side_thin_risk_norm": one_side_thin_risk,
            "net_power_mtf_signed": net_power_signed,
            "impact_flow_signed": impact_flow_signed,
            "money_flow_stack_signed": money_flow_stack_signed,
            "inventory_pressure_signed": inventory_pressure_signed,
            "liquidity_gap_signed": htf_gap,
            "htf_gap_signed": htf_gap,
            "ltf_gap_signed": ltf_gap,
            "dir_er_15m_signed": dir_er_15m_signed,
            "dir_er_1h_signed": dir_er_1h_signed,
            "dir_er_4h_signed": dir_er_4h_signed,
            "trap_15m_norm": _float(sig, "trap_15m_norm", fragility_norm),
            "trap_1h_norm": _float(sig, "trap_1h_norm", fragility_norm),
            "trap_4h_norm": _float(sig, "trap_4h_norm", fragility_norm),
            "setup_failed_auction_flag": 1.0 if str(plan.get("setup_class") or plan.get("trade_grade") or "").strip().upper() == "FAILED_AUCTION" else 0.0,
            "ce_contract_quality_norm": ce_quality_norm,
            "pe_contract_quality_norm": pe_quality_norm,
            "ce_trade_score_raw_norm": ce_trade_score_norm,
            "pe_trade_score_raw_norm": pe_trade_score_norm,
        }
    )

    # Mechanics-first hybrid mode:
    # keep operator mechanics as authority and use model probabilities as a thin calibrator.
    mode_raw = str(runtime_cfg.get("mode") or "mechanics_first_hybrid_v1").strip().lower()
    mechanics_mode_active = mode_raw not in {"legacy_confidence_v1", "legacy", "legacy_v1"}
    mechanics_weight = clamp(_float(runtime_cfg, "mechanics_weight", 0.78), 0.0, 1.0)
    xgb_weight = clamp(_float(runtime_cfg, "xgb_weight", 0.22), 0.0, 1.0)
    total_weight = mechanics_weight + xgb_weight
    if total_weight <= 0.0:
        mechanics_weight = 0.78
        xgb_weight = 0.22
        total_weight = 1.0
    mechanics_weight /= total_weight
    xgb_weight /= total_weight

    direction_prob = clamp(_float(sig, "direction_probability", 0.5), 0.0, 1.0)
    blast_prob = clamp(_float(sig, "blast_probability", 0.0), 0.0, 1.0)
    selected_side_prob = direction_prob if side == "CE" else (1.0 - direction_prob if side == "PE" else 0.5)
    xgb_side_conf = clamp((0.65 * selected_side_prob + 0.35 * blast_prob) * 100.0, 0.0, 100.0)
    xgb_path_conf = clamp((0.55 * blast_prob + 0.45 * selected_side_prob) * 100.0, 0.0, 100.0)
    xgb_timing_conf = clamp((0.50 * blast_prob + 0.25 * selected_side_prob + 0.25 * (speed_score / 100.0)) * 100.0, 0.0, 100.0)

    mechanics_side_alignment = clamp(
        side_sign
        * (
            0.38 * htf_gap
            + 0.24 * ltf_gap
            + 0.20 * impact_flow_signed
            + 0.18 * inventory_pressure_signed
        ),
        -1.0,
        1.0,
    )
    mechanics_side_conf = clamp(
        50.0 + 38.0 * mechanics_side_alignment + 12.0 * (cross_asset_agreement - 0.5) + 8.0 * (1.0 - fragility_norm),
        0.0,
        100.0,
    )
    mechanics_path_conf = _score_mean(
        100.0 * (1.0 - fragility_norm),
        100.0 * replenishment_norm,
        100.0 * cross_asset_agreement,
        speed_score,
        grade_score,
    )
    mechanics_execution_conf = _score_mean(
        tradeability_score,
        spread_penalty_score,
        100.0 * (1.0 - execution_friction),
        100.0 * (1.0 - pin_risk),
        feed_score,
    )
    mechanics_risk_conf = _score_mean(
        100.0 * (1.0 - fragility_norm),
        100.0 * replenishment_norm,
        100.0 * (1.0 - toxicity_norm),
        truth_score,
    )
    mechanics_timing_conf = _score_mean(
        speed_score,
        100.0 * replenishment_norm,
        100.0 * (1.0 - fragility_norm),
        100.0 * cross_asset_agreement,
    )
    mechanics_stress_pct = clamp(
        100.0 * ((0.45 * impact_depth_stress) + (0.35 * fragility_norm) + (0.20 * execution_friction)),
        0.0,
        100.0,
    )

    if mechanics_mode_active:
        side_confidence = _score_mean(
            mechanics_side_conf * mechanics_weight + xgb_side_conf * xgb_weight,
            grade_score * 0.25 + 72.0,
            truth_score * 0.20 + 64.0,
        )
        path_confidence = _score_mean(
            mechanics_path_conf * mechanics_weight + xgb_path_conf * xgb_weight,
            bottom_state_score,
        )
        execution_confidence = _score_mean(
            mechanics_execution_conf,
            execution_confidence,
            100.0 if max_pay_ok else 16.0,
            100.0 if gate_reason == "" else 40.0,
        )
        risk_confidence = _score_mean(
            mechanics_risk_conf,
            risk_confidence,
            100.0 - mechanics_stress_pct,
        )
        timing_confidence = _score_mean(
            mechanics_timing_conf * mechanics_weight + xgb_timing_conf * xgb_weight,
            timing_confidence,
        )

        stress_block_enabled = bool(runtime_cfg.get("stress_block_enabled", True))
        stress_block_threshold = clamp(_float(runtime_cfg, "stress_block_threshold_pct", 78.0), 40.0, 99.0)
        stress_fragility_min = clamp(_float(runtime_cfg, "stress_fragility_min_pct", 70.0), 30.0, 100.0)
        stress_replenishment_max = clamp(_float(runtime_cfg, "stress_replenishment_max_pct", 45.0), 0.0, 100.0)
        if (
            stress_block_enabled
            and not simple_conf_allow
            and gate_state == GATE_ALLOW
            and mechanics_stress_pct >= stress_block_threshold
            and (fragility_norm * 100.0) >= stress_fragility_min
            and (replenishment_norm * 100.0) <= stress_replenishment_max
        ):
            gate_state = "BLOCK"
            gate_reason = "mechanics_stress_block"
            allowed = False

        base_barrier_score = _score_mean(side_confidence, path_confidence, execution_confidence, risk_confidence)
        allow_penalty = 0.0 if allowed else -28.0
        p_hit_1p3x = clamp(
            base_barrier_score
            + _probability_bonus_for_reach(0.30, t1_option_pct, t2_option_pct)
            + speed_bonus
            + grade_bonus
            + allow_penalty,
            0.0,
            99.0,
        )
        p_hit_1p5x = clamp(
            base_barrier_score
            + _probability_bonus_for_reach(0.50, t1_option_pct, t2_option_pct)
            + speed_bonus
            + grade_bonus
            + allow_penalty
            - 6.0,
            0.0,
            99.0,
        )
        p_hit_2p0x = clamp(
            base_barrier_score
            + _probability_bonus_for_reach(1.00, t1_option_pct, t2_option_pct)
            + speed_bonus
            + grade_bonus
            + allow_penalty
            - 16.0,
            0.0,
            99.0,
        )
        p_hit_1p5x = min(p_hit_1p3x, p_hit_1p5x)
        p_hit_2p0x = min(p_hit_1p5x, p_hit_2p0x)
        p_fail_before_1p3x = clamp(100.0 - p_hit_1p3x + (100.0 - risk_confidence) * 0.18, 1.0, 99.0)
        p_fail_after_1p3_before_1p5 = clamp(max(0.0, p_hit_1p3x - p_hit_1p5x), 0.0, 99.0)

    dow_primary_signed = clamp(
        0.55 * dir_er_4h_signed + 0.30 * dir_er_1h_signed + 0.15 * dir_er_15m_signed,
        -1.0,
        1.0,
    )
    dow_secondary_signed = clamp(0.70 * dir_er_15m_signed + 0.30 * dir_er_1h_signed, -1.0, 1.0)
    dow_signal_coverage = max(
        abs(dow_primary_signed),
        abs(dow_secondary_signed),
        abs(htf_gap),
        abs(ltf_gap),
        abs(impact_flow_signed),
        abs(inventory_pressure_signed),
    )
    dow_sparse_signal = dow_signal_coverage < 0.08
    dow_sparse_barrier_score = _score_mean(side_confidence, path_confidence, execution_confidence, risk_confidence)
    dow_sparse_neutral_abstain = (
        allowed
        and dow_sparse_signal
        and abs(mechanics_side_alignment) < 0.08
        and dow_sparse_barrier_score < 70.0
    )
    if dow_sparse_neutral_abstain:
        dow_primary_state = "RANGE"
        dow_secondary_state = "NORMAL"
        dow_confirmation_state = "NON_CONFIRMED"
        dow_volume_confirm_state = "FADE"
        dow_reversal_state = "REVERSAL_CANDIDATE"
        dow_primary_signed = 0.0
        dow_secondary_signed = 0.0
        allowed = False
        gate_state = "BLOCK"
        gate_reason = _merge_reason_token(gate_reason, "dow_sparse_neutral_abstain")
    elif dow_sparse_signal and side_sign != 0.0:
        dow_primary_state = "UP" if side_sign > 0 else "DOWN"
        dow_secondary_state = "NORMAL"
        dow_confirmation_state = "CONFIRMED" if path_confidence >= 58.0 and execution_confidence >= 55.0 else "NON_CONFIRMED"
        dow_volume_confirm_state = "CONFIRM" if replenishment_norm >= 0.45 and fragility_norm <= 0.68 else "FADE"
        dow_reversal_state = "INTACT" if fragility_norm <= 0.70 else "REVERSAL_CANDIDATE"
        dow_primary_signed = side_sign * max(0.08, abs(dow_primary_signed))
        dow_secondary_signed = side_sign * max(0.08, abs(dow_secondary_signed))
    else:
        dow_primary_state = _dow_primary_state(dow_primary_signed)
        dow_secondary_state = _dow_secondary_state(dow_primary_state, dow_secondary_signed)
        dow_confirmation_state = _dow_confirmation_state(
            primary_signed=dow_primary_signed,
            cross_asset_agreement=cross_asset_agreement,
            ltf_gap=ltf_gap,
            impact_flow_signed=impact_flow_signed,
            inventory_pressure_signed=inventory_pressure_signed,
        )
        dow_volume_confirm_state = _dow_volume_confirm_state(
            primary_state=dow_primary_state,
            persistence_norm=persistence_norm,
            replenishment_norm=replenishment_norm,
            fragility_norm=fragility_norm,
            impact_flow_signed=impact_flow_signed,
            inventory_pressure_signed=inventory_pressure_signed,
        )
        dow_reversal_state = _dow_reversal_state(
            primary_state=dow_primary_state,
            secondary_state=dow_secondary_state,
            confirmation_state=dow_confirmation_state,
            fragility_norm=fragility_norm,
            impact_flow_signed=impact_flow_signed,
            inventory_pressure_signed=inventory_pressure_signed,
        )
    dow_gate_pass = (
        dow_primary_state in {"UP", "DOWN"}
        and dow_secondary_state == "NORMAL"
        and dow_confirmation_state == "CONFIRMED"
        and dow_volume_confirm_state == "CONFIRM"
        and dow_reversal_state == "INTACT"
    )
    dow_gate_reason = (
        "dow_sparse_neutral_abstain"
        if dow_sparse_neutral_abstain
        else "dow_sparse_fallback_confirmed"
        if dow_sparse_signal and dow_gate_pass
        else "dow_confirmed"
    )
    if not dow_gate_pass:
        reason_tokens: list[str] = []
        if dow_sparse_neutral_abstain:
            reason_tokens.append("dow_sparse_neutral_abstain")
        if dow_primary_state == "RANGE":
            reason_tokens.append("dow_primary_range")
        if dow_secondary_state == "COUNTERTREND":
            reason_tokens.append("dow_secondary_countertrend")
        if dow_confirmation_state != "CONFIRMED":
            reason_tokens.append("dow_confirmation_fail")
        if dow_volume_confirm_state != "CONFIRM":
            reason_tokens.append("dow_volume_fade")
        if dow_reversal_state != "INTACT":
            reason_tokens.append("dow_reversal_risk")
        dow_gate_reason = "|".join(reason_tokens) if reason_tokens else "dow_gate_fail"
    dow_primary_strength = clamp(abs(dow_primary_signed) / 0.45, 0.0, 1.0)
    dow_state_score_pct = clamp(
        100.0
        * (
            0.30 * dow_primary_strength
            + 0.24 * (1.0 if dow_confirmation_state == "CONFIRMED" else 0.0)
            + 0.20 * (1.0 if dow_volume_confirm_state == "CONFIRM" else 0.0)
            + 0.14 * (1.0 if dow_reversal_state == "INTACT" else 0.0)
            + 0.12 * (1.0 if dow_secondary_state == "NORMAL" else 0.0)
        ),
        0.0,
        100.0,
    )
    if allowed and not dow_gate_pass and not simple_conf_allow:
        gate_state = "BLOCK"
        gate_reason = _merge_reason_token(gate_reason, dow_gate_reason)
        allowed = False
        # Preserve probabilities as informational, but mark gating clearly as non-tradable.
        allow_penalty = -28.0

    underlying_entry = current_underlying
    sign = 1.0 if side == "CE" else -1.0 if side == "PE" else 0.0
    t1_underlying_points = _float(plan, "t1_underlying_points", 0.0)
    t2_underlying_points = _float(plan, "t2_underlying_points", max(t1_underlying_points, 0.0))
    invalidation_underlying = _float(plan, "invalidation_underlying", underlying_entry)

    underlying_mid = underlying_entry + sign * max(0.0, t1_underlying_points) * 0.55
    underlying_high = underlying_entry + sign * max(0.0, t2_underlying_points)
    option_q10 = max(0.01, entry_price * (1.0 - (adverse_excursion_pct_q50 / 100.0)))
    option_q50 = max(entry_price, fair_price + max(0.0, _float(plan, "t1_option_price", fair_price) - fair_price) * 0.55)
    option_q90 = max(option_q50, _float(plan, "t2_option_price", option_q50))

    publish_score = _score_mean(
        side_confidence,
        path_confidence,
        execution_confidence,
        risk_confidence,
        timing_confidence,
    )
    publish_grade = _publish_grade(publish_score)

    virtual_class = "NO_TRADE"
    virtual_state = "IDLE"
    virtual_reason = gate_reason or "contract_not_ready"
    if allowed:
        eta_2_p50 = eta_2p0x.get("p50")
        eta_15_p50 = eta_1p5x.get("p50")
        eta_13_p50 = eta_1p3x.get("p50")
        if (
            p_hit_2p0x >= 30.0
            and path_confidence >= 60.0
            and risk_confidence >= 58.0
            and dow_confirmation_state == "CONFIRMED"
            and dow_volume_confirm_state == "CONFIRM"
            and eta_15_p50 is not None
            and float(eta_15_p50) <= 22.0
        ):
            virtual_class = "RUNNER_2P0X"
            virtual_state = "ARMED"
            virtual_reason = "runner_extension_ready"
        elif (
            p_hit_1p5x >= 55.0
            and execution_confidence >= 60.0
            and risk_confidence >= 55.0
            and eta_15_p50 is not None
            and float(eta_15_p50) <= 20.0
        ):
            virtual_class = "FULL_1P5X"
            virtual_state = "ARMED"
            virtual_reason = "primary_buyer_target_ready"
        elif (
            p_hit_1p3x >= 65.0
            and execution_confidence >= 55.0
            and eta_13_p50 is not None
            and float(eta_13_p50) <= 12.0
        ):
            virtual_class = "PROBE_1P3X"
            virtual_state = "ARMED"
            virtual_reason = "probe_ready"
        else:
            virtual_reason = "confidence_or_eta_not_clean"
        if eta_2_p50 is None and virtual_class == "RUNNER_2P0X":
            virtual_class = "FULL_1P5X"
            virtual_reason = "runner_eta_unresolved"

    soft_risk_advisory = _soft_risk_advisory(
        publish_score=float(publish_score),
        publish_grade=publish_grade,
        gate_state=gate_state,
        gate_reason=gate_reason,
        mechanics_stress_pct=float(mechanics_stress_pct),
        mechanics_side_alignment=float(mechanics_side_alignment),
        replenishment_pct=float(replenishment_norm * 100.0),
        fragility_pct=float(fragility_norm * 100.0),
        execution_friction_pct=float(execution_friction * 100.0),
        pin_risk_pct=float(pin_risk * 100.0),
        cross_asset_agreement_pct=float(cross_asset_agreement * 100.0),
    )

    return {
        "version": "option_buyer_multi_output_v1",
        "engine_mode": mode_raw,
        "side": side,
        "publish_grade": publish_grade,
        "publish_score_pct": round(float(publish_score), 2),
        "gate_state": gate_state,
        "gate_reason": gate_reason,
        "entry_price": round(float(entry_price), 4),
        "entry_option_fair_price": _round_or_none(fair_price),
        "entry_option_max_pay": _round_or_none(max_pay),
        "invalidation_underlying": _round_or_none(invalidation_underlying),
        "confidence_vector": {
            "side_confidence_pct": round(float(side_confidence), 2),
            "path_confidence_pct": round(float(path_confidence), 2),
            "execution_confidence_pct": round(float(execution_confidence), 2),
            "timing_confidence_pct": round(float(timing_confidence), 2),
            "risk_confidence_pct": round(float(risk_confidence), 2),
        },
        "barrier_probabilities_pct": {
            "p_hit_1p3x": round(float(p_hit_1p3x), 2),
            "p_hit_1p5x": round(float(p_hit_1p5x), 2),
            "p_hit_2p0x": round(float(p_hit_2p0x), 2),
            "p_fail_before_1p3x": round(float(p_fail_before_1p3x), 2),
            "p_fail_after_1p3_before_1p5": round(float(p_fail_after_1p3_before_1p5), 2),
        },
        "eta_minutes": {
            "1p3x": eta_1p3x,
            "1p5x": eta_1p5x,
            "2p0x": eta_2p0x,
        },
        "path_bands": {
            "underlying_q10_low": _round_or_none(min(underlying_entry, invalidation_underlying)),
            "underlying_q50_mid": _round_or_none(underlying_mid),
            "underlying_q90_high": _round_or_none(underlying_high),
            "option_q10_low": _round_or_none(option_q10),
            "option_q50_mid": _round_or_none(option_q50),
            "option_q90_high": _round_or_none(option_q90),
        },
        "mae_mfe_bands_pct": {
            "mae_q50_pct": round(float(adverse_excursion_pct_q50), 2),
            "mae_q90_pct": round(float(adverse_excursion_pct_q90), 2),
            "mfe_q50_pct": round(float(mfe_q50_pct), 2),
            "mfe_q90_pct": round(float(mfe_q90_pct), 2),
        },
        "market_mechanics": {
            "impact_flow_signed": round(float(impact_flow_signed), 4),
            "impact_depth_stress_pct": round(float(impact_depth_stress * 100.0), 2),
            "stress_score_pct": round(float(mechanics_stress_pct), 2),
            "replenishment_pct": round(float(replenishment_norm * 100.0), 2),
            "fragility_pct": round(float(fragility_norm * 100.0), 2),
            "inventory_pressure_signed": round(float(inventory_pressure_signed), 4),
            "execution_friction_pct": round(float(execution_friction * 100.0), 2),
            "pin_risk_pct": round(float(pin_risk * 100.0), 2),
            "cross_asset_agreement_pct": round(float(cross_asset_agreement * 100.0), 2),
            "selected_side_alignment_signed": round(float(mechanics_side_alignment), 4),
            "session_regime": session_regime,
        },
        "dow_context": {
            "primary_state": dow_primary_state,
            "secondary_state": dow_secondary_state,
            "confirmation_state": dow_confirmation_state,
            "volume_confirm_state": dow_volume_confirm_state,
            "reversal_state": dow_reversal_state,
            "primary_signed": round(float(dow_primary_signed), 4),
            "secondary_signed": round(float(dow_secondary_signed), 4),
            "signal_coverage_pct": round(float(dow_signal_coverage * 100.0), 2),
            "sparse_signal": bool(dow_sparse_signal),
            "neutral_abstain": bool(dow_sparse_neutral_abstain),
            "state_score_pct": round(float(dow_state_score_pct), 2),
            "gate_pass": bool(dow_gate_pass),
            "gate_reason": str(dow_gate_reason or ""),
        },
        "observer_surface": {
            "hint_label": str(observer_surface.get("zone_action_label") or "ZONE_NEUTRAL"),
            "selected_side_power_pct": round(
                float(
                    observer_surface.get(
                        "ce_demand_bounce_score" if side == "CE" else "pe_breakdown_pressure_score",
                        0.0,
                    )
                )
                * 100.0,
                2,
            ),
            "demand_bounce_power_pct": round(float(observer_surface.get("ce_demand_bounce_score", 0.0)) * 100.0, 2),
            "pe_breakdown_pressure_pct": round(float(observer_surface.get("pe_breakdown_pressure_score", 0.0)) * 100.0, 2),
            "vacuum_zone_edge_pct": round(float(observer_surface.get("vacuum_zone_edge_score", 0.0)) * 100.0, 2),
            "support_anchor_below_pct": round(float(observer_surface.get("support_anchor_below_score", 0.0)) * 100.0, 2),
            "vacuum_above_support_pct": round(float(observer_surface.get("vacuum_above_support_score", 0.0)) * 100.0, 2),
            "support_reclaim_advantage_pct": round(float(observer_surface.get("support_reclaim_advantage_score", 0.0)) * 100.0, 2),
            "support_break_risk_pct": round(float(observer_surface.get("support_break_risk_norm", 0.0)) * 100.0, 2),
            "support_anchor_price": _round_or_none(observer_surface.get("support_anchor_price")),
            "resistance_anchor_price": _round_or_none(observer_surface.get("resistance_anchor_price")),
            "zone_no_power_risk_pct": round(float(observer_surface.get("zone_no_power_risk_norm", 0.0)) * 100.0, 2),
            "one_side_thin_risk_pct": round(float(observer_surface.get("one_side_thin_risk_norm", 0.0)) * 100.0, 2),
            "stale_quote_risk_pct": round(float(observer_surface.get("stale_quote_risk_norm", 0.0)) * 100.0, 2),
            "ce_formula_verified": True,
            "pe_formula_proven": False,
        },
        "calibration": {
            "mechanics_weight": round(float(mechanics_weight), 4),
            "xgb_weight": round(float(xgb_weight), 4),
            "xgb_selected_side_prob_pct": round(float(xgb_side_conf), 2),
            "xgb_path_prob_pct": round(float(xgb_path_conf), 2),
        },
        "soft_risk_advisory": soft_risk_advisory,
        "virtual_trade_policy": {
            "class": virtual_class,
            "state": virtual_state,
            "reason": virtual_reason,
            "open_allowed": bool(virtual_class != "NO_TRADE"),
            "warmup_target_multiple": 1.30,
            "primary_target_multiple": 1.50,
            "runner_target_multiple": 2.00,
        },
    }


def flatten_prediction_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    payload = contract if isinstance(contract, Mapping) else {}
    conf = payload.get("confidence_vector") if isinstance(payload.get("confidence_vector"), Mapping) else {}
    probs = payload.get("barrier_probabilities_pct") if isinstance(payload.get("barrier_probabilities_pct"), Mapping) else {}
    eta = payload.get("eta_minutes") if isinstance(payload.get("eta_minutes"), Mapping) else {}
    eta_13 = eta.get("1p3x") if isinstance(eta.get("1p3x"), Mapping) else {}
    eta_15 = eta.get("1p5x") if isinstance(eta.get("1p5x"), Mapping) else {}
    eta_20 = eta.get("2p0x") if isinstance(eta.get("2p0x"), Mapping) else {}
    mech = payload.get("market_mechanics") if isinstance(payload.get("market_mechanics"), Mapping) else {}
    dow = payload.get("dow_context") if isinstance(payload.get("dow_context"), Mapping) else {}
    observer = payload.get("observer_surface") if isinstance(payload.get("observer_surface"), Mapping) else {}
    policy = payload.get("virtual_trade_policy") if isinstance(payload.get("virtual_trade_policy"), Mapping) else {}
    soft = payload.get("soft_risk_advisory") if isinstance(payload.get("soft_risk_advisory"), Mapping) else {}
    soft_score = _round_or_none(soft.get("risk_score_pct"), 2)
    return {
        "prediction_contract_version": str(payload.get("version") or ""),
        "prediction_contract_engine_mode": str(payload.get("engine_mode") or ""),
        "prediction_contract_publish_grade": str(payload.get("publish_grade") or ""),
        "prediction_contract_publish_score_pct": _round_or_none(payload.get("publish_score_pct"), 2),
        "prediction_contract_gate_state": str(payload.get("gate_state") or ""),
        "prediction_contract_gate_reason": str(payload.get("gate_reason") or ""),
        "side_confidence_pct": _round_or_none(conf.get("side_confidence_pct"), 2),
        "path_confidence_pct": _round_or_none(conf.get("path_confidence_pct"), 2),
        "execution_confidence_pct": _round_or_none(conf.get("execution_confidence_pct"), 2),
        "timing_confidence_pct": _round_or_none(conf.get("timing_confidence_pct"), 2),
        "risk_confidence_pct": _round_or_none(conf.get("risk_confidence_pct"), 2),
        "target_confidence_1p3x_pct": _round_or_none(probs.get("p_hit_1p3x"), 2),
        "target_confidence_1p5x_pct": _round_or_none(probs.get("p_hit_1p5x"), 2),
        "target_confidence_2p0x_pct": _round_or_none(probs.get("p_hit_2p0x"), 2),
        "eta_1p3x_p50_min": _round_or_none(eta_13.get("p50"), 4),
        "eta_1p3x_p75_min": _round_or_none(eta_13.get("p75"), 4),
        "eta_1p5x_p50_min": _round_or_none(eta_15.get("p50"), 4),
        "eta_1p5x_p75_min": _round_or_none(eta_15.get("p75"), 4),
        "eta_2p0x_p50_min": _round_or_none(eta_20.get("p50"), 4),
        "eta_2p0x_p75_min": _round_or_none(eta_20.get("p75"), 4),
        "entry_option_fair_price": _round_or_none(payload.get("entry_option_fair_price")),
        "entry_option_max_pay": _round_or_none(payload.get("entry_option_max_pay")),
        "mechanics_impact_flow_signed": _round_or_none(mech.get("impact_flow_signed"), 4),
        "mechanics_impact_depth_stress_pct": _round_or_none(mech.get("impact_depth_stress_pct"), 2),
        "mechanics_stress_score_pct": _round_or_none(mech.get("stress_score_pct"), 2),
        "mechanics_replenishment_pct": _round_or_none(mech.get("replenishment_pct"), 2),
        "mechanics_fragility_pct": _round_or_none(mech.get("fragility_pct"), 2),
        "mechanics_inventory_pressure_signed": _round_or_none(mech.get("inventory_pressure_signed"), 4),
        "mechanics_execution_friction_pct": _round_or_none(mech.get("execution_friction_pct"), 2),
        "mechanics_pin_risk_pct": _round_or_none(mech.get("pin_risk_pct"), 2),
        "mechanics_cross_asset_agreement_pct": _round_or_none(mech.get("cross_asset_agreement_pct"), 2),
        "mechanics_selected_side_alignment_signed": _round_or_none(mech.get("selected_side_alignment_signed"), 4),
        "mechanics_session_regime": str(mech.get("session_regime") or ""),
        "dow_primary_state": str(dow.get("primary_state") or ""),
        "dow_secondary_state": str(dow.get("secondary_state") or ""),
        "dow_confirmation_state": str(dow.get("confirmation_state") or ""),
        "dow_volume_confirm_state": str(dow.get("volume_confirm_state") or ""),
        "dow_reversal_state": str(dow.get("reversal_state") or ""),
        "dow_primary_signed": _round_or_none(dow.get("primary_signed"), 4),
        "dow_secondary_signed": _round_or_none(dow.get("secondary_signed"), 4),
        "dow_signal_coverage_pct": _round_or_none(dow.get("signal_coverage_pct"), 2),
        "dow_sparse_signal": bool(dow.get("sparse_signal", False)),
        "dow_neutral_abstain": bool(dow.get("neutral_abstain", False)),
        "dow_state_score_pct": _round_or_none(dow.get("state_score_pct"), 2),
        "dow_gate_pass": bool(dow.get("gate_pass", False)),
        "dow_gate_reason": str(dow.get("gate_reason") or ""),
        "observer_hint_label": str(observer.get("hint_label") or ""),
        "observer_selected_side_power_pct": _round_or_none(observer.get("selected_side_power_pct"), 2),
        "observer_demand_bounce_power_pct": _round_or_none(observer.get("demand_bounce_power_pct"), 2),
        "observer_pe_breakdown_pressure_pct": _round_or_none(observer.get("pe_breakdown_pressure_pct"), 2),
        "observer_vacuum_zone_edge_pct": _round_or_none(observer.get("vacuum_zone_edge_pct"), 2),
        "observer_support_anchor_below_pct": _round_or_none(observer.get("support_anchor_below_pct"), 2),
        "observer_vacuum_above_support_pct": _round_or_none(observer.get("vacuum_above_support_pct"), 2),
        "observer_support_reclaim_advantage_pct": _round_or_none(observer.get("support_reclaim_advantage_pct"), 2),
        "observer_support_break_risk_pct": _round_or_none(observer.get("support_break_risk_pct"), 2),
        "observer_support_anchor_price": _round_or_none(observer.get("support_anchor_price")),
        "observer_resistance_anchor_price": _round_or_none(observer.get("resistance_anchor_price")),
        "observer_contract_support_anchor_price": _round_or_none(observer.get("contract_support_anchor_price")),
        "observer_contract_support_anchor_gap_pct": _round_or_none(observer.get("contract_support_anchor_gap_pct"), 2),
        "observer_contract_bounce_memory_pct": _round_or_none(observer.get("contract_bounce_memory_pct"), 2),
        "observer_contract_support_anchor_strength_pct": _round_or_none(
            observer.get("contract_support_anchor_strength_pct"), 2
        ),
        "observer_contract_support_anchor_break_risk_pct": _round_or_none(
            observer.get("contract_support_anchor_break_risk_pct"), 2
        ),
        "observer_contract_support_anchor_rr_1p5x": _round_or_none(
            observer.get("contract_support_anchor_rr_1p5x"), 2
        ),
        "observer_contract_support_anchor_rr_2p0x": _round_or_none(
            observer.get("contract_support_anchor_rr_2p0x"), 2
        ),
        "observer_contract_support_anchor_label": str(observer.get("contract_support_anchor_label") or ""),
        "observer_contract_support_anchor_live_bar_count": _int_or_zero(
            observer.get("contract_support_anchor_live_bar_count")
        ),
        "observer_zone_no_power_risk_pct": _round_or_none(observer.get("zone_no_power_risk_pct"), 2),
        "observer_one_side_thin_risk_pct": _round_or_none(observer.get("one_side_thin_risk_pct"), 2),
        "observer_stale_quote_risk_pct": _round_or_none(observer.get("stale_quote_risk_pct"), 2),
        "observer_ce_formula_verified": bool(observer.get("ce_formula_verified", True)),
        "observer_pe_formula_proven": bool(observer.get("pe_formula_proven", False)),
        "soft_risk_tier": str(soft.get("tier") or ""),
        "soft_risk_score": soft_score,
        "soft_risk_score_pct": soft_score,
        "suggested_size_mult": _round_or_none(soft.get("suggested_size_mult"), 2),
        "tier_action_note": str(soft.get("action_note") or ""),
        "soft_risk_profile_name": str(soft.get("profile_name") or ""),
        "soft_risk_observer_only": bool(soft.get("observer_only", False)),
        "auto_virtual_trade_class": str(policy.get("class") or ""),
        "auto_virtual_trade_state": str(policy.get("state") or ""),
        "auto_virtual_trade_reason": str(policy.get("reason") or ""),
    }
