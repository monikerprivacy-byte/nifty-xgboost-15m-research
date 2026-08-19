from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from utils.operator_contract import GATE_ALLOW, GATE_BLOCK, clamp


@dataclass(frozen=True)
class HardLiquidityGates:
    min_oi: float = 500.0
    max_spread_pct: float = 0.05
    max_quote_age_sec: float = 60.0
    min_contract_quality: float = 45.0


HARD_LIQUIDITY_GATES = HardLiquidityGates()


@dataclass(frozen=True)
class ScenarioParams:
    eta_multiplier: float
    delta_multiplier: float
    theta_multiplier: float
    iv_penalty: float


SCENARIO_FAST = ScenarioParams(
    eta_multiplier=0.50,
    delta_multiplier=1.20,
    theta_multiplier=0.50,
    iv_penalty=0.00,
)
SCENARIO_BASE = ScenarioParams(
    eta_multiplier=1.00,
    delta_multiplier=1.00,
    theta_multiplier=1.00,
    iv_penalty=0.03,
)
SCENARIO_SLOW = ScenarioParams(
    eta_multiplier=2.00,
    delta_multiplier=0.80,
    theta_multiplier=2.00,
    iv_penalty=0.08,
)
SCENARIOS: dict[str, ScenarioParams] = {
    "fast": SCENARIO_FAST,
    "base": SCENARIO_BASE,
    "slow": SCENARIO_SLOW,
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


def _int_or_zero(payload: Mapping[str, Any], key: str) -> int:
    return max(0, round(_float(payload, key, 0.0)))


def check_hard_liquidity_gates(
    payload: Mapping[str, Any],
    gates: HardLiquidityGates | None = None,
) -> tuple[bool, str]:
    g = gates or HARD_LIQUIDITY_GATES
    oi = _int_or_zero(payload, "oi")
    if oi < g.min_oi:
        return False, f"oi_too_low:{oi}<{g.min_oi}"
    spread_pct = _float(payload, "spread_pct", 0.0)
    if spread_pct > g.max_spread_pct:
        return False, f"spread_too_wide:{spread_pct:.4f}>{g.max_spread_pct}"
    quote_age = _float(payload, "quote_age_sec", 0.0)
    if quote_age > g.max_quote_age_sec:
        return False, f"quote_stale:{quote_age:.0f}s>{g.max_quote_age_sec}"
    cq = _float(payload, "contract_quality_score", 50.0)
    if cq < g.min_contract_quality:
        return False, f"contract_quality_low:{cq:.1f}<{g.min_contract_quality}"
    return True, ""


def _option_translate_for_scenario(
    *,
    forecast_underlying_move_pct: float,
    underlying_price: float,
    eta_minutes: float,
    delta: float,
    gamma: float,
    theta_per_min: float,
    mid_price: float,
    spread_pct: float,
    scenario: ScenarioParams,
) -> dict[str, float]:
    underlying_move_pts = (forecast_underlying_move_pct / 100.0) * underlying_price
    spread_pts = mid_price * spread_pct
    entry_price = mid_price + min(0.35 * spread_pts, 0.08 * mid_price)
    spread_haircut_pts = 0.60 * spread_pts
    delta_eff = clamp(delta * scenario.delta_multiplier, 0.05, 0.95)
    theta_haircut_pts = theta_per_min * eta_minutes * scenario.theta_multiplier
    iv_haircut_pts = mid_price * scenario.iv_penalty
    option_move_delta = underlying_move_pts * delta_eff
    option_move_gamma = 0.5 * gamma * underlying_move_pts * underlying_move_pts
    option_move_pts_pre = option_move_delta + option_move_gamma
    option_move_pts_net = max(0.0, option_move_pts_pre - spread_haircut_pts - theta_haircut_pts - iv_haircut_pts)
    target_price = entry_price + option_move_pts_net
    target_multiple = (target_price / entry_price) if entry_price > 0 else 1.0
    return {
        "entry_price": round(entry_price, 4),
        "target_price": round(target_price, 4),
        "target_multiple": round(target_multiple, 4),
        "option_move_pts_net": round(option_move_pts_net, 4),
        "delta_eff": round(delta_eff, 4),
        "theta_haircut_pts": round(theta_haircut_pts, 4),
        "iv_haircut_pts": round(iv_haircut_pts, 4),
        "eta_effective": round(eta_minutes * scenario.eta_multiplier, 2),
        "underlying_move_pts": round(underlying_move_pts, 4),
    }


def scan_contract(
    payload: Mapping[str, Any],
    *,
    gates: HardLiquidityGates | None = None,
) -> dict[str, Any]:
    gates_pass, gates_reason = check_hard_liquidity_gates(payload, gates)
    if not gates_pass:
        return {
            "feasible": False,
            "gate_reason": gates_reason,
            "scenarios": {},
        }

    underlying_price = max(_float(payload, "underlying_price", 0.0), 0.01)
    forecast_move_pct = _float(payload, "forecast_underlying_move_pct", 0.3)
    eta_minutes = _float(payload, "eta_minutes", 15.0)
    delta = _float(payload, "delta_live", 0.35)
    gamma = _float(payload, "gamma_live", 0.0)
    theta_per_min = abs(_float(payload, "theta_per_min", 0.0))
    mid_price = max(_float(payload, "mid_price", _float(payload, "live_option_last", 0.0)), 0.01)
    spread_pct = _float(payload, "spread_pct", 0.01)
    dte_days = max(_float(payload, "dte_days", 3.0), 1.0)

    scenario_results: dict[str, dict[str, Any]] = {}
    for name, params in SCENARIOS.items():
        eta_scaled = eta_minutes * params.eta_multiplier
        result = _option_translate_for_scenario(
            forecast_underlying_move_pct=forecast_move_pct,
            underlying_price=underlying_price,
            eta_minutes=eta_scaled,
            delta=delta,
            gamma=gamma,
            theta_per_min=theta_per_min,
            mid_price=mid_price,
            spread_pct=spread_pct,
            scenario=params,
        )
        scenario_results[name] = {
            **result,
            "eta_scaled": round(eta_scaled, 2),
        }

    slow_multiple = scenario_results.get("slow", {}).get("target_multiple", 1.0)
    base_multiple = scenario_results.get("base", {}).get("target_multiple", 1.0)
    fast_multiple = scenario_results.get("fast", {}).get("target_multiple", 1.0)

    hits_1p3x = slow_multiple >= 1.30
    hits_1p5x = slow_multiple >= 1.50
    hits_2p0x = slow_multiple >= 2.00

    return {
        "feasible": bool(hits_1p3x),
        "gate_reason": "",
        "scenarios": scenario_results,
        "hits_1p3x": hits_1p3x,
        "hits_1p5x": hits_1p5x,
        "hits_2p0x": hits_2p0x,
        "fast_multiple": round(fast_multiple, 4),
        "base_multiple": round(base_multiple, 4),
        "slow_multiple": round(slow_multiple, 4),
        "dte_days": round(dte_days, 2),
        "delta": round(delta, 4),
        "gamma": round(gamma, 4),
        "theta_per_min": round(theta_per_min, 6),
        "forecast_move_pct": round(forecast_move_pct, 4),
        "underlying_price": round(underlying_price, 2),
    }


def compare_multiple_targets(
    payload: Mapping[str, Any],
    *,
    targets: tuple[float, ...] = (1.3, 1.5, 2.0),
    gates: HardLiquidityGates | None = None,
) -> dict[str, Any]:
    result = scan_contract(payload, gates=gates)
    if not result["feasible"]:
        return result
    feasible_targets: dict[str, bool] = {}
    slow_multiple = result["slow_multiple"]
    for target in targets:
        feasible_targets[f"hit_{target:.1f}x".replace(".", "p")] = slow_multiple >= target
    result["feasible_targets"] = feasible_targets
    return result
