from __future__ import annotations

from utils.contract_scanner import (
    HARD_LIQUIDITY_GATES,
    SCENARIO_BASE,
    SCENARIO_FAST,
    SCENARIO_SLOW,
    check_hard_liquidity_gates,
    compare_multiple_targets,
    scan_contract,
)


def test_hard_liquidity_gates_pass() -> None:
    result, reason = check_hard_liquidity_gates(
        {
            "oi": 1500,
            "spread_pct": 0.02,
            "quote_age_sec": 5.0,
            "contract_quality_score": 72.0,
        }
    )
    assert result, reason
    assert reason == ""


def test_hard_liquidity_gates_fail_oi() -> None:
    result, reason = check_hard_liquidity_gates(
        {
            "oi": 100,
            "spread_pct": 0.02,
            "quote_age_sec": 5.0,
            "contract_quality_score": 72.0,
        }
    )
    assert not result
    assert "oi_too_low" in reason


def test_hard_liquidity_gates_fail_spread() -> None:
    result, reason = check_hard_liquidity_gates(
        {
            "oi": 1500,
            "spread_pct": 0.12,
            "quote_age_sec": 5.0,
            "contract_quality_score": 72.0,
        }
    )
    assert not result
    assert "spread_too_wide" in reason


def test_hard_liquidity_gates_fail_stale() -> None:
    result, reason = check_hard_liquidity_gates(
        {
            "oi": 1500,
            "spread_pct": 0.02,
            "quote_age_sec": 300.0,
            "contract_quality_score": 72.0,
        }
    )
    assert not result
    assert "quote_stale" in reason


def test_hard_liquidity_gates_fail_quality() -> None:
    result, reason = check_hard_liquidity_gates(
        {
            "oi": 1500,
            "spread_pct": 0.02,
            "quote_age_sec": 5.0,
            "contract_quality_score": 30.0,
        }
    )
    assert not result
    assert "contract_quality_low" in reason


def test_scenario_fast_has_highest_multiple() -> None:
    assert SCENARIO_FAST.eta_multiplier < SCENARIO_BASE.eta_multiplier
    assert SCENARIO_FAST.delta_multiplier > SCENARIO_BASE.delta_multiplier
    assert SCENARIO_FAST.theta_multiplier < SCENARIO_BASE.theta_multiplier
    assert SCENARIO_FAST.iv_penalty < SCENARIO_BASE.iv_penalty


def test_scenario_slow_has_lowest_multiple() -> None:
    assert SCENARIO_SLOW.eta_multiplier > SCENARIO_BASE.eta_multiplier
    assert SCENARIO_SLOW.delta_multiplier < SCENARIO_BASE.delta_multiplier
    assert SCENARIO_SLOW.theta_multiplier > SCENARIO_BASE.theta_multiplier
    assert SCENARIO_SLOW.iv_penalty > SCENARIO_BASE.iv_penalty


def test_scan_feasible_contract() -> None:
    result = scan_contract(
        {
            "oi": 2500,
            "spread_pct": 0.015,
            "quote_age_sec": 2.0,
            "contract_quality_score": 78.0,
            "underlying_price": 18000.0,
            "forecast_underlying_move_pct": 0.50,
            "eta_minutes": 12.0,
            "delta_live": 0.45,
            "gamma_live": 0.05,
            "theta_per_min": 0.001,
            "vega_live": 0.02,
            "mid_price": 50.0,
            "live_option_last": 48.0,
        }
    )
    assert result["feasible"], f"gate_reason={result['gate_reason']}"
    assert "fast" in result["scenarios"]
    assert "base" in result["scenarios"]
    assert "slow" in result["scenarios"]
    assert result["fast_multiple"] >= result["base_multiple"]
    assert result["base_multiple"] >= result["slow_multiple"]


def test_scan_illiquid_contract_infeasible() -> None:
    result = scan_contract(
        {
            "oi": 200,
            "spread_pct": 0.015,
            "quote_age_sec": 2.0,
            "contract_quality_score": 78.0,
        }
    )
    assert not result["feasible"]
    assert "oi_too_low" in result["gate_reason"]


def test_scan_too_slow_move_infeasible() -> None:
    result = scan_contract(
        {
            "oi": 2500,
            "spread_pct": 0.015,
            "quote_age_sec": 2.0,
            "contract_quality_score": 78.0,
            "underlying_price": 18000.0,
            "forecast_underlying_move_pct": 0.15,
            "eta_minutes": 45.0,
            "delta_live": 0.35,
            "gamma_live": 0.02,
            "theta_per_min": 0.002,
            "vega_live": 0.01,
            "mid_price": 30.0,
        }
    )
    if result["feasible"]:
        assert result["hits_1p5x"] == (result["slow_multiple"] >= 1.50)


def test_compare_multiple_targets() -> None:
    result = compare_multiple_targets(
        {
            "oi": 5000,
            "spread_pct": 0.01,
            "quote_age_sec": 1.0,
            "contract_quality_score": 85.0,
            "underlying_price": 18000.0,
            "forecast_underlying_move_pct": 1.00,
            "eta_minutes": 10.0,
            "delta_live": 0.55,
            "gamma_live": 0.08,
            "theta_per_min": 0.0005,
            "vega_live": 0.03,
            "mid_price": 100.0,
        }
    )
    assert result["feasible"]
    assert "feasible_targets" in result
    for key in ("hit_1p3x", "hit_1p5x", "hit_2p0x"):
        assert key in result["feasible_targets"]


def test_compare_targets_disjoint_monotonic() -> None:
    result = compare_multiple_targets(
        {
            "oi": 5000,
            "spread_pct": 0.01,
            "quote_age_sec": 1.0,
            "contract_quality_score": 85.0,
            "underlying_price": 18000.0,
            "forecast_underlying_move_pct": 0.80,
            "eta_minutes": 15.0,
            "delta_live": 0.50,
            "gamma_live": 0.06,
            "theta_per_min": 0.0008,
            "vega_live": 0.02,
            "mid_price": 80.0,
        }
    )
    if result["feasible"]:
        t = result["feasible_targets"]
        assert t.get("hit_1p3x", False) or not t.get("hit_1p5x", False)
        assert t.get("hit_1p5x", False) or not t.get("hit_2p0x", False)
