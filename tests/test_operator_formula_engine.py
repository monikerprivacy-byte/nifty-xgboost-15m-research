from __future__ import annotations

from utils.operator_formula_engine import build_trade_plan


def test_build_trade_plan_emits_positive_ce_plan() -> None:
    plan = build_trade_plan(
        "CE",
        {
            "anchor_15m_setup_label": "CONTINUATION_BASE",
            "underlying_ltp": 22105.0,
            "accept_zone_low": 22080.0,
            "accept_zone_high": 22100.0,
            "break_level": 22110.0,
            "pullback_ref": 22095.0,
            "nearest_liquidity_above": 22130.0,
            "next_liquidity_above": 22180.0,
            "nearest_liquidity_below": 22060.0,
            "next_liquidity_below": 22020.0,
            "atr_15m": 18.0,
            "atr_1m": 3.6,
            "delta_live": 0.75,
            "theta_per_min": 0.001,
            "mid_price": 60.0,
            "live_option_last": 60.2,
            "spread_pct": 0.004,
            "dte_days": 1.0,
            "contract_quality_score": 82.0,
            "iv_state": "FAIR",
            "moneyness_bucket": "ATM",
            "velocity_15m_norm": 1.0,
            "flow_persistence_norm": 1.0,
            "agreement_norm": 1.0,
            "regime_norm": 1.0,
            "vacuum_norm": 0.9,
            "friction_norm": 0.03,
        },
    )
    assert plan["entry_mode"] == "pullback_entry"
    assert plan["gate_state"] == "ALLOW"
    assert plan["no_trade_reason"] == ""
    assert plan["t2_option_price"] > plan["t1_option_price"] > plan["entry_option_fair_price"]
    assert plan["trade_grade"] in {"A+", "A", "B"}


def test_build_trade_plan_blocks_max_pay_violation() -> None:
    plan = build_trade_plan(
        "CE",
        {
            "anchor_15m_setup_label": "RECLAIM",
            "underlying_ltp": 22105.0,
            "accept_zone_low": 22090.0,
            "accept_zone_high": 22110.0,
            "break_level": 22112.0,
            "pullback_ref": 22100.0,
            "nearest_liquidity_above": 22140.0,
            "next_liquidity_above": 22190.0,
            "atr_15m": 18.0,
            "atr_1m": 4.0,
            "delta_live": 0.30,
            "theta_per_min": 0.03,
            "mid_price": 100.0,
            "live_option_last": 150.0,
            "spread_pct": 0.012,
            "dte_days": 1.0,
            "contract_quality_score": 82.0,
            "iv_state": "SLIGHTLY_RICH",
            "moneyness_bucket": "ATM",
            "velocity_15m_norm": 0.50,
            "flow_persistence_norm": 0.45,
            "agreement_norm": 0.55,
            "regime_norm": 0.50,
            "vacuum_norm": 0.35,
            "friction_norm": 0.20,
        },
    )
    assert plan["gate_state"] == "BLOCK"
    assert plan["gate_reason"] == "max_pay_violated"
    assert plan["no_trade_reason"] == "max_pay_violated"
