from __future__ import annotations

import asyncio
from datetime import datetime, timedelta

import pytest

from live_gateway import LiveGateway


def _auto_virtual_signal(gateway: LiveGateway) -> dict[str, object]:
    expiry = (gateway._market_now_local() + timedelta(days=1)).date().isoformat()
    return {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": expiry,
        "adjusted_strike": 22000.0,
        "current_price": 100.0,
        "blast_probability": 0.72,
        "selection_confidence_pct": 72.0,
        "composite_confidence_pct": 74.0,
        "entry_confidence_pct": 72.0,
        "target_gain_%": 50.0,
        "stoploss_%": -0.25,
        "rr_ratio": 2.0,
        "lot_size": 25,
        "quantity_freeze": 1800,
        "contract_exchange": "NSE",
        "contract_truth_complete": True,
        "contract_truth_source": "unit_test",
        "contract_truth_note": "complete",
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": datetime.now().isoformat(),
        "manual_virtual_review_only": False,
        "manual_virtual_reliability_grade": "A",
        "manual_virtual_reliability_note": "Exact live side contract quote with complete truth.",
        "prediction_contract": {
            "publish_grade": "A",
            "publish_score_pct": 74.0,
            "gate_state": "ALLOW",
            "gate_reason": "",
        },
        "prediction_contract_publish_grade": "A",
        "prediction_contract_publish_score_pct": 74.0,
        "prediction_contract_gate_state": "ALLOW",
        "prediction_contract_gate_reason": "",
        "target_confidence_1p3x_pct": 68.0,
        "target_confidence_1p5x_pct": 61.0,
        "target_confidence_2p0x_pct": 33.0,
        "eta_1p3x_p50_min": 8.0,
        "eta_1p5x_p50_min": 15.0,
        "eta_2p0x_p50_min": 29.0,
        "auto_virtual_trade_class": "FULL_1P5X",
        "auto_virtual_trade_state": "ARMED",
        "auto_virtual_trade_reason": "full_policy_ready",
        "_auto_virtual_contract_mode": True,
        "_auto_virtual_requested_lots": 1,
        "_auto_virtual_contract_policy_class": "FULL_1P5X",
        "_auto_virtual_contract_policy_reason": "full_policy_ready",
        "_auto_virtual_contract_publish_score_pct": 74.0,
        "_auto_virtual_contract_gate_state": "ALLOW",
        "_auto_virtual_contract_gate_reason": "",
        "_auto_virtual_contract_source": "prediction_contract",
    }


def _mechanics_auto_virtual_signal(gateway: LiveGateway, *, side: str) -> dict[str, object]:
    signal = _auto_virtual_signal(gateway)
    side_u = str(side).strip().upper()
    signal["option_type"] = side_u
    signal["prediction_contract_gate_state"] = "ALLOW"
    signal["prediction_contract_gate_reason"] = ""
    signal["prediction_contract_publish_score_pct"] = 74.0
    signal["path_confidence_pct"] = 66.0
    signal["execution_confidence_pct"] = 68.0
    signal["risk_confidence_pct"] = 64.0
    signal["target_confidence_1p3x_pct"] = 69.0
    signal["target_confidence_1p5x_pct"] = 63.0
    signal["target_confidence_2p0x_pct"] = 38.0
    signal["mechanics_selected_side_alignment_signed"] = 0.34
    signal["mechanics_session_regime"] = "OPEN_DRIVE"
    signal["observer_zone_no_power_risk_pct"] = 22.0
    signal["observer_contract_support_anchor_strength_pct"] = 67.0
    signal["observer_contract_support_anchor_break_risk_pct"] = 18.0
    signal["observer_contract_support_anchor_rr_1p5x"] = 1.62
    signal["observer_contract_support_anchor_live_bar_count"] = 5
    signal["soft_risk_tier"] = "A_PLUS"
    if side_u == "CE":
        signal["observer_hint_label"] = "SUPPORT_BELOW_VACUUM"
        signal["observer_support_reclaim_advantage_pct"] = 72.0
        signal["observer_demand_bounce_power_pct"] = 68.0
        signal["observer_support_break_risk_pct"] = 24.0
        signal["observer_vacuum_above_support_pct"] = 61.0
        signal["observer_pe_breakdown_pressure_pct"] = 18.0
    else:
        signal["observer_hint_label"] = "PE_BREAKDOWN_PRESSURE"
        signal["observer_support_reclaim_advantage_pct"] = 24.0
        signal["observer_demand_bounce_power_pct"] = 18.0
        signal["observer_support_break_risk_pct"] = 61.0
        signal["observer_vacuum_above_support_pct"] = 28.0
        signal["observer_pe_breakdown_pressure_pct"] = 71.0
    return signal


def test_open_auto_virtual_contract_position_isolated_from_main_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    baseline_closed = len(gateway.state.get("closed_trades", []))
    gateway.state.setdefault("market", {})["NIFTY"] = {"symbol": "NIFTY"}
    monkeypatch.setattr(
        gateway,
        "_auto_virtual_contract_candidate_from_market_row",
        lambda symbol, row: (_auto_virtual_signal(gateway), "", {"policy_class": "FULL_1P5X", "publish_score_pct": 74.0}),
    )

    ok, reason, pos = gateway._open_auto_virtual_contract_position("NIFTY")

    assert ok is True
    assert reason == ""
    assert pos is not None
    assert "NIFTY" not in gateway.state.get("positions", {})
    assert "NIFTY" in gateway.state.get("auto_virtual_positions", {})
    opened = gateway.state["auto_virtual_positions"]["NIFTY"]
    assert opened["strategy_mode"] == "AUTO_VIRTUAL_CONTRACT"
    assert opened["decision_engine"] == "AUTO_VIRTUAL_CONTRACT"
    assert opened["auto_virtual_contract_mode"] is True
    assert opened["manual_virtual_mode"] is False
    assert opened["auto_virtual_trade_state"] == "OPEN"
    assert len(gateway.state.get("closed_trades", [])) == baseline_closed


def test_refresh_auto_virtual_positions_closes_into_isolated_closed_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    baseline_closed = len(gateway.state.get("closed_trades", []))
    gateway.state.setdefault("market", {})["NIFTY"] = {
        "symbol": "NIFTY",
        "prediction_contract_publish_score_pct": 78.0,
        "prediction_contract_gate_state": "ALLOW",
        "prediction_contract_gate_reason": "",
        "prediction_contract": {"publish_score_pct": 78.0, "gate_state": "ALLOW", "gate_reason": ""},
    }
    monkeypatch.setattr(
        gateway,
        "_auto_virtual_contract_candidate_from_market_row",
        lambda symbol, row: (_auto_virtual_signal(gateway), "", {"policy_class": "FULL_1P5X", "publish_score_pct": 74.0}),
    )
    ok, _, _ = gateway._open_auto_virtual_contract_position("NIFTY")
    assert ok is True

    async def _fake_thread_call(fn, signal_like, timeout_sec=None):
        return 260.0, "DHAN_WS_LIVE"

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call)

    asyncio.run(gateway._refresh_auto_virtual_positions_ltp())

    assert gateway.state.get("auto_virtual_positions", {}) == {}
    assert len(gateway.state.get("auto_virtual_closed_trades", [])) == 1
    closed = gateway.state["auto_virtual_closed_trades"][0]
    assert closed["decision_engine"] == "AUTO_VIRTUAL_CONTRACT"
    assert closed["auto_virtual_contract_mode"] is True
    assert closed["exit_reason"] == "TARGET_HIT"
    assert len(gateway.state.get("closed_trades", [])) == baseline_closed


def test_auto_virtual_contract_candidate_uses_mechanics_ce_defended_reclaim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    gateway.load_config()
    row = {
        "symbol": "NIFTY",
        "selected_side": "CE",
        "prediction_contract_publish_score_pct": 74.0,
        "prediction_contract_gate_state": "ALLOW",
        "prediction_contract_gate_reason": "",
        "auto_virtual_trade_class": "NO_TRADE",
        "auto_virtual_trade_reason": "confidence_or_eta_not_clean",
    }
    signal = _mechanics_auto_virtual_signal(gateway, side="CE")
    monkeypatch.setattr(
        gateway,
        "_manual_virtual_signal_from_market_row",
        lambda symbol, market_row, side: (dict(signal), "", {"symbol": symbol, "side": side}),
    )

    candidate, reason, meta = gateway._auto_virtual_contract_candidate_from_market_row("NIFTY", row)

    assert reason == ""
    assert candidate is not None
    assert candidate["_auto_virtual_contract_source"] == "mechanics_policy_v1"
    assert candidate["_auto_virtual_mechanics_day_state"] == "UP_AUCTION"
    assert candidate["_auto_virtual_mechanics_trigger_state"] == "CE_DEFENDED_RECLAIM"
    assert candidate["_auto_virtual_contract_policy_class"] == "RUNNER_2P0X"
    assert meta["policy_class"] == "RUNNER_2P0X"


def test_auto_virtual_contract_candidate_blocks_ce_without_reclaim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    gateway.load_config()
    row = {
        "symbol": "NIFTY",
        "selected_side": "CE",
        "prediction_contract_publish_score_pct": 74.0,
        "prediction_contract_gate_state": "ALLOW",
        "prediction_contract_gate_reason": "",
        "auto_virtual_trade_class": "FULL_1P5X",
        "auto_virtual_trade_reason": "legacy_policy_ready",
    }
    signal = _mechanics_auto_virtual_signal(gateway, side="CE")
    signal["observer_support_reclaim_advantage_pct"] = 40.0
    monkeypatch.setattr(
        gateway,
        "_manual_virtual_signal_from_market_row",
        lambda symbol, market_row, side: (dict(signal), "", {"symbol": symbol, "side": side}),
    )

    candidate, reason, meta = gateway._auto_virtual_contract_candidate_from_market_row("NIFTY", row)

    assert candidate is None
    assert reason == "auto_virtual_ce_reclaim_not_ready"
    assert meta["selected_side"] == "CE"


def test_auto_virtual_contract_candidate_uses_mechanics_pe_breakdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = LiveGateway()
    gateway.load_config()
    row = {
        "symbol": "NIFTY",
        "selected_side": "PE",
        "prediction_contract_publish_score_pct": 74.0,
        "prediction_contract_gate_state": "ALLOW",
        "prediction_contract_gate_reason": "",
        "auto_virtual_trade_class": "NO_TRADE",
        "auto_virtual_trade_reason": "confidence_or_eta_not_clean",
    }
    signal = _mechanics_auto_virtual_signal(gateway, side="PE")
    monkeypatch.setattr(
        gateway,
        "_manual_virtual_signal_from_market_row",
        lambda symbol, market_row, side: (dict(signal), "", {"symbol": symbol, "side": side}),
    )

    candidate, reason, meta = gateway._auto_virtual_contract_candidate_from_market_row("NIFTY", row)

    assert reason == ""
    assert candidate is not None
    assert candidate["_auto_virtual_mechanics_day_state"] == "DOWN_AUCTION"
    assert candidate["_auto_virtual_mechanics_trigger_state"] == "PE_BREAKDOWN_CONTINUATION"
    assert candidate["_auto_virtual_contract_policy_class"] == "RUNNER_2P0X"
    assert meta["policy_class"] == "RUNNER_2P0X"
