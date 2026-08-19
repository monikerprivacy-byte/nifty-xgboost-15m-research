from __future__ import annotations

import time

import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


def _gateway_for_analysis_scores(monkeypatch: pytest.MonkeyPatch) -> LiveGateway:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"enabled": False, "connected": False})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"enabled": False, "connected": False})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda market, compact=False: {})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {})
    monkeypatch.setattr(gateway, "_load_market_close_snapshot", lambda force=False: {})
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)
    return gateway


def test_snapshot_exposes_multilevel_analysis_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    current_day = gateway._market_now_local()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 44.5,
            "auto_quality_pass": True,
            "ce_volume": 260.0,
            "pe_volume": 15145.0,
            "side_total_volume": 240.0,
            "pe_tick_volume_delta": 220.0,
            "ce_tick_volume_delta": 40.0,
            "contract_total_buy_qty": 12000,
            "contract_total_sell_qty": 6000,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
            "signal_updated_at": current_day.replace(hour=9, minute=45, second=0, microsecond=0).isoformat(),
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 41.0,
            "auto_quality_pass": True,
            "ce_volume": 134550.0,
            "pe_volume": 2164080.0,
            "side_total_volume": 680.0,
            "ce_tick_volume_delta": None,
            "pe_tick_volume_delta": None,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
            "signal_updated_at": current_day.replace(hour=9, minute=46, second=0, microsecond=0).isoformat(),
        },
    }

    snap = gateway.snapshot(compact=True)
    payload = snap["analysis_scores"]

    assert payload["available"] is True
    assert payload["scope"] == "index_multilevel_probability_v1"
    assert len(payload["rows"]) == 2
    assert payload["carry_eod_meta"]["enabled"] is True
    assert payload["carry_eod_meta"]["daily_recalculated"] is False
    assert payload["carry_eod_meta"]["mode"] == "static_research_prior"
    assert payload["carry_eod_meta"]["calibration_as_of"] == "2026-03-19"
    assert payload["volume_proxy"]["available"] is True
    assert payload["true_live_volume"]["available"] is False
    assert payload["intent_tick_flow"]["available"] is True

    by_symbol = {row["symbol"]: row for row in payload["rows"]}
    nifty = by_symbol["NIFTY"]
    banknifty = by_symbol["BANKNIFTY"]
    volume_proxy = payload["volume_proxy"]
    intent_tick = payload["intent_tick_flow"]

    assert nifty["selected_side"] == "PE"
    assert nifty["tick"]["status"] == "CONFIRM"
    assert nifty["timing_1m"]["state"] == "READY"
    assert nifty["timing_1m"]["probability_pct"] == pytest.approx(17.19)
    assert nifty["trend_15m"]["buyer_proxy_1p5x_pct"] == pytest.approx(72.73)
    assert nifty["carry_eod"]["aligns_current_side"] is True
    assert nifty["carry_eod"]["favored_probability_pct"] == pytest.approx(81.25)

    assert banknifty["selected_side"] == "CE"
    assert banknifty["tick"]["status"] == "MISSING"
    assert banknifty["timing_1m"]["state"] == "READY"
    assert banknifty["carry_eod"]["aligns_current_side"] is True
    assert banknifty["carry_eod"]["favored_probability_pct"] == pytest.approx(79.41)
    assert volume_proxy["metric_kind"] == "resolved_expiry_side_agg_proxy_v1"
    assert volume_proxy["totals"]["ce_volume_total"] == pytest.approx(134810.0)
    assert volume_proxy["totals"]["pe_volume_total"] == pytest.approx(2179225.0)
    by_symbol_proxy = {row["symbol"]: row for row in volume_proxy["rows"]}
    assert by_symbol_proxy["NIFTY"]["dominant_side"] == "PE"
    assert by_symbol_proxy["BANKNIFTY"]["dominant_side"] == "PE"
    assert by_symbol_proxy["BANKNIFTY"]["imbalance_tag"] == "EXTREME"
    assert intent_tick["metric_kind"] == "selected_contract_intent_weighted_tick_v1"
    assert intent_tick["totals"]["symbols_with_depth_weighting"] == 1
    assert intent_tick["totals"]["symbols_with_velocity"] == 0
    assert intent_tick["session"]["available"] is True
    assert intent_tick["session"]["metric_kind"] == "selected_contract_intent_session_cumulative_v1"
    assert intent_tick["session"]["totals"]["sample_count"] == 1
    assert intent_tick["session"]["totals"]["depth_weighted_samples"] == 1
    intent_by_symbol = {row["symbol"]: row for row in intent_tick["rows"]}
    session_by_symbol = {row["symbol"]: row for row in intent_tick["session"]["rows"]}
    assert intent_by_symbol["NIFTY"]["coverage_mode"] == "dhan_depth_weighted"
    assert intent_by_symbol["NIFTY"]["support_tag"] == "BUY_SUPPORT"
    assert intent_by_symbol["NIFTY"]["intent_state"] == "FOLLOW_THROUGH"
    assert intent_by_symbol["NIFTY"]["intent_velocity_tag"] == "BASELINE"
    assert intent_by_symbol["NIFTY"]["dar_tag"] == "BASELINE"
    assert intent_by_symbol["NIFTY"]["dar_ratio"] is None
    assert intent_by_symbol["NIFTY"]["selection_confidence_pct"] == pytest.approx(44.5)
    assert intent_by_symbol["NIFTY"]["state_1m"] == "FOLLOW"
    assert intent_by_symbol["NIFTY"]["state_5m"] == "FOLLOW"
    assert intent_by_symbol["NIFTY"]["state_15m"] == "FOLLOW"
    assert intent_by_symbol["NIFTY"]["mtf_sync_tag"] == "ALIGNED"
    assert intent_by_symbol["NIFTY"]["absorption_tag"] == "BASELINE"
    assert intent_by_symbol["NIFTY"]["regime_15m"] == "EARLY_TREND"
    assert intent_by_symbol["NIFTY"]["intent_caution_tags"] == []
    assert intent_by_symbol["NIFTY"]["weighted_tick_delta"] == pytest.approx(245.6667, abs=0.1)
    assert session_by_symbol["NIFTY"]["latest_selected_side"] == "PE"
    assert session_by_symbol["NIFTY"]["sample_count"] == 1
    assert session_by_symbol["NIFTY"]["depth_weighted_samples"] == 1
    assert session_by_symbol["NIFTY"]["avg_intent_ratio"] == pytest.approx(0.3333, abs=0.001)


def test_intent_tick_snapshot_falls_back_to_raw_when_depth_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 41.0,
            "auto_quality_pass": True,
            "ce_tick_volume_delta": 180.0,
            "contract_tick_flow_source": "UPSTOX_WS_LIVE",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
            "signal_updated_at": "2026-03-19T10:15:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    intent_tick = snap["analysis_scores"]["intent_tick_flow"]

    assert intent_tick["available"] is True
    row = intent_tick["rows"][0]
    assert row["symbol"] == "BANKNIFTY"
    assert row["coverage_mode"] == "tick_only_fallback"
    assert row["support_tag"] == "RAW_ONLY"
    assert row["intent_state"] == "TAPE_ONLY"


def test_volume_proxy_snapshot_skips_poisoned_side_aggregate_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    volume_proxy = gateway._analysis_volume_proxy_snapshot(
        market={
            "NIFTY": {
                "symbol": "NIFTY",
                "selected_side": "PE",
                "ce_volume": 1200.0,
                "pe_volume": 2400.0,
                "contract_volume": 180.0,
                "signal_updated_at": "2026-03-19T10:15:00+05:30",
            },
            "SENSEX": {
                "symbol": "SENSEX",
                "selected_side": "CE",
                "ce_volume": 4.617246183486254e30,
                "pe_volume": 1.7904398e8,
                "contract_volume": 640.0,
                "signal_updated_at": "2026-03-19T10:16:00+05:30",
            },
        },
        compact=True,
    )

    assert volume_proxy["available"] is True
    assert volume_proxy["totals"]["sanitized_rows_skipped"] == 1
    assert volume_proxy["totals"]["ce_volume_total"] == pytest.approx(1200.0)
    assert volume_proxy["totals"]["pe_volume_total"] == pytest.approx(2400.0)
    symbols = {row["symbol"] for row in volume_proxy["rows"]}
    assert "NIFTY" in symbols
    assert "SENSEX" not in symbols


def test_snapshot_sanitizes_poisoned_market_side_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "HDFCBANK": {
            "symbol": "HDFCBANK",
            "selected_side": "CE",
            "selection_confidence_pct": 18.0,
            "auto_quality_pass": False,
            "ce_volume": 2.9630374799573434e43,
            "pe_volume": 2200.0,
            "ce_oi": 1.3543216097096591e44,
            "pe_oi": 640000.0,
            "contract_volume": 340.0,
            "contract_oi": 120000.0,
            "side_total_volume": 2.9630374799573434e43,
            "side_total_oi": 1.3543216097096591e44,
            "signal_updated_at": "2026-04-06T14:55:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    row = snap["market"]["HDFCBANK"]

    assert row["ce_volume"] is None
    assert row["ce_oi"] is None
    assert row["side_total_volume"] is None
    assert row["side_total_oi"] is None
    assert row["pe_volume"] == pytest.approx(2200.0)
    assert row["pe_oi"] == pytest.approx(640000.0)


def test_snapshot_uses_side_tick_refs_for_side_aggregate_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "selected_side": "CE",
            "selection_confidence_pct": 27.0,
            "auto_quality_pass": True,
            "contract_volume": 5.0,
            "contract_oi": 25.0,
            "ce_tick_volume": 125000.0,
            "pe_tick_volume": 118000.0,
            "ce_tick_oi": 220000.0,
            "pe_tick_oi": 210000.0,
            "ce_volume": 2.15e9,
            "pe_volume": 1.86e9,
            "ce_oi": 1.82e10,
            "pe_oi": 1.11e10,
            "side_total_volume": 2.15e9,
            "side_total_oi": 1.82e10,
            "signal_updated_at": "2026-04-09T14:55:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    row = snap["market"]["RELIANCE"]

    assert row["ce_volume"] == pytest.approx(2.15e9)
    assert row["pe_volume"] == pytest.approx(1.86e9)
    assert row["ce_oi"] == pytest.approx(1.82e10)
    assert row["pe_oi"] == pytest.approx(1.11e10)
    assert row["side_total_volume"] == pytest.approx(2.15e9)
    assert row["side_total_oi"] == pytest.approx(1.82e10)


def test_snapshot_exposes_sensex_in_analysis_scores_and_intent_tick(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "SENSEX": {
            "symbol": "SENSEX",
            "selected_side": "CE",
            "selection_confidence_pct": 47.5,
            "auto_quality_pass": True,
            "ce_volume": 18200.0,
            "pe_volume": 12480.0,
            "ce_tick_volume_delta": 210.0,
            "contract_total_buy_qty": 2600,
            "contract_total_sell_qty": 900,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
            "signal_updated_at": "2026-03-19T10:18:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    payload = snap["analysis_scores"]

    assert payload["available"] is True
    by_symbol = {row["symbol"]: row for row in payload["rows"]}
    assert "SENSEX" in by_symbol
    assert by_symbol["SENSEX"]["selected_side"] == "CE"
    assert by_symbol["SENSEX"]["tick"]["status"] == "CONFIRM"

    intent_tick = payload["intent_tick_flow"]
    assert intent_tick["available"] is True
    intent_by_symbol = {row["symbol"]: row for row in intent_tick["rows"]}
    assert "SENSEX" in intent_by_symbol
    assert intent_by_symbol["SENSEX"]["coverage_mode"] == "dhan_depth_weighted"
    assert intent_by_symbol["SENSEX"]["support_tag"] == "BUY_SUPPORT_STRONG"
    index_caps = {row["symbol"]: row for row in payload["index_capabilities"]["rows"]}
    assert index_caps["SENSEX"]["tick_capability"] == "ACTIVE"
    assert index_caps["SENSEX"]["depth_capability"] == "FULL"
    assert index_caps["SENSEX"]["intent_capability"] == "ACTIVE"
    assert "row-scoped proof" in index_caps["SENSEX"]["capability_note"]


def test_analysis_scores_expose_pending_sensex_capability_without_live_row(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 43.0,
            "auto_quality_pass": True,
            "ce_tick_volume_delta": 120.0,
            "contract_total_buy_qty": 900,
            "contract_total_sell_qty": 700,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "signal_updated_at": "2026-03-19T10:18:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    caps = {row["symbol"]: row for row in snap["analysis_scores"]["index_capabilities"]["rows"]}

    assert caps["NIFTY"]["tick_capability"] == "ACTIVE"
    assert caps["SENSEX"]["tick_capability"] == "PENDING"
    assert caps["SENSEX"]["depth_capability"] == "PENDING"
    assert caps["SENSEX"]["intent_capability"] == "PENDING"
    assert "Do not assume NIFTY-style depth parity." in caps["SENSEX"]["capability_note"]


def test_intent_tick_snapshot_marks_arming_when_depth_supports_before_tape(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 51.0,
            "auto_quality_pass": True,
            "pe_tick_volume_delta": 0.0,
            "contract_total_buy_qty": 1800,
            "contract_total_sell_qty": 600,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
            "signal_updated_at": "2026-03-19T10:15:00+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    intent_tick = snap["analysis_scores"]["intent_tick_flow"]

    assert intent_tick["available"] is True
    assert intent_tick["totals"]["arming_rows"] == 1
    row = intent_tick["rows"][0]
    assert row["symbol"] == "NIFTY"
    assert row["support_tag"] == "BUY_SUPPORT_STRONG"
    assert row["intent_state"] == "ARMING"
    assert row["weighted_tick_delta"] == pytest.approx(0.0)


def test_intent_tick_snapshot_tracks_velocity_from_prior_depth_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    current = {"t": 1000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["t"])

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 44.5,
            "auto_quality_pass": True,
            "pe_tick_volume_delta": 220.0,
            "contract_total_buy_qty": 1200,
            "contract_total_sell_qty": 800,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
        },
    }

    first = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    first_row = first["rows"][0]
    assert first_row["intent_velocity_per_min"] is None
    assert first_row["intent_velocity_tag"] == "BASELINE"
    assert first_row["dar_ratio"] is None
    assert first_row["dar_tag"] == "BASELINE"

    current["t"] = 1012.0
    gateway.state["market"]["NIFTY"]["pe_tick_volume_delta"] = 440.0
    gateway.state["market"]["NIFTY"]["contract_total_buy_qty"] = 1600
    gateway.state["market"]["NIFTY"]["contract_total_sell_qty"] = 400

    second = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    second_row = second["rows"][0]
    assert second["totals"]["symbols_with_velocity"] == 1
    assert second["totals"]["rising_velocity_rows"] == 1
    assert second["totals"]["fastest_velocity_symbol"] == "NIFTY"
    assert second_row["intent_velocity_per_min"] == pytest.approx(2.0, abs=0.01)
    assert second_row["intent_velocity_tag"] == "ACCEL_UP_STRONG"
    assert second_row["dar_ratio"] == pytest.approx(2.2617, abs=0.01)
    assert second_row["dar_tag"] == "EXPANDING"
    assert second_row["time_in_state_sec"] == pytest.approx(12.0, abs=0.01)


def test_intent_tick_snapshot_marks_regime_aware_state_staleness(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 51.0,
            "auto_quality_pass": True,
            "pe_tick_volume_delta": 0.0,
            "contract_total_buy_qty": 1800,
            "contract_total_sell_qty": 600,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "signal_updated_at": "2026-03-19T11:20:00+05:30",
        },
    }

    first = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    first_row = first["rows"][0]
    assert first_row["regime_15m"] == "MIDDAY_COMPRESSION"
    assert first_row["time_in_state_sec"] == pytest.approx(0.0, abs=0.01)
    assert first_row["intent_caution_tags"] == []

    gateway.state["market"]["NIFTY"]["signal_updated_at"] = "2026-03-19T11:35:00+05:30"

    second = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    second_row = second["rows"][0]
    assert second_row["time_in_state_sec"] == pytest.approx(900.0, abs=0.01)
    assert second_row["state_age_tag"] == "STALE"
    assert "STATE_STALE" in second_row["intent_caution_tags"]
    assert second["totals"]["stale_state_rows"] == 1
    assert second["totals"]["top_stale_symbol"] == "NIFTY"


def test_intent_tick_snapshot_marks_absorption_and_nifty_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    current = {"t": 1000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["t"])

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 61.0,
            "auto_quality_pass": True,
            "ce_tick_volume_delta": 600.0,
            "contract_total_buy_qty": 2000,
            "contract_total_sell_qty": 500,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "underlying": 100.0,
        },
    }

    first = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    assert first["rows"][0]["absorption_tag"] == "BASELINE"

    current["t"] = 1120.0
    gateway.state["market"]["NIFTY"]["ce_tick_volume_delta"] = 1200.0
    gateway.state["market"]["NIFTY"]["contract_total_buy_qty"] = 2600
    gateway.state["market"]["NIFTY"]["contract_total_sell_qty"] = 400
    gateway.state["market"]["NIFTY"]["underlying"] = 100.01

    second = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    row = second["rows"][0]

    assert row["absorption_tag"] == "ABSORB"
    assert row["state_1m"] == "FOLLOW"
    assert row["state_5m"] == "FOLLOW"
    assert row["state_15m"] == "FOLLOW"
    assert row["mtf_sync_tag"] == "ALIGNED"
    assert row["selection_confidence_pct"] == pytest.approx(61.0)
    assert row["absorption_index"] is not None
    assert "ABSORPTION_TRAP" in row["intent_caution_tags"]
    assert second["totals"]["absorption_trap_rows"] == 1
    assert second["totals"]["mtf_aligned_rows"] == 1
    assert second["totals"]["nifty_confidence_pct"] == pytest.approx(61.0)
    assert second["totals"]["nifty_mtf_sync_tag"] == "ALIGNED"
    assert second["totals"]["nifty_absorption_tag"] == "ABSORB"
    assert second["totals"]["nifty_decay_watch"] is True


def test_intent_tick_snapshot_marks_breakout_when_price_expands_with_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    current = {"t": 2000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["t"])

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 58.0,
            "auto_quality_pass": True,
            "ce_tick_volume_delta": 500.0,
            "contract_total_buy_qty": 1800,
            "contract_total_sell_qty": 900,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
            "underlying": 100.0,
        },
    }

    gateway.snapshot(compact=True)
    current["t"] = 2012.0
    gateway.state["market"]["NIFTY"]["ce_tick_volume_delta"] = 1400.0
    gateway.state["market"]["NIFTY"]["contract_total_buy_qty"] = 2600
    gateway.state["market"]["NIFTY"]["contract_total_sell_qty"] = 200
    gateway.state["market"]["NIFTY"]["underlying"] = 100.35

    second = gateway.snapshot(compact=True)["analysis_scores"]["intent_tick_flow"]
    row = second["rows"][0]

    assert row["absorption_tag"] == "BREAKOUT"
    assert row["favorable_move_bps"] is not None
    assert row["favorable_move_bps"] > 4.0
    assert second["totals"]["breakout_rows"] == 1


def test_intent_tick_session_accumulates_once_per_newer_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    current = {"t": gateway._market_now_local().timestamp()}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["t"])

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 52.0,
            "pe_tick_volume_delta": 300.0,
            "contract_total_buy_qty": 1500,
            "contract_total_sell_qty": 500,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        },
    }

    first = gateway._analysis_intent_tick_snapshot(market=gateway.state["market"], compact=True)
    assert first["session"]["available"] is True
    assert first["session"]["totals"]["sample_count"] == 1
    first_row = first["session"]["rows"][0]
    assert first_row["sample_count"] == 1

    current["t"] += 10.0
    gateway.state["market"]["NIFTY"]["pe_tick_volume_delta"] = 600.0
    gateway.state["market"]["NIFTY"]["contract_total_buy_qty"] = 1800
    gateway.state["market"]["NIFTY"]["contract_total_sell_qty"] = 200
    second = gateway._analysis_intent_tick_snapshot(market=gateway.state["market"], compact=True)
    assert second["session"]["totals"]["sample_count"] == 2
    second_row = second["session"]["rows"][0]
    assert second_row["sample_count"] == 2
    assert second_row["pe_weighted_delta_total"] > first_row["pe_weighted_delta_total"]

    gateway.state["market"]["NIFTY"]["pe_tick_volume_delta"] = 900.0
    gateway.state["market"]["NIFTY"]["contract_total_buy_qty"] = 2000
    gateway.state["market"]["NIFTY"]["contract_total_sell_qty"] = 100
    third = gateway._analysis_intent_tick_snapshot(market=gateway.state["market"], compact=True)
    assert third["session"]["totals"]["sample_count"] == 2
    third_row = third["session"]["rows"][0]
    assert third_row["sample_count"] == 2
    assert third_row["pe_weighted_delta_total"] == pytest.approx(second_row["pe_weighted_delta_total"])


def test_intent_tick_session_flushes_when_market_closes(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 47.0,
            "pe_tick_volume_delta": 240.0,
            "contract_total_buy_qty": 1200,
            "contract_total_sell_qty": 400,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        },
    }

    open_snap = gateway._analysis_intent_tick_snapshot(market=gateway.state["market"], compact=True)
    assert open_snap["session"]["available"] is True
    assert gateway._analysis_intent_session_state["symbols"]

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    closed_snap = gateway._analysis_intent_tick_snapshot(market=gateway.state["market"], compact=True)
    assert closed_snap["session"]["available"] is False
    assert closed_snap["session"]["rows"] == []
    assert gateway._analysis_intent_session_state["symbols"] == {}


def test_analysis_scores_downgrade_timing_when_tick_opposes(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)

    row = {
        "symbol": "NIFTY",
        "selected_side": "PE",
        "selection_confidence_pct": 48.0,
        "auto_quality_pass": True,
        "side_total_volume": 300.0,
        "pe_tick_volume_delta": 20.0,
        "ce_tick_volume_delta": 300.0,
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
        },
        "signal_updated_at": "2026-03-19T10:05:00+05:30",
    }

    score_row = gateway._analysis_score_row("NIFTY", row)

    assert score_row is not None
    assert score_row["tick"]["status"] == "OPPOSE"
    assert score_row["timing_1m"]["state"] in {"WATCH", "LOW"}
    assert score_row["timing_1m"]["probability_pct"] < 17.19


def test_true_live_volume_snapshot_prefers_live_contract_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 44.5,
            "auto_quality_pass": True,
            "ce_tick_volume": 22373585.0,
            "pe_tick_volume": 15145.0,
            "contract_volume": 15145.0,
            "signal_updated_at": "2026-03-19T15:00:24+05:30",
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selected_side": "PE",
            "selection_confidence_pct": 41.0,
            "auto_quality_pass": True,
            "ce_tick_volume": 1292700.0,
            "pe_tick_volume": 1230.0,
            "contract_volume": 1230.0,
            "signal_updated_at": "2026-03-19T15:00:24+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    live_volume = snap["analysis_scores"]["true_live_volume"]

    assert live_volume["metric_kind"] == "selected_contract_live_volume_v1"
    assert live_volume["totals"]["ce_live_volume_total"] == pytest.approx(23666285.0)
    assert live_volume["totals"]["pe_live_volume_total"] == pytest.approx(16375.0)
    assert live_volume["totals"]["symbols_with_both_live"] == 2
    assert live_volume["totals"]["symbols_single_side_live"] == 0
    assert live_volume["totals"]["symbols_with_selected_fallback"] == 0
    by_symbol = {row["symbol"]: row for row in live_volume["rows"]}
    assert by_symbol["NIFTY"]["dominant_side"] == "CE"
    assert by_symbol["NIFTY"]["coverage_mode"] == "paired_live_contract_rows"


def test_true_live_volume_snapshot_uses_side_cache_for_missing_opposite_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "selection_confidence_pct": 44.5,
            "auto_quality_pass": True,
            "ce_tick_volume": 1200.0,
            "pe_tick_volume": None,
            "contract_volume": 1200.0,
            "ce_contract_expiry_live": "2026-03-24",
            "ce_contract_strike_live": 23650.0,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_expiry_live": "2026-03-24",
            "pe_contract_strike_live": 23650.0,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "signal_updated_at": "2026-03-19T15:00:24+05:30",
        },
    }
    pe_key = gateway._contract_key(
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-24",
            "adjusted_strike": 23650.0,
        }
    )
    gateway._option_quote_meta_cache[pe_key] = {
        "source": "DHAN_WS_LIVE",
        "ts": time.time(),
        "volume": 900.0,
    }

    snap = gateway.snapshot(compact=True)
    live_volume = snap["analysis_scores"]["true_live_volume"]

    assert live_volume["totals"]["symbols_with_both_live"] == 1
    assert live_volume["totals"]["symbols_single_side_live"] == 0
    row = live_volume["rows"][0]
    assert row["symbol"] == "NIFTY"
    assert row["pe_live_volume"] == pytest.approx(900.0)
    assert row["coverage_mode"] == "paired_live_contract_cache"
    assert row["pe_source_mode"] == "quote_meta_cache"


def test_true_live_volume_snapshot_labels_single_side_rows_honestly(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_analysis_scores(monkeypatch)
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "selected_side": "PE",
            "selection_confidence_pct": 63.0,
            "auto_quality_pass": True,
            "ce_tick_volume": None,
            "pe_tick_volume": 13915500.0,
            "contract_volume": 13915500.0,
            "signal_updated_at": "2026-03-19T15:00:24+05:30",
        },
    }

    snap = gateway.snapshot(compact=True)
    live_volume = snap["analysis_scores"]["true_live_volume"]

    assert live_volume["totals"]["symbols_with_both_live"] == 0
    assert live_volume["totals"]["symbols_single_side_live"] == 1
    row = live_volume["rows"][0]
    assert row["symbol"] == "RELIANCE"
    assert row["coverage_mode"] == "single_side_live_only"
