from __future__ import annotations

import asyncio
import contextlib
import json
import os
import struct
import time
from collections import deque
from datetime import date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway
from utils.dhan_ws_feed import DhanWebsocketFeed
from utils.upstox_ws_feed import UpstoxWebsocketFeed


@pytest.fixture(autouse=True)
def _isolate_runtime_trade_paths(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(live_gateway_module, "TRADE_LOG_PATH", tmp_path / "live_trade_log.jsonl")
    monkeypatch.setattr(live_gateway_module, "TRADE_LEARNING_PATH", tmp_path / "live_trade_learning.csv")
    monkeypatch.setattr(live_gateway_module, "POSITIONS_PATH", tmp_path / "live_open_positions.json")


def _gateway_for_runtime_safety(monkeypatch: pytest.MonkeyPatch) -> LiveGateway:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_sync_config_from_shared_token_cache", lambda force=True: False)
    monkeypatch.setattr(gateway, "_apply_duckdb_read_mode_policy", lambda: None)
    monkeypatch.setattr(gateway, "_resolve_symbols", lambda: [])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: [])
    monkeypatch.setattr(gateway, "save_config", lambda: None)
    return gateway


def _allow_auto_trade_entry(monkeypatch: pytest.MonkeyPatch, gateway: LiveGateway) -> None:
    monkeypatch.setattr(gateway, "_market_session_entry_guard_reason", lambda: "")
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")


def _pin_market_now(
    monkeypatch: pytest.MonkeyPatch,
    gateway: LiveGateway,
    *,
    dt: datetime | None = None,
) -> datetime:
    fixed_now = dt or datetime(2026, 3, 16, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    if fixed_now.tzinfo is None or fixed_now.utcoffset() is None:
        fixed_now = fixed_now.replace(tzinfo=ZoneInfo("Asia/Kolkata"))

    def _fixed_market_now(now_dt=None):
        if now_dt is None:
            return fixed_now
        if now_dt.tzinfo is None or now_dt.utcoffset() is None:
            return now_dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
        return now_dt.astimezone(ZoneInfo("Asia/Kolkata"))

    monkeypatch.setattr(gateway, "_market_now_local", _fixed_market_now)
    return fixed_now


def _prepare_auto_trend_gateway(monkeypatch: pytest.MonkeyPatch) -> tuple[LiveGateway, list[dict]]:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = False
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_conversion_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_conversion_window_sec"] = 20.0

    monkeypatch.setattr(
        gateway,
        "_fetch_option_live_multi_meta",
        lambda signal: (float(signal.get("current_price", 0.0) or 0.0), "DHAN_WS_LIVE"),
    )
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)
    return gateway, captured


def _trend_signal(
    *,
    side: str,
    conf_pct: float,
    current_price: float,
    selected_side: str = "",
    candidate_side: str = "",
    is_trade_allowed: bool = False,
    auto_gate_reasons: list[str] | None = None,
) -> dict:
    side_u = str(side).upper()
    signal = {
        "symbol": "NIFTY",
        "option_type": side_u,
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "current_price": float(current_price),
        "blast_probability": max(0.01, float(conf_pct) / 100.0),
        "selection_confidence_pct": float(conf_pct),
        "composite_confidence_pct": float(conf_pct) + 1.0,
        "_selected_selection_conf_pct": float(conf_pct),
        "feed_quality_grade": "GREEN",
        "selected_side": str(selected_side or ""),
        "_candidate_side": str(candidate_side or ""),
        "candidate_side": str(candidate_side or ""),
        "_candidate_allowed": False,
        "_candidate_prob_pct": float(max(conf_pct - 1.0, 0.0)),
        "_selected_prob_pct": float(conf_pct + 1.0),
        "is_trade_allowed": bool(is_trade_allowed),
        "auto_gate_reasons": list(auto_gate_reasons or []),
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }
    side_l = side_u.lower()
    signal[f"{side_l}_live_quote_fresh"] = True
    signal[f"{side_l}_live_quote_age_sec"] = 1.0
    return signal


def _opening_row(
    *,
    ce_conf: float,
    pe_conf: float,
    selected_side: str = "PE",
    selected_ltp: float = 148.0,
    ce_ltp: float = 141.0,
    pe_ltp: float = 148.0,
    symbol: str = "NIFTY",
    expiry: str = "2026-03-24",
    strike: float = 22550.0,
) -> dict:
    ts_iso = datetime.now().isoformat()
    symbol_u = str(symbol).upper()
    row = {
        "symbol": symbol_u,
        "trade": "AVOID",
        "bias": str(selected_side).upper(),
        "selected_side": str(selected_side).upper(),
        "expiry": expiry,
        "strike": float(strike),
        "contract_ltp": float(selected_ltp),
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": ts_iso,
        "selected_contract_key": f"{symbol_u}|{str(selected_side).upper()}|{expiry}|{int(float(strike))}",
        "auto_quality_pass": True,
        "feed_quality_grade": "GREEN",
        "entry_block_reason": "signal_not_allowed",
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "live_side_balance_class": "OK",
        "live_side_balance_issue": False,
        "live_side_balance_reasons": [],
        "atm_corr_gate_reasons": [],
        "signal": {
            "target_gain_pct": 4.0,
            "stoploss_pct": -0.25,
            "rr_ratio": 1.8,
        },
        "ce_selection_confidence": float(ce_conf),
        "ce_confidence_composite": float(ce_conf),
        "ce_confidence_model": float(ce_conf),
        "ce_confidence": float(ce_conf),
        "ce_allowed": False,
        "ce_contract_ltp_live": float(ce_ltp),
        "ce_contract_source_live": "DHAN_WS_LIVE",
        "ce_contract_updated_at_live": ts_iso,
        "ce_contract_expiry_live": expiry,
        "ce_contract_strike_live": float(strike),
        "pe_selection_confidence": float(pe_conf),
        "pe_confidence_composite": float(pe_conf),
        "pe_confidence_model": float(pe_conf),
        "pe_confidence": float(pe_conf),
        "pe_allowed": False,
        "pe_contract_ltp_live": float(pe_ltp),
        "pe_contract_source_live": "DHAN_WS_LIVE",
        "pe_contract_updated_at_live": ts_iso,
        "pe_contract_expiry_live": expiry,
        "pe_contract_strike_live": float(strike),
    }
    return row


def test_live_snapshot_records_include_stock_pressure_sidecar_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_build_guard_seed_rows_for_market_row", lambda *args, **kwargs: [])
    monkeypatch.setattr(gateway, "_update_buyer_flow_daily_from_snapshot_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_persist_buyer_flow_daily_state", lambda archive=False: None)
    monkeypatch.setattr(gateway, "_prune_live_intraday_snapshot_file", lambda: None)
    monkeypatch.setattr(
        gateway,
        "_active_symbols",
        lambda: [
            "NIFTY",
            "HDFCBANK",
            "ICICIBANK",
            "RELIANCE",
            "BHARTIARTL",
            "SBIN",
            "AXISBANK",
            "KOTAKBANK",
            "BAJFINANCE",
        ],
    )

    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    gateway.state["config"]["market_session_guard_enabled"] = True

    ts_iso = datetime.now().isoformat()

    def _stock_row(symbol: str, ce_conf: float, pe_conf: float, selected_side: str = "PE") -> dict:
        return {
            "symbol": symbol,
            "trade": "AVOID",
            "bias": str(selected_side).upper(),
            "selected_side": str(selected_side).upper(),
            "expiry": "2026-03-30",
            "strike": 100.0,
            "contract_ltp": 12.5,
            "underlying": 100.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": ts_iso,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": ts_iso,
            "signal_updated_at": ts_iso,
            "auto_quality_pass": True,
            "feed_quality_grade": "GREEN",
            "live_side_balance_class": "OK",
            "live_side_balance_issue": False,
            "entry_block_reason": "signal_not_allowed",
            "threshold_pass_breakdown": {
                "direction": False,
                "spike": False,
                "score": False,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": False,
            },
            "ce_selection_confidence": float(ce_conf),
            "ce_confidence": float(ce_conf),
            "pe_selection_confidence": float(pe_conf),
            "pe_confidence": float(pe_conf),
            "ce_contract_ltp_live": 12.0,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "ce_contract_updated_at_live": ts_iso,
            "ce_contract_expiry_live": "2026-03-30",
            "ce_contract_strike_live": 100.0,
            "pe_contract_ltp_live": 13.0,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": ts_iso,
            "pe_contract_expiry_live": "2026-03-30",
            "pe_contract_strike_live": 100.0,
        }

    gateway.state["market"] = {
        "NIFTY": _stock_row("NIFTY", 40.5, 46.0, selected_side="PE"),
        "HDFCBANK": _stock_row("HDFCBANK", 24.0, 57.0),
        "ICICIBANK": _stock_row("ICICIBANK", 28.0, 54.0),
        "RELIANCE": _stock_row("RELIANCE", 31.0, 55.0),
        "BHARTIARTL": _stock_row("BHARTIARTL", 34.0, 50.0),
        "SBIN": _stock_row("SBIN", 37.0, 44.0),
        "AXISBANK": _stock_row("AXISBANK", 33.0, 48.0),
        "KOTAKBANK": _stock_row("KOTAKBANK", 32.0, 49.0),
        "BAJFINANCE": _stock_row("BAJFINANCE", 29.0, 51.0),
    }

    rows_written = gateway._append_live_intraday_snapshots(force_store=True)

    assert rows_written > 0
    payloads = [
        json.loads(line)
        for line in snapshot_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert payloads
    sample = payloads[0]
    assert sample["stock_pressure_scope"] == "nifty_weighted_stock_pressure_sidecar_v1"
    assert sample["stock_pressure_breadth_confirm_state"] == "PE_CONFIRM"
    assert sample["stock_pressure_bear_warning_score"] >= 55.0
    assert sample["stock_pressure_suppressor_mode"] == "CE_ONLY"
    assert sample["stock_pressure_suppressor_ce_penalty_pct"] >= 6.0


def test_live_snapshot_prefers_selected_contract_side_over_stale_bias(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_build_guard_seed_rows_for_market_row", lambda *args, **kwargs: [])
    monkeypatch.setattr(gateway, "_update_buyer_flow_daily_from_snapshot_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_persist_buyer_flow_daily_state", lambda archive=False: None)
    monkeypatch.setattr(gateway, "_prune_live_intraday_snapshot_file", lambda: None)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    gateway.state["config"]["market_session_guard_enabled"] = True

    ts_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "bias": "PE",
            "option_type": "PE",
            "selected_side": "CE",
            "selected_contract_key": "NIFTY|CE|2026-04-17|24050",
            "expiry": "2026-04-17",
            "strike": 24050.0,
            "contract_ltp": 146.0,
            "underlying": 24040.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": ts_iso,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": ts_iso,
            "signal_updated_at": ts_iso,
            "ce_volume": 1050000.0,
            "pe_volume": 980000.0,
            "ce_oi": 2200000.0,
            "pe_oi": 2100000.0,
            "ce_tick_updated_at": ts_iso,
            "pe_tick_updated_at": ts_iso,
            "ce_selection_confidence": 62.0,
            "pe_selection_confidence": 38.0,
            "ce_confidence_composite": 63.0,
            "pe_confidence_composite": 39.0,
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(force_store=True)
    assert rows_written == 1

    payload = json.loads(snapshot_path.read_text(encoding="utf-8").strip())
    assert payload["side"] == "CE"
    assert payload["option_type"] == "CE"
    assert payload["selected_side"] == "CE"
    assert payload["selected_contract_key"] == "NIFTY|CE|2026-04-17|24050"
    assert payload["snapshot_side_source"] == "selected_contract_key"
    assert payload["bias_side"] == "PE"


def test_prediction_cycle_budget_respects_market_timeout_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["prediction_batch_size"] = 6
    gateway.state["config"]["prediction_call_timeout_sec"] = 12.0
    gateway.state["config"]["prediction_market_timeout_cap_sec"] = 10.0

    batch_size, timeout_sec = gateway._prediction_cycle_budget(
        "MARKET",
        symbol_count=10,
        timeout_ratio=0.0,
    )

    assert batch_size == 4
    assert timeout_sec == pytest.approx(10.0)


def test_thread_call_with_timeout_supports_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    async def _run() -> str:
        return await gateway._thread_call_with_timeout(
            lambda *, preferred_source="": preferred_source or "missing",
            timeout_sec=1.0,
            preferred_source="DHAN_WS_LIVE",
        )

    out = asyncio.run(_run())

    assert out == "DHAN_WS_LIVE"


def test_prediction_cycle_budget_backs_off_without_exceeding_market_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["prediction_batch_size"] = 4
    gateway.state["config"]["prediction_call_timeout_sec"] = 10.0
    gateway.state["config"]["prediction_market_timeout_cap_sec"] = 10.0

    batch_size, timeout_sec = gateway._prediction_cycle_budget(
        "MARKET",
        symbol_count=8,
        timeout_ratio=0.55,
    )

    assert batch_size == 2
    assert timeout_sec == pytest.approx(10.0)


def test_load_config_lifts_board_min_conf_floor_for_live_highest_conf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    cfg_path = tmp_path / "live_gateway_config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "auto_trade_enabled": True,
                "auto_trade_highest_conf_mode_enabled": True,
                "auto_trade_highest_conf_min_confidence_pct": 55.0,
                "auto_trade_highest_conf_ignore_allowed_gate": True,
                "auto_trade_highest_conf_new_high_only": False,
                "min_signal_confidence_pct": 0.0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "CFG_PATH", cfg_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)

    gateway.load_config()

    cfg = gateway.state["config"]
    assert cfg["min_signal_confidence_pct"] == pytest.approx(45.0)
    assert cfg["auto_trade_highest_conf_ignore_allowed_gate"] is False
    assert cfg["prediction_market_timeout_cap_sec"] == pytest.approx(12.0)


def test_model_context_segment_falls_back_to_segment_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    payload = gateway._apply_model_context_guard(
        "NIFTY",
        {
            "segment_key": "INTRADAY_INDEX_15M",
            "data_source_used": "INTRADAY",
        },
    )

    assert payload["model_context_segment"] == "INTRADAY_INDEX_15M"
    assert payload["model_context_segment_resolved"] == "INTRADAY_INDEX_15M"
    assert payload["model_context_run_type"] == "intraday_router"
    assert payload["model_context_run_type_resolved"] == "intraday_router"


def test_model_context_defaults_to_eod_stock_when_source_is_eod(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    payload = gateway._stamp_resolved_model_context(
        "RELIANCE",
        {
            "data_source_used": "EOD",
        },
    )

    assert payload["model_context_segment"] == "EOD_STOCKS"
    assert payload["model_context_segment_resolved"] == "EOD_STOCKS"
    assert payload["model_context_run_type"] == "eod_router"


def test_entry_block_reason_keeps_pending_before_first_prediction_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "entry_block_reason": "prediction_pending",
            "trade": "AVOID",
        },
        is_allowed=False,
    )

    assert reason == "prediction_pending"


def test_entry_block_reason_clears_pending_after_prediction_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "entry_block_reason": "prediction_pending",
            "trade": "AVOID",
            "signal_updated_at": "2026-03-12T14:00:00+05:30",
        },
        is_allowed=False,
    )

    assert reason == "signal_not_allowed"


def test_entry_block_reason_prefers_timeout_after_pending_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "entry_block_reason": "prediction_pending",
            "trade": "AVOID",
            "signal_updated_at": "2026-03-12T14:00:00+05:30",
            "timeout_fallback_reason": "Timeout(10.0s)",
        },
        is_allowed=False,
    )

    assert reason == "Timeout(10.0s)"


def test_selected_buyer_block_reason_surfaces_source_truth_ltp_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._selected_buyer_block_reason(
        {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "is_trade_allowed": False,
            "source_alignment_truth_tier": "LTP_ONLY",
        }
    )

    assert reason == "source_truth_ltp_only"


def test_selected_buyer_block_reason_ignores_stale_pair_state_gate_reason_when_truth_is_pair_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._selected_buyer_block_reason(
        {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "is_trade_allowed": False,
            "pair_state_gate_reason": "source_truth_mixed_pair",
            "source_alignment_truth_tier": "PAIR_FULL",
        }
    )

    assert reason == ""


def test_selected_buyer_block_reason_uses_pair_state_gate_reason_without_current_pair_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._selected_buyer_block_reason(
        {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "is_trade_allowed": False,
            "pair_state_gate_reason": "source_truth_mixed_pair",
        }
    )

    assert reason == "source_truth_mixed_pair"


def test_entry_block_reason_surfaces_selected_buyer_gate_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "trade": "AVOID",
            "auto_quality_pass": True,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        },
        is_allowed=False,
    )

    assert reason == "selected_but_not_tradeable:min_gain+rr_ratio"


def test_entry_block_reason_replaces_generic_signal_not_allowed_with_selected_buyer_gate_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "entry_block_reason": "signal_not_allowed",
            "trade": "AVOID",
            "auto_quality_pass": True,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        },
        is_allowed=False,
    )

    assert reason == "selected_but_not_tradeable:min_gain+rr_ratio"


def test_entry_block_reason_detail_preserves_buyer_failure_under_opening_window_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    detail = gateway._entry_block_reason_detail(
        {
            "symbol": "NIFTY",
            "entry_block_reason": "opening_window_expired",
            "trade": "AVOID",
            "auto_quality_pass": True,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        },
        primary_reason="opening_window_expired",
        is_allowed=False,
    )

    assert detail == "selected_but_not_tradeable:min_gain+rr_ratio"


def test_entry_block_reason_prefers_stock_thin_stale_pairing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "symbol": "AXISBANK",
            "trade": "AVOID",
            "live_side_balance_class": "THIN",
            "live_side_balance_pairing_counts_stale": True,
            "live_side_balance_pairing_source": "options_data",
        },
        is_allowed=False,
    )

    assert reason == "stock_thin_stale_pairing"


def test_entry_block_reason_prefers_pair_truth_issue_for_one_sided_stale_pairing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "symbol": "RELIANCE",
            "trade": "AVOID",
            "live_side_balance_class": "ONE_SIDED",
            "live_side_balance_pairing_counts_stale": True,
            "live_side_balance_pair_issue": True,
        },
        is_allowed=False,
    )

    assert reason == "pair_truth_issue"


def test_entry_block_reason_recomputes_stale_source_truth_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._normalize_entry_block_reason(
        {
            "entry_block_reason": "source_truth_mixed_pair",
            "trade": "AVOID",
            "source_alignment_tag": "AGREE",
            "source_alignment_truth_tier": "PAIR_FULL",
        },
        is_allowed=False,
    )

    assert reason == "signal_not_allowed"


def test_shadow_execution_snapshot_marks_daemon_offline_shadow_as_not_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    sample_iso = (now - timedelta(minutes=20)).isoformat()
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 2}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 2}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": sample_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {"daemon_pid": 95268, "daemon_running": False, "pid_file_present": True},
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["available"] is True
    assert snap["daemon_running"] is False
    assert snap["current"] is False
    assert snap["status"] == "daemon_offline"
    assert snap["status_reason"] == "shadow_daemon_not_running"
    assert snap["sample_fresh"] is False
    assert snap["sample_age_sec"] is not None
    assert snap["last_valid_session_by_symbol"]["NIFTY"]["rows"] == 2
    assert snap["display_latest_session_by_symbol"] == {}
    assert snap["display_hidden_due_stale"] is True


def test_shadow_daemon_runtime_status_prefers_port_scoped_pid_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    legacy_pid = tmp_path / "shadow_intraday_index_15m_daemon.pid"
    port_pid = tmp_path / "shadow_intraday_index_15m_daemon_8900.pid"
    heartbeat = tmp_path / "shadow_intraday_index_15m_heartbeat.json"
    port_pid.write_text("14852\n", encoding="utf-8")
    heartbeat.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    monkeypatch.setenv("PORT", "8900")
    monkeypatch.setattr(live_gateway_module, "SHADOW_DAEMON_PID_PATH", legacy_pid)
    monkeypatch.setattr(live_gateway_module, "SHADOW_HEARTBEAT_PATH", heartbeat)

    def _fake_shadow_runtime_status_from_files(pid_file, heartbeat_path, **kwargs):
        captured["pid_file"] = pid_file
        captured["heartbeat_path"] = heartbeat_path
        captured["kwargs"] = kwargs
        return {
            "daemon_running": True,
            "daemon_pid": 14852,
            "pid_file_present": True,
            "heartbeat_file_present": True,
        }

    monkeypatch.setattr(
        live_gateway_module,
        "shadow_runtime_status_from_files",
        _fake_shadow_runtime_status_from_files,
    )

    payload = gateway._shadow_daemon_runtime_status()

    assert payload["daemon_running"] is True
    assert captured["pid_file"] == port_pid
    assert captured["heartbeat_path"] == heartbeat


def test_shadow_daemon_runtime_status_falls_back_to_legacy_pid_file_when_port_file_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    legacy_pid = tmp_path / "shadow_intraday_index_15m_daemon.pid"
    heartbeat = tmp_path / "shadow_intraday_index_15m_heartbeat.json"
    legacy_pid.write_text("95268\n", encoding="utf-8")
    heartbeat.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    monkeypatch.setenv("PORT", "8900")
    monkeypatch.setattr(live_gateway_module, "SHADOW_DAEMON_PID_PATH", legacy_pid)
    monkeypatch.setattr(live_gateway_module, "SHADOW_HEARTBEAT_PATH", heartbeat)

    def _fake_shadow_runtime_status_from_files(pid_file, heartbeat_path, **kwargs):
        captured["pid_file"] = pid_file
        return {
            "daemon_running": False,
            "daemon_pid": 95268,
            "pid_file_present": True,
            "heartbeat_file_present": True,
        }

    monkeypatch.setattr(
        live_gateway_module,
        "shadow_runtime_status_from_files",
        _fake_shadow_runtime_status_from_files,
    )

    payload = gateway._shadow_daemon_runtime_status()

    assert payload["daemon_running"] is False
    assert captured["pid_file"] == legacy_pid


def test_shadow_daemon_runtime_status_reads_port_from_uvicorn_argv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    legacy_pid = tmp_path / "shadow_intraday_index_15m_daemon.pid"
    port_pid = tmp_path / "shadow_intraday_index_15m_daemon_8900.pid"
    heartbeat = tmp_path / "shadow_intraday_index_15m_heartbeat.json"
    port_pid.write_text("39507\n", encoding="utf-8")
    heartbeat.write_text("{}", encoding="utf-8")
    captured: dict[str, object] = {}

    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.setattr(
        live_gateway_module.sys,
        "argv",
        ["uvicorn", "live_gateway:app", "--host", "127.0.0.1", "--port", "8900"],
    )
    monkeypatch.setattr(live_gateway_module, "SHADOW_DAEMON_PID_PATH", legacy_pid)
    monkeypatch.setattr(live_gateway_module, "SHADOW_HEARTBEAT_PATH", heartbeat)

    def _fake_shadow_runtime_status_from_files(pid_file, heartbeat_path, **kwargs):
        captured["pid_file"] = pid_file
        return {
            "daemon_running": True,
            "daemon_pid": 39507,
            "pid_file_present": True,
            "heartbeat_file_present": True,
        }

    monkeypatch.setattr(
        live_gateway_module,
        "shadow_runtime_status_from_files",
        _fake_shadow_runtime_status_from_files,
    )

    payload = gateway._shadow_daemon_runtime_status()

    assert payload["daemon_running"] is True
    assert captured["pid_file"] == port_pid


def test_shadow_daemon_runtime_status_local_fallback_recovers_shadow_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    legacy_pid = tmp_path / "shadow_intraday_index_15m_daemon.pid"
    port_pid = tmp_path / "shadow_intraday_index_15m_daemon_8900.pid"
    heartbeat = tmp_path / "shadow_intraday_index_15m_heartbeat.json"
    port_pid.write_text(str(os.getpid()), encoding="utf-8")
    fresh_iso = datetime.now().astimezone().isoformat()
    heartbeat.write_text(
        json.dumps(
            {
                "updated_at": fresh_iso,
                "daemon_pid": os.getpid(),
                "daemon_started_at": fresh_iso,
                "status": "OFFMARKET_IDLE",
                "status_reason": "market_closed_idle",
                "market_session_active": False,
                "last_cycle_at": fresh_iso,
                "last_progress_at": fresh_iso,
                "last_write_ts": fresh_iso,
                "frozen_slot_count": 0,
                "auto_reset_pending_count": 0,
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(live_gateway_module, "SHADOW_DAEMON_PID_PATH", legacy_pid)
    monkeypatch.setattr(live_gateway_module, "SHADOW_HEARTBEAT_PATH", heartbeat)
    monkeypatch.setattr(
        live_gateway_module,
        "shadow_runtime_status_from_files",
        lambda *args, **kwargs: {
            "daemon_pid": None,
            "daemon_running": False,
            "pid_file_present": False,
            "heartbeat_file_present": False,
            "heartbeat_last_at": "",
        },
    )

    payload = gateway._shadow_daemon_runtime_status()

    assert payload["daemon_running"] is True
    assert payload["daemon_pid"] == os.getpid()
    assert payload["heartbeat_file_present"] is True
    assert payload["heartbeat_status"] == "OFFMARKET_IDLE"
    assert payload["pid_file_present"] is True
    assert payload["pid_file_path"] == str(port_pid)


def test_shadow_execution_snapshot_marks_fresh_running_shadow_as_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    sample_iso = (now - timedelta(seconds=12)).isoformat()
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": sample_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {"daemon_pid": 95268, "daemon_running": True, "pid_file_present": True},
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["daemon_running"] is True
    assert snap["current"] is True
    assert snap["status"] == "live"
    assert snap["status_reason"] == ""
    assert snap["sample_fresh"] is True
    assert snap["display_latest_session_by_symbol"]["NIFTY"]["rows"] == 2
    assert snap["display_hidden_due_stale"] is False


def test_shadow_execution_snapshot_reuses_recent_cached_payload_on_transient_read_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    sample_iso = (now - timedelta(seconds=12)).isoformat()
    session_date = now.date().isoformat()

    def _good_read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": sample_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _good_read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {"daemon_pid": 95268, "daemon_running": True, "pid_file_present": True},
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    first = gateway._shadow_execution_snapshot(compact=True)
    assert first["status"] == "live"
    assert first["display_latest_session_by_symbol"]["NIFTY"]["rows"] == 2

    gateway._shadow_execution_snapshot_cache["compact"]["at"] = time.time() - 6.0
    monkeypatch.setattr(gateway, "_read_json_file", lambda path: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {"daemon_pid": None, "daemon_running": False, "pid_file_present": False},
    )

    second = gateway._shadow_execution_snapshot(compact=True)

    assert second["display_latest_session_by_symbol"]["NIFTY"]["rows"] == 2
    assert second["status"] == "live"
    assert second["current"] is True
    assert second["read_fallback"] is True
    assert second["read_fallback_reason"] == "shadow_transient_read_gap"


def test_shadow_execution_snapshot_marks_offmarket_idle_heartbeat_as_current_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    sample_iso = (now - timedelta(minutes=45)).isoformat()
    heartbeat_iso = (now - timedelta(seconds=12)).isoformat()
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": sample_iso,
                "active_session_date": "",
                "symbols": ["NIFTY"],
                "completed_sessions": [session_date],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": heartbeat_iso,
            "heartbeat_age_sec": 12.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "OFFMARKET_IDLE",
            "heartbeat_status_reason": "market_closed_idle",
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 2,
            "auto_reset_pending_count": 1,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["daemon_running"] is True
    assert snap["current"] is True
    assert snap["status"] == "idle"
    assert snap["status_reason"] == "market_closed_idle"
    assert snap["heartbeat_fresh"] is True
    assert snap["frozen_slot_count"] == 2
    assert snap["auto_reset_pending_count"] == 1
    assert snap["display_latest_session_by_symbol"]["NIFTY"]["rows"] == 2
    assert snap["display_hidden_due_stale"] is False


def test_shadow_execution_snapshot_marks_offmarket_no_sample_heartbeat_as_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    heartbeat_iso = (now - timedelta(seconds=8)).isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": heartbeat_iso,
                "session_dates": [],
                "sessions": {},
                "sessions_by_symbol": {},
                "overall": {"rows": 0, "by_symbol": {}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": "",
                "active_session_date": "",
                "symbols": ["NIFTY", "BANKNIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": heartbeat_iso,
            "heartbeat_age_sec": 8.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "OFFMARKET_IDLE",
            "heartbeat_status_reason": "market_closed_idle",
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 0,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["daemon_running"] is True
    assert snap["current"] is True
    assert snap["status"] == "idle"
    assert snap["status_reason"] == "market_closed_idle"
    assert snap["sample_last_at"] == ""
    assert snap["overall_rows"] == 0


def test_shadow_execution_snapshot_uses_retained_archived_summary_when_offmarket_latest_empty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    heartbeat_iso = (now - timedelta(seconds=8)).isoformat()
    retained_session_date = (now - timedelta(days=1)).date().isoformat()
    latest_summary_path = tmp_path / "shadow_intraday_index_15m_summary_latest.json"
    empty_archive_path = tmp_path / "shadow_intraday_index_15m_summary_20260403_230843.json"
    retained_archive_path = tmp_path / "shadow_intraday_index_15m_summary_20260403_165806.json"

    monkeypatch.setattr(live_gateway_module, "SHADOW_SUMMARY_LATEST_PATH", latest_summary_path)

    empty_archive_path.write_text(
        json.dumps(
            {
                "session_dates": [],
                "sessions": {},
                "sessions_by_symbol": {},
                "overall": {"rows": 0, "by_symbol": {}},
            }
        ),
        encoding="utf-8",
    )
    retained_archive_path.write_text(
        json.dumps(
            {
                "session_dates": [retained_session_date],
                "sessions": {
                    retained_session_date: {
                        "rows": 4,
                        "allowed_flip_pos": 1,
                        "allowed_flip_neg": 0,
                    }
                },
                "sessions_by_symbol": {
                    retained_session_date: {
                        "NIFTY": {"rows": 2, "allowed_flip_pos": 1, "allowed_flip_neg": 0},
                        "BANKNIFTY": {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 0},
                    }
                },
                "overall": {
                    "rows": 4,
                    "by_symbol": {
                        "NIFTY": {"rows": 2},
                        "BANKNIFTY": {"rows": 2},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": heartbeat_iso,
                "session_dates": [],
                "sessions": {},
                "sessions_by_symbol": {},
                "overall": {"rows": 0, "by_symbol": {}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": "",
                "active_session_date": "",
                "symbols": ["NIFTY", "BANKNIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return live_gateway_module.LiveGateway._read_json_file(path)

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": heartbeat_iso,
            "heartbeat_age_sec": 8.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "OFFMARKET_IDLE",
            "heartbeat_status_reason": "market_closed_idle",
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 0,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["daemon_running"] is True
    assert snap["current"] is True
    assert snap["status"] == "idle"
    assert snap["status_reason"] == "market_closed_idle"
    assert snap["latest_session_date"] == retained_session_date
    assert snap["overall_rows"] == 4
    assert snap["display_latest_session_by_symbol"]["NIFTY"]["rows"] == 2
    assert snap["display_latest_session_by_symbol"]["BANKNIFTY"]["rows"] == 2
    assert snap["display_latest_session_by_symbol"]["NIFTY"]["segment_key"] == "INTRADAY_INDEX_15M"
    assert snap["retained_summary_fallback"] is True
    assert snap["retained_summary_source"] == "archived_summary"
    assert snap["retained_summary_path"] == str(retained_archive_path)


def test_shadow_execution_snapshot_keeps_partial_live_symbols_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    stale_iso = (now - timedelta(minutes=5)).isoformat()
    live_seen_iso = (now - timedelta(seconds=18)).isoformat()
    live_input_iso = (now - timedelta(seconds=22)).isoformat()
    session_date = now.date().isoformat()
    prev_date = (now - timedelta(days=1)).date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": stale_iso,
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 6, "allowed_flip_pos": 0, "allowed_flip_neg": 0}},
                "sessions_by_symbol": {
                    session_date: {
                        "NIFTY": {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 0},
                        "SENSEX": {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 0},
                    }
                },
                "overall": {"rows": 6, "by_symbol": {"NIFTY": {"rows": 2}, "SENSEX": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": stale_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY", "SENSEX"],
                "completed_sessions": [],
                "paper_positions": {},
                "watchdog": {
                    "slots": {
                        "NIFTY|CE": {
                            "slot_key": "NIFTY|CE",
                            "symbol": "NIFTY",
                            "option_type": "CE",
                            "status": "LIVE",
                            "last_seen_at": live_seen_iso,
                            "last_input_ts": live_seen_iso,
                            "last_input_signature": {
                                "contract_updated_at": live_input_iso,
                                "underlying_updated_at": live_input_iso,
                            },
                        },
                        "NIFTY|PE": {
                            "slot_key": "NIFTY|PE",
                            "symbol": "NIFTY",
                            "option_type": "PE",
                            "status": "LIVE",
                            "last_seen_at": live_seen_iso,
                            "last_input_ts": live_seen_iso,
                            "last_input_signature": {
                                "contract_updated_at": live_input_iso,
                                "underlying_updated_at": live_input_iso,
                            },
                        },
                        "SENSEX|CE": {
                            "slot_key": "SENSEX|CE",
                            "symbol": "SENSEX",
                            "option_type": "CE",
                            "status": "STALE_FROZEN",
                            "last_seen_at": stale_iso,
                            "last_input_ts": stale_iso,
                            "last_input_signature": {
                                "contract_updated_at": f"{prev_date}T15:15:00+05:30",
                                "underlying_updated_at": f"{prev_date}T15:15:00+05:30",
                            },
                        },
                    }
                },
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": live_seen_iso,
            "heartbeat_age_sec": 18.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "LIVE_CYCLE",
            "heartbeat_status_reason": "market_session_active",
            "last_prediction_ts": live_seen_iso,
            "last_input_ts": live_input_iso,
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 1,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["current"] is True
    assert snap["status"] == "live"
    assert snap["fresh_symbol_count"] == 1
    assert snap["fresh_symbols"] == ["NIFTY"]
    assert snap["stale_symbols"] == ["SENSEX"]
    assert snap["sample_fresh"] is True
    assert snap["sample_last_at"] == live_seen_iso
    assert snap["symbol_statuses"]["NIFTY"]["status"] == "live"
    assert snap["symbol_statuses"]["SENSEX"]["status"] == "stale"


def test_shadow_execution_snapshot_marks_fresh_starting_daemon_as_bootstrapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    stale_iso = (now - timedelta(minutes=8)).isoformat()
    heartbeat_iso = (now - timedelta(seconds=6)).isoformat()
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": stale_iso,
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 0}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2, "allowed_flip_pos": 0, "allowed_flip_neg": 0}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": stale_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": heartbeat_iso,
            "heartbeat_age_sec": 6.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "STARTING",
            "heartbeat_status_reason": "shadow_loop_bootstrap",
            "bootstrap_grace_active": True,
            "startup_grace_sec": 720.0,
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 0,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["current"] is False
    assert snap["status"] == "bootstrapping"
    assert snap["status_reason"] == "shadow_loop_bootstrap"
    assert snap["display_latest_session_by_symbol"] == {}
    assert snap["display_hidden_due_stale"] is True


def test_shadow_execution_snapshot_handles_mixed_naive_and_aware_slot_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    aware_iso = now.isoformat()
    naive_iso = now.replace(tzinfo=None).isoformat(timespec="seconds")
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": aware_iso,
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 2}},
                "sessions_by_symbol": {session_date: {"NIFTY": {"rows": 2}}},
                "overall": {"rows": 2, "by_symbol": {"NIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": aware_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
                "watchdog": {
                    "slots": {
                        "NIFTY|CE": {
                            "slot_key": "NIFTY|CE",
                            "symbol": "NIFTY",
                            "option_type": "CE",
                            "status": "LIVE",
                            "last_seen_at": naive_iso,
                            "last_input_ts": aware_iso,
                            "last_input_signature": {
                                "contract_updated_at": naive_iso,
                                "underlying_updated_at": aware_iso,
                            },
                        },
                        "NIFTY|PE": {
                            "slot_key": "NIFTY|PE",
                            "symbol": "NIFTY",
                            "option_type": "PE",
                            "status": "LIVE",
                            "last_seen_at": aware_iso,
                            "last_input_ts": naive_iso,
                            "last_input_signature": {
                                "contract_updated_at": aware_iso,
                                "underlying_updated_at": naive_iso,
                            },
                        },
                    }
                },
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": aware_iso,
            "heartbeat_age_sec": 5.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "LIVE_CYCLE",
            "heartbeat_status_reason": "market_session_active",
            "last_prediction_ts": aware_iso,
            "last_input_ts": naive_iso,
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 0,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["available"] is True
    assert snap["current"] is True
    assert snap["status"] == "live"
    assert snap["sample_last_at"] in {aware_iso, naive_iso}
    assert snap["symbol_statuses"]["NIFTY"]["status"] == "live"


def test_shadow_execution_snapshot_keeps_frozen_same_day_symbols_current_when_slots_are_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    sample_iso = (now - timedelta(seconds=8)).isoformat()
    input_iso = (now - timedelta(minutes=18)).isoformat()
    session_date = now.date().isoformat()

    def _read_json(path):
        if path == live_gateway_module.SHADOW_SUMMARY_LATEST_PATH:
            return {
                "generated_at": sample_iso,
                "session_dates": [session_date],
                "sessions": {session_date: {"rows": 4}},
                "sessions_by_symbol": {
                    session_date: {
                        "NIFTY": {"rows": 2},
                        "BANKNIFTY": {"rows": 2},
                    }
                },
                "overall": {"rows": 4, "by_symbol": {"NIFTY": {"rows": 2}, "BANKNIFTY": {"rows": 2}}},
            }
        if path == live_gateway_module.SHADOW_STATE_PATH:
            return {
                "last_sample_at": sample_iso,
                "active_session_date": session_date,
                "symbols": ["NIFTY", "BANKNIFTY"],
                "completed_sessions": [],
                "paper_positions": {},
                "watchdog": {
                    "slots": {
                        "NIFTY|CE": {
                            "slot_key": "NIFTY|CE",
                            "symbol": "NIFTY",
                            "option_type": "CE",
                            "status": "STALE_FROZEN",
                            "last_seen_at": sample_iso,
                            "last_input_ts": sample_iso,
                            "last_input_signature": {
                                "contract_updated_at": input_iso,
                                "underlying_updated_at": input_iso,
                            },
                        },
                        "NIFTY|PE": {
                            "slot_key": "NIFTY|PE",
                            "symbol": "NIFTY",
                            "option_type": "PE",
                            "status": "STALE_FROZEN",
                            "last_seen_at": sample_iso,
                            "last_input_ts": sample_iso,
                            "last_input_signature": {
                                "contract_updated_at": input_iso,
                                "underlying_updated_at": input_iso,
                            },
                        },
                        "BANKNIFTY|CE": {
                            "slot_key": "BANKNIFTY|CE",
                            "symbol": "BANKNIFTY",
                            "option_type": "CE",
                            "status": "STALE_FROZEN",
                            "last_seen_at": sample_iso,
                            "last_input_ts": sample_iso,
                            "last_input_signature": {
                                "contract_updated_at": input_iso,
                                "underlying_updated_at": input_iso,
                            },
                        },
                        "BANKNIFTY|PE": {
                            "slot_key": "BANKNIFTY|PE",
                            "symbol": "BANKNIFTY",
                            "option_type": "PE",
                            "status": "STALE_FROZEN",
                            "last_seen_at": sample_iso,
                            "last_input_ts": sample_iso,
                            "last_input_signature": {
                                "contract_updated_at": input_iso,
                                "underlying_updated_at": input_iso,
                            },
                        },
                    }
                },
            }
        if path == live_gateway_module.SHADOW_BUILD_REPORT_LATEST_PATH:
            return {"segment": "INTRADAY_INDEX_15M", "direction_feature_mode": "shadow_intraday"}
        if path == live_gateway_module.SHADOW_TRADES_SUMMARY_LATEST_PATH:
            return {}
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _read_json)
    monkeypatch.setattr(gateway, "_read_jsonl_tail", lambda path, max_rows=20: [])
    monkeypatch.setattr(gateway, "_shadow_live_session_rollup", lambda target: {})
    monkeypatch.setattr(
        gateway,
        "_shadow_daemon_runtime_status",
        lambda: {
            "daemon_pid": 95268,
            "daemon_running": True,
            "pid_file_present": True,
            "heartbeat_file_present": True,
            "heartbeat_last_at": sample_iso,
            "heartbeat_age_sec": 8.0,
            "heartbeat_fresh": True,
            "heartbeat_status": "LIVE_CYCLE",
            "heartbeat_status_reason": "market_session_active",
            "last_prediction_ts": sample_iso,
            "last_input_ts": sample_iso,
            "should_restart": False,
            "restart_reason": "",
            "frozen_slot_count": 4,
            "auto_reset_pending_count": 0,
        },
    )
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._shadow_execution_snapshot(compact=True)

    assert snap["current"] is True
    assert snap["status"] == "live"
    assert snap["status_reason"] == ""
    assert snap["fresh_symbols"] == ["BANKNIFTY", "NIFTY"]
    assert snap["stale_symbols"] == []
    assert snap["display_hidden_due_stale"] is False
    assert snap["symbol_statuses"]["NIFTY"]["status"] == "live"
    assert snap["symbol_statuses"]["NIFTY"]["status_reason"] == "shadow_symbol_live_frozen_2"
    assert snap["symbol_statuses"]["BANKNIFTY"]["status"] == "live"
    assert snap["symbol_statuses"]["BANKNIFTY"]["status_reason"] == "shadow_symbol_live_frozen_2"


def test_feature_rows_from_gain_map_maps_booster_indexes_to_feature_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    rows = gateway._feature_rows_from_gain_map(
        {"f2": 4.0, "f0": 2.0, "raw_custom": 1.0, "f1": 0.0},
        ["oi_delta_5m", "volume_ratio", "confidence_gap"],
    )

    assert [row["feature"] for row in rows] == [
        "confidence_gap",
        "oi_delta_5m",
        "raw_custom",
    ]
    assert rows[0]["gain_share_pct"] == pytest.approx(57.14, abs=0.01)
    assert rows[1]["rank"] == 2


def test_hydrate_sync_status_prefers_complete_live_file_over_stale_legacy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    live_path = tmp_path / "last_sync_status_live.json"
    legacy_path = tmp_path / "last_sync_status.json"
    now = datetime.now()
    live_written_at = (now - timedelta(hours=6)).isoformat()
    legacy_written_at = (now - timedelta(minutes=45)).isoformat()
    live_path.write_text(
        json.dumps(
            {
                "written_at": live_written_at,
                "sync_completion_status": "COMPLETE",
                "sync_pending_message": "live complete",
                "rows_inserted": 808,
                "contracts_processed": 12,
                "pending_contracts": 0,
            }
        ),
        encoding="utf-8",
    )
    legacy_path.write_text(
        json.dumps(
            {
                "written_at": legacy_written_at,
                "sync_completion_status": "RUNNING",
                "sync_pending_message": "legacy running",
                "rows_inserted": 511,
                "contracts_processed": 39,
                "pending_contracts": 9,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_SYNC_STATUS_PATH", live_path)
    monkeypatch.setattr(live_gateway_module, "LAST_SYNC_STATUS_PATH", legacy_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)

    gateway._hydrate_sync_status_from_disk()

    learning = gateway.state["learning"]
    assert learning["upstox_intraday_sync_status"] == "COMPLETE"
    assert learning["upstox_intraday_sync_message"] == "live complete"
    assert learning["upstox_intraday_last_rows_inserted"] == 808
    assert learning["upstox_intraday_last_contracts"] == 12


def test_hydrate_sync_status_keeps_fresh_running_sync_over_older_complete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    live_path = tmp_path / "last_sync_status_live.json"
    legacy_path = tmp_path / "last_sync_status.json"
    now = datetime.now()
    live_written_at = (now - timedelta(hours=2)).isoformat()
    legacy_written_at = (now - timedelta(seconds=30)).isoformat()
    live_path.write_text(
        json.dumps(
            {
                "written_at": live_written_at,
                "sync_completion_status": "COMPLETE",
                "sync_pending_message": "older complete",
                "rows_inserted": 808,
                "contracts_processed": 12,
                "pending_contracts": 0,
            }
        ),
        encoding="utf-8",
    )
    legacy_path.write_text(
        json.dumps(
            {
                "written_at": legacy_written_at,
                "sync_completion_status": "RUNNING",
                "sync_pending_message": "fresh running",
                "rows_inserted": 25,
                "contracts_processed": 4,
                "pending_contracts": 7,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_SYNC_STATUS_PATH", live_path)
    monkeypatch.setattr(live_gateway_module, "LAST_SYNC_STATUS_PATH", legacy_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)

    gateway._hydrate_sync_status_from_disk()

    learning = gateway.state["learning"]
    assert learning["upstox_intraday_sync_status"] == "RUNNING"
    assert learning["upstox_intraday_sync_message"] == "fresh running"
    assert learning["upstox_intraday_last_rows_inserted"] == 25
    assert learning["upstox_intraday_pending_contracts"] == 7


def test_hydrate_sync_status_handles_mixed_naive_and_aware_written_at(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    live_path = tmp_path / "last_sync_status_live.json"
    legacy_path = tmp_path / "last_sync_status.json"
    aware_now = datetime.now(ZoneInfo("Asia/Kolkata"))
    live_written_at = (aware_now - timedelta(hours=2)).isoformat()
    legacy_written_at = (datetime.now() - timedelta(seconds=20)).isoformat()
    live_path.write_text(
        json.dumps(
            {
                "written_at": live_written_at,
                "sync_completion_status": "RUNNING",
                "sync_pending_message": "aware stale running",
                "rows_inserted": 101,
                "contracts_processed": 7,
                "pending_contracts": 2,
            }
        ),
        encoding="utf-8",
    )
    legacy_path.write_text(
        json.dumps(
            {
                "written_at": legacy_written_at,
                "sync_completion_status": "COMPLETE",
                "sync_pending_message": "naive fresh complete",
                "rows_inserted": 404,
                "contracts_processed": 11,
                "pending_contracts": 0,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_SYNC_STATUS_PATH", live_path)
    monkeypatch.setattr(live_gateway_module, "LAST_SYNC_STATUS_PATH", legacy_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_upstox_sync_lock_active", lambda: False)

    gateway._hydrate_sync_status_from_disk()

    learning = gateway.state["learning"]
    assert learning["upstox_intraday_sync_status"] == "COMPLETE"
    assert learning["upstox_intraday_sync_message"] == "naive fresh complete"
    assert learning["upstox_intraday_last_rows_inserted"] == 404
    assert learning["upstox_intraday_last_contracts"] == 11


def test_contract_backfill_state_uses_trading_day_gap_for_weekend_carry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "contract_backfill.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.UPSTOX_SYNC_STATE_TABLE}(
                instrument_key varchar,
                symbol varchar,
                option_type varchar,
                expiry_date date,
                strike double,
                last_candle_ts timestamp,
                last_sync_at timestamp,
                status varchar,
                error_count integer,
                last_error varchar
            )
            """
        )
        con.execute(
            f"""
            create table {live_gateway_module.INTRADAY_TABLE_NAME}(
                ts timestamp,
                symbol varchar,
                option_type varchar,
                expiry_date date,
                strike double
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.UPSTOX_SYNC_STATE_TABLE} values
            ('test-key', 'BAJFINANCE', 'CE', '2026-03-30', 880.0,
             '2026-03-13 09:15:00', '2026-03-12 21:07:28', 'synced', 0, '')
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.INTRADAY_TABLE_NAME} values
            ('2026-03-13 09:15:00', 'BAJFINANCE', 'CE', '2026-03-30', 880.0)
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 3, 16, 9, 3, 0)
            if tz is not None:
                return current.replace(tzinfo=tz)
            return current

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)
    monkeypatch.setattr(live_gateway_module, "datetime", FrozenDateTime)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    state = gateway._contract_backfill_state(
        "BAJFINANCE",
        {
            "symbol": "BAJFINANCE",
            "option_type": "CE",
            "adjusted_strike": 880.0,
            "selected_expiry": "2026-03-30",
        },
    )

    assert state["found"] is True
    assert state["pending"] is False
    assert state["pending_days"] == 1
    assert state["reason"] == ""
    assert state["status"] == "synced"


def test_query_data_freshness_snapshot_uses_elapsed_age_for_previous_session_reference(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "freshness_snapshot.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.INTRADAY_TABLE_NAME}(
                date date,
                ts timestamp,
                symbol varchar,
                source varchar
            )
            """
        )
        con.execute(
            f"""
            create table {live_gateway_module.DB_TABLE_NAME}(
                date date
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.INTRADAY_TABLE_NAME} values
            ('2026-03-25', '2026-03-25 15:29:58', 'NIFTY', 'UPSTOX_API_15M')
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.DB_TABLE_NAME} values
            ('2026-03-25')
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    now_ts = datetime(2026, 3, 26, 9, 5, 0).timestamp()
    snap = gateway._query_data_freshness_snapshot(now_ts=now_ts)

    assert snap["freshness_reference_date"] == "2026-03-25"
    assert snap["intraday_lag_days"] == 0
    assert float(snap["intraday_data_age_sec"]) > 60000.0
    assert float(snap["symbol_data_age_sec"]["NIFTY"]) > 60000.0


def test_query_data_freshness_snapshot_accepts_15m_tagged_backfill_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "freshness_snapshot_15m_tagged.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.INTRADAY_TABLE_NAME}(
                date date,
                ts timestamp,
                symbol varchar,
                source varchar
            )
            """
        )
        con.execute(
            f"""
            create table {live_gateway_module.DB_TABLE_NAME}(
                date date
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.INTRADAY_TABLE_NAME} values
            ('2026-03-26', '2026-03-26 09:20:00', 'NIFTY', 'SAFE_RECENT_15M_DHAN')
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.DB_TABLE_NAME} values
            ('2026-03-26')
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["data_freshness_intraday_source_mode"] = "upstox_api_15m_or_live_gateway"
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    now_ts = datetime(2026, 3, 26, 9, 25, 0).timestamp()
    snap = gateway._query_data_freshness_snapshot(now_ts=now_ts)

    assert snap["intraday_max_date"] == "2026-03-26"
    assert snap["intraday_has_today"] is True
    assert "NIFTY" in snap["symbol_max_ts"]
    assert float(snap["symbol_data_age_sec"]["NIFTY"]) == pytest.approx(300.0)


def test_live_quote_freshness_separates_execution_truth_from_stale_primary_db(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["entry_max_quote_age_sec"] = 8.0
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "underlying_age_sec": 1.2,
            "contract_age_sec": 2.1,
        }
    }
    _pin_market_now(monkeypatch, gateway)

    live = gateway._live_quote_freshness_snapshot(now_ts=time.time())
    assert live["live_quote_fresh"] is True
    assert live["live_quote_fresh_symbols"] == ["NIFTY"]

    stale_primary = {
        "intraday_lag_days": 1,
        "intraday_data_age_sec": 50_000.0,
        "symbol_lag_days": {"NIFTY": 1},
        "symbol_data_age_sec": {"NIFTY": 50_000.0},
        **live,
    }
    assert gateway._stale_trade_block_reason(symbol="NIFTY", freshness=stale_primary) == ""


def test_stale_live_pair_still_blocks_when_primary_db_is_old(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    stale = {
        "intraday_lag_days": 1,
        "intraday_data_age_sec": 50_000.0,
        "symbol_lag_days": {"NIFTY": 1},
        "symbol_data_age_sec": {"NIFTY": 50_000.0},
        "live_quote_fresh_symbols": [],
    }
    reason = gateway._stale_trade_block_reason(symbol="NIFTY", freshness=stale)
    assert reason == "data_stale_intraday_age_50000s"


def test_api_chart_history_side_resolves_selected_buyer_cost_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "chart_history_side.duckdb"
    now_epoch = datetime.now().timestamp()
    base_epoch = float((int(now_epoch) // 60) * 60 - 15)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.LIVE_INTRADAY_DUCKDB_TABLE}(
                ts_epoch double,
                symbol varchar,
                side varchar,
                underlying double,
                confidence_pct double,
                contract_ltp double,
                is_allowed boolean,
                contract_bid_price double,
                contract_ask_price double,
                contract_spread_pct double,
                contract_iv double,
                contract_theta double,
                signal_seq integer
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.LIVE_INTRADAY_DUCKDB_TABLE} values
            ({base_epoch}, 'NIFTY', 'CE', 22450.0, 42.0, 120.0, true, 119.0, 121.0, 1.67, 18.1, -3.4, 1),
            ({base_epoch}, 'NIFTY', 'PE', 22450.0, 55.0, 210.0, false, 208.0, 212.0, 1.90, 22.1, -4.4, 1),
            ({base_epoch + 10.0}, 'NIFTY', 'PE', 22460.0, 58.0, 216.0, true, 214.0, 218.0, 1.85, 23.6, -4.8, 2)
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)

    out = asyncio.run(
        live_gateway_module.api_chart_history(
            symbol="NIFTY",
            minutes=30,
            limit=50,
            bucket_sec=60,
            side="PE",
        )
    )

    assert out["symbol"] == "NIFTY"
    assert out["side"] == "PE"
    assert out["error"] == ""
    assert out["readiness_status"] == "sparse"
    assert out["readiness_reason"] == "rows_below_ready_threshold"
    assert out["live_rows"] == 1
    assert out["fallback_rows"] == 0
    assert out["min_points_for_ready"] == 24
    assert len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["side"] == "PE"
    assert row["underlying"] == pytest.approx(22460.0)
    assert row["confidence_pct"] == pytest.approx(58.0)
    assert row["contract_ltp"] == pytest.approx(216.0)
    assert row["contract_bid_price"] == pytest.approx(214.0)
    assert row["contract_ask_price"] == pytest.approx(218.0)
    assert row["contract_spread_pct"] == pytest.approx(1.85)
    assert row["contract_iv"] == pytest.approx(23.6)
    assert row["contract_theta"] == pytest.approx(-4.8)
    assert row["contract_mid_price"] == pytest.approx(216.0)
    assert row["contract_mid_gap_pct"] == pytest.approx(0.0)


def test_api_chart_history_fallback_rows_preserve_market_local_bucket_time(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "chart_history_fallback_time.duckdb"
    market_now = datetime.now(ZoneInfo("Asia/Kolkata")).replace(second=42, microsecond=0)
    naive_market_ts = market_now.replace(tzinfo=None)
    expected_bucket_ms = int(market_now.replace(second=0, microsecond=0).timestamp() * 1000.0)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.INTRADAY_TABLE_NAME}(
                ts timestamp,
                symbol varchar,
                option_type varchar,
                underlying_price double,
                close double
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.INTRADAY_TABLE_NAME} values
            (?, 'BANKNIFTY', 'CE', 51234.0, 188.5)
            """,
            [naive_market_ts],
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)

    out = asyncio.run(
        live_gateway_module.api_chart_history(
            symbol="BANKNIFTY",
            minutes=180,
            limit=50,
            bucket_sec=60,
            side="CE",
        )
    )

    assert out["error"] == ""
    assert "fallback" in str(out["source"] or "")
    assert out["readiness_status"] == "sparse"
    assert out["readiness_reason"] == "rows_below_ready_threshold"
    assert out["live_rows"] == 0
    assert out["fallback_rows"] == 1
    assert out["fallback_tables"] == [live_gateway_module.INTRADAY_TABLE_NAME]
    assert len(out["rows"]) == 1
    row = out["rows"][0]
    assert row["t"] == expected_bucket_ms
    assert row["underlying"] == pytest.approx(51234.0)
    assert row["contract_ltp"] == pytest.approx(188.5)
    assert row["side"] == "CE"


def test_api_chart_history_exposes_empty_readiness_reason(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "chart_history_empty.duckdb"
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.LIVE_INTRADAY_DUCKDB_TABLE}(
                ts_epoch double,
                symbol varchar,
                side varchar,
                underlying double,
                confidence_pct double,
                contract_ltp double,
                is_allowed boolean,
                contract_bid_price double,
                contract_ask_price double,
                contract_spread_pct double,
                contract_iv double,
                contract_theta double,
                signal_seq integer
            )
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)

    out = asyncio.run(
        live_gateway_module.api_chart_history(
            symbol="SBIN",
            minutes=30,
            limit=50,
            bucket_sec=60,
            side="CE",
        )
    )

    assert out["error"] == "history_empty"
    assert out["rows"] == []
    assert out["row_count"] == 0
    assert out["readiness_status"] == "empty"
    assert out["readiness_reason"] == "history_empty"
    assert "SBIN" in str(out["readiness_note"] or "")


def test_api_chart_history_off_market_anchors_to_latest_symbol_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "chart_history_off_market_anchor.duckdb"
    now_epoch = datetime.now().timestamp()
    base_epoch = float((int(now_epoch - (20 * 60 * 60)) // 60) * 60)
    with duckdb.connect(str(db_path)) as con:
        con.execute(
            f"""
            create table {live_gateway_module.LIVE_INTRADAY_DUCKDB_TABLE}(
                ts_epoch double,
                symbol varchar,
                side varchar,
                underlying double,
                confidence_pct double,
                contract_ltp double,
                is_allowed boolean,
                contract_bid_price double,
                contract_ask_price double,
                contract_spread_pct double,
                contract_iv double,
                contract_theta double,
                signal_seq integer
            )
            """
        )
        con.execute(
            f"""
            insert into {live_gateway_module.LIVE_INTRADAY_DUCKDB_TABLE} values
            ({base_epoch}, 'SBIN', 'CE', 981.25, 44.0, 42.0, true, 41.8, 42.2, 0.95, 21.0, -1.6, 1)
            """
        )

    @contextlib.contextmanager
    def fake_open_read_connection(path, logger=None, context=""):
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            yield con
        finally:
            con.close()

    monkeypatch.setattr(live_gateway_module, "open_read_connection", fake_open_read_connection)
    monkeypatch.setattr(live_gateway_module.gateway, "_is_market_open_now", lambda: False)

    out = asyncio.run(
        live_gateway_module.api_chart_history(
            symbol="SBIN",
            minutes=60,
            limit=50,
            bucket_sec=60,
            side="CE",
        )
    )

    assert out["error"] == ""
    assert out["row_count"] == 1
    assert out["live_rows"] == 1
    assert out["readiness_status"] == "sparse"
    assert out["readiness_reason"] == "rows_below_ready_threshold"
    row = out["rows"][0]
    assert row["underlying"] == pytest.approx(981.25)
    assert row["contract_ltp"] == pytest.approx(42.0)
    assert row["side"] == "CE"


def test_live_health_snapshot_uses_lag_days_not_elapsed_age_off_market(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    captured: dict = {}

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "CLOSED")
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_aggregate_feed_quality_health", lambda: {})
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(
        gateway,
        "_atomic_write_json",
        lambda path, payload, ensure_ascii=True: captured.update(payload),
    )

    gateway._write_live_health_snapshot(
        freshness={
            "intraday_max_date": "2026-03-25",
            "intraday_max_ts": "2026-03-25T15:29:58",
            "intraday_data_age_sec": 63302.0,
            "intraday_lag_days": 0,
            "symbol_data_age_sec": {"NIFTY": 63302.0},
            "symbol_lag_days": {"NIFTY": 0},
            "eod_max_date": "2026-03-25",
        },
        force=True,
    )

    assert captured["market_open_now"] is False
    assert captured["market_session_phase"] == "CLOSED"
    assert captured["intraday_data_age_sec"] == pytest.approx(63302.0)
    assert captured["lag_detected"] is False
    assert captured["symbols_lagging_over_threshold"] == []


def test_bootstrap_market_from_close_snapshot_preserves_signal_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    snapshot_row = {
        "ts": 1774432798.62,
        "ts_iso": "2026-03-25T15:29:58.620160",
        "symbol": "NIFTY",
        "side": "CE",
        "option_type": "CE",
        "underlying": 23306.15,
        "confidence_pct": 40.54,
        "is_allowed": False,
        "contract_ltp": 269.0,
        "underlying_source": "UPSTOX_WS_LIVE",
        "contract_source": "DHAN_WS_LIVE",
        "contract_volume": 1000.0,
        "contract_oi": 500.0,
        "side_total_volume": 2000.0,
        "side_total_oi": 900.0,
        "strike": 23300.0,
        "expiry_date": "2026-03-30",
        "signal_updated_at": "2026-03-25T15:29:24.616252",
        "signal_selected_at": "2026-03-25T15:28:10.113999",
        "signal_age_sec": 0.0,
        "signal_refresh_age_sec": 0.0,
        "signal_origin_age_sec": 66.684,
        "signal_anchor_age_sec": 66.684,
        "entry_block_reason": "opening_window_expired",
        "auto_gate_reasons": ["late_session_lt_30m_left_0m"],
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {},
        "auto_quality_pass": True,
        "signal_seq": 12,
    }
    snapshot_path.write_text(json.dumps(snapshot_row) + "\n", encoding="utf-8")

    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", tmp_path / "missing_market_close_snapshot.json")
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_freshness_reference_date", lambda now_dt=None: date(2026, 3, 25))

    gateway._bootstrap_market_from_close_snapshot()

    row = gateway.state["market"]["NIFTY"]
    assert row["signal_updated_at"] == "2026-03-25T15:29:24.616252"
    assert row["signal_selected_at"] == "2026-03-25T15:28:10.113999"
    assert row["signal_origin_age_sec"] == pytest.approx(66.684)


def test_bootstrap_market_from_close_snapshot_prefers_snapshot_payload_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    close_snapshot_path = tmp_path / "live_market_close_snapshot_latest.json"
    close_snapshot_path.write_text(
        json.dumps(
            {
                "saved_at": "2026-03-27T09:07:33.678030",
                "state_ts": "2026-03-27T09:07:30+05:30",
                "session_date": "2026-03-27",
                "market_open_now": False,
                "source": "market_open_candidate",
                "rows": [
                    {
                        "symbol": "NIFTY",
                        "selected_side": "PE",
                        "bias": "PE",
                        "trade": "AVOID",
                        "strike": 23300.0,
                        "expiry": "2026-03-30",
                        "contract_ltp": 269.0,
                        "contract_source": "DHAN_WS_LIVE",
                        "signal_updated_at": "2026-03-27T09:06:34.456075",
                    }
                ],
                "stats": {
                    "total_rows": 1,
                    "populated_rows": 1,
                    "confidence_rows": 1,
                    "rich_rows": 1,
                    "score": 50,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", close_snapshot_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    gateway._bootstrap_market_from_close_snapshot()

    row = gateway.state["market"]["NIFTY"]
    assert row["selected_side"] == "PE"
    assert row["contract_ltp"] == pytest.approx(269.0)
    assert row["signal_updated_at"] == "2026-03-27T09:06:34.456075"
    assert row["close_snapshot_bootstrapped"] is True
    assert gateway.state["learning"]["live_close_snapshot_bootstrap_source"] == "market_open_candidate"


def test_market_session_phase_supports_preopen_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["market_preopen_hhmm"] = "09:00"
    cfg["market_open_hhmm"] = "09:15"
    cfg["market_close_hhmm"] = "15:30"
    now_dt = datetime(2026, 3, 27, 9, 7, tzinfo=ZoneInfo("Asia/Kolkata"))
    monkeypatch.setattr(gateway, "_is_nse_holiday", lambda now_local: False)

    assert gateway._is_market_preopen_now(now_dt=now_dt) is True
    assert gateway._is_market_open_now(now_dt=now_dt) is False
    assert gateway._market_session_phase(now_dt=now_dt) == "PREOPEN"


def test_market_session_entry_guard_reason_returns_preopen_review_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "PREOPEN")
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)

    assert gateway._market_session_entry_guard_reason() == "market_preopen_review_only"


def test_market_close_snapshot_persists_quality_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_market_close_snapshot_latest.json"
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_MIN_WRITE_SEC", 0.0)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["ts"] = "2026-03-12T15:29:58+05:30"
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 44.8,
            "ce_confidence": 42.0,
            "pe_confidence": 47.6,
            "ce_volume": 1000,
            "pe_volume": 900,
            "underlying": 23641.1,
            "contract_ltp": 172.3,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "confidence": 41.3,
            "ce_confidence": 40.5,
            "pe_confidence": 42.1,
            "ce_volume": 1100,
            "pe_volume": 1150,
            "underlying": 55109.75,
            "contract_ltp": 983.05,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "RELIANCE": {
            "symbol": "RELIANCE",
            "confidence": 53.2,
            "ce_confidence": 55.0,
            "pe_confidence": 49.8,
            "ce_volume": 950,
            "pe_volume": 870,
            "underlying": 1391.0,
            "contract_ltp": 18.1,
            "underlying_source": "UPSTOX_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "SBIN": {
            "symbol": "SBIN",
            "confidence": 50.4,
            "ce_confidence": 46.4,
            "pe_confidence": 54.4,
            "ce_volume": 980,
            "pe_volume": 1020,
            "underlying": 1087.2,
            "contract_ltp": 20.25,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "UPSTOX_WS_LIVE",
        },
    }

    ok = gateway._persist_market_close_snapshot(
        market=gateway.state["market"],
        source="unit_test",
        market_open_now=False,
        force=True,
    )

    assert ok is True
    loaded = gateway._load_market_close_snapshot(force=True)
    assert loaded["source"] == "unit_test"
    assert loaded["session_date"] == "2026-03-12"
    assert loaded["stats"]["populated_rows"] == 4
    assert loaded["stats"]["confidence_rows"] == 4
    assert loaded["stats"]["rich_rows"] == 4


def test_market_close_snapshot_rejects_sparse_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_market_close_snapshot_latest.json"
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_MIN_WRITE_SEC", 0.0)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["ts"] = "2026-03-12T15:29:58+05:30"
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 23641.1,
        },
    }

    ok = gateway._persist_market_close_snapshot(
        market=gateway.state["market"],
        source="unit_test_sparse",
        market_open_now=False,
        force=True,
    )

    assert ok is False


def test_market_close_snapshot_fills_missing_ce_pe_from_exact_close_pair(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_market_close_snapshot_latest.json"
    intraday_snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    intraday_snapshot_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "symbol": "SBIN",
                        "side": "CE",
                        "strike": 1075,
                        "expiry_date": "2026-03-30",
                        "confidence_pct": 44.25,
                        "contract_ltp": 31.15,
                        "contract_source": "UPSTOX_WS_LIVE",
                        "side_total_volume": 1500,
                        "side_total_oi": 8000,
                        "contract_volume": 120,
                        "contract_oi": 410,
                        "is_allowed": False,
                        "ts_iso": "2026-03-12T15:29:54+05:30",
                    }
                ),
                json.dumps(
                    {
                        "symbol": "SBIN",
                        "side": "PE",
                        "strike": 1075,
                        "expiry_date": "2026-03-30",
                        "confidence_pct": 57.87,
                        "contract_ltp": 22.40,
                        "contract_source": "UPSTOX_WS_LIVE",
                        "side_total_volume": 1700,
                        "side_total_oi": 8200,
                        "contract_volume": 140,
                        "contract_oi": 420,
                        "is_allowed": False,
                        "ts_iso": "2026-03-12T15:29:55+05:30",
                    }
                ),
                json.dumps(
                    {
                        "symbol": "SBIN",
                        "side": "CE",
                        "strike": 1080,
                        "expiry_date": "2026-03-30",
                        "confidence_pct": 99.0,
                        "contract_ltp": 88.0,
                        "contract_source": "UPSTOX_WS_LIVE",
                        "ts_iso": "2026-03-12T15:29:56+05:30",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", intraday_snapshot_path)
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_MIN_WRITE_SEC", 0.0)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["ts"] = "2026-03-12T15:29:58+05:30"
    gateway.state["market"] = {
        "SBIN": {
            "symbol": "SBIN",
            "bias": "PE",
            "strike": 1075,
            "expiry": "2026-03-30",
            "pe_confidence": 57.87,
            "pe_current_price": 22.40,
            "contract_ltp": 22.40,
            "confidence": 57.87,
            "underlying": 1086.70,
            "underlying_source": "UPSTOX_WS_LIVE",
            "contract_source": "UPSTOX_WS_LIVE",
        },
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 44.8,
            "ce_confidence": 42.0,
            "pe_confidence": 47.6,
            "ce_volume": 1000,
            "pe_volume": 900,
            "underlying": 23641.1,
            "contract_ltp": 172.3,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "confidence": 41.3,
            "ce_confidence": 40.5,
            "pe_confidence": 42.1,
            "ce_volume": 1100,
            "pe_volume": 1150,
            "underlying": 55109.75,
            "contract_ltp": 983.05,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "RELIANCE": {
            "symbol": "RELIANCE",
            "confidence": 53.2,
            "ce_confidence": 55.0,
            "pe_confidence": 49.8,
            "ce_volume": 950,
            "pe_volume": 870,
            "underlying": 1391.0,
            "contract_ltp": 18.1,
            "underlying_source": "UPSTOX_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
    }

    ok = gateway._persist_market_close_snapshot(
        market=gateway.state["market"],
        source="unit_test_pair_fill",
        market_open_now=False,
        force=True,
    )

    assert ok is True
    loaded = gateway._load_market_close_snapshot(force=True)
    sbin = next(row for row in loaded["rows"] if row["symbol"] == "SBIN")
    assert sbin["ce_confidence"] == pytest.approx(44.25)
    assert sbin["ce_current_price"] == pytest.approx(31.15)
    assert sbin["ce_contract_source_live"] == "UPSTOX_WS_LIVE"
    assert sbin["close_snapshot_pair_fill"] is True
    assert "CE" in sbin["close_snapshot_pair_fill_sides"]


def test_market_close_snapshot_preserves_selected_side_confidence_pct(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_market_close_snapshot_latest.json"
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "MARKET_CLOSE_SNAPSHOT_MIN_WRITE_SEC", 0.0)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["ts"] = "2026-04-06T15:29:58+05:30"
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "selected_side": "PE",
            "bias": "PE",
            "strike": 1320,
            "expiry": "2026-04-28",
            "underlying": 1302.6,
            "contract_ltp": 43.60,
            "contract_source": "DHAN_WS_LIVE",
            "underlying_source": "DHAN_WS_LIVE",
            "ce_selection_confidence": 18.42,
            "pe_selection_confidence": 32.91,
            "selection_confidence_pct": None,
            "confidence": None,
            "confidence_pct": None,
        },
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 44.8,
            "ce_confidence": 42.0,
            "pe_confidence": 47.6,
            "ce_volume": 1000,
            "pe_volume": 900,
            "underlying": 23641.1,
            "contract_ltp": 172.3,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "confidence": 41.3,
            "ce_confidence": 40.5,
            "pe_confidence": 42.1,
            "ce_volume": 1100,
            "pe_volume": 1150,
            "underlying": 55109.75,
            "contract_ltp": 983.05,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
        },
        "SBIN": {
            "symbol": "SBIN",
            "confidence": 50.4,
            "ce_confidence": 46.4,
            "pe_confidence": 54.4,
            "ce_volume": 980,
            "pe_volume": 1020,
            "underlying": 1087.2,
            "contract_ltp": 20.25,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "UPSTOX_WS_LIVE",
        },
    }

    ok = gateway._persist_market_close_snapshot(
        market=gateway.state["market"],
        source="unit_test_selected_conf",
        market_open_now=False,
        force=True,
    )

    assert ok is True
    loaded = gateway._load_market_close_snapshot(force=True)
    reliance = next(row for row in loaded["rows"] if row["symbol"] == "RELIANCE")
    assert reliance["selection_confidence_pct"] == pytest.approx(32.91)
    assert reliance["confidence"] == pytest.approx(32.91)
    assert reliance["confidence_pct"] == pytest.approx(32.91)
    assert reliance["close_snapshot_selected_confidence_fill"] is True


def test_live_side_balance_snapshot_flags_one_sided_stock_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()
    stale_iso = (now - timedelta(minutes=18)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._live_side_balance_snapshot(
        "RELIANCE",
        row={
            "bias": "CE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_ltp": 18.6,
            "ce_contract_ltp_live": 18.6,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "ce_contract_updated_at_live": fresh_iso,
            "pe_contract_ltp_live": 22.4,
            "pe_contract_source_live": "UPSTOX_WS_LIVE",
            "pe_contract_updated_at_live": stale_iso,
            "ce_strike_count": 8,
            "pe_strike_count": 8,
            "strike": 1420.0,
            "expiry": "2026-03-30",
        },
    )

    assert snap["issue"] is True
    assert snap["one_sided"] is True
    assert snap["badge"] == "1SIDE"
    assert snap["grade"] == "RED"
    assert "one_sided_live" in snap["reasons"]
    assert snap["ce_fresh"] is True
    assert snap["pe_fresh"] is False


def test_live_side_balance_snapshot_flags_pair_truth_issue_for_index_age_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()
    lagged_iso = (now - timedelta(seconds=41)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._live_side_balance_snapshot(
        "BANKNIFTY",
        row={
            "bias": "PE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_ltp": 1104.65,
            "ce_contract_ltp_live": 1169.85,
            "ce_contract_source_live": "UPSTOX_LIVE",
            "ce_contract_updated_at_live": lagged_iso,
            "pe_contract_ltp_live": 1104.65,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": fresh_iso,
            "ce_strike_count": 8,
            "pe_strike_count": 8,
            "strike": 51800.0,
            "expiry": "2026-03-30",
        },
    )

    assert snap["issue"] is True
    assert snap["badge"] == "PAIR"
    assert snap["issue_class"] == "PAIR"
    assert snap["pair_issue"] is True
    assert snap["pair_source_mixed"] is True
    assert snap["pair_age_gap_sec"] is not None
    reasons = [str(x) for x in list(snap.get("reasons") or [])]
    assert any(x.startswith("pair_side_age_gt_") for x in reasons)
    assert any(x.startswith("pair_age_gap_gt_") for x in reasons)
    assert "pair_source_mixed" in list(snap.get("reasons") or [])


def test_live_side_balance_snapshot_tolerates_same_provider_pair_age_cadence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = now.isoformat()
    lagged_iso = (now - timedelta(seconds=30)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._live_side_balance_snapshot(
        "NIFTY",
        row={
            "bias": "CE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_ltp": 178.35,
            "ce_contract_ltp_live": 178.35,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "ce_contract_updated_at_live": fresh_iso,
            "pe_contract_ltp_live": 214.80,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": lagged_iso,
            "ce_strike_count": 9,
            "pe_strike_count": 9,
            "strike": 23950.0,
            "expiry": "2026-03-30",
        },
    )

    assert snap["ce_fresh"] is True
    assert snap["pe_fresh"] is True
    assert snap["pair_source_mixed"] is False
    assert snap["pair_issue"] is False
    assert snap["issue"] is False
    reasons = [str(x) for x in list(snap.get("reasons") or [])]
    assert not any(x.startswith("pair_side_age_gt_") for x in reasons)
    assert not any(x.startswith("pair_age_gap_gt_") for x in reasons)


def test_live_side_balance_snapshot_does_not_thin_penalize_fallback_date_pairing_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._live_side_balance_snapshot(
        "NIFTY",
        row={
            "bias": "PE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_ltp": 151.4,
            "ce_contract_ltp_live": 340.0,
            "ce_contract_source_live": "UPSTOX_WS_LIVE",
            "ce_contract_updated_at_live": fresh_iso,
            "pe_contract_ltp_live": 151.4,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": fresh_iso,
            "ce_strike_count": 1,
            "pe_strike_count": 1,
            "ce_pe_pairing_source": "intraday_15m_compatible_fallback_date",
            "strike": 23650.0,
            "expiry": "2026-03-24",
        },
    )

    assert snap["pairing_counts_stale"] is True
    assert snap["pairing_source"] == "intraday_15m_compatible_fallback_date"
    assert snap["issue"] is False
    assert snap["badge"] == ""
    assert snap["grade"] == "AMBER"
    assert "ce_live_strike_floor_lt_8" not in list(snap.get("reasons") or [])
    assert "pe_live_strike_floor_lt_8" not in list(snap.get("reasons") or [])
    assert "fallback trade date" in str(snap.get("note") or "")


def test_live_side_balance_snapshot_keeps_same_day_thin_penalty_for_sparse_live_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    snap = gateway._live_side_balance_snapshot(
        "BANKNIFTY",
        row={
            "bias": "CE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "contract_ltp": 1108.9,
            "ce_contract_ltp_live": 1108.9,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "ce_contract_updated_at_live": fresh_iso,
            "pe_contract_ltp_live": 619.35,
            "pe_contract_source_live": "UPSTOX_WS_LIVE",
            "pe_contract_updated_at_live": fresh_iso,
            "ce_strike_count": 2,
            "pe_strike_count": 2,
            "ce_pe_pairing_source": "intraday_15m_compatible",
            "strike": 55000.0,
            "expiry": "2026-03-30",
        },
    )

    assert snap["pairing_counts_stale"] is False
    assert snap["issue"] is True
    assert snap["badge"] == "THIN"
    assert snap["issue_class"] == "THIN"
    assert snap["remediation"] == "same_day_index_ladder_backfill"
    assert "ce_live_strike_floor_lt_8" in list(snap.get("reasons") or [])
    assert "pe_live_strike_floor_lt_8" in list(snap.get("reasons") or [])


def test_issue_auto_backfill_candidates_include_index_thin_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()

    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["BANKNIFTY", "BAJFINANCE"])
    monkeypatch.setattr(gateway, "_contract_backfill_state", lambda symbol, signal: {"pending": False, "status": "ok"})
    monkeypatch.setattr(
        gateway,
        "_data_freshness_snapshot",
        lambda: {
            "intraday_lag_days": 0,
            "intraday_data_age_sec": 0.0,
            "symbol_lag_days": {"BANKNIFTY": 0, "BAJFINANCE": 0},
            "symbol_data_age_sec": {"BANKNIFTY": 60.0, "BAJFINANCE": 60.0},
        },
    )

    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "bias": "CE",
            "expiry": "2026-03-30",
            "strike": 55000.0,
            "contract_ltp": 1108.9,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "live_side_balance_issue": True,
            "live_side_balance_reasons": ["ce_live_strike_floor_lt_8", "pe_live_strike_floor_lt_8"],
            "auto_quality_pass": False,
            "feed_quality_grade": "AMBER",
        },
        "BAJFINANCE": {
            "symbol": "BAJFINANCE",
            "bias": "CE",
            "expiry": "2026-03-30",
            "strike": 870.0,
            "contract_ltp": 22.5,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "live_side_balance_issue": True,
            "live_side_balance_reasons": ["live_side_ratio_lt_0.50"],
            "auto_quality_pass": True,
            "feed_quality_grade": "AMBER",
        },
    }

    symbols, reason_map, eligible_rows = gateway._collect_issue_auto_backfill_candidates(now_ts=now.timestamp())

    assert eligible_rows == 2
    assert symbols == ["BANKNIFTY", "BAJFINANCE"]
    assert "thin_same_day_index_ladder" in reason_map["BANKNIFTY"]
    assert "auto_quality_failed" in reason_map["BANKNIFTY"]
    assert "feed_quality:AMBER" in reason_map["BANKNIFTY"]
    assert "thin_same_day_stock_ladder" in reason_map["BAJFINANCE"]


def test_issue_auto_backfill_candidates_include_stock_thin_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()

    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["ICICIBANK"])
    monkeypatch.setattr(gateway, "_contract_backfill_state", lambda symbol, signal: {"pending": False, "status": "ok"})
    monkeypatch.setattr(
        gateway,
        "_data_freshness_snapshot",
        lambda: {
            "intraday_lag_days": 0,
            "intraday_data_age_sec": 0.0,
            "symbol_lag_days": {"ICICIBANK": 0},
            "symbol_data_age_sec": {"ICICIBANK": 60.0},
        },
    )

    gateway.state["market"] = {
        "ICICIBANK": {
            "symbol": "ICICIBANK",
            "bias": "PE",
            "expiry": "2026-03-30",
            "strike": 1290.0,
            "contract_ltp": 27.8,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "live_side_balance_issue": True,
            "live_side_balance_class": "THIN",
            "live_side_balance_reasons": ["live_side_ratio_lt_0.50"],
            "feed_quality_grade": "AMBER",
        },
    }

    symbols, reason_map, eligible_rows = gateway._collect_issue_auto_backfill_candidates(now_ts=now.timestamp())

    assert eligible_rows == 1
    assert symbols == ["ICICIBANK"]
    assert "thin_same_day_stock_ladder" in reason_map["ICICIBANK"]
    assert "feed_quality:AMBER" in reason_map["ICICIBANK"]


def test_issue_auto_backfill_candidates_include_stale_data_symbols(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now().astimezone()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()

    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["BANKNIFTY", "NIFTY", "RELIANCE"])
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_contract_backfill_state", lambda symbol, signal: {"pending": False, "status": "ok"})
    monkeypatch.setattr(
        gateway,
        "_data_freshness_snapshot",
        lambda: {
            "intraday_lag_days": 0,
            "intraday_data_age_sec": 0.0,
            "symbol_lag_days": {"BANKNIFTY": 0, "NIFTY": 0, "RELIANCE": 0},
            "symbol_data_age_sec": {"BANKNIFTY": 60.0, "NIFTY": 2705.0, "RELIANCE": 2460.0},
        },
    )

    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "bias": "CE",
            "expiry": "2026-03-30",
            "strike": 55000.0,
            "contract_ltp": 1108.9,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "live_side_balance_issue": True,
            "live_side_balance_reasons": ["ce_live_strike_floor_lt_8", "pe_live_strike_floor_lt_8"],
            "auto_quality_pass": False,
            "feed_quality_grade": "AMBER",
        },
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "expiry": "2026-04-07",
            "strike": 22800.0,
            "contract_ltp": 211.45,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "feed_quality_grade": "GREEN",
        },
        "RELIANCE": {
            "symbol": "RELIANCE",
            "bias": "PE",
            "expiry": "2026-04-28",
            "strike": 1350.0,
            "contract_ltp": 35.95,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "feed_quality_grade": "GREEN",
        },
    }

    symbols, reason_map, eligible_rows = gateway._collect_issue_auto_backfill_candidates(now_ts=now.timestamp())

    assert eligible_rows == 3
    assert symbols == ["NIFTY", "RELIANCE", "BANKNIFTY"]
    assert "data_stale_intraday_age_2705s" in reason_map["NIFTY"]
    assert "data_stale_intraday_age_2460s" in reason_map["RELIANCE"]
    assert "thin_same_day_index_ladder" in reason_map["BANKNIFTY"]


def test_issue_auto_backfill_schedule_requires_systematic_streak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["issue_auto_backfill_enabled"] = True
    cfg["issue_auto_backfill_market_open_only"] = True
    cfg["issue_auto_backfill_interval_sec"] = 120.0
    cfg["issue_auto_backfill_systematic_only_enabled"] = True
    cfg["issue_auto_backfill_systematic_min_scans"] = 2
    cfg["issue_auto_backfill_systematic_min_symbols"] = 1
    cfg["issue_auto_backfill_skip_when_serving_stressed"] = False
    gateway._issue_auto_backfill_started_at = 0.0
    gateway._issue_auto_backfill_last_at = 0.0
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(
        gateway,
        "_collect_issue_auto_backfill_candidates",
        lambda now_ts=None: (
            ["NIFTY"],
            {"NIFTY": ["data_stale_intraday_age_2705s"]},
            1,
        ),
    )

    scheduled: list[str] = []

    class _DummyTask:
        def done(self) -> bool:
            return False

        def cancel(self) -> None:
            return None

    def _fake_create_task(coro):
        scheduled.append("scheduled")
        coro.close()
        return _DummyTask()

    monkeypatch.setattr(asyncio, "create_task", _fake_create_task)

    gateway._maybe_schedule_issue_auto_backfill(now_ts=1000.0)
    assert scheduled == []
    assert gateway.state["learning"]["issue_auto_backfill_last_skip_reason"] == "systematic_streak_below_min:1/2"

    gateway._maybe_schedule_issue_auto_backfill(now_ts=1130.0)
    assert scheduled == ["scheduled"]
    assert gateway.state["learning"]["issue_auto_backfill_last_skip_reason"] == ""


def test_issue_auto_backfill_schedule_runs_in_preopen_when_market_open_only_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["issue_auto_backfill_enabled"] = True
    cfg["issue_auto_backfill_market_open_only"] = True
    cfg["issue_auto_backfill_interval_sec"] = 120.0
    cfg["issue_auto_backfill_systematic_only_enabled"] = False
    cfg["issue_auto_backfill_skip_when_serving_stressed"] = False
    gateway._issue_auto_backfill_started_at = 0.0
    gateway._issue_auto_backfill_last_at = 0.0
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: False)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "PREOPEN")
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(
        gateway,
        "_collect_issue_auto_backfill_candidates",
        lambda now_ts=None: (
            ["NIFTY"],
            {"NIFTY": ["data_stale_intraday_age_2705s"]},
            1,
        ),
    )

    scheduled: list[str] = []

    class _DummyTask:
        def done(self) -> bool:
            return False

        def cancel(self) -> None:
            return None

    def _fake_create_task(coro):
        scheduled.append("scheduled")
        coro.close()
        return _DummyTask()

    monkeypatch.setattr(asyncio, "create_task", _fake_create_task)

    gateway._maybe_schedule_issue_auto_backfill(now_ts=1000.0)

    assert scheduled == ["scheduled"]
    assert gateway.state["learning"]["issue_auto_backfill_last_skip_reason"] == ""


def test_issue_auto_backfill_schedule_skips_when_serving_stressed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["issue_auto_backfill_enabled"] = True
    cfg["issue_auto_backfill_market_open_only"] = True
    cfg["issue_auto_backfill_interval_sec"] = 120.0
    cfg["issue_auto_backfill_systematic_only_enabled"] = True
    cfg["issue_auto_backfill_systematic_min_scans"] = 1
    cfg["issue_auto_backfill_systematic_min_symbols"] = 1
    cfg["issue_auto_backfill_skip_when_serving_stressed"] = True
    gateway._issue_auto_backfill_started_at = 0.0
    gateway._issue_auto_backfill_last_at = 0.0
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(
        gateway,
        "_collect_issue_auto_backfill_candidates",
        lambda now_ts=None: (
            ["NIFTY"],
            {"NIFTY": ["thin_same_day_index_ladder"]},
            1,
        ),
    )
    monkeypatch.setattr(
        gateway,
        "_issue_auto_backfill_stress_snapshot",
        lambda now_ts=None, cfg=None: {
            "active": True,
            "reasons": ["serving_busy"],
        },
    )

    def _fail_if_scheduled(coro):
        coro.close()
        raise AssertionError("issue auto backfill must not schedule under serving stress")

    monkeypatch.setattr(asyncio, "create_task", _fail_if_scheduled)

    gateway._maybe_schedule_issue_auto_backfill(now_ts=1000.0)

    assert gateway._issue_auto_backfill_task is None
    assert gateway.state["learning"]["issue_auto_backfill_last_skip_reason"] == "serving_stressed:serving_busy"


def test_refresh_market_dual_side_live_quotes_hydrates_stock_opposite_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_quote_priority_symbols", lambda: ["RELIANCE"])
    monkeypatch.setattr(gateway, "_record_contract_tick", lambda *args, **kwargs: None)

    async def _fake_thread_call_with_timeout(fn, *args, **kwargs):
        return fn(*args)

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)
    monkeypatch.setattr(
        gateway,
        "_fetch_option_live_multi_meta",
        lambda signal: (27.25, "DHAN_LIVE") if str(signal.get("option_type", "")).upper() == "PE" else (None, ""),
    )

    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "bias": "CE",
            "expiry": "2026-03-30",
            "strike": 1420.0,
            "contract_ltp": 18.9,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "ce_contract_ltp_live": 18.9,
            "ce_contract_source_live": "DHAN_WS_LIVE",
            "ce_contract_updated_at_live": fresh_iso,
        }
    }

    asyncio.run(
        gateway._refresh_market_dual_side_live_quotes(
            timeout_sec=0.05,
            bootstrap_timeout_sec=0.05,
        )
    )

    row = gateway.state["market"]["RELIANCE"]
    assert row["pe_contract_ltp_live"] == pytest.approx(27.25)
    assert row["pe_contract_source_live"] == "DHAN_LIVE"
    assert row["pe_live_quote_fresh"] is True
    assert row["live_side_balance_one_sided"] is False


def test_annotate_live_side_balance_row_syncs_display_prices_from_live_side_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    row = {
        "symbol": "BHARTIARTL",
        "bias": "PE",
        "expiry": "2026-03-30",
        "strike": 1840.0,
        "contract_ltp": 53.15,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
        "ce_current_price": 19.05,
        "pe_current_price": 58.75,
        "ce_contract_ltp_live": 29.9,
        "ce_contract_source_live": "UPSTOX_WS_LIVE",
        "ce_contract_updated_at_live": fresh_iso,
        "ce_strike_count": 1,
        "pe_strike_count": 1,
    }

    gateway._annotate_live_side_balance_row("BHARTIARTL", row)

    assert row["ce_current_price"] == pytest.approx(29.9)
    assert row["ce_current_price_source"] == "UPSTOX_WS_LIVE"
    assert row["pe_current_price"] == pytest.approx(53.15)
    assert row["pe_current_price_source"] == "DHAN_WS_LIVE"
    assert row["pe_contract_ltp_live"] == pytest.approx(53.15)
    assert row["pe_contract_source_live"] == "DHAN_WS_LIVE"


def test_annotate_live_side_balance_row_refreshes_selected_side_live_fields_from_fresher_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    stale_iso = (now - timedelta(minutes=8)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    row = {
        "symbol": "RELIANCE",
        "bias": "CE",
        "expiry": "2026-03-30",
        "strike": 1420.0,
        "contract_ltp": 19.75,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
        "ce_contract_ltp_live": 20.1,
        "ce_contract_source_live": "UPSTOX_LIVE",
        "ce_contract_updated_at_live": stale_iso,
        "pe_contract_ltp_live": 42.65,
        "pe_contract_source_live": "UPSTOX_WS_LIVE_HOLD",
        "pe_contract_updated_at_live": fresh_iso,
        "ce_strike_count": 1,
        "pe_strike_count": 1,
    }

    gateway._annotate_live_side_balance_row("RELIANCE", row)

    assert row["ce_contract_ltp_live"] == pytest.approx(19.75)
    assert row["ce_contract_source_live"] == "DHAN_WS_LIVE"
    assert row["ce_contract_updated_at_live"] == fresh_iso
    assert row["ce_current_price"] == pytest.approx(19.75)
    assert row["ce_current_price_source"] == "DHAN_WS_LIVE"
    assert row["live_side_balance_one_sided"] is False


def test_annotate_live_side_balance_row_exposes_pair_truth_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=4)).isoformat()
    lagged_iso = (now - timedelta(seconds=41)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    row = {
        "symbol": "BANKNIFTY",
        "bias": "PE",
        "expiry": "2026-03-30",
        "strike": 51800.0,
        "contract_ltp": 1104.65,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
        "ce_contract_ltp_live": 1169.85,
        "ce_contract_source_live": "UPSTOX_LIVE",
        "ce_contract_updated_at_live": lagged_iso,
        "pe_contract_ltp_live": 1104.65,
        "pe_contract_source_live": "DHAN_WS_LIVE",
        "pe_contract_updated_at_live": fresh_iso,
        "ce_strike_count": 8,
        "pe_strike_count": 8,
    }

    gateway._annotate_live_side_balance_row("BANKNIFTY", row)

    assert row["live_side_balance_pair_issue"] is True
    assert row["live_side_balance_pair_source_mixed"] is True
    assert row["live_side_balance_pair_age_gap_sec"] is not None
    assert row["ce_live_quote_provider"] == "upstox"
    assert row["pe_live_quote_provider"] == "dhan"
    assert row["live_side_balance_badge"] == "PAIR"
    assert row["pair_state_gate_reason"] == "pair_truth_issue"
    assert row["pair_state_strictness"] == "PAIR_MIXED_PROVIDER"
    assert row["pair_state_provider_mixed"] is True


def test_annotate_live_side_balance_row_promotes_recent_quote_meta_for_stale_opposite_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    stale_iso = (now - timedelta(seconds=24)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    row = {
        "symbol": "RELIANCE",
        "bias": "CE",
        "expiry": "2026-03-30",
        "strike": 1420.0,
        "contract_ltp": 18.9,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
        "ce_contract_ltp_live": 18.9,
        "ce_contract_source_live": "DHAN_WS_LIVE",
        "ce_contract_updated_at_live": fresh_iso,
        "pe_contract_ltp_live": 42.65,
        "pe_contract_source_live": "DHAN_WS_LIVE",
        "pe_contract_updated_at_live": stale_iso,
        "ce_strike_count": 8,
        "pe_strike_count": 8,
    }
    pe_signal = {
        "symbol": "RELIANCE",
        "option_type": "PE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 1420.0,
        "current_price": 41.75,
    }
    gateway._cache_option_quote_meta(
        gateway._contract_key(pe_signal),
        {"price": 41.75},
        "DHAN_WS_LIVE",
    )

    gateway._annotate_live_side_balance_row("RELIANCE", row)

    assert row["pe_contract_ltp_live"] == pytest.approx(41.75)
    assert row["pe_contract_source_live"] == "DHAN_WS_LIVE"
    assert row["pe_current_price"] == pytest.approx(41.75)
    assert row["pe_current_price_source"] == "DHAN_WS_LIVE"
    assert row["live_side_balance_pair_issue"] is False


def test_selected_signal_source_truth_snapshot_prefers_selected_contract_source_over_stale_market_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=1)).isoformat()
    stale_iso = (now - timedelta(seconds=18)).isoformat()

    row = {
        "symbol": "RELIANCE",
        "selected_side": "CE",
        "bias": "CE",
        "option_type": "CE",
        "expiry": "2026-03-30",
        "strike": 1420.0,
        "underlying_source": "DHAN_WS_LIVE",
        "underlying_updated_at": fresh_iso,
        "contract_source": "UPSTOX_LIVE",
        "contract_updated_at": stale_iso,
        "ce_contract_source_live": "UPSTOX_LIVE",
        "ce_contract_updated_at_live": stale_iso,
        "pe_contract_source_live": "DHAN_WS_LIVE",
        "pe_contract_updated_at_live": fresh_iso,
        "pe_contract_ltp_live": 42.65,
    }
    signal = {
        "symbol": "RELIANCE",
        "option_type": "PE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 1420.0,
        "current_price": 42.65,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
        "_market_contract_source": "UPSTOX_LIVE",
        "_market_contract_updated_at": stale_iso,
    }

    snapshot = gateway._selected_signal_source_truth_snapshot(signal, row)

    assert snapshot["tag"] == "AGREE"
    assert snapshot["underlying_provider"] == "DHAN"
    assert snapshot["contract_provider"] == "DHAN"
    assert snapshot["truth_tier"] != "MIXED_PAIR"


def test_refresh_source_truth_auto_gate_reasons_clears_stale_source_truth_residue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    row = {
        "symbol": "SBIN",
        "source_alignment_tag": "AGREE",
        "source_alignment_truth_tier": "PAIR_FULL",
        "auto_gate_reasons": ["late_session_lt_30m_left_2m", "source_truth_mixed_pair"],
    }

    gateway._refresh_source_truth_auto_gate_reasons(
        row,
        gateway._source_truth_auto_gate_reason_from_snapshot(
            {"tag": "AGREE", "truth_tier": "PAIR_FULL", "pair_age_gap_sec": None}
        ),
    )

    assert row["auto_gate_reasons"] == ["late_session_lt_30m_left_2m"]


def test_best_signal_for_symbol_prefers_selection_confidence_over_stability_biased_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {"RELIANCE": {"bias": "CE"}}
    gateway.state["config"]["deterministic_intrabar_confidence_enabled"] = False
    gateway.state["config"]["underlying_first_side_authority_enabled"] = False
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda payload: payload)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda *args, **kwargs: args[1])
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda payload: payload)

    def _fake_attach(symbol: str, signal: dict, freshness=None) -> dict:
        out = dict(signal)
        out["selection_confidence_pct"] = 20.0 if out.get("option_type") == "CE" else 80.0
        out["model_confidence_pct"] = out["selection_confidence_pct"]
        out["composite_confidence_pct"] = 60.0 if out.get("option_type") == "CE" else 40.0
        return out

    monkeypatch.setattr(gateway, "_attach_composite_confidence", _fake_attach)

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            side = str(kwargs.get("option_type") or "").upper()
            return {
                "symbol": "RELIANCE",
                "option_type": side,
                "blast_probability": 0.20 if side == "CE" else 0.80,
                "current_price": 19.5 if side == "CE" else 43.1,
                "side_total_volume": 1000 if side == "CE" else 900,
                "side_total_oi": 2000 if side == "CE" else 1800,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert best["option_type"] == "PE"
    assert best["_side_prob_pct"]["CE"] == pytest.approx(60.0)
    assert best["_side_prob_pct"]["PE"] == pytest.approx(40.0)
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(20.0)
    assert best["_side_selection_conf_pct"]["PE"] == pytest.approx(80.0)
    assert best["_side_model_prob_pct"]["CE"] == pytest.approx(20.0)
    assert best["_side_model_prob_pct"]["PE"] == pytest.approx(80.0)
    assert best["_opp_prob"] == pytest.approx(60.0)
    assert best["_opp_selection_conf"] == pytest.approx(20.0)
    assert best["_opp_model_prob"] == pytest.approx(20.0)


def test_best_signal_for_symbol_underlying_first_keeps_strong_side_when_contract_is_bad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {"RELIANCE": {"symbol": "RELIANCE", "bias": "CE"}}
    gateway.state["config"]["deterministic_intrabar_confidence_enabled"] = False
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(
        gateway,
        "_maybe_reanchor_side_flip_best",
        lambda symbol, best, side_results, market_row, **kwargs: best,
    )

    def _fake_predict(_eng, symbol, side, **kwargs):
        base = {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 1400.0 if side == "CE" else 1390.0,
            "underlying_price": 1405.0,
            "selection_confidence_pct": 61.0 if side == "CE" else 58.0,
            "composite_confidence_pct": 60.0 if side == "CE" else 57.0,
            "blast_probability": 0.61 if side == "CE" else 0.58,
            "current_price": 21.0 if side == "CE" else 18.0,
            "is_trade_allowed": False,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": True,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        }
        return base

    def _fake_attach(signal: dict) -> dict:
        out = dict(signal)
        if out.get("option_type") == "CE":
            out.update(
                {
                    "side_confidence_pct": 80.0,
                    "prediction_contract_gate_state": "BLOCK",
                    "prediction_contract_publish_score_pct": 72.0,
                    "contract_tradeability_score": 35.0,
                    "dow_neutral_abstain": False,
                }
            )
        else:
            out.update(
                {
                    "side_confidence_pct": 62.0,
                    "prediction_contract_gate_state": "ALLOW",
                    "prediction_contract_publish_score_pct": 68.0,
                    "contract_tradeability_score": 88.0,
                    "dow_neutral_abstain": False,
                }
            )
        return out

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_attach_prediction_contract", _fake_attach)

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert best["option_type"] == "CE"
    assert best["underlying_first_overlay_penalty_pct"] > 0.0
    assert best["_side_selection_conf_pct"]["CE"] > best["_side_selection_conf_pct"]["PE"]


def test_best_signal_for_symbol_underlying_first_can_rerank_to_cleaner_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {"RELIANCE": {"symbol": "RELIANCE", "bias": "CE"}}
    gateway.state["config"]["deterministic_intrabar_confidence_enabled"] = False
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(
        gateway,
        "_maybe_reanchor_side_flip_best",
        lambda symbol, best, side_results, market_row, **kwargs: best,
    )

    def _fake_predict(_eng, symbol, side, **kwargs):
        base = {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 1400.0 if side == "CE" else 1390.0,
            "underlying_price": 1405.0,
            "selection_confidence_pct": 63.0 if side == "CE" else 58.0,
            "composite_confidence_pct": 64.0 if side == "CE" else 59.0,
            "blast_probability": 0.63 if side == "CE" else 0.58,
            "current_price": 21.0 if side == "CE" else 18.0,
            "is_trade_allowed": False,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": True,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        }
        return base

    def _fake_attach(signal: dict) -> dict:
        out = dict(signal)
        if out.get("option_type") == "CE":
            out.update(
                {
                    "side_confidence_pct": 52.0,
                    "prediction_contract_gate_state": "BLOCK",
                    "prediction_contract_publish_score_pct": 55.0,
                    "contract_tradeability_score": 30.0,
                    "dow_neutral_abstain": False,
                }
            )
        else:
            out.update(
                {
                    "side_confidence_pct": 70.0,
                    "prediction_contract_gate_state": "ALLOW",
                    "prediction_contract_publish_score_pct": 71.0,
                    "contract_tradeability_score": 82.0,
                    "dow_neutral_abstain": False,
                }
            )
        return out

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_attach_prediction_contract", _fake_attach)

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert best["option_type"] == "PE"
    assert best["_side_selection_conf_pct"]["PE"] > best["_side_selection_conf_pct"]["CE"]


def test_best_signal_for_symbol_uses_pair_state_latency_relief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "pair_state_gate_reason": "source_truth_mixed_pair",
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0 if side == "CE" else 138.0,
            "blast_probability": 0.61 if side == "CE" else 0.52,
            "selection_confidence_pct": 61.0 if side == "CE" else 52.0,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("NIFTY")

    assert calls == ["CE"]
    assert best["_prediction_single_side_latency_relief_used"] is True
    assert best["_prediction_pair_state_latency_reason"] == "source_truth_mixed_pair"
    assert best["_prediction_single_side_latency_relief_reason"] == "source_truth_mixed_pair"
    assert best["_prediction_single_side_latency_relief_block_reason"] == ""
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(61.0)
    assert best["_side_selection_conf_pct"]["PE"] is None
    assert best["_side_prediction_available"]["CE"] is True
    assert best["_side_prediction_available"]["PE"] is False


def test_best_signal_for_symbol_clears_stale_source_truth_latency_relief_on_clean_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "selected_side": "CE",
            "option_type": "CE",
            "pair_state_gate_reason": "source_truth_mixed_pair",
            "source_alignment_tag": "AGREE",
            "source_alignment_truth_tier": "PAIR_FULL",
            "source_alignment_pair_age_gap_sec": 0.2,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
            "live_side_balance_class": "",
            "live_side_balance_pair_issue": False,
            "live_side_balance_one_sided": False,
            "live_side_balance_pairing_counts_stale": False,
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0 if side == "CE" else 138.0,
            "blast_probability": 0.61 if side == "CE" else 0.52,
            "selection_confidence_pct": 61.0 if side == "CE" else 52.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("NIFTY")

    assert calls == ["CE", "PE"]
    assert best["_prediction_single_side_latency_relief_used"] is False
    assert best["_prediction_pair_state_latency_reason"] == ""


def test_best_signal_for_symbol_pair_aged_pair_full_keeps_dual_side_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "selected_side": "CE",
            "pair_state_gate_reason": "pair_truth_issue",
            "live_side_balance_class": "PAIR",
            "live_side_balance_pair_issue": True,
            "live_side_balance_one_sided": False,
            "live_side_balance_pair_source_mixed": False,
            "source_alignment_tag": "AGREE",
            "source_alignment_truth_tier": "PAIR_FULL",
            "source_alignment_pair_age_gap_sec": 0.8,
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0 if side == "CE" else 138.0,
            "blast_probability": 0.61 if side == "CE" else 0.52,
            "selection_confidence_pct": 61.0 if side == "CE" else 52.0,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("NIFTY")

    assert calls == ["CE", "PE"]
    assert best["_prediction_single_side_latency_relief_used"] is False
    assert best["_prediction_pair_state_latency_reason"] == "pair_truth_issue"
    assert best["_prediction_single_side_latency_relief_reason"] == ""
    assert best["_prediction_single_side_latency_relief_block_reason"] == "pair_truth_issue_dual_eval_enforced"
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(61.0)
    assert best["_side_selection_conf_pct"]["PE"] == pytest.approx(52.0)


def test_best_signal_for_symbol_stale_pairing_counts_pair_full_clean_keeps_dual_side_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "bias": "CE",
            "selected_side": "CE",
            "pair_state_gate_reason": "stale_pairing_counts",
            "source_alignment_tag": "AGREE",
            "source_alignment_truth_tier": "PAIR_FULL",
            "live_side_balance_pairing_counts_stale": True,
            "live_side_balance_pair_issue": False,
            "live_side_balance_one_sided": False,
            "ce_live_quote_fresh": True,
            "pe_live_quote_fresh": True,
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 1420.0,
            "current_price": 33.0 if side == "CE" else 27.0,
            "blast_probability": 0.56 if side == "CE" else 0.48,
            "selection_confidence_pct": 56.0 if side == "CE" else 48.0,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert calls == ["CE", "PE"]
    assert best["_prediction_single_side_latency_relief_used"] is False
    assert best["_prediction_pair_state_latency_reason"] == ""
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(56.0)
    assert best["_side_selection_conf_pct"]["PE"] == pytest.approx(48.0)


def test_best_signal_for_symbol_stale_pairing_counts_mixed_pair_keeps_single_side_relief(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "bias": "CE",
            "selected_side": "CE",
            "pair_state_gate_reason": "stale_pairing_counts",
            "source_alignment_tag": "MIXED",
            "source_alignment_truth_tier": "MIXED_PAIR",
            "live_side_balance_pairing_counts_stale": True,
            "live_side_balance_pair_issue": False,
            "live_side_balance_one_sided": False,
            "ce_live_quote_fresh": True,
            "pe_live_quote_fresh": True,
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 1420.0,
            "current_price": 33.0 if side == "CE" else 27.0,
            "blast_probability": 0.56 if side == "CE" else 0.48,
            "selection_confidence_pct": 56.0 if side == "CE" else 48.0,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert calls == ["CE"]
    assert best["_prediction_single_side_latency_relief_used"] is True
    assert best["_prediction_pair_state_latency_reason"] in {"stale_pairing_counts", "source_truth_mixed_pair"}
    assert best["_prediction_single_side_latency_relief_reason"] in {"stale_pairing_counts", "source_truth_mixed_pair"}
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(56.0)
    assert best["_side_selection_conf_pct"]["PE"] is None


def test_best_signal_for_symbol_single_side_relief_carries_recent_opposite_side_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "pair_state_gate_reason": "source_truth_mixed_pair",
            "pe_selection_confidence": 44.8,
            "pe_confidence_composite": 42.1,
            "pe_confidence_model": 41.2,
            "pe_allowed": False,
            "pe_current_price": 182.5,
            "pe_volume": 125000.0,
            "pe_oi": 450000.0,
            "pe_live_quote_fresh": True,
            "pe_live_quote_age_sec": 2.5,
        }
    }
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_board_bucket_cap", lambda *args, **kwargs: 1)
    monkeypatch.setattr(gateway, "_effective_monitoring_bucket_cap", lambda *args, **kwargs: (1, ""))
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(gateway, "_maybe_reanchor_side_flip_best", lambda *args, **kwargs: args[1])
    calls: list[str] = []

    def _fake_predict(eng, symbol, side, **kwargs):
        calls.append(str(side))
        return {
            "symbol": symbol,
            "option_type": side,
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0,
            "blast_probability": 0.61,
            "selection_confidence_pct": 61.0,
            "is_trade_allowed": False,
        }

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda payload: dict(payload))

    best = gateway._best_signal_for_symbol("NIFTY")

    assert calls == ["CE"]
    assert best["_side_selection_conf_pct"]["CE"] == pytest.approx(61.0)
    assert best["_side_selection_conf_pct"]["PE"] == pytest.approx(44.8)
    assert best["_side_prob_pct"]["PE"] == pytest.approx(42.1)
    assert best["_side_model_prob_pct"]["PE"] == pytest.approx(41.2)
    assert best["_side_prediction_available"]["PE"] is False
    assert best["_side_prediction_carried_forward"]["PE"] is True


def test_best_signal_for_symbol_reanchors_execution_universe_when_monitor_signal_too_far(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {"NIFTY": {"bias": "CE"}}
    gateway.state["config"]["buyer_board_monitor_bucket_abs_cap_index"] = 5
    gateway.state["config"]["buyer_board_execution_bucket_abs_cap_index"] = 1
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda payload: payload)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda *args, **kwargs: args[1])
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda payload: payload)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda payload: payload)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, signal, freshness=None: signal)

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            side = str(kwargs.get("option_type") or "").upper()
            bucket_abs_cap = kwargs.get("bucket_abs_cap")
            strike = 25250.0 if side == "CE" else 24750.0
            if bucket_abs_cap == 1:
                strike = 25050.0 if side == "CE" else 24950.0
            conf = 82.0 if side == "CE" else 51.0
            return {
                "symbol": "NIFTY",
                "option_type": side,
                "selected_expiry": "2026-03-17",
                "adjusted_strike": strike,
                "underlying_price": 25020.0,
                "selection_confidence_pct": conf,
                "composite_confidence_pct": conf - 2.0,
                "blast_probability": conf / 100.0,
                "current_price": 185.0 if side == "CE" else 164.0,
                "side_total_volume": 1000.0,
                "side_total_oi": 2000.0,
                "is_trade_allowed": side == "CE",
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("NIFTY")

    assert best["option_type"] == "CE"
    assert best["adjusted_strike"] == pytest.approx(25050.0)
    assert best["_execution_universe_reanchor_used"] is True
    assert best["_buyer_board_results"]["CE"]["monitoring"]["adjusted_strike"] == pytest.approx(25250.0)
    assert best["_buyer_board_results"]["CE"]["execution"]["adjusted_strike"] == pytest.approx(25050.0)


def test_select_signal_for_board_uses_selection_confidence_for_side_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["strike_switch_min_delta_pct"] = 0.6
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "composite_confidence_pct": 60.0,
        "selection_confidence_pct": 49.0,
        "_selected_at_ts": datetime.now().timestamp(),
        "_signal_refreshed_at_ts": datetime.now().timestamp(),
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "PE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "composite_confidence_pct": 40.0,
        "selection_confidence_pct": 50.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["option_type"] == "PE"
    assert selected["_switch_reason"] == "PROBABILITY_UPGRADE"


def test_select_signal_for_board_preserves_underlying_anchor_on_same_contract_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    now_ts = datetime.now().timestamp()
    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 55.0,
        "_selected_at_ts": now_ts - 180.0,
        "_signal_refreshed_at_ts": now_ts - 30.0,
        "_selected_underlying_price": 1396.0,
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 56.0,
        "underlying_price": 1388.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["option_type"] == "CE"
    assert selected["_switch_reason"].endswith("REFRESH")
    assert selected["_selected_underlying_price"] == pytest.approx(1396.0)


def test_select_signal_for_board_reanchors_same_contract_after_refresh_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["same_contract_refresh_reanchor_count"] = 3
    gateway.state["config"]["same_contract_reanchor_age_sec"] = 900.0
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    old_selected_at = datetime.now().timestamp() - 90.0
    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 55.0,
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at,
        "_selected_underlying_price": 1396.0,
        "_same_contract_refresh_count": 2,
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1420.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 56.0,
        "underlying_price": 1388.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["option_type"] == "CE"
    assert selected["_switch_reason"] == "SAME_CONTRACT_REANCHOR"
    assert selected["_same_contract_refresh_count"] == 0
    assert selected["_selected_underlying_price"] == pytest.approx(1388.0)
    assert selected["_selection_anchor_reset_reason"] == "SAME_CONTRACT_REANCHOR"
    assert float(selected["_selected_at_ts"]) > old_selected_at


def test_select_signal_for_board_ignores_previous_session_cache_when_market_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    old_ts = datetime.now().timestamp() - 90000.0
    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "PE",
        "adjusted_strike": 1400.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 63.0,
        "_selected_at_ts": old_ts,
        "_signal_refreshed_at_ts": old_ts,
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1410.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 51.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["_switch_reason"] == "INIT"
    assert selected["_same_contract_refresh_count"] == 0
    assert selected["option_type"] == "CE"


def test_select_signal_for_board_drops_expired_cache_before_reinit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    fixed_now = datetime(2026, 4, 16, 10, 5, tzinfo=ZoneInfo("Asia/Kolkata"))

    def _fixed_market_now(now_dt=None):
        if now_dt is None:
            return fixed_now
        if now_dt.tzinfo is None or now_dt.utcoffset() is None:
            return now_dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
        return now_dt.astimezone(ZoneInfo("Asia/Kolkata"))

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_now_local", _fixed_market_now)

    old_ts = fixed_now.timestamp() - 120.0
    gateway._last_signal_cache["SENSEX"] = {
        "symbol": "SENSEX",
        "option_type": "CE",
        "adjusted_strike": 78500.0,
        "selected_expiry": "2026-03-12",
        "selection_confidence_pct": 58.0,
        "_selected_at_ts": old_ts,
        "_signal_refreshed_at_ts": old_ts,
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "SENSEX",
        "option_type": "CE",
        "adjusted_strike": 78500.0,
        "selected_expiry": "2026-04-16",
        "selection_confidence_pct": 52.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("SENSEX", candidate)

    assert selected["_switch_reason"] == "INIT"
    assert selected["selected_expiry"] == "2026-04-16"
    assert gateway._last_signal_cache["SENSEX"]["selected_expiry"] == "2026-04-16"


def test_predict_live_side_signal_rejects_expired_contract_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    fixed_now = datetime(2026, 4, 16, 10, 5, tzinfo=ZoneInfo("Asia/Kolkata"))

    def _fixed_market_now(now_dt=None):
        if now_dt is None:
            return fixed_now
        if now_dt.tzinfo is None or now_dt.utcoffset() is None:
            return now_dt.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
        return now_dt.astimezone(ZoneInfo("Asia/Kolkata"))

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            return {
                "symbol": "SENSEX",
                "option_type": "CE",
                "selected_expiry": "2026-03-12",
                "adjusted_strike": 78500.0,
                "selection_confidence_pct": 61.0,
                "is_trade_allowed": True,
                "core_prediction": {"meta": {}},
            }

    monkeypatch.setattr(gateway, "_market_now_local", _fixed_market_now)
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_register_side_suppression", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_clear_side_suppression", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda signal: signal)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda signal: signal)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda signal: signal)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda signal: signal)
    monkeypatch.setattr(
        gateway,
        "_apply_hybrid_sequence_buffer_gate",
        lambda symbol, signal, freshness=None: signal,
    )
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda signal: signal)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda signal: signal)
    monkeypatch.setattr(
        gateway,
        "_attach_composite_confidence",
        lambda symbol, signal, freshness=None: signal,
    )
    monkeypatch.setattr(gateway, "_annotate_signal_moneyness", lambda signal: signal)

    result = gateway._predict_live_side_signal(
        _FakeEngine(),
        "SENSEX",
        "CE",
        cfg=gateway.state["config"],
        freshness={},
        lookback_days=180,
        min_days=8,
        now_ts=fixed_now.timestamp(),
    )

    assert result == {}


def test_select_signal_for_board_uses_board_quality_upgrade_for_cleaner_notrade_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "PE",
        "adjusted_strike": 1400.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 61.0,
        "composite_confidence_pct": 62.0,
        "live_side_balance_class": "THIN",
        "live_side_balance_pairing_counts_stale": True,
        "live_side_balance_pairing_source": "options_data",
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "_selected_at_ts": datetime.now().timestamp(),
        "_signal_refreshed_at_ts": datetime.now().timestamp(),
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1410.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 56.0,
        "composite_confidence_pct": 57.0,
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": True,
            "rr_ratio": True,
            "max_stop_pct": True,
        },
        "auto_quality_pass": True,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["option_type"] == "CE"
    assert selected["_switch_reason"] == "BOARD_QUALITY_UPGRADE"


def test_select_signal_for_board_reanchors_stock_same_contract_after_sticky_notrade_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)

    old_selected_at = datetime.now().timestamp() - 75.0
    gateway._last_signal_cache["RELIANCE"] = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1410.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 57.0,
        "composite_confidence_pct": 58.0,
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at + 20.0,
        "_selected_underlying_price": 1402.0,
        "_same_contract_refresh_count": 2,
        "is_trade_allowed": False,
    }

    candidate = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "adjusted_strike": 1410.0,
        "selected_expiry": "2026-05-07",
        "selection_confidence_pct": 58.0,
        "composite_confidence_pct": 59.0,
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "underlying_price": 1405.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("RELIANCE", candidate)

    assert selected["_switch_reason"] == "SAME_CONTRACT_NOTRADE_REANCHOR"
    assert selected["_same_contract_refresh_count"] == 0
    assert selected["_selected_underlying_price"] == pytest.approx(1405.0)


def test_best_signal_for_symbol_prefers_cleaner_notrade_side_over_thin_high_conf_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {"RELIANCE": {"symbol": "RELIANCE", "bias": "CE"}}
    monkeypatch.setattr(gateway, "_ensure_engine", lambda: object())
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(
        gateway,
        "_apply_intrabar_confidence_maps",
        lambda symbol, side_results, buyer_board_results: (side_results, buyer_board_results),
    )
    monkeypatch.setattr(
        gateway,
        "_maybe_reanchor_side_flip_best",
        lambda symbol, best, side_results, market_row, **kwargs: best,
    )

    def _fake_predict(_eng, symbol, side, **kwargs):
        base = {
            "symbol": symbol,
            "selected_expiry": "2026-03-30",
            "underlying_price": 1405.0,
            "auto_quality_pass": True,
            "blast_probability": 0.55 if side == "PE" else 0.63,
            "selection_confidence_pct": 55.0 if side == "PE" else 63.0,
            "composite_confidence_pct": 56.0 if side == "PE" else 64.0,
            "is_trade_allowed": False,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": True if side == "PE" else False,
                "rr_ratio": True if side == "PE" else False,
                "max_stop_pct": True,
            },
        }
        if side == "CE":
            base.update(
                {
                    "option_type": "CE",
                    "adjusted_strike": 1410.0,
                    "live_side_balance_class": "THIN",
                    "live_side_balance_pairing_counts_stale": True,
                    "live_side_balance_pairing_source": "options_data",
                }
            )
        else:
            base.update(
                {
                    "option_type": "PE",
                    "adjusted_strike": 1400.0,
                    "live_side_balance_class": "OK",
                }
            )
        return base

    monkeypatch.setattr(gateway, "_predict_live_side_signal", _fake_predict)

    best = gateway._best_signal_for_symbol("RELIANCE")

    assert best["option_type"] == "PE"


def test_maybe_reanchor_same_contract_after_guard_resets_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["same_contract_guard_reanchor_enabled"] = True
    gateway.state["config"]["index_same_contract_guard_reanchor_age_sec"] = 45.0

    old_selected_at = datetime.now().timestamp() - 120.0
    signal = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "underlying_price": 23121.0,
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at + 60.0,
        "_selected_underlying_price": 23105.0,
        "_same_contract_refresh_count": 5,
        "_switch_reason": "SAME_CONTRACT_REFRESH|allowed_sync_lost:live_sync_contract_ticks<2",
    }

    out = gateway._maybe_reanchor_same_contract_after_guard("NIFTY", signal)

    assert out["_same_contract_refresh_count"] == 0
    assert out["_selection_anchor_reset_reason"] == "GUARD_REANCHOR"
    assert out["_selected_underlying_price"] == pytest.approx(23121.0)
    assert out["_switch_reason"].endswith("GUARD_REANCHOR")
    assert float(out["_selected_at_ts"]) > old_selected_at


def test_apply_index_moneyness_step_cap_blocks_far_index_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["index_moneyness_step_cap_enabled"] = True
    gateway.state["config"]["index_moneyness_step_cap_steps"] = 5.0

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "adjusted_strike": 23550.0,
        "underlying_price": 23300.0,
        "is_trade_allowed": True,
        "auto_gate_reasons": [],
    }

    out = gateway._apply_index_moneyness_step_cap(signal)

    assert out["is_trade_allowed"] is False
    assert out["index_moneyness_step_cap_blocked"] is True
    assert out["moneyness_bucket"] == 5
    assert out["moneyness_label"] == "OTM"
    assert out["signed_steps_from_atm"] == pytest.approx(5.0)
    assert "index_moneyness_steps_gte_5" in out["auto_gate_reasons"]


@pytest.mark.parametrize(
    ("symbol", "underlying_price", "cached_strike", "current_strike", "expiry"),
    [
        ("NIFTY", 23121.0, 23500.0, 23150.0, "2026-04-17"),
        ("BANKNIFTY", 53591.2, 54800.0, 53600.0, "2026-04-30"),
    ],
)
def test_select_signal_for_board_reanchors_generic_index_after_repeated_drift_blocks(
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    underlying_price: float,
    cached_strike: float,
    current_strike: float,
    expiry: str,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["index_contract_drift_reanchor_enabled"] = True
    gateway.state["config"]["index_contract_drift_reanchor_block_count"] = 3
    gateway.state["config"]["index_contract_drift_reanchor_min_improvement_steps"] = 0.5

    old_selected_at = datetime.now().timestamp() - 120.0
    cached = {
        "symbol": symbol,
        "option_type": "PE",
        "adjusted_strike": cached_strike,
        "selected_expiry": expiry,
        "selection_confidence_pct": 45.0,
        "blast_probability": 0.45,
        "underlying_price": underlying_price,
        "is_trade_allowed": False,
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at + 30.0,
        "_selected_underlying_price": underlying_price,
        "_same_contract_refresh_count": 4,
    }

    for expected_count in (1, 2, 3):
        blocked = gateway._apply_index_strike_stretch_guard(dict(cached))
        blocked = gateway._apply_index_contract_drift_guard(blocked)
        assert blocked["index_contract_drift_blocked"] is True
        assert blocked["index_contract_drift_block_count"] == expected_count

    gateway._last_signal_cache[symbol] = {
        **cached,
        "_selected_at_ts": datetime.now().timestamp() - 5.0,
        "_signal_refreshed_at_ts": datetime.now().timestamp() - 1.0,
    }
    candidate = {
        "symbol": symbol,
        "option_type": "PE",
        "adjusted_strike": current_strike,
        "selected_expiry": expiry,
        "selection_confidence_pct": 44.5,
        "blast_probability": 0.445,
        "underlying_price": underlying_price,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board(symbol, candidate)

    assert selected["symbol"] == symbol
    assert selected["adjusted_strike"] == pytest.approx(current_strike)
    assert selected["_switch_reason"] == "INDEX_CONTRACT_DRIFT_REANCHOR"
    assert selected["_selection_anchor_reset_reason"] == "INDEX_CONTRACT_DRIFT_REANCHOR"
    assert selected["index_contract_drift_block_count"] == 3
    assert selected["index_contract_drift_reanchor_from_steps"] > selected["index_contract_drift_reanchor_to_steps"]
    assert gateway._index_drift_reanchor_state.get(symbol) is None


def test_select_signal_for_board_does_not_reanchor_index_drift_on_side_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["index_contract_drift_reanchor_enabled"] = True
    gateway.state["config"]["index_contract_drift_reanchor_block_count"] = 1

    old_selected_at = datetime.now().timestamp() - 120.0
    cached = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "adjusted_strike": 23500.0,
        "selected_expiry": "2026-04-17",
        "selection_confidence_pct": 45.0,
        "blast_probability": 0.45,
        "underlying_price": 23121.0,
        "is_trade_allowed": False,
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at + 30.0,
        "_selected_underlying_price": 23121.0,
    }
    blocked = gateway._apply_index_strike_stretch_guard(dict(cached))
    blocked = gateway._apply_index_contract_drift_guard(blocked)
    assert blocked["index_contract_drift_block_count"] == 1

    gateway._last_signal_cache["NIFTY"] = {
        **cached,
        "_selected_at_ts": datetime.now().timestamp() - 5.0,
        "_signal_refreshed_at_ts": datetime.now().timestamp() - 1.0,
    }
    candidate = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "adjusted_strike": 23150.0,
        "selected_expiry": "2026-04-17",
        "selection_confidence_pct": 44.0,
        "blast_probability": 0.44,
        "underlying_price": 23121.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("NIFTY", candidate)

    assert selected["option_type"] == "CE"
    assert selected["adjusted_strike"] == pytest.approx(23500.0)
    assert selected["_switch_reason"] == "HOLD"
    assert selected["index_contract_drift_block_count"] == 1


def test_select_signal_for_board_does_not_reanchor_index_drift_without_material_improvement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["index_contract_drift_reanchor_enabled"] = True
    gateway.state["config"]["index_contract_drift_reanchor_block_count"] = 1
    gateway.state["config"]["index_contract_drift_reanchor_min_improvement_steps"] = 2.0

    old_selected_at = datetime.now().timestamp() - 120.0
    cached = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "adjusted_strike": 23400.0,
        "selected_expiry": "2026-04-17",
        "selection_confidence_pct": 45.0,
        "blast_probability": 0.45,
        "underlying_price": 23121.0,
        "is_trade_allowed": False,
        "_selected_at_ts": old_selected_at,
        "_signal_refreshed_at_ts": old_selected_at + 30.0,
        "_selected_underlying_price": 23121.0,
    }
    blocked = gateway._apply_index_strike_stretch_guard(dict(cached))
    blocked = gateway._apply_index_contract_drift_guard(blocked)
    assert blocked["index_contract_drift_block_count"] == 1

    gateway._last_signal_cache["NIFTY"] = {
        **cached,
        "_selected_at_ts": datetime.now().timestamp() - 5.0,
        "_signal_refreshed_at_ts": datetime.now().timestamp() - 1.0,
    }
    candidate = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "adjusted_strike": 23350.0,
        "selected_expiry": "2026-04-17",
        "selection_confidence_pct": 44.5,
        "blast_probability": 0.445,
        "underlying_price": 23121.0,
        "is_trade_allowed": False,
    }

    selected = gateway._select_signal_for_board("NIFTY", candidate)

    assert selected["adjusted_strike"] == pytest.approx(23400.0)
    assert selected["_switch_reason"] == "HOLD"
    assert selected["index_contract_drift_block_count"] == 1


def test_selection_status_text_exposes_refresh_count_and_stale_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    status = gateway._selection_status_text(
        {
            "_switch_reason": "REFRESH",
            "_same_contract_refresh_count": 75,
        },
        signal_anchor_age_sec=14236.0,
    )

    assert status == "REFRESH|R#75|A14236s"


def test_attach_composite_confidence_applies_anchor_drift_penalty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {}
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_feed_quality_snapshot", lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0})
    monkeypatch.setattr(gateway, "_live_side_balance_snapshot", lambda *args, **kwargs: {"issue": False, "grade": "GREEN", "reasons": [], "penalty_pct": 0.0})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    old_ts = datetime.now().timestamp() - 300.0
    payload = gateway._attach_composite_confidence(
        "RELIANCE",
        {
            "symbol": "RELIANCE",
            "option_type": "CE",
            "blast_probability": 0.60,
            "is_trade_allowed": False,
            "_selected_at_ts": old_ts,
            "_signal_refreshed_at_ts": old_ts,
            "_selected_underlying_price": 1400.0,
            "underlying_price": 1380.0,
        },
        freshness={},
    )

    assert payload["confidence_anchor_drift_penalty_pct"] > 0.0
    assert payload["selection_confidence_pct"] < 60.0
    assert payload["selected_underlying_anchor"] == pytest.approx(1400.0)


def test_attach_composite_confidence_hard_blocks_mixed_source_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "underlying": 22500.0,
            "underlying_source": "UPSTOX_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
        }
    }
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_feed_quality_snapshot", lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0})
    monkeypatch.setattr(gateway, "_live_side_balance_snapshot", lambda *args, **kwargs: {"issue": False, "grade": "GREEN", "reasons": [], "penalty_pct": 0.0})
    monkeypatch.setattr(gateway, "_selected_contract_tick_overlay_snapshot", lambda *args, **kwargs: {"available": False})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    payload = gateway._attach_composite_confidence(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0,
            "blast_probability": 0.60,
            "is_trade_allowed": True,
        },
        freshness={},
    )

    assert payload["source_alignment_truth_tier"] == "MIXED_PAIR"
    assert payload["source_truth_hard_blocked"] is True
    assert payload["source_truth_reason"] == "source_truth_mixed_pair"
    assert payload["is_trade_allowed"] is False
    assert payload["source_truth_penalty_pct"] > 0.0
    assert payload["selection_confidence_pct"] < 60.0
    assert payload["pair_state_gate_reason"] == "source_truth_mixed_pair"
    assert payload["pair_state_strictness"] == "PAIR_SOURCE_MIXED"
    assert "source_truth_mixed_pair" in list(payload.get("auto_gate_reasons") or [])


def test_attach_composite_confidence_pair_state_gate_blocks_stock_thin_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "AXISBANK": {
            "symbol": "AXISBANK",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-04-28",
            "strike": 1160.0,
            "underlying": 1199.10,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 45.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
        }
    }
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        gateway,
        "_feed_quality_snapshot",
        lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(
        gateway,
        "_live_side_balance_snapshot",
        lambda *args, **kwargs: {
            "issue": True,
            "grade": "AMBER",
            "reasons": ["live_side_ratio_lt_0.50"],
            "penalty_pct": 6.0,
            "issue_class": "THIN",
            "pairing_counts_stale": False,
            "pair_issue": False,
            "one_sided": False,
            "pair_source_mixed": False,
            "pair_age_gap_sec": None,
            "pairing_source": "intraday_15m_compatible",
            "ce_provider": "dhan",
            "pe_provider": "dhan",
            "note": "Both sides live but strike coverage is thin/imbalanced",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_selected_signal_source_truth_snapshot",
        lambda *args, **kwargs: {
            "tag": "AGREE",
            "note": "Underlying and selected contract agree on DHAN live truth.",
            "sources": ["DHAN_WS_LIVE"],
            "providers": ["DHAN"],
            "source_count": 1,
            "live_provider_count": 1,
            "truth_tier": "PAIR_FULL",
            "underlying_provider": "DHAN",
            "contract_provider": "DHAN",
            "pair_age_gap_sec": None,
        },
    )
    monkeypatch.setattr(gateway, "_selected_contract_tick_overlay_snapshot", lambda *args, **kwargs: {"available": False})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    payload = gateway._attach_composite_confidence(
        "AXISBANK",
        {
            "symbol": "AXISBANK",
            "option_type": "CE",
            "selected_expiry": "2026-04-28",
            "adjusted_strike": 1160.0,
            "current_price": 45.0,
            "blast_probability": 0.58,
            "is_trade_allowed": True,
        },
        freshness={},
    )

    assert payload["pair_state_gate_reason"] == "stock_thin"
    assert payload["pair_state_strictness"] == "PAIR_THIN"
    assert payload["is_trade_allowed"] is False
    assert "stock_thin" in list(payload.get("auto_gate_reasons") or [])


def test_attach_composite_confidence_clears_stale_source_truth_auto_gate_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "AXISBANK": {
            "symbol": "AXISBANK",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "expiry": "2026-04-28",
            "strike": 1160.0,
            "underlying": 1199.10,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 45.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
            "contract_bid_price": 44.85,
            "contract_ask_price": 45.25,
            "pe_contract_ltp_live": 45.0,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": now_iso,
        }
    }
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        gateway,
        "_feed_quality_snapshot",
        lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(
        gateway,
        "_live_side_balance_snapshot",
        lambda *args, **kwargs: {"issue": False, "grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(gateway, "_selected_contract_tick_overlay_snapshot", lambda *args, **kwargs: {"available": False})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    payload = gateway._attach_composite_confidence(
        "AXISBANK",
        {
            "symbol": "AXISBANK",
            "option_type": "PE",
            "selected_expiry": "2026-04-28",
            "adjusted_strike": 1160.0,
            "current_price": 45.0,
            "blast_probability": 0.58,
            "is_trade_allowed": True,
            "auto_gate_reasons": [
                "entry_price_outside_optimal_zone",
                "source_truth_mixed_pair",
            ],
        },
        freshness={},
    )

    assert payload["source_alignment_truth_tier"] == "PAIR_PARTIAL"
    assert payload["source_alignment_tag"] == "AGREE"
    assert payload["source_truth_hard_blocked"] is False
    assert payload["source_truth_reason"] == ""
    assert payload["is_trade_allowed"] is True
    assert list(payload.get("auto_gate_reasons") or []) == ["entry_price_outside_optimal_zone"]


def test_attach_composite_confidence_runtime_calibration_haircuts_high_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["config"]["confidence_runtime_calibration_enabled"] = True
    gateway.state["config"]["confidence_runtime_calibration_selection_slope"] = 1.0
    gateway.state["config"]["confidence_runtime_calibration_composite_slope"] = 1.0
    gateway.state["config"]["confidence_runtime_calibration_selection_offset_pct"] = 0.0
    gateway.state["config"]["confidence_runtime_calibration_composite_offset_pct"] = 0.0
    gateway.state["config"]["confidence_runtime_calibration_high_conf_start_pct"] = 50.0
    gateway.state["config"]["confidence_runtime_calibration_high_conf_haircut_mult"] = 0.5
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "underlying": 22500.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
        }
    }
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        gateway,
        "_feed_quality_snapshot",
        lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(
        gateway,
        "_live_side_balance_snapshot",
        lambda *args, **kwargs: {"issue": False, "grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(gateway, "_selected_contract_tick_overlay_snapshot", lambda *args, **kwargs: {"available": False})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    payload = gateway._attach_composite_confidence(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0,
            "blast_probability": 0.82,
            "is_trade_allowed": True,
            "_signal_refreshed_at_ts": datetime.now().timestamp(),
        },
        freshness={"symbol_data_age_sec": {"NIFTY": 0.0}, "symbol_lag_days": {"NIFTY": 0}},
    )

    assert 40.0 < payload["selection_confidence_raw_pct"] < 82.0
    assert payload["selection_confidence_pct"] < payload["selection_confidence_raw_pct"]
    assert payload["composite_confidence_pct"] < payload["composite_confidence_raw_pct"]
    assert payload["confidence_runtime_calibration_enabled"] is True
    assert payload["confidence_runtime_calibration"]["selection"]["high_conf_haircut_pct"] > 0.0
    assert payload["confidence_runtime_calibration"]["composite"]["high_conf_haircut_pct"] > 0.0


def test_attach_composite_confidence_runtime_calibration_disable_keeps_raw_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    gateway.state["config"]["confidence_runtime_calibration_enabled"] = False
    gateway.state["config"]["confidence_runtime_calibration_selection_slope"] = 0.6
    gateway.state["config"]["confidence_runtime_calibration_composite_slope"] = 0.6
    gateway.state["config"]["confidence_runtime_calibration_selection_offset_pct"] = -8.0
    gateway.state["config"]["confidence_runtime_calibration_composite_offset_pct"] = -10.0
    gateway.state["config"]["confidence_runtime_calibration_high_conf_start_pct"] = 45.0
    gateway.state["config"]["confidence_runtime_calibration_high_conf_haircut_mult"] = 0.7
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "underlying": 22500.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
        }
    }
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(
        gateway,
        "_feed_quality_snapshot",
        lambda *args, **kwargs: {"grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(
        gateway,
        "_live_side_balance_snapshot",
        lambda *args, **kwargs: {"issue": False, "grade": "GREEN", "reasons": [], "penalty_pct": 0.0},
    )
    monkeypatch.setattr(gateway, "_selected_contract_tick_overlay_snapshot", lambda *args, **kwargs: {"available": False})
    monkeypatch.setattr(gateway, "_underlying_ticks", {})

    payload = gateway._attach_composite_confidence(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22550.0,
            "current_price": 141.0,
            "blast_probability": 0.76,
            "is_trade_allowed": True,
            "_signal_refreshed_at_ts": datetime.now().timestamp(),
        },
        freshness={"symbol_data_age_sec": {"NIFTY": 0.0}, "symbol_lag_days": {"NIFTY": 0}},
    )

    assert payload["selection_confidence_pct"] == pytest.approx(payload["selection_confidence_raw_pct"])
    assert payload["composite_confidence_pct"] == pytest.approx(payload["composite_confidence_raw_pct"])
    assert payload["confidence_runtime_calibration_enabled"] is False
    assert payload["confidence_runtime_calibration"]["selection"]["enabled"] is False
    assert payload["confidence_runtime_calibration"]["composite"]["enabled"] is False


def test_side_display_confidence_prefers_selection_confidence_then_composite(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    signal = {
        "_side_selection_conf_pct": {"CE": 44.5},
        "_side_prob_pct": {"CE": 41.2, "PE": 48.1},
    }

    assert gateway._side_display_confidence(signal, "CE") == pytest.approx(44.5)
    assert gateway._side_display_confidence(signal, "PE") == pytest.approx(48.1)


def test_snapshot_recomputes_row_signal_ages_from_signal_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    refreshed_iso = (now - timedelta(seconds=45)).isoformat()
    selected_iso = (now - timedelta(minutes=5)).isoformat()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: cfg)
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_compact_ws_health_snapshot", lambda payload: payload)

    gateway.state["ts"] = now.isoformat()
    gateway.state["tick"] = 1
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 44.27,
            "signal_updated_at": refreshed_iso,
            "signal_selected_at": selected_iso,
            "signal_age_sec": 0.0,
            "signal_refresh_age_sec": 0.0,
            "signal_origin_age_sec": 0.0,
            "signal_anchor_age_sec": 0.0,
        }
    }

    snap = gateway.snapshot(compact=False)
    row = snap["market"]["NIFTY"]

    assert row["signal_age_sec"] >= 44.0
    assert row["signal_refresh_age_sec"] >= 44.0
    assert row["signal_origin_age_sec"] >= 299.0
    assert row["signal_anchor_age_sec"] >= 299.0


def test_snapshot_includes_buyer_board_runtime_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now = datetime.now()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: cfg)
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_compact_ws_health_snapshot", lambda payload: payload)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    gateway.state["ts"] = now.isoformat()
    gateway.state["tick"] = 2
    ce_monitor = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 25250.0,
        "underlying_price": 25020.0,
        "selection_confidence_pct": 78.0,
        "composite_confidence_pct": 76.0,
        "blast_probability": 0.78,
        "current_price": 245.0,
        "signed_steps_from_atm": 5.0,
        "abs_steps_from_atm": 5.0,
        "moneyness_label": "CE_OTM",
        "is_trade_allowed": False,
        "auto_gate_reasons": ["execution_universe_steps_gt_1"],
        "_buyer_board_bucket_cap": 5,
    }
    ce_execution = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 25050.0,
        "underlying_price": 25020.0,
        "selection_confidence_pct": 82.0,
        "composite_confidence_pct": 80.0,
        "blast_probability": 0.82,
        "current_price": 188.0,
        "signed_steps_from_atm": 1.0,
        "abs_steps_from_atm": 1.0,
        "moneyness_label": "CE_OTM",
        "is_trade_allowed": True,
        "_execution_universe_reanchor_used": True,
        "_buyer_board_bucket_cap": 1,
    }
    gateway._buyer_board_signal_cache["CE"]["monitoring"]["NIFTY"] = ce_monitor
    gateway._buyer_board_signal_cache["CE"]["execution"]["NIFTY"] = ce_execution
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "confidence": 80.0,
            "trade": "ALLOWED",
            "selected_side": "CE",
            "selected_contract_key": gateway._contract_key(ce_execution),
            "underlying": 25020.0,
        }
    }

    snap = gateway.snapshot(compact=False)
    ce_row = snap["buyer_boards"]["sides"]["CE"]["rows"][0]

    assert snap["buyer_boards"]["runtime_enabled"] is True
    assert ce_row["arbiter_selected"] is True
    assert ce_row["arbiter_matches_execution"] is True
    assert ce_row["verdict"] == "READY"
    assert ce_row["monitoring"]["strike"] == pytest.approx(25250.0)
    assert ce_row["execution"]["strike"] == pytest.approx(25050.0)
    assert ce_row["execution"]["execution_reanchor_used"] is True


def test_compact_snapshot_reuses_recent_cache_even_when_tick_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls = {"hydrate": 0}

    def _hydrate() -> None:
        calls["hydrate"] += 1

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", _hydrate)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: cfg)
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_compact_ws_health_snapshot", lambda payload: payload)
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {})

    gateway.state["market"] = {"NIFTY": {"symbol": "NIFTY", "confidence": 42.0}}
    gateway.state["positions"] = {}
    gateway.state["closed_trades"] = []
    gateway.state["errors"] = deque(maxlen=gateway._max_errors)
    gateway.state["learning"] = {}
    gateway.state["ts"] = datetime.now().isoformat()
    gateway.state["tick"] = 1

    first = gateway.snapshot(compact=True)
    gateway.state["tick"] = 2
    gateway.state["ts"] = datetime.now().isoformat()
    second = gateway.snapshot(compact=True)

    assert first == second
    assert calls["hydrate"] == 1


def test_compact_snapshot_returns_cached_payload_while_build_in_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    cached = {"running": True, "tick": 7, "ts": "cached"}
    gateway._snapshot_cache["compact"] = {
        "at": time.time(),
        "tick": 7,
        "ts": "cached",
        "payload": dict(cached),
    }
    gateway._snapshot_build_state["compact"]["in_progress"] = True

    def _boom() -> None:
        raise AssertionError("compact snapshot should have returned cached payload")

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", _boom)

    snap = gateway.snapshot(compact=True)

    assert snap["running"] is True
    assert snap["tick"] == 7
    assert snap["ts"] == "cached"
    assert snap["analysis_scores"] == {}


def test_compact_snapshot_patches_live_meta_continuity_into_cached_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway._snapshot_cache["compact"] = {
        "at": time.time(),
        "tick": 7,
        "ts": "cached",
        "payload": {
            "analysis_scores": {
                "live_meta_desk": {
                    "available": True,
                    "execution_mode": "REVIEW_ONLY",
                }
            }
        },
    }

    monkeypatch.setattr(
        gateway,
        "_read_json_file",
        lambda path: {
            "generated_at": "2026-03-31T18:33:29.465509",
            "scope": "post_2026_03_10_live_meta_desk_continuity",
            "start_date": "2026-03-13",
            "snapshot_dates": ["2026-03-13", "2026-03-16", "2026-03-27", "2026-03-30"],
            "rows_evaluated": 8337,
            "tier_rollups": {
                "HOLD": {
                    "hit_rate_1p5x_post30_same_day_pct": 40.23,
                    "hit_rate_1p5x_next_day_60m_pct": 82.44,
                },
                "CARRY": {"hit_rate_1p5x_post30_same_day_pct": 85.71},
                "INTRADAY": {"hit_rate_1p5x_post30_same_day_pct": 15.43},
                "BLOCK": {
                    "hit_rate_1p5x_post30_same_day_pct": 0.29,
                    "hit_rate_1p5x_next_day_full_pct": 0.0,
                },
            },
            "key_findings": ["ordered tiers hold across current continuity window"],
        },
    )

    snap = gateway.snapshot(compact=True)
    continuity = snap["analysis_scores"]["live_meta_desk"]["continuity"]

    assert continuity["available"] is True
    assert continuity["rows_evaluated"] == 8337
    assert continuity["hold_post30_pct"] == pytest.approx(40.23)
    assert continuity["block_post30_pct"] == pytest.approx(0.29)


def test_stock_regime_observer_snapshot_exposes_side_specific_meta_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    observer_artifact = {
        "generated_at": "2026-03-31T22:10:00+05:30",
        "as_of_date": "2026-03-30",
        "latest_snapshot_date": "2026-03-30",
        "trend_context": {
            "trend_trade_date": "2026-03-30",
            "primary_side_bias": "PE",
            "bias_confidence": "high",
            "ret_10d_pct": -3.4,
            "note": "PE carry bias active.",
        },
        "trend_operator_posture": {
            "posture": "pe_carry_bias",
            "primary_side_bias": "PE",
            "confidence": "high",
            "action": "Keep PE carry default.",
            "note": "PE carry bias active.",
        },
        "next_expiry_context": {
            "current_by_symbol": {
                "NIFTY": {
                    "trade_date": "2026-03-27",
                    "nifty_term_participation_bucket": "mid",
                    "next_front_total_vol_ratio": 0.0326,
                    "term_context_note": "Term neutral.",
                }
            }
        },
        "next_expiry_operator_posture": {
            "posture": "nifty_term_neutral",
            "nifty_participation_bucket": "mid",
            "nifty_trade_date": "2026-03-27",
            "action": "Keep trend and gap ahead of next expiry.",
            "note": "Term neutral.",
        },
        "desk": {
            "hold_watch_next_session": [
                {
                    "symbol": "SBIN",
                    "selected_side": "PE",
                    "classification": "hold_watch_next_session",
                    "lane": "flat_gap_carry",
                    "route_reason_code": "flat_gap_base_pe_carry",
                    "auto_quality_pass": True,
                    "abs_steps_from_atm": 1.0,
                    "selection_confidence_pct": 41.8,
                    "trend_context": {
                        "primary_side_bias": "PE",
                        "bias_confidence": "high",
                        "ret_10d_pct": -3.4,
                        "selected_side_matches_trend_bias": True,
                    },
                    "next_expiry_context": {
                        "stock_after15_carry_bucket": "high",
                        "total_oi_ratio": 0.9631,
                        "total_vol_ratio": 0.3326,
                    },
                    "buyer_flow_proxies": {
                        "daily_tick_hit_rate_pct": 15.9,
                        "daily_selected_side_buying_share_pct": 79.9,
                        "snapshot_contract_reality_grade": "C",
                    },
                    "historical_reference": {
                        "hit_rate_1p5x_30m": 19.4,
                        "hit_rate_1p5x_post30_same_day": 52.4,
                        "hit_rate_1p5x_next_day_full": 100.0,
                    },
                }
            ],
            "same_day_carry_watch": [],
            "intraday_only": [],
            "observe_only": [],
            "avoid": [],
            "index_posture": {},
        },
    }
    fusion_artifact = {
        "generated_at": "2026-03-31T21:43:36.783054",
        "snapshot_dates": ["2026-03-27", "2026-03-30"],
        "rows_evaluated": 3955,
        "rows_with_flow": 3955,
        "evaluation": {
            "top_quartiles": {
                "score_conf": {
                    "overall": {
                        "rows": 990,
                        "hit_rate_1p5x_30m_pct": 8.59,
                        "hit_rate_1p5x_post30_same_day_pct": 27.58,
                        "hit_rate_1p5x_next_day_full_pct": 64.74,
                    }
                },
                "score_share": {
                    "overall": {
                        "rows": 990,
                        "hit_rate_1p5x_30m_pct": 7.44,
                        "hit_rate_1p5x_post30_same_day_pct": 25.91,
                        "hit_rate_1p5x_next_day_full_pct": 63.10,
                    }
                },
                "score_fusion_50_30_20": {
                    "overall": {
                        "rows": 990,
                        "hit_rate_1p5x_30m_pct": 8.59,
                        "hit_rate_1p5x_post30_same_day_pct": 29.70,
                        "hit_rate_1p5x_next_day_full_pct": 68.40,
                    }
                },
                "score_meta_gate": {
                    "overall": {
                        "rows": 990,
                        "hit_rate_1p5x_30m_pct": 10.75,
                        "hit_rate_1p5x_post30_same_day_pct": 30.65,
                        "hit_rate_1p5x_next_day_full_pct": 74.69,
                    },
                    "CE": {
                        "rows": 468,
                        "hit_rate_1p5x_30m_pct": 11.03,
                        "hit_rate_1p5x_post30_same_day_pct": 7.24,
                        "hit_rate_1p5x_next_day_full_pct": 0.0,
                    },
                    "PE": {
                        "rows": 522,
                        "hit_rate_1p5x_30m_pct": 10.50,
                        "hit_rate_1p5x_post30_same_day_pct": 40.14,
                        "hit_rate_1p5x_next_day_full_pct": 100.0,
                    },
                },
            }
        },
    }

    def _fake_read_json_file(path):
        if path == live_gateway_module.STOCK_REGIME_OBSERVER_V2_LATEST_PATH:
            return observer_artifact
        if path == live_gateway_module.STOCK_PROBABILITY_FLOW_META_FUSION_LATEST_PATH:
            return fusion_artifact
        return {}

    monkeypatch.setattr(gateway, "_read_json_file", _fake_read_json_file)

    snap = gateway._stock_regime_observer_snapshot(force=True)
    row = snap["desk"]["hold_watch_next_session"][0]
    meta = row["meta_score"]

    assert snap["meta_score_context"]["available"] is True
    assert snap["meta_score_context"]["best_score_name"] == "score_meta_gate"
    assert meta["selected_side_profile"] == "PE Carry"
    assert meta["selected_side_score_pct"] == pytest.approx(67.2)
    assert meta["pe_carry_score_pct"] > meta["ce_rebound_score_pct"]
    assert meta["components"]["quality_pass"] is True
    assert meta["components"]["trend_match"] is True


def test_shadow_live_rollup_keeps_latest_side_shadow_strike_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["shadow_live_rollup_mode"] = "realtime"
    gateway.state["config"]["shadow_live_rollup_window_min"] = 30
    log_path = tmp_path / "shadow_intraday_index_15m_predictions.jsonl"
    rows = [
        {
            "ts": "2026-03-13T13:03:00+05:30",
            "session_date": "2026-03-13",
            "symbol": "NIFTY",
            "option_type": "CE",
            "challenger": {
                "segment_key": "INTRADAY_INDEX_15M",
                "run_type": "shadow_micro_alpha_pack",
                "selected_expiry": "2026-03-17",
                "strike": 23300,
                "current_price": 205.8,
                "confidence_pct": 0.4494,
                "is_trade_allowed": False,
            },
            "delta": {
                "direction_probability": 0.0019,
                "spike_probability": 0.0,
                "target_gain_pct": 3.137,
                "stoploss_pct": -0.25,
                "trade_allowed_flip": 0,
            },
        },
        {
            "ts": "2026-03-13T13:03:05+05:30",
            "session_date": "2026-03-13",
            "symbol": "NIFTY",
            "option_type": "PE",
            "challenger": {
                "segment_key": "INTRADAY_INDEX_15M",
                "run_type": "shadow_micro_alpha_pack",
                "selected_expiry": "2026-03-17",
                "strike": 23300,
                "current_price": 262.95,
                "confidence_pct": 0.4127,
                "is_trade_allowed": False,
            },
            "delta": {
                "direction_probability": -0.0021,
                "spike_probability": 0.0,
                "target_gain_pct": 3.001,
                "stoploss_pct": -0.25,
                "trade_allowed_flip": 0,
            },
        },
    ]
    log_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(gateway, "_shadow_prediction_log_candidates", lambda: [(log_path, 0.0, 2)])

    payload = gateway._shadow_live_session_rollup("2026-03-13")
    nifty = payload["latest_session_by_symbol"]["NIFTY"]

    assert nifty["ce_shadow_strike"] == pytest.approx(23300.0)
    assert nifty["ce_shadow_expiry"] == "2026-03-17"
    assert nifty["ce_shadow_current_price"] == pytest.approx(205.8)
    assert nifty["pe_shadow_strike"] == pytest.approx(23300.0)
    assert nifty["pe_shadow_current_price"] == pytest.approx(262.95)


def test_min_confidence_gate_uses_segment_specific_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["min_signal_confidence_pct"] = 45.0
    gateway.state["config"]["min_signal_confidence_pct_index"] = 35.0
    gateway.state["config"]["min_signal_confidence_pct_stocks"] = 45.0

    index_signal = gateway._apply_min_confidence_gate(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "blast_probability": 0.40,
            "is_trade_allowed": True,
        }
    )
    stock_signal = gateway._apply_min_confidence_gate(
        {
            "symbol": "RELIANCE",
            "option_type": "CE",
            "blast_probability": 0.40,
            "is_trade_allowed": True,
        }
    )

    assert index_signal["is_trade_allowed"] is True
    assert stock_signal["is_trade_allowed"] is False
    assert "conf_below_45%" in list(stock_signal.get("auto_gate_reasons") or [])


def test_simple_confidence_allow_reopens_soft_blocked_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["simple_confidence_allow_enabled"] = True
    gateway.state["config"]["simple_confidence_allow_min_confidence_pct"] = 50.0
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)

    out = gateway._apply_simple_confidence_allow(
        {
            "symbol": "RELIANCE",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 1460.0,
            "current_price": 22.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": datetime.now().isoformat(),
            "selection_confidence_pct": 48.0,
            "composite_confidence_pct": 52.0,
            "is_trade_allowed": False,
            "entry_block_reason": "selected_but_not_tradeable:min_gain+rr_ratio",
            "auto_gate_reasons": ["selected_but_not_tradeable:min_gain+rr_ratio"],
        }
    )

    assert out["is_trade_allowed"] is True
    assert out["simple_confidence_allow_applied"] is True
    assert out["simple_confidence_allow_reason"] == "confidence_floor_only"
    assert out["entry_block_reason"] == ""
    assert out["auto_gate_reasons"] == []
    assert out["simple_confidence_allow_original_entry_block_reason"] == "selected_but_not_tradeable:min_gain+rr_ratio"


def test_simple_confidence_allow_keeps_hard_safety_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["simple_confidence_allow_enabled"] = True
    gateway.state["config"]["simple_confidence_allow_min_confidence_pct"] = 50.0
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "execution_transport_stale")
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)

    out = gateway._apply_simple_confidence_allow(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22500.0,
            "current_price": 125.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": datetime.now().isoformat(),
            "selection_confidence_pct": 55.0,
            "composite_confidence_pct": 58.0,
            "is_trade_allowed": False,
        }
    )

    assert out["is_trade_allowed"] is False
    assert out["simple_confidence_allow_applied"] is False
    assert out["simple_confidence_allow_reason"] == "execution_transport_stale"


def test_best_signal_uses_segment_specific_predictor_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_predictor_override_enabled"] = True
    gateway.state["config"]["live_predictor_min_gain_pct"] = None
    gateway.state["config"]["live_predictor_rr_ratio_min"] = None
    gateway.state["config"]["live_predictor_min_gain_pct_index"] = 3.0
    gateway.state["config"]["live_predictor_rr_ratio_min_index"] = 1.1
    gateway.state["config"]["live_predictor_min_gain_pct_stocks"] = None
    gateway.state["config"]["live_predictor_rr_ratio_min_stocks"] = None
    gateway.state["market"]["NIFTY"] = {"bias": ""}
    gateway.state["market"]["RELIANCE"] = {"bias": ""}

    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(
        gateway,
        "_maybe_reanchor_side_flip_best",
        lambda symbol, best, side_results, market_row, **kwargs: best,
    )

    captured: list[dict[str, object]] = []

    class _FakeEngine:
        def predict_auto(self, **kwargs):
            captured.append(dict(kwargs))
            return {
                "symbol": kwargs["symbol"],
                "option_type": kwargs["option_type"],
                "blast_probability": 0.5,
                "selection_confidence_pct": 50.0,
                "current_price": 10.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    gateway._best_signal_for_symbol("NIFTY", time_budget_sec=2.0)
    gateway._best_signal_for_symbol("RELIANCE", time_budget_sec=2.0)

    nifty_calls = [row for row in captured if row.get("symbol") == "NIFTY"]
    reliance_calls = [row for row in captured if row.get("symbol") == "RELIANCE"]
    assert nifty_calls
    assert reliance_calls
    assert nifty_calls[0]["min_gain_pct"] == pytest.approx(3.0)
    assert nifty_calls[0]["rr_ratio_min"] == pytest.approx(1.1)
    assert "min_gain_pct" not in reliance_calls[0]
    assert "rr_ratio_min" not in reliance_calls[0]


def test_best_signal_for_symbol_reanchors_same_strike_side_flip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"]["RELIANCE"] = {
        "selected_side": "PE",
        "strike": 1460.0,
        "expiry": "2026-03-30",
    }

    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)

    captured: list[dict[str, object]] = []

    class _FakeEngine:
        def predict_auto(self, **kwargs):
            captured.append(dict(kwargs))
            side = kwargs["option_type"]
            if side == "CE" and kwargs.get("bucket_abs_cap") == 1:
                return {
                    "symbol": "RELIANCE",
                    "option_type": "CE",
                    "selected_expiry": "2026-03-30",
                    "adjusted_strike": 1440.0,
                    "underlying_price": 1412.0,
                    "moneyness_bucket": 1,
                    "moneyness_label": "OTM",
                    "selection_confidence_pct": 58.0,
                    "blast_probability": 0.58,
                    "current_price": 22.0,
                    "is_trade_allowed": False,
                }
            if side == "CE":
                return {
                    "symbol": "RELIANCE",
                    "option_type": "CE",
                    "selected_expiry": "2026-03-30",
                    "adjusted_strike": 1460.0,
                    "underlying_price": 1412.0,
                    "moneyness_bucket": 3,
                    "moneyness_label": "OTM",
                    "selection_confidence_pct": 60.0,
                    "blast_probability": 0.60,
                    "current_price": 18.0,
                    "is_trade_allowed": False,
                }
            return {
                "symbol": "RELIANCE",
                "option_type": "PE",
                "selected_expiry": "2026-03-30",
                "adjusted_strike": 1460.0,
                "underlying_price": 1412.0,
                "moneyness_bucket": 3,
                "moneyness_label": "ITM",
                "selection_confidence_pct": 52.0,
                "blast_probability": 0.52,
                "current_price": 35.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("RELIANCE", time_budget_sec=2.0)

    assert best["option_type"] == "CE"
    assert best["adjusted_strike"] == pytest.approx(1440.0)
    assert best["_side_flip_reanchor_used"] is True
    assert any(row.get("bucket_abs_cap") == 1 for row in captured if row.get("option_type") == "CE")


def test_best_signal_for_symbol_holds_previous_side_when_same_strike_side_flip_cannot_reanchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"]["RELIANCE"] = {
        "selected_side": "PE",
        "strike": 1460.0,
        "expiry": "2026-03-30",
    }

    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)

    class _FakeEngine:
        def predict_auto(self, **kwargs):
            if kwargs["option_type"] == "CE":
                return {
                    "symbol": "RELIANCE",
                    "option_type": "CE",
                    "selected_expiry": "2026-03-30",
                    "adjusted_strike": 1460.0,
                    "underlying_price": 1412.0,
                    "moneyness_bucket": 3,
                    "moneyness_label": "OTM",
                    "selection_confidence_pct": 60.0,
                    "blast_probability": 0.60,
                    "current_price": 18.0,
                    "is_trade_allowed": False,
                }
            return {
                "symbol": "RELIANCE",
                "option_type": "PE",
                "selected_expiry": "2026-03-30",
                "adjusted_strike": 1460.0,
                "underlying_price": 1412.0,
                "moneyness_bucket": 3,
                "moneyness_label": "ITM",
                "selection_confidence_pct": 52.0,
                "blast_probability": 0.52,
                "current_price": 35.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("RELIANCE", time_budget_sec=2.0)

    assert best["option_type"] == "PE"
    assert best["adjusted_strike"] == pytest.approx(1460.0)
    assert best["_side_flip_reanchor_pending"] is True
    assert best["_side_flip_candidate_side"] == "CE"


def test_annotate_signal_moneyness_overrides_stale_model_label_from_live_atm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    out = gateway._annotate_signal_moneyness(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "adjusted_strike": 54800.0,
            "underlying_price": 54255.25,
            "moneyness_bucket": 0,
            "moneyness_label": "ATM",
        }
    )

    assert out["moneyness_bucket"] == 5
    assert out["moneyness_label"] == "ITM"
    assert out["model_moneyness_bucket"] == 0
    assert out["model_moneyness_label"] == "ATM"
    assert out["moneyness_source"] == "LIVE_ATM"
    assert out["signed_steps_from_atm"] == pytest.approx(5.0)


def test_annotate_signal_moneyness_infers_stock_atm_from_engine_strike_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    class _FakeEngine:
        @staticmethod
        def _strike_step_for_symbol(symbol: str) -> float:
            assert symbol == "AXISBANK"
            return 10.0

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    out = gateway._annotate_signal_moneyness(
        {
            "symbol": "AXISBANK",
            "option_type": "PE",
            "adjusted_strike": 1210.0,
            "underlying_price": 1226.2,
            "moneyness_bucket": 1,
            "moneyness_label": "ITM",
        }
    )

    assert out["atm_strike"] == pytest.approx(1230.0)
    assert out["signed_steps_from_atm"] == pytest.approx(-2.0)
    assert out["moneyness_bucket"] == -2
    assert out["moneyness_label"] == "OTM"
    assert out["moneyness_source"] == "LIVE_ATM"


def test_best_signal_for_symbol_applies_intrabar_confidence_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_self_training_post_market_only"] = False
    gateway.state["config"]["underlying_first_side_authority_enabled"] = False
    gateway.state["market"]["NIFTY"] = {"bias": "PE"}
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(
        gateway,
        "_maybe_reanchor_side_flip_best",
        lambda symbol, best, side_results, market_row, **kwargs: best,
    )
    future_expiry = "2026-06-17"

    now_ts = datetime.now().timestamp()
    gateway._underlying_ticks["NIFTY"] = [
        (now_ts - 170.0, 25000.0, "DHAN_WS_LIVE"),
        (now_ts - 5.0, 25100.0, "DHAN_WS_LIVE"),
    ]
    gateway._contract_ticks["NIFTY"] = [
        (now_ts - 170.0, f"NIFTY|CE|{future_expiry}|25050", 100.0, "DHAN_WS_LIVE"),
        (now_ts - 5.0, f"NIFTY|CE|{future_expiry}|25050", 111.0, "DHAN_WS_LIVE"),
        (now_ts - 170.0, f"NIFTY|PE|{future_expiry}|24950", 100.0, "DHAN_WS_LIVE"),
        (now_ts - 5.0, f"NIFTY|PE|{future_expiry}|24950", 95.0, "DHAN_WS_LIVE"),
    ]

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            side = str(kwargs.get("option_type") or "").upper()
            return {
                "symbol": "NIFTY",
                "option_type": side,
                "selected_expiry": future_expiry,
                "adjusted_strike": 25050.0 if side == "CE" else 24950.0,
                "underlying_price": 25100.0,
                "selection_confidence_pct": 50.0,
                "composite_confidence_pct": 50.0,
                "blast_probability": 0.50,
                "current_price": 111.0 if side == "CE" else 95.0,
                "contract_source": "DHAN_WS_LIVE",
                "underlying_source": "DHAN_WS_LIVE",
                "contract_volume": 2500.0,
                "contract_oi": 5000.0,
                "side_total_volume": 5000.0,
                "side_total_oi": 10000.0,
                "volume_rank": 0.45,
                "oi_rank": 0.40,
                "auto_quality_pass": True,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("NIFTY")

    assert best["option_type"] == "CE"
    assert best["_side_intrabar_conf_delta_pct"]["CE"] > 0
    assert best["_side_intrabar_conf_delta_pct"]["PE"] < 0
    assert best["_side_selection_conf_pct"]["CE"] > best["_side_selection_conf_pct"]["PE"]


def test_best_signal_for_symbol_reduces_monitoring_cap_after_recent_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"]["NIFTY"] = {"bias": "CE"}
    gateway.state["config"]["buyer_board_monitor_bucket_abs_cap_index"] = 10
    gateway.state["config"]["buyer_board_execution_bucket_abs_cap_index"] = 1
    gateway.state["errors"].append("step_prediction_symbol:NIFTY:Timeout(12.0s)")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)

    calls = []

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            calls.append((str(kwargs.get("option_type") or "").upper(), int(kwargs.get("bucket_abs_cap") or 0)))
            side = str(kwargs.get("option_type") or "").upper()
            return {
                "symbol": "NIFTY",
                "option_type": side,
                "selected_expiry": "2026-03-17",
                "adjusted_strike": 25050.0 if side == "CE" else 24950.0,
                "underlying_price": 25020.0,
                "selection_confidence_pct": 55.0 if side == "CE" else 52.0,
                "composite_confidence_pct": 55.0 if side == "CE" else 52.0,
                "blast_probability": 0.55 if side == "CE" else 0.52,
                "current_price": 110.0 if side == "CE" else 96.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    best = gateway._best_signal_for_symbol("NIFTY")

    assert best["_buyer_board_requested_bucket_cap"] == 10
    assert best["_buyer_board_bucket_backoff_used"] is True
    assert best["_buyer_board_bucket_backoff_reason"] == "recent_symbol_timeout_1"
    assert best["_prediction_single_side_latency_relief_used"] is True
    assert ("CE", 1) in calls
    assert ("PE", 1) not in calls


def test_background_parallel_worker_target_clamps_to_safe_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    gateway.state["config"]["background_parallel_workers"] = 99
    assert gateway._background_parallel_worker_target() == 12

    gateway.state["config"]["background_parallel_workers"] = 1
    assert gateway._background_parallel_worker_target() == 4


def test_reset_stale_timeout_row_signal_state_clears_old_session_timing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    out = gateway._reset_stale_timeout_row_signal_state(
        {
            "switch_reason": "late_session_lt_30m_left_2m|signal_window_expired_76m",
            "signal_selected_at": "2026-03-31T15:27:00+05:30",
            "signal_age_sec": 41.0,
            "signal_refresh_age_sec": 41.0,
            "signal_origin_age_sec": 3600.0,
            "signal_anchor_age_sec": 3600.0,
            "selection_status": "late_session_lt_30m_left_2m|A3600s",
            "selection_anchor_reset_reason": "carry_forward",
            "same_contract_refresh_count": 7,
        }
    )

    assert out["switch_reason"] == "late_session_lt_30m_left_2m|signal_window_expired_76m"
    assert out["same_contract_refresh_count"] == 0
    assert "signal_selected_at" not in out
    assert "signal_age_sec" not in out
    assert "signal_refresh_age_sec" not in out
    assert "signal_origin_age_sec" not in out
    assert "signal_anchor_age_sec" not in out
    assert "selection_status" not in out
    assert "selection_anchor_reset_reason" not in out


def test_apply_post_guard_self_heal_replaces_blocked_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    future_expiry = (date.today() + timedelta(days=7)).isoformat()
    gateway.state["config"]["live_self_training_post_market_only"] = False
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
                return {
                    "symbol": "NIFTY",
                    "option_type": "CE",
                    "selected_expiry": future_expiry,
                    "adjusted_strike": 25100.0,
                "underlying_price": 25050.0,
                "selection_confidence_pct": 58.0,
                "composite_confidence_pct": 58.0,
                "blast_probability": 0.58,
                "current_price": 132.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    out = gateway._apply_post_guard_self_heal(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": future_expiry,
            "adjusted_strike": 25300.0,
            "underlying_price": 25050.0,
            "is_trade_allowed": False,
            "index_moneyness_step_cap_blocked": True,
            "auto_gate_reasons": ["index_moneyness_steps_gte_5"],
            "_switch_reason": "SAME_CONTRACT_REFRESH|index_moneyness_steps_gte_5",
        },
        freshness={},
        now_ts=datetime.now().timestamp(),
    )

    assert out["_post_guard_reanchor_used"] is True
    assert out["adjusted_strike"] == pytest.approx(25100.0)
    assert out["_switch_reason"] == "POST_GUARD_REPLACE|index_moneyness_steps_gte_5"
    assert out["_post_guard_reanchor_bucket_cap"] == 4
    assert out["_post_guard_reanchor_strategy"] == "ATM_FIRST_WIDE"


def test_apply_post_guard_self_heal_marks_no_safe_contract_when_replacement_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    future_expiry = (date.today() + timedelta(days=7)).isoformat()
    gateway.state["config"]["live_self_training_post_market_only"] = False
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_is_side_suppressed", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_has_min_history_cached", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_apply_live_signal_relaxation", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_adaptive_overlay", lambda row: row)
    monkeypatch.setattr(gateway, "_enforce_hard_allow_logic", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_ce_pe_pairing_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_hybrid_sequence_buffer_gate", lambda symbol, row, freshness=None: row)
    monkeypatch.setattr(gateway, "_apply_live_window_gate", lambda row: row)
    monkeypatch.setattr(gateway, "_apply_live_target_policy", lambda row: row)
    monkeypatch.setattr(gateway, "_attach_composite_confidence", lambda symbol, row, freshness=None: row)

    class _FakeEngine:
        @staticmethod
        def predict_auto(**kwargs):
            return {
                "symbol": "NIFTY",
                "option_type": "CE",
                "selected_expiry": future_expiry,
                "adjusted_strike": 25300.0,
                "underlying_price": 25050.0,
                "selection_confidence_pct": 58.0,
                "composite_confidence_pct": 58.0,
                "blast_probability": 0.58,
                "current_price": 132.0,
                "is_trade_allowed": False,
            }

    monkeypatch.setattr(gateway, "_ensure_engine", lambda: _FakeEngine())

    out = gateway._apply_post_guard_self_heal(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": future_expiry,
            "adjusted_strike": 25300.0,
            "underlying_price": 25050.0,
            "is_trade_allowed": False,
            "index_moneyness_step_cap_blocked": True,
            "auto_gate_reasons": ["index_moneyness_steps_gte_5"],
            "_switch_reason": "SAME_CONTRACT_REFRESH|index_moneyness_steps_gte_5",
        },
        freshness={},
        now_ts=datetime.now().timestamp(),
    )

    assert out["post_guard_no_safe_contract"] is True
    assert out["_switch_reason"] == "NO_SAFE_CONTRACT|index_moneyness_steps_gte_5"
    assert out["_same_contract_refresh_count"] == 0
    assert out["post_guard_reanchor_bucket_cap"] == 4
    assert out["post_guard_reanchor_strategy"] == "ATM_FIRST_WIDE"


def test_contract_tradeability_snapshot_penalizes_index_no_safe_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    out = gateway._contract_tradeability_snapshot(
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "blast_probability": 0.42,
            "selection_confidence_pct": 14.5,
            "contract_reality_grade": "B",
            "post_guard_no_safe_contract": True,
            "index_strike_stretch_blocked": True,
            "index_moneyness_step_cap_blocked": True,
            "index_contract_drift_blocked": True,
            "index_strike_steps_from_atm": 11.0,
            "is_trade_allowed": False,
            "entry_block_reason": "selected_but_not_tradeable:min_gain+rr_ratio",
        }
    )

    assert out["raw_direction_confidence_pct"] == pytest.approx(42.0)
    assert out["selected_contract_confidence_pct"] == pytest.approx(14.5)
    assert out["selected_confidence_drop_pct"] == pytest.approx(27.5)
    assert out["contract_tradeability_grade"] == "X"
    assert out["contract_tradeability_score"] < 30.0
    assert "no safe contract" in out["contract_tradeability_note"]


def test_contract_tradeability_snapshot_demotes_stock_cheap_decay_max_pay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 5, 22, 10, 0, 0))

    out = gateway._contract_tradeability_snapshot(
        {
            "symbol": "KOTAKBANK",
            "option_type": "CE",
            "selected_expiry": "2026-05-26",
            "current_price": 4.95,
            "blast_probability": 0.54,
            "selection_confidence_pct": 42.0,
            "contract_reality_grade": "A",
            "prediction_contract_gate_reason": "max_pay_violated",
            "is_trade_allowed": False,
            "entry_block_reason": "selected_but_not_tradeable:min_gain",
        }
    )

    assert out["contract_tradeability_grade"] == "X"
    assert out["contract_tradeability_score"] < 36.0
    assert "max pay violated" in out["contract_tradeability_note"]
    assert "stock premium below floor" in out["contract_tradeability_note"]


def test_contract_tradeability_snapshot_demotes_short_dte_index_otm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 5, 22, 14, 55, 0))

    out = gateway._contract_tradeability_snapshot(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-05-22",
            "current_price": 35.0,
            "blast_probability": 0.82,
            "selection_confidence_pct": 78.0,
            "contract_reality_grade": "A",
            "moneyness_label": "OTM",
            "selection_status": "SAME_CONTRACT_REANCHOR|late_session_lt_30m_left_1m",
            "is_trade_allowed": True,
        }
    )

    assert out["contract_tradeability_grade"] == "C"
    assert out["contract_tradeability_score"] < 68.0
    assert "short-dte OTM decay risk" in out["contract_tradeability_note"]


def test_live_adaptive_overlay_flushes_previous_session_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_self_training_post_market_only"] = False
    gateway.state["config"]["live_self_training_same_day_only"] = True
    gateway.state["config"]["live_self_training_daily_reset_enabled"] = True
    gateway._live_adaptive_model = {
        "generated_at": "2026-03-16T18:00:00",
        "summary": {"side_balance_ratio": 0.4, "dominant_side": "PE"},
        "side_defaults": {"CE": {"conf_delta_pct": 4.0, "samples": 20}},
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 3, 17, 10, 0, 0))

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "blast_probability": 0.50,
    }

    out = gateway._apply_live_adaptive_overlay(signal)

    assert out == signal
    assert gateway._live_adaptive_model == {}
    assert gateway.state["learning"]["live_model_loaded"] is False


def test_live_self_training_anchors_same_day_window_to_latest_snapshot_after_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_self_training_read_duckdb_snapshots"] = False
    gateway.state["config"]["live_self_training_same_day_only"] = True
    fixed_now = _pin_market_now(monkeypatch, gateway, dt=datetime(2026, 3, 17, 21, 5))

    rows = []
    for minutes, underlying in ((15 * 60, 25000.0), (15 * 60 + 20, 25100.0)):
        ts_dt = fixed_now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=minutes)
        rows.append(
            {
                "ts": ts_dt.timestamp(),
                "ts_iso": ts_dt.isoformat(),
                "symbol": "NIFTY",
                "side": "CE",
                "underlying": underlying,
                "confidence_pct": 55.0,
                "is_allowed": False,
                "underlying_source": "DHAN_WS_LIVE",
                "contract_source": "DHAN_WS_LIVE",
                "contract_volume": 1000.0,
                "contract_oi": 2000.0,
                "side_total_volume": 5000.0,
                "side_total_oi": 10000.0,
            }
        )
    snapshot_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = gateway._train_live_adaptive_model_sync(force=True)

    assert out["updated"] is True
    assert out["reason"] == "UPDATED"
    assert out["summary"]["rows"] == 2
    assert out["summary"]["pairs"] >= 1
    anchor = out["summary"]["snapshot_session_anchor"]
    assert anchor["rows_before_anchor"] == 2
    assert anchor["rows_after_anchor"] == 2
    assert out["summary"]["snapshot_sources"] == {"jsonl": 2}


def test_live_self_training_reads_duckdb_snapshot_fallback_when_jsonl_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "missing_live_intraday_snapshots.jsonl"
    db_path = tmp_path / "snapshots.duckdb"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)
    monkeypatch.setattr(live_gateway_module, "DB_PATH", db_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_self_training_same_day_only"] = True
    fixed_now = _pin_market_now(monkeypatch, gateway, dt=datetime(2026, 3, 17, 21, 5))

    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE live_intraday_feed (
                ts_epoch DOUBLE,
                ts TIMESTAMP,
                ts_iso VARCHAR,
                symbol VARCHAR,
                side VARCHAR,
                underlying DOUBLE,
                confidence_pct DOUBLE,
                is_allowed BOOLEAN,
                contract_volume DOUBLE,
                contract_oi DOUBLE,
                underlying_source VARCHAR,
                contract_source VARCHAR
            )
            """
        )
        for minutes, underlying in ((15 * 60, 25000.0), (15 * 60 + 20, 24900.0)):
            ts_dt = fixed_now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(minutes=minutes)
            con.execute(
                """
                INSERT INTO live_intraday_feed VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    ts_dt.timestamp(),
                    ts_dt.replace(tzinfo=None),
                    ts_dt.isoformat(),
                    "NIFTY",
                    "PE",
                    underlying,
                    56.0,
                    False,
                    1200.0,
                    2200.0,
                    "DHAN_WS_LIVE",
                    "DHAN_WS_LIVE",
                ],
            )
    finally:
        con.close()

    out = gateway._train_live_adaptive_model_sync(force=True)

    assert out["updated"] is True
    assert out["reason"] == "UPDATED"
    assert out["summary"]["snapshot_sources"] == {"duckdb": 2}
    diag = gateway.state["learning"]["live_snapshot_training_diagnostics"]
    assert diag["jsonl"]["exists"] is False
    assert diag["duckdb"]["table_exists"] is True
    assert diag["duckdb"]["accepted_before_gap"] == 2


def test_live_intraday_snapshot_persists_confidence_and_signal_age_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)

    gateway.state["market"] = {
        "NIFTY": {
            "bias": "CE",
            "underlying": 23350.0,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "confidence": 44.5,
            "trade": "AVOID",
            "strike": 23300.0,
            "expiry": "2026-03-17",
            "atm_strike": 23350.0,
            "moneyness_bucket": -1,
            "moneyness_label": "ITM",
            "signed_steps_from_atm": -1.0,
            "contract_ltp": 205.8,
            "contract_volume": 12.0,
            "contract_oi": 50.0,
            "ce_volume": 1000.0,
            "ce_oi": 5000.0,
            "ce_selection_confidence": 42.0,
            "ce_confidence_composite": 44.5,
            "signal_age_sec": 12.0,
            "signal_refresh_age_sec": 12.0,
            "signal_origin_age_sec": 90.0,
            "signal_anchor_age_sec": 90.0,
            "signal_updated_at": "2026-03-13T12:00:00+05:30",
            "signal_selected_at": "2026-03-13T11:58:42+05:30",
            "switch_reason": "REFRESH",
            "same_contract_refresh_count": 7,
            "candidate_side": "PE",
            "candidate_allowed": False,
            "candidate_prob_pct": 41.0,
            "selected_prob_pct": 42.0,
            "target_gain_model_raw_%": 1.85,
            "feed_quality_grade": "AMBER",
            "live_side_balance_issue": True,
            "live_side_balance_class": "THIN",
            "live_side_balance_remediation": "same_day_stock_ladder_backfill",
            "live_side_balance_reasons": ["ce_live_strike_floor_lt_4"],
            "contract_backfill_pending": True,
            "contract_backfill_pending_days": 3,
            "contract_backfill_reason": "contract_backfill_pending_3d",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
            "signal_seq": 11,
            "pe_contract_ltp_live": 262.95,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": "2026-03-13T12:00:01+05:30",
            "pe_contract_expiry_live": "2026-03-17",
            "pe_contract_strike_live": 23300.0,
            "pe_selection_confidence": 44.0,
            "pe_confidence_composite": 45.5,
            "pe_confidence": 45.5,
            "pe_allowed": False,
            "pe_tick_volume": 15.0,
            "pe_tick_oi": 60.0,
            "pe_volume": 1200.0,
            "pe_oi": 5100.0,
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(now_ts=1_741_848_000.0, force_store=True)

    assert rows_written == 2
    lines = [json.loads(line) for line in snapshot_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    first = lines[0]
    second = lines[1]
    assert first["selection_confidence_pct"] == pytest.approx(42.0)
    assert first["composite_confidence_pct"] == pytest.approx(44.5)
    assert first["signal_age_sec"] == pytest.approx(12.0)
    assert first["signal_refresh_age_sec"] == pytest.approx(12.0)
    assert first["signal_origin_age_sec"] == pytest.approx(90.0)
    assert first["signal_anchor_age_sec"] == pytest.approx(90.0)
    assert first["selected_side"] == "CE"
    assert first["selected_contract_key"]
    assert first["switch_reason"] == "REFRESH"
    assert first["selection_status"] == "REFRESH|R#7"
    assert first["selection_anchor_reset_reason"] == ""
    assert first["same_contract_refresh_count"] == 7
    assert first["candidate_side"] == "PE"
    assert first["candidate_allowed"] is False
    assert first["candidate_prob_pct"] == pytest.approx(41.0)
    assert first["selected_prob_pct"] == pytest.approx(42.0)
    assert first["target_gain_model_raw_pct"] == pytest.approx(1.85)
    assert first["current_price"] == pytest.approx(205.8)
    assert first["contract_current_price"] == pytest.approx(205.8)
    assert first["trade"] == "AVOID"
    assert first["block_reason"] == "selected_but_not_tradeable:min_gain+rr_ratio"
    assert first["feed_quality_grade"] == "AMBER"
    assert first["atm_strike"] == pytest.approx(23350.0)
    assert first["moneyness_bucket"] == -1
    assert first["moneyness_label"] == "ITM"
    assert first["signed_steps_from_atm"] == pytest.approx(-1.0)
    assert first["live_side_balance_issue"] is True
    assert first["live_side_balance_class"] == "THIN"
    assert first["live_side_balance_remediation"] == "same_day_stock_ladder_backfill"
    assert "live_side_balance_pairing_counts_stale" in first
    assert first["live_side_balance_pairing_counts_stale"] is False
    assert first["contract_backfill_pending"] is True
    assert first["contract_backfill_pending_days"] == 3
    assert first["contract_backfill_reason"] == "contract_backfill_pending_3d"
    assert second["selection_confidence_pct"] == pytest.approx(44.0)
    assert second["composite_confidence_pct"] == pytest.approx(45.5)
    assert second["selected_side"] == "CE"
    assert second["selected_contract_key"]
    assert second["switch_reason"] == "REFRESH"
    assert second["atm_strike"] == pytest.approx(23350.0)
    assert second["moneyness_bucket"] == -1
    assert second["moneyness_label"] == "OTM"
    assert second["signed_steps_from_atm"] == pytest.approx(-1.0)
    assert second["selection_status"] == "REFRESH|R#7"
    assert second["current_price"] == pytest.approx(262.95)
    assert second["contract_current_price"] == pytest.approx(262.95)
    assert second["target_gain_model_raw_pct"] == pytest.approx(1.85)
    assert second["trade"] == "AVOID"
    assert second["feed_quality_grade"] == "AMBER"
    assert "live_side_balance_pairing_counts_stale" in second
    assert second["live_side_balance_pairing_counts_stale"] is False


def test_live_intraday_snapshot_recomputes_stale_pair_state_block_reason_from_current_row(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = False
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_build_guard_seed_rows_for_market_row", lambda *args, **kwargs: [])
    monkeypatch.setattr(gateway, "_update_buyer_flow_daily_from_snapshot_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_persist_buyer_flow_daily_state", lambda archive=False: None)
    monkeypatch.setattr(gateway, "_prune_live_intraday_snapshot_file", lambda: None)

    ts_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "bias": "CE",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 23100.0,
            "contract_ltp": 120.5,
            "underlying": 23102.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": ts_iso,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": ts_iso,
            "signal_updated_at": ts_iso,
            "signal_selected_at": ts_iso,
            "signal_seq": 3,
            "confidence": 47.0,
            "ce_selection_confidence": 47.0,
            "ce_confidence_composite": 49.0,
            "selected_prob_pct": 47.0,
            "contract_volume": 2150.0,
            "contract_oi": 15000.0,
            "ce_volume": 12250.0,
            "ce_oi": 54000.0,
            "entry_block_reason": "pair_truth_issue",
            "pair_state_gate_reason": "pair_truth_issue",
            "source_alignment_truth_tier": "PAIR_FULL",
            "source_alignment_tag": "AGREE",
            "live_side_balance_pair_issue": False,
            "live_side_balance_one_sided": False,
            "live_side_balance_pairing_counts_stale": False,
            "live_side_balance_class": "GREEN",
            "ce_live_quote_fresh": True,
            "pe_live_quote_fresh": True,
            "auto_quality_pass": True,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": False,
                "rr_ratio": False,
                "max_stop_pct": True,
            },
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(force_store=True)

    assert rows_written == 1
    payload = [
        json.loads(line)
        for line in snapshot_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec = payload[0]
    assert rec["entry_block_reason"] == "selected_but_not_tradeable:min_gain+rr_ratio"
    assert rec["entry_block_reason_detail"] == ""
    assert rec["block_reason"] == "selected_but_not_tradeable:min_gain+rr_ratio"
    assert rec["pair_state_gate_reason"] != "pair_truth_issue"
    assert rec["live_side_balance_pairing_counts_stale"] is False


def test_live_intraday_snapshot_writes_guard_seed_rows_to_sidecar_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "live_guard_seed.duckdb"
    monkeypatch.setattr(live_gateway_module, "DB_PATH", db_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = True
    gateway.state["config"]["live_snapshot_file_enabled"] = False
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: False)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)

    now_ts = datetime.now().timestamp()
    expiry = "2026-03-24"
    for strike, price in [(23300.0, 180.0), (23250.0, 192.0), (23350.0, 171.0)]:
        gateway._option_quote_meta_cache[gateway._contract_key(
            {
                "symbol": "NIFTY",
                "option_type": "PE",
                "selected_expiry": expiry,
                "adjusted_strike": strike,
            }
        )] = {
            "source": "DHAN_WS_LIVE",
            "ts": now_ts,
            "price": price,
            "volume": 1000.0 + strike,
            "oi": 500.0 + strike,
        }

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "PE",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": f"NIFTY|PE|{expiry}|23650",
            "underlying": 23103.85,
            "underlying_source": "DHAN_WS_LIVE",
            "contract_source": "DHAN_WS_LIVE",
            "confidence": 44.5,
            "trade": "AVOID",
            "strike": 23650.0,
            "expiry": expiry,
            "atm_strike": 23300.0,
            "contract_ltp": 229.15,
            "contract_volume": 1200.0,
            "contract_oi": 900.0,
            "pe_volume": 15145.0,
            "pe_oi": 4300.0,
            "pe_selection_confidence": 44.5,
            "pe_confidence_composite": 46.0,
            "signal_age_sec": 0.0,
            "signal_refresh_age_sec": 0.0,
            "signal_origin_age_sec": 0.0,
            "signal_anchor_age_sec": 0.0,
            "signal_updated_at": "2026-03-19T09:17:25+05:30",
            "signal_selected_at": "2026-03-19T09:17:25+05:30",
            "selection_status": "NO_SAFE_CONTRACT|index_strike_stretch_gt_7",
            "selection_anchor_reset_reason": "NO_SAFE_CONTRACT",
            "same_contract_refresh_count": 0,
            "post_guard_no_safe_contract": True,
            "post_guard_reanchor_used": False,
            "post_guard_reanchor_bucket_cap": 1,
            "monitor_bucket_requested_cap": 10,
            "signal_seq": 7,
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(now_ts=now_ts, force_store=True)

    assert rows_written == 1
    gateway._close_live_snapshot_duckdb_conn()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        intraday_exists = int(
            con.execute(
                """
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE lower(table_name) = 'intraday_options_data'
                """
            ).fetchone()[0]
            or 0
        )
        intraday_rows = 0
        if intraday_exists:
            intraday_rows = con.execute(
                "SELECT COUNT(*) FROM intraday_options_data"
            ).fetchone()[0]
        seed_rows = con.execute(
            """
            SELECT strike, source, quote_source
            FROM live_intraday_guard_seed
            ORDER BY strike
            """
        ).fetchall()
    finally:
        con.close()

    assert intraday_rows == 0
    assert [row[0] for row in seed_rows] == [23250.0, 23300.0, 23350.0]
    assert {row[1] for row in seed_rows} == {"LIVE_GUARD_SEED"}
    assert {row[2] for row in seed_rows} == {"DHAN_WS_LIVE"}


def test_live_intraday_snapshot_persists_exact_contract_truth_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    db_path = tmp_path / "live_truth.duckdb"
    snapshot_path = tmp_path / "live_intraday_snapshots.jsonl"
    monkeypatch.setattr(live_gateway_module, "DB_PATH", db_path)
    monkeypatch.setattr(live_gateway_module, "LIVE_INTRADAY_SNAPSHOT_PATH", snapshot_path)

    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_intraday_persist_enabled"] = True
    gateway.state["config"]["live_snapshot_file_enabled"] = True
    gateway.state["config"]["live_intraday_store_live_only"] = False
    gateway.state["config"]["live_intraday_drop_stale_ticks"] = False
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_append_reversal_diagnostics_lines", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_build_guard_seed_rows_for_market_row", lambda *args, **kwargs: [])
    monkeypatch.setattr(gateway, "_update_buyer_flow_daily_from_snapshot_record", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_persist_buyer_flow_daily_state", lambda archive=False: None)
    monkeypatch.setattr(gateway, "_prune_live_intraday_snapshot_file", lambda: None)
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])

    ts_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "ALLOWED",
            "bias": "CE",
            "selected_side": "CE",
            "expiry": "2026-03-30",
            "strike": 23000.0,
            "contract_ltp": 184.5,
            "underlying": 22995.25,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": ts_iso,
            "contract_source": "UPSTOX_LIVE",
            "contract_updated_at": ts_iso,
            "signal_updated_at": ts_iso,
            "signal_selected_at": ts_iso,
            "signal_seq": 21,
            "confidence": 44.8,
            "raw_direction_confidence_pct": 61.9,
            "ce_selection_confidence": 44.8,
            "selected_contract_confidence_pct": 44.8,
            "selected_confidence_drop_pct": 17.1,
            "ce_confidence_composite": 48.6,
            "ce_confidence": 44.8,
            "contract_volume": 3250.0,
            "contract_oi": 14500.0,
            "contract_total_buy_qty": 2400,
            "contract_total_sell_qty": 2100,
            "contract_bid_price": 184.1,
            "contract_ask_price": 184.9,
            "contract_bid_qty": 1800,
            "contract_ask_qty": 1600,
            "contract_tbq": 9500.0,
            "contract_tsq": 9100.0,
            "contract_spread_pct": 0.43,
            "contract_depth_support_qty": 9100.0,
            "contract_depth_support_lots": 182.0,
            "contract_iv": 13.7,
            "contract_delta": 0.44,
            "contract_theta": -2.9,
            "contract_gamma": 0.0011,
            "contract_vega": 12.8,
            "contract_rho": 1.3,
            "contract_reality_grade": "A",
            "contract_mark_mode": "MID",
            "contract_buyer_cost_tone": "ok",
            "contract_buyer_cost_note": "spread 0.43% · depth 9100",
            "contract_wide_spread": False,
            "contract_thin_depth": False,
            "contract_tradeability_score": 63.4,
            "contract_tradeability_grade": "C",
            "contract_tradeability_note": "raw-selected gap 17.1%; 8 steps from ATM",
            "selection_status": "SAME_CONTRACT_REFRESH|R#2",
            "entry_block_reason": "",
            "entry_block_reason_detail": "",
            "prediction_contract_engine_mode": "mechanics_first_hybrid_v1",
            "prediction_contract_version": "2026.04.20",
            "prediction_contract_publish_grade": "A",
            "prediction_contract_publish_score_pct": 74.2,
            "prediction_contract_gate_state": "PUBLISH",
            "prediction_contract_gate_reason": "",
            "side_confidence_pct": 69.8,
            "path_confidence_pct": 63.1,
            "execution_confidence_pct": 58.6,
            "timing_confidence_pct": 56.2,
            "target_confidence_1p3x_pct": 67.0,
            "target_confidence_1p5x_pct": 58.0,
            "target_confidence_2p0x_pct": 34.0,
            "eta_1p3x_p50_min": 11.0,
            "eta_1p5x_p50_min": 19.0,
            "eta_2p0x_p50_min": 43.0,
            "entry_option_fair_price": 183.9,
            "entry_option_max_pay": 188.5,
            "mechanics_impact_flow_signed": 0.62,
            "mechanics_impact_depth_stress_pct": 31.5,
            "mechanics_stress_score_pct": 29.0,
            "mechanics_replenishment_pct": 68.0,
            "mechanics_fragility_pct": 27.0,
            "mechanics_inventory_pressure_signed": 0.34,
            "mechanics_execution_friction_pct": 22.0,
            "mechanics_pin_risk_pct": 18.0,
            "mechanics_cross_asset_agreement_pct": 74.0,
            "mechanics_selected_side_alignment_signed": 0.81,
            "mechanics_session_regime": "OPEN_DRIVE",
            "auto_virtual_trade_class": "PROBE_1P3X",
            "auto_virtual_trade_state": "ARMED",
            "auto_virtual_trade_reason": "publish_grade_a",
            "post_guard_no_safe_contract": False,
            "post_guard_reanchor_used": False,
            "post_guard_reanchor_reason": "",
            "post_guard_reanchor_strategy": "",
            "post_guard_reanchor_bucket_cap": 2,
            "feed_quality_grade": "AMBER",
            "live_side_balance_issue": True,
            "live_side_balance_class": "THIN",
            "live_side_balance_remediation": "same_provider_pair_refresh",
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "min_gain": True,
                "rr_ratio": True,
                "max_stop_pct": True,
            },
        }
    }

    rows_written = gateway._append_live_intraday_snapshots(force_store=True)

    assert rows_written == 1
    payloads = [
        json.loads(line)
        for line in snapshot_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rec = payloads[0]
    assert rec["contract_bid_price"] == pytest.approx(184.1)
    assert rec["contract_ask_price"] == pytest.approx(184.9)
    assert rec["contract_spread_pct"] == pytest.approx(0.43)
    assert rec["contract_depth_support_qty"] == pytest.approx(9100.0)
    assert rec["contract_iv"] == pytest.approx(13.7)
    assert rec["contract_delta"] == pytest.approx(0.44)
    assert rec["contract_theta"] == pytest.approx(-2.9)
    assert rec["contract_gamma"] == pytest.approx(0.0011)
    assert rec["contract_vega"] == pytest.approx(12.8)
    assert rec["contract_reality_grade"] == "A"
    assert rec["contract_mark_mode"] == "MID"
    assert rec["raw_direction_confidence_pct"] == pytest.approx(61.9)
    assert rec["selection_confidence_pct"] == pytest.approx(44.8)
    assert rec["selected_contract_confidence_pct"] == pytest.approx(44.8)
    assert rec["selected_confidence_drop_pct"] == pytest.approx(17.1)
    assert rec["composite_confidence_pct"] == pytest.approx(48.6)
    assert rec["prediction_contract_engine_mode"] == "mechanics_first_hybrid_v1"
    assert rec["prediction_contract_publish_grade"] == "A"
    assert rec["prediction_contract_publish_score_pct"] == pytest.approx(74.2)
    assert rec["side_confidence_pct"] == pytest.approx(69.8)
    assert rec["path_confidence_pct"] == pytest.approx(63.1)
    assert rec["execution_confidence_pct"] == pytest.approx(58.6)
    assert rec["timing_confidence_pct"] == pytest.approx(56.2)
    assert rec["target_confidence_1p3x_pct"] == pytest.approx(67.0)
    assert rec["target_confidence_1p5x_pct"] == pytest.approx(58.0)
    assert rec["target_confidence_2p0x_pct"] == pytest.approx(34.0)
    assert rec["eta_1p3x_p50_min"] == pytest.approx(11.0)
    assert rec["eta_1p5x_p50_min"] == pytest.approx(19.0)
    assert rec["eta_2p0x_p50_min"] == pytest.approx(43.0)
    assert rec["entry_option_fair_price"] == pytest.approx(183.9)
    assert rec["entry_option_max_pay"] == pytest.approx(188.5)
    assert rec["mechanics_stress_score_pct"] == pytest.approx(29.0)
    assert rec["mechanics_fragility_pct"] == pytest.approx(27.0)
    assert rec["mechanics_selected_side_alignment_signed"] == pytest.approx(0.81)
    assert rec["mechanics_session_regime"] == "OPEN_DRIVE"
    assert rec["auto_virtual_trade_class"] == "PROBE_1P3X"
    assert rec["auto_virtual_trade_state"] == "ARMED"
    assert rec["selection_status"] == "SAME_CONTRACT_REFRESH|R#2"
    assert rec["contract_tradeability_score"] == pytest.approx(63.4)
    assert rec["contract_tradeability_grade"] == "C"
    assert "raw-selected gap" in rec["contract_tradeability_note"]
    assert rec["feed_quality_grade"] == "AMBER"
    assert rec["live_side_balance_issue"] is True
    assert rec["live_side_balance_class"] == "THIN"
    assert rec["live_side_balance_remediation"] == "same_provider_pair_refresh"
    assert rec["source_alignment_tag"] == "MIXED"
    assert rec["source_alignment_truth_tier"] == "MIXED_PAIR"
    assert rec["source_alignment_underlying_provider"] == "DHAN"
    assert rec["source_alignment_contract_provider"] == "UPSTOX"
    assert rec["source_alignment_live_provider_count"] == 2
    assert rec["underlying_age_sec"] is not None
    assert rec["contract_age_sec"] is not None

    gateway._close_live_snapshot_duckdb_conn()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        row = con.execute(
            """
            SELECT
                contract_bid_price,
                contract_ask_price,
                contract_spread_pct,
                contract_depth_support_qty,
                contract_iv,
                contract_delta,
                contract_theta,
                contract_gamma,
                contract_vega,
                contract_reality_grade,
                contract_mark_mode,
                raw_direction_confidence_pct,
                selection_confidence_pct,
                selected_contract_confidence_pct,
                selected_confidence_drop_pct,
                composite_confidence_pct,
                selection_status,
                contract_tradeability_score,
                contract_tradeability_grade,
                contract_tradeability_note,
                feed_quality_grade,
                live_side_balance_issue,
                live_side_balance_class,
                live_side_balance_remediation,
                source_alignment_tag,
                source_alignment_truth_tier,
                source_alignment_underlying_provider,
                source_alignment_contract_provider,
                source_alignment_live_provider_count
            FROM live_intraday_feed
            WHERE symbol = 'NIFTY' AND side = 'CE'
            """
        ).fetchone()
    finally:
        con.close()

    assert row is not None
    assert row[0] == pytest.approx(184.1)
    assert row[1] == pytest.approx(184.9)
    assert row[2] == pytest.approx(0.43)
    assert row[3] == pytest.approx(9100.0)
    assert row[4] == pytest.approx(13.7)
    assert row[5] == pytest.approx(0.44)
    assert row[6] == pytest.approx(-2.9)
    assert row[7] == pytest.approx(0.0011)
    assert row[8] == pytest.approx(12.8)
    assert row[9] == "A"
    assert row[10] == "MID"
    assert row[11] == pytest.approx(61.9)
    assert row[12] == pytest.approx(44.8)
    assert row[13] == pytest.approx(44.8)
    assert row[14] == pytest.approx(17.1)
    assert row[15] == pytest.approx(48.6)
    assert row[16] == "SAME_CONTRACT_REFRESH|R#2"
    assert row[17] == pytest.approx(63.4)
    assert row[18] == "C"
    assert "raw-selected gap" in row[19]
    assert row[20] == "AMBER"
    assert row[21] is True
    assert row[22] == "THIN"
    assert row[23] == "same_provider_pair_refresh"
    assert row[24] == "MIXED"
    assert row[25] == "MIXED_PAIR"
    assert row[26] == "DHAN"
    assert row[27] == "UPSTOX"
    assert row[28] == 2


def test_auto_trade_index_only_blocks_stock_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["auto_trade_enabled"] = True
    gateway.state["config"]["auto_trade_index_only_enabled"] = True

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (19.25, "DHAN_WS_LIVE"))

    signal = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 1420.0,
        "current_price": 19.25,
        "is_trade_allowed": True,
    }

    gateway._apply_auto_trade("RELIANCE", signal)

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["RELIANCE"]["entry_block_reason"] == "auto_trade_index_only"


def test_auto_trade_relaxed_index_virtual_blocks_without_trend_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_min_confidence_pct"] = 40.0
    cfg["auto_trade_relaxed_index_min_confidence_pct_ce"] = 40.0
    cfg["auto_trade_highest_conf_mode_enabled"] = False

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (205.8, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23300.0,
        "current_price": 205.8,
        "blast_probability": 0.42,
        "selection_confidence_pct": 42.0,
        "composite_confidence_pct": 44.5,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "feed_quality_grade": "GREEN",
        "is_trade_allowed": False,
        "target_gain_%": 3.9,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" not in gateway.state["positions"]
    assert captured == []
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "relaxed_index_auto_trend_not_ready"


def test_virtual_relaxed_index_gate_blocks_untrusted_truth_tier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_allowed_truth_tiers"] = ["PAIR_FULL", "PAIR_PARTIAL"]
    cfg["auto_trade_relaxed_index_disallow_one_sided_balance"] = True

    ok, reason, meta = gateway._virtual_relaxed_index_candidate_gate(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selection_confidence_pct": 57.0,
            "auto_quality_pass": True,
            "atm_corr_gate_reasons": [],
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
                "max_stop_pct": True,
            },
            "feed_quality_grade": "GREEN",
            "source_alignment_truth_tier": "HOLD_PAIR",
            "live_side_balance_class": "OK",
        },
    )

    assert ok is False
    assert reason == "relaxed_index_truth_tier_hold_pair"
    assert meta["truth_tier"] == "HOLD_PAIR"


def test_confidence_reversal_skips_low_peak_confidence_below_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["exit_on_confidence_reversal"] = True
    cfg["confidence_reversal_floor_pct"] = 75.0
    cfg["confidence_reversal_delta_pct"] = 8.0
    cfg["confidence_reversal_min_hold_sec_index"] = 20

    closed: list[str] = []
    monkeypatch.setattr(gateway, "_close_position", lambda symbol, pos, ltp, reason: closed.append(str(reason)))

    pos = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "ltp": 99.5,
        "stop_price": 80.0,
        "target_price": 140.0,
        "opened_at": (datetime.now() - timedelta(seconds=30)).isoformat(),
        "peak_confidence": 52.0,
        "confidence": 52.0,
    }
    signal = {
        "symbol": "NIFTY",
        "blast_probability": 0.52,
        "is_trade_allowed": True,
    }

    closed_now = gateway._close_if_needed("NIFTY", pos, signal=signal, ltp_source="DHAN_WS_LIVE")
    assert closed_now is False
    assert closed == []


def test_confidence_reversal_still_closes_after_peak_confidence_crosses_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["exit_on_confidence_reversal"] = True
    cfg["confidence_reversal_floor_pct"] = 75.0
    cfg["confidence_reversal_delta_pct"] = 8.0
    cfg["confidence_reversal_min_hold_sec_index"] = 20

    closed: list[str] = []
    monkeypatch.setattr(gateway, "_close_position", lambda symbol, pos, ltp, reason: closed.append(str(reason)))

    pos = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "ltp": 99.5,
        "stop_price": 80.0,
        "target_price": 140.0,
        "opened_at": (datetime.now() - timedelta(seconds=30)).isoformat(),
        "peak_confidence": 90.0,
        "confidence": 90.0,
    }
    signal = {
        "symbol": "NIFTY",
        "blast_probability": 0.60,
        "is_trade_allowed": True,
    }

    closed_now = gateway._close_if_needed("NIFTY", pos, signal=signal, ltp_source="DHAN_WS_LIVE")
    assert closed_now is True
    assert closed == ["CONFIDENCE_REVERSAL"]


def test_auto_trade_relaxed_index_virtual_blocks_quote_divergence_from_market_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_min_confidence_pct"] = 40.0
    cfg["auto_trade_relaxed_index_quote_guard_enabled"] = True
    cfg["auto_trade_relaxed_index_quote_guard_max_divergence_pct"] = 12.0

    fresh_iso = datetime.now().isoformat()
    gateway.state["market"]["NIFTY"] = {
        "symbol": "NIFTY",
        "bias": "PE",
        "expiry": "2026-03-24",
        "strike": 22550.0,
        "contract_ltp": 209.35,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": fresh_iso,
    }

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (368.0, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    signal = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-24",
        "adjusted_strike": 22550.0,
        "current_price": 368.0,
        "blast_probability": 0.5561,
        "selection_confidence_pct": 55.61,
        "composite_confidence_pct": 57.2,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "feed_quality_grade": "GREEN",
        "is_trade_allowed": False,
        "target_gain_%": 3.5,
        "stoploss_%": -0.268,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "relaxed_index_quote_divergence_gt_12.00pct"


def test_auto_trade_relaxed_index_virtual_still_blocks_no_safe_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_min_confidence_pct"] = 38.0

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (1022.0, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    signal = {
        "symbol": "BANKNIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 54800.0,
        "current_price": 1022.0,
        "blast_probability": 0.48,
        "selection_confidence_pct": 48.0,
        "composite_confidence_pct": 49.5,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "feed_quality_grade": "GREEN",
        "selection_status": "NO_SAFE_CONTRACT|index_moneyness_steps_gte_5",
        "_switch_reason": "NO_SAFE_CONTRACT|index_moneyness_steps_gte_5",
        "is_trade_allowed": False,
        "target_gain_%": 3.9,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("BANKNIFTY", signal)

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["BANKNIFTY"]["entry_block_reason"] == "NO_SAFE_CONTRACT|index_moneyness_steps_gte_5"


def test_auto_trade_relaxed_index_virtual_still_blocks_late_session_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_min_confidence_pct"] = 38.0

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (168.4, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23300.0,
        "current_price": 168.4,
        "blast_probability": 0.47,
        "selection_confidence_pct": 47.0,
        "composite_confidence_pct": 48.0,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "feed_quality_grade": "GREEN",
        "auto_gate_reasons": ["late_session_lt_30m_left_11m"],
        "_switch_reason": "INIT|late_session_lt_30m_left_11m",
        "is_trade_allowed": False,
        "target_gain_%": 3.9,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "late_session_lt_30m_left_11m"


def test_auto_trend_candidate_profile_uses_relaxed_virtual_floor_and_stop_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True

    signal = _trend_signal(
        side="CE",
        conf_pct=38.6,
        current_price=118.2,
        is_trade_allowed=False,
    )

    profile = gateway._auto_trend_candidate_profile(
        signal,
        ltp_source="DHAN_WS_LIVE",
        ltp_ts=datetime.now().isoformat(),
    )

    assert profile["eligible"] is True
    assert profile["virtual_relaxed_candidate"] is True
    assert profile["min_confidence_pct"] == pytest.approx(38.0)
    assert profile["confidence_pass"] is True
    assert profile["structural_stop_pct"] == pytest.approx(6.75)
    assert profile["disable_contract_shift_exit"] is True


def test_auto_trend_candidate_profile_blocks_when_bottom_state_requires_pair_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_bottom_state_gate_enabled"] = True

    signal = _trend_signal(
        side="PE",
        conf_pct=44.0,
        current_price=132.5,
        is_trade_allowed=False,
    )
    signal["source_alignment_truth_tier"] = "MIXED_PAIR"
    signal["live_side_balance_class"] = "PAIR"
    signal["auto_quality_pass"] = True
    signal["threshold_pass_breakdown"] = {
        "direction": True,
        "spike": True,
        "score": True,
        "min_gain": False,
        "rr_ratio": False,
        "max_stop_pct": True,
    }

    profile = gateway._auto_trend_candidate_profile(
        signal,
        ltp_source="DHAN_WS_LIVE",
        ltp_ts=datetime.now().isoformat(),
    )

    assert profile["eligible"] is False
    assert profile["bottom_state_gate_enabled"] is True
    assert profile["bottom_state_gate_pass"] is False
    assert profile["bottom_state_gate_reason"] == "source_truth_mixed_pair"


def test_auto_trend_candidate_profile_uses_stock_bottom_continuation_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_index_only_enabled"] = False
    cfg["auto_trade_stock_min_confidence_pct"] = 60.0
    cfg["auto_trade_stock_require_allowed_signal"] = True
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_index_only"] = False
    cfg["ai_position_manager"]["auto_trend_bottom_state_gate_enabled"] = True

    signal = _trend_signal(
        side="PE",
        conf_pct=68.0,
        current_price=18.4,
        is_trade_allowed=True,
    )
    signal["symbol"] = "BHARTIARTL"
    signal["selected_expiry"] = "2026-03-30"
    signal["adjusted_strike"] = 1860.0
    signal["source_alignment_truth_tier"] = "PAIR_FULL"
    signal["live_side_balance_class"] = "PAIR"
    signal["auto_quality_pass"] = True
    signal["contract_tradeability_score"] = 84.0
    signal["contract_tradeability_grade"] = "A"
    signal["contract_spread_pct"] = 1.4
    signal["abs_steps_from_atm"] = 1.0
    signal["threshold_pass_breakdown"] = {
        "direction": True,
        "spike": True,
        "score": True,
        "min_gain": True,
        "rr_ratio": True,
        "max_stop_pct": True,
    }

    profile = gateway._auto_trend_candidate_profile(
        signal,
        ltp_source="DHAN_WS_LIVE",
        ltp_ts=datetime.now().isoformat(),
    )

    assert profile["eligible"] is True
    assert profile["segment"] == "STOCK"
    assert profile["bottom_state"] == "READY"
    assert profile["bottom_state_gate_pass"] is True
    assert profile["partial_trigger_pct"] == pytest.approx(30.0)
    assert profile["partial_book_pct"] == pytest.approx(50.0)
    assert profile["trail_gap_pct"] == pytest.approx(18.0)
    assert profile["continuation_p_1p5_given_1p2_pct"] == pytest.approx(38.98)
    assert profile["continuation_p_2p0_given_1p5_pct"] == pytest.approx(39.13)


def test_auto_trade_entry_guard_blocks_before_configured_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["market_open_hhmm"] = "09:00"
    cfg["auto_trade_entry_start_hhmm"] = "09:15"
    monkeypatch.setattr(gateway, "_market_session_entry_guard_reason", lambda: "")
    now_local = datetime.now().astimezone().replace(
        year=2026,
        month=3,
        day=20,
        hour=9,
        minute=5,
        second=0,
        microsecond=0,
    )
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: now_local)

    assert gateway._auto_trade_entry_guard_reason() == "auto_trade_before_0915"


def test_auto_trade_stock_entry_requires_allowed_signal_and_min_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    cfg = gateway.state["config"]
    cfg["auto_trade_index_only_enabled"] = False
    cfg["auto_trade_stock_min_confidence_pct"] = 60.0
    cfg["auto_trade_stock_require_allowed_signal"] = True
    cfg["ai_position_manager"]["auto_trend_index_only"] = False

    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    signal = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 1400.0,
        "current_price": 32.4,
        "blast_probability": 0.78,
        "selection_confidence_pct": 78.0,
        "composite_confidence_pct": 79.5,
        "_selected_selection_conf_pct": 78.0,
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "is_trade_allowed": False,
        "auto_gate_reasons": ["allowed_sync_lost:live_sync_contract_move<0.00%"],
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("RELIANCE", signal)

    assert gateway.state["positions"] == {}
    assert captured == []
    assert gateway.state["market"]["RELIANCE"]["entry_block_reason"] == "stock_signal_not_allowed"


def test_auto_trade_stock_high_confidence_can_open_with_auto_trend_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    cfg = gateway.state["config"]
    cfg["auto_trade_index_only_enabled"] = False
    cfg["auto_trade_stock_min_confidence_pct"] = 60.0
    cfg["auto_trade_stock_require_allowed_signal"] = True
    cfg["ai_position_manager"]["auto_trend_index_only"] = False

    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    signal = {
        "symbol": "RELIANCE",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 1400.0,
        "current_price": 32.4,
        "blast_probability": 0.62,
        "selection_confidence_pct": 62.0,
        "composite_confidence_pct": 63.4,
        "_selected_selection_conf_pct": 62.0,
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "is_trade_allowed": True,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    profile = gateway._auto_trend_candidate_profile(
        signal,
        ltp_source="DHAN_WS_LIVE",
        ltp_ts=datetime.now().isoformat(),
    )

    assert profile["eligible"] is True
    assert profile["min_confidence_pct"] == pytest.approx(60.0)
    assert profile["confidence_pass"] is True

    gateway._apply_auto_trade("RELIANCE", signal)

    assert "RELIANCE" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_mode"] == "CE_BURST"


def test_snapshot_open_blocks_stock_below_min_confidence_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = False
    cfg["auto_trade_stock_min_confidence_pct"] = 60.0
    cfg["auto_trade_stock_require_allowed_signal"] = True

    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["RELIANCE"])
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)

    now_iso = datetime.now().isoformat()
    gateway.state["market"]["RELIANCE"] = {
        "trade": "ALLOWED",
        "bias": "CE",
        "expiry": "2026-03-30",
        "strike": 1400.0,
        "contract_ltp": 32.4,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": now_iso,
        "confidence": 55.0,
        "signal_seq": 3,
        "signal": {
            "target_gain_pct": 4.0,
            "stoploss_pct": -0.25,
        },
    }

    gateway._try_open_from_market_snapshot()

    assert captured == []
    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["RELIANCE"]["entry_block_reason"] == "stock_below_min_conf"


def test_auto_trade_relaxed_index_virtual_entry_enables_auto_trend_with_relaxed_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = True
    cfg["auto_trade_relaxed_index_min_confidence_pct"] = 38.0
    cfg["auto_trade_relaxed_index_min_confidence_pct_ce"] = 38.0
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_min_confidence_pct_ce"] = 38.0
    cfg["ai_position_manager"]["auto_trend_virtual_relaxed_min_confidence_pct_ce"] = 38.0

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (118.2, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "current_price": 118.2,
        "blast_probability": 0.386,
        "selection_confidence_pct": 38.6,
        "composite_confidence_pct": 39.8,
        "_selected_selection_conf_pct": 38.6,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "is_trade_allowed": False,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_virtual_relaxed_index_mode"] is True
    assert captured[0]["_auto_trend_mode"] == "CE_BURST"
    assert captured[0]["_auto_trend_disable_contract_shift_exit"] is True
    assert captured[0]["_auto_trend_structural_stop_pct"] == pytest.approx(6.75)


def test_opening_window_virtual_snapshot_opens_delta_lead_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_relaxed_index_virtual_enabled"] = False
    cfg["auto_trade_opening_window_virtual_enabled"] = True
    cfg["auto_trade_opening_window_symbols"] = ["NIFTY"]
    cfg["auto_trade_opening_window_decision_sec"] = 15
    cfg["auto_trade_opening_window_expire_sec"] = 20
    cfg["auto_trade_opening_window_min_confidence_pct"] = 50.0
    cfg["auto_trade_opening_window_min_delta_confidence_pct"] = 0.25

    clock = {"now": datetime(2026, 3, 24, 9, 15, 5, tzinfo=ZoneInfo("Asia/Kolkata"))}
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: clock["now"])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=42.0, pe_conf=46.0, selected_side="PE")

    gateway._try_open_from_market_snapshot()

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "opening_window_wait_091515"

    clock["now"] = datetime(2026, 3, 24, 9, 15, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=53.0, pe_conf=50.0, selected_side="PE")

    gateway._try_open_from_market_snapshot()

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["option_type"] == "CE"
    assert captured[0]["_opening_window_virtual_mode"] is True
    assert captured[0]["_opening_window_virtual_side_source"] == "delta_lead"
    assert captured[0]["_opening_window_virtual_selected_confidence_pct"] == pytest.approx(53.0)


def test_opening_window_virtual_snapshot_blocks_below_min_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_opening_window_virtual_enabled"] = True
    cfg["auto_trade_opening_window_symbols"] = ["NIFTY"]
    cfg["auto_trade_opening_window_decision_sec"] = 15
    cfg["auto_trade_opening_window_expire_sec"] = 20
    cfg["auto_trade_opening_window_min_confidence_pct"] = 50.0

    clock = {"now": datetime(2026, 3, 24, 9, 15, 5, tzinfo=ZoneInfo("Asia/Kolkata"))}
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: clock["now"])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)

    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=42.0, pe_conf=44.0, selected_side="PE")
    gateway._try_open_from_market_snapshot()

    clock["now"] = datetime(2026, 3, 24, 9, 15, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=47.0, pe_conf=48.0, selected_side="PE")
    gateway._try_open_from_market_snapshot()

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "opening_window_below_min_conf"


def test_opening_window_expired_does_not_mask_existing_live_block_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_opening_window_virtual_enabled"] = True
    cfg["auto_trade_opening_window_symbols"] = ["NIFTY"]
    cfg["auto_trade_opening_window_decision_sec"] = 15
    cfg["auto_trade_opening_window_expire_sec"] = 20
    cfg["auto_trade_opening_window_min_confidence_pct"] = 50.0

    clock = {"now": datetime(2026, 3, 24, 9, 15, 25, tzinfo=ZoneInfo("Asia/Kolkata"))}
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: clock["now"])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)

    row = _opening_row(ce_conf=45.0, pe_conf=44.0, selected_side="PE")
    row["entry_block_reason"] = "conf_below_35_pct"
    row["auto_gate_reasons"] = ["conf_below_35_pct", "source_truth_age_gap"]
    gateway.state["market"]["NIFTY"] = row

    gateway._try_open_from_market_snapshot()

    assert gateway.state["positions"] == {}
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "conf_below_35_pct"


def test_opening_window_virtual_snapshot_allows_last_conf_fallback_and_single_trade_per_day(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["auto_trade_opening_window_virtual_enabled"] = True
    cfg["auto_trade_opening_window_symbols"] = ["NIFTY"]
    cfg["auto_trade_opening_window_decision_sec"] = 15
    cfg["auto_trade_opening_window_expire_sec"] = 20
    cfg["auto_trade_opening_window_min_confidence_pct"] = 50.0
    cfg["auto_trade_opening_window_min_delta_confidence_pct"] = 5.0
    cfg["auto_trade_opening_window_single_trade_per_day"] = True

    clock = {"now": datetime(2026, 3, 24, 9, 15, 5, tzinfo=ZoneInfo("Asia/Kolkata"))}
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: clock["now"])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=46.0, pe_conf=47.5, selected_side="PE")
    gateway._try_open_from_market_snapshot()

    clock["now"] = datetime(2026, 3, 24, 9, 15, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=50.5, pe_conf=52.0, selected_side="PE")
    gateway._try_open_from_market_snapshot()

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["option_type"] == "PE"
    assert captured[0]["_opening_window_virtual_side_source"] == "higher_last_conf"

    gateway.state["positions"] = {}
    gateway.state["market"]["NIFTY"] = _opening_row(ce_conf=61.0, pe_conf=58.0, selected_side="CE")
    gateway._try_open_from_market_snapshot()

    assert len(captured) == 1
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "opening_window_already_traded"


def test_auto_trend_entry_can_bypass_candidate_side_conflict_when_selection_confidence_leads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (205.8, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "current_price": 205.8,
        "blast_probability": 0.46,
        "selection_confidence_pct": 46.0,
        "composite_confidence_pct": 51.0,
        "_selected_selection_conf_pct": 46.0,
        "_candidate_selection_conf_pct": 44.0,
        "_candidate_side": "PE",
        "_candidate_allowed": True,
        "_candidate_prob_pct": 50.9,
        "_selected_prob_pct": 51.0,
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "is_trade_allowed": True,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_mode"] == "CE_BURST"
    assert captured[0]["_auto_trend_side_conflict_bypassed"] is True


def test_auto_trend_entry_can_bypass_selected_contract_sync_loss_when_quote_is_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    cfg = gateway.state["config"]
    cfg["auto_trade_enabled"] = True
    cfg["auto_trade_index_only_enabled"] = True
    cfg["ai_position_manager"]["auto_trend_ride_enabled"] = True

    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (184.35, "DHAN_WS_LIVE"))
    _allow_auto_trade_entry(monkeypatch, gateway)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_is_reentry_blocked", lambda *args, **kwargs: False)
    monkeypatch.setattr(gateway, "_is_entry_quote_usable", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        gateway,
        "_live_sync_entry_check",
        lambda *args, **kwargs: (False, "live_sync_contract_ticks<2"),
    )
    monkeypatch.setattr(gateway, "_resolve_long_term_entry_mode", lambda *args, **kwargs: (True, False, ""))
    monkeypatch.setattr(gateway, "_daily_risk_gate", lambda: (True, ""))
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)

    captured: list[dict] = []

    def _fake_open_position(open_signal: dict, entry: float) -> dict:
        captured.append(dict(open_signal))
        return {
            "symbol": open_signal["symbol"],
            "option_type": open_signal["option_type"],
            "entry_price": float(entry),
            "contract_key": gateway._contract_key(open_signal),
        }

    monkeypatch.setattr(gateway, "_open_position", _fake_open_position)

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "current_price": 184.35,
        "blast_probability": 0.45,
        "selection_confidence_pct": 45.0,
        "composite_confidence_pct": 45.6,
        "_selected_selection_conf_pct": 45.0,
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "is_trade_allowed": True,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_mode"] == "CE_BURST"
    assert captured[0]["_auto_trend_sync_bypassed"] is True


def test_open_position_auto_trend_widens_stop_and_targets_one_point_five_x(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["capital_per_trade"] = 100000.0

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "lot_size": 50,
        "current_price": 100.0,
        "blast_probability": 0.46,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
        "_auto_trend_mode": "CE_BURST",
        "_auto_trend_structural_stop_pct": 6.0,
        "_auto_trend_catastrophic_stop_pct": 12.0,
        "_auto_trend_partial_trigger_pct": 50.0,
        "_auto_trend_partial_book_pct": 35.0,
        "_auto_trend_partial_lock_capture_ratio": 0.40,
        "_auto_trend_trail_trigger_pct": 50.0,
        "_auto_trend_trail_gap_pct": 15.0,
        "_auto_trend_target_extend_trigger_pct": 50.0,
        "_auto_trend_target_extend_gap_pct": 20.0,
    }

    pos = gateway._open_position(signal, 100.0)

    assert pos["auto_trend_mode"] == "CE_BURST"
    assert pos["stop_price"] == pytest.approx(pos["entry_price"] * 0.94)
    assert pos["catastrophic_stop_price"] == pytest.approx(pos["entry_price"] * 0.88)
    assert pos["target_price"] >= (pos["entry_price"] * 1.50) - 1e-9
    assert pos["auto_trend_partial_done"] is False


def test_auto_trend_contract_shift_hold_keeps_position_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (110.0, "DHAN_WS_LIVE"))
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_save_positions", lambda: None)
    start_closed = len(gateway.state.get("closed_trades", []))

    old_contract_key = "NIFTY|CE|2026-03-17|23150"
    gateway.state["positions"]["NIFTY"] = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "ltp": 100.0,
        "target_price": 200.0,
        "stop_price": 80.0,
        "qty": 50,
        "lot_size": 50,
        "lots": 1,
        "contract_key": old_contract_key,
        "opened_at": datetime.now().isoformat(),
        "status": "OPEN",
        "auto_trend_mode": "CE_BURST",
        "auto_trend_disable_contract_shift_exit": True,
        "high_ltp": 100.0,
        "low_ltp": 100.0,
    }

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23200.0,
        "current_price": 110.0,
        "is_trade_allowed": True,
        "blast_probability": 0.46,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["contract_key"] == old_contract_key
    assert pos["auto_trend_contract_shift_ignored_count"] == 1
    assert pos["auto_trend_last_candidate_contract_key"] == "NIFTY|CE|2026-03-17|23200"
    assert len(gateway.state["closed_trades"]) == start_closed


def test_existing_position_does_not_signal_flip_before_auto_trade_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (110.0, "DHAN_WS_LIVE"))
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "auto_trade_before_0915")

    opened_at = datetime.now().isoformat()
    gateway.state["positions"]["NIFTY"] = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "ltp": 100.0,
        "target_price": 150.0,
        "stop_price": 90.0,
        "qty": 50,
        "lot_size": 50,
        "lots": 1,
        "contract_key": "NIFTY|CE|2026-03-17|23150",
        "opened_at": opened_at,
        "status": "OPEN",
    }

    signal = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "current_price": 110.0,
        "is_trade_allowed": True,
        "blast_probability": 0.62,
        "selection_confidence_pct": 62.0,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert gateway.state["positions"]["NIFTY"]["option_type"] == "CE"
    assert gateway.state["closed_trades"] == []
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "auto_trade_before_0915"


def test_existing_position_does_not_contract_shift_after_session_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_fetch_option_live_multi_meta", lambda signal: (110.0, "DHAN_WS_LIVE"))
    monkeypatch.setattr(gateway, "_auto_trade_entry_guard_reason", lambda *args, **kwargs: "market_closed_session_guard")

    opened_at = datetime.now().isoformat()
    gateway.state["positions"]["NIFTY"] = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "ltp": 100.0,
        "target_price": 150.0,
        "stop_price": 90.0,
        "qty": 50,
        "lot_size": 50,
        "lots": 1,
        "contract_key": "NIFTY|CE|2026-03-17|23150",
        "opened_at": opened_at,
        "status": "OPEN",
    }

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23200.0,
        "current_price": 110.0,
        "is_trade_allowed": True,
        "blast_probability": 0.58,
        "selection_confidence_pct": 58.0,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("NIFTY", signal)

    assert gateway.state["positions"]["NIFTY"]["contract_key"] == "NIFTY|CE|2026-03-17|23150"
    assert gateway.state["closed_trades"] == []
    assert gateway.state["market"]["NIFTY"]["entry_block_reason"] == "market_closed_session_guard"


def test_auto_trend_partial_lock_books_partial_and_extends_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["closed_trades"] = []
    gateway.state["config"]["capital_per_trade"] = 100000.0

    signal = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "lot_size": 50,
        "current_price": 100.0,
        "blast_probability": 0.44,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
        "_auto_trend_mode": "PE_CONTINUATION",
        "_auto_trend_structural_stop_pct": 5.0,
        "_auto_trend_catastrophic_stop_pct": 10.0,
        "_auto_trend_partial_trigger_pct": 50.0,
        "_auto_trend_partial_book_pct": 35.0,
        "_auto_trend_partial_lock_capture_ratio": 0.35,
        "_auto_trend_trail_trigger_pct": 50.0,
        "_auto_trend_trail_gap_pct": 20.0,
        "_auto_trend_target_extend_trigger_pct": 50.0,
        "_auto_trend_target_extend_gap_pct": 25.0,
    }

    pos = gateway._open_position(signal, 100.0)
    pos["qty"] = 100
    pos["entry_qty"] = 100
    pos["lot_size"] = 50
    pos["lots"] = 2
    pos["ltp"] = 160.0
    pos["high_ltp"] = 160.0
    pos["low_ltp"] = pos["entry_price"]

    gateway._auto_adjust_position(pos, signal=None)

    assert pos["auto_trend_partial_done"] is True
    assert pos["qty"] == 50
    assert pos["stop_price"] > pos["entry_price"]
    assert pos["target_price"] > 160.0
    assert any(t.get("status") == "PARTIAL_CLOSED" for t in gateway.state["closed_trades"])


def test_auto_trend_warmup_lock_uses_peak_gain_even_after_pullback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "lot_size": 50,
        "current_price": 100.0,
        "blast_probability": 0.46,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
        "_auto_trend_mode": "CE_BURST",
        "_auto_trend_structural_stop_pct": 6.0,
        "_auto_trend_catastrophic_stop_pct": 12.0,
        "_auto_trend_breakeven_trigger_pct": 50.0,
        "_auto_trend_warmup_trigger_pct": 8.0,
        "_auto_trend_warmup_lock_pct": 3.0,
        "_auto_trend_partial_trigger_pct": 50.0,
        "_auto_trend_partial_book_pct": 35.0,
        "_auto_trend_partial_lock_capture_ratio": 0.40,
        "_auto_trend_trail_trigger_pct": 50.0,
        "_auto_trend_trail_gap_pct": 15.0,
        "_auto_trend_target_extend_trigger_pct": 50.0,
        "_auto_trend_target_extend_gap_pct": 20.0,
    }

    pos = gateway._open_position(signal, 100.0)
    pos["ltp"] = 101.0
    pos["high_ltp"] = 110.0
    pos["low_ltp"] = 99.0

    gateway._auto_adjust_position(pos, signal=None)

    assert pos["auto_trend_warmup_done"] is True
    assert pos["stop_price"] >= 103.0


def test_auto_trend_trail_uses_peak_when_live_gain_has_faded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"].setdefault("ai_position_manager", {})["trail_trigger_pct"] = 5.0

    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-17",
        "adjusted_strike": 23150.0,
        "lot_size": 50,
        "current_price": 100.0,
        "blast_probability": 0.46,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
        "_auto_trend_mode": "CE_BURST",
        "_auto_trend_structural_stop_pct": 6.0,
        "_auto_trend_catastrophic_stop_pct": 12.0,
        "_auto_trend_breakeven_trigger_pct": 50.0,
        "_auto_trend_warmup_trigger_pct": 0.0,
        "_auto_trend_warmup_lock_pct": 0.0,
        "_auto_trend_partial_trigger_pct": 50.0,
        "_auto_trend_partial_book_pct": 35.0,
        "_auto_trend_partial_lock_capture_ratio": 0.40,
        "_auto_trend_trail_trigger_pct": 10.0,
        "_auto_trend_trail_gap_pct": 10.0,
        "_auto_trend_target_extend_trigger_pct": 50.0,
        "_auto_trend_target_extend_gap_pct": 20.0,
    }

    pos = gateway._open_position(signal, 100.0)
    pos["ltp"] = 101.0
    pos["high_ltp"] = 112.0
    pos["low_ltp"] = 99.0

    gateway._auto_adjust_position(pos, signal=None)

    assert pos["trail_active"] is True
    assert pos["stop_price"] >= 100.8


def test_daily_risk_gate_ignores_partial_books_for_trade_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["max_daily_trades"] = 1
    now_iso = datetime.now().isoformat()
    gateway.state["closed_trades"] = [
        {
            "symbol": "NIFTY",
            "status": "PARTIAL_CLOSED",
            "pnl": 120.0,
            "closed_at": now_iso,
        }
    ]

    ok, reason = gateway._daily_risk_gate()

    assert ok is True
    assert reason == ""


def test_load_persisted_trades_skips_rows_opened_after_expiry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    valid_row = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "strike": 23150.0,
        "expiry": "2026-03-24",
        "opened_at": "2026-03-19T09:20:00",
        "closed_at": "2026-03-19T09:21:00",
        "exit_reason": "AUTO_TREND_LOCK_50",
        "status": "PARTIAL_CLOSED",
        "pnl": 10.0,
    }
    invalid_row = {
        "symbol": "NIFTY",
        "option_type": "PE",
        "strike": 23150.0,
        "expiry": "2026-03-17",
        "opened_at": "2026-03-19T09:20:00",
        "closed_at": "2026-03-19T09:21:00",
        "exit_reason": "AUTO_TREND_LOCK_50",
        "status": "PARTIAL_CLOSED",
        "pnl": 10.0,
    }
    live_gateway_module.TRADE_LOG_PATH.write_text(
        json.dumps(valid_row) + "\n" + json.dumps(invalid_row) + "\n",
        encoding="utf-8",
    )

    gateway._load_persisted_trades()

    assert gateway.state["closed_trades"] == [valid_row]
    assert gateway.state["learning"]["persisted_trade_rows_skipped_invalid"] == 1
    stored_lines = [
        json.loads(line)
        for line in live_gateway_module.TRADE_LOG_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert stored_lines == [valid_row]


def test_auto_trend_conversion_0955_pe_ride_window_passes_after_micro_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    first = _trend_signal(
        side="PE",
        conf_pct=38.82,
        current_price=139.8,
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )
    second = _trend_signal(
        side="PE",
        conf_pct=42.25,
        current_price=144.2,
        selected_side="PE",
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )

    gateway._apply_auto_trade("NIFTY", first)
    assert "NIFTY" not in gateway.state["positions"]
    assert "NIFTY" in gateway._auto_trend_conversion_windows

    gateway._apply_auto_trade("NIFTY", second)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_mode"] == "PE_CONTINUATION"
    assert captured[0]["_auto_trend_conversion_used"] is True
    assert captured[0]["_auto_trend_conversion_gate_family"] == "allowed_sync_lost"


def test_auto_trend_conversion_1055_ce_ride_window_passes_after_micro_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    first = _trend_signal(
        side="CE",
        conf_pct=38.43,
        current_price=113.55,
        is_trade_allowed=False,
        auto_gate_reasons=["side_conflict_delta_lt_2.0"],
    )
    second = _trend_signal(
        side="CE",
        conf_pct=45.10,
        current_price=118.4,
        selected_side="CE",
        is_trade_allowed=False,
        auto_gate_reasons=["side_conflict_delta_lt_2.0"],
    )

    gateway._apply_auto_trade("NIFTY", first)
    assert "NIFTY" not in gateway.state["positions"]
    assert "NIFTY" in gateway._auto_trend_conversion_windows

    gateway._apply_auto_trade("NIFTY", second)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_mode"] == "CE_BURST"
    assert captured[0]["_auto_trend_conversion_used"] is True
    assert captured[0]["_auto_trend_conversion_gate_family"] == "side_conflict"


def test_auto_trend_conversion_1425_ce_allowed_sync_window_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=41.75,
            current_price=128.2,
            is_trade_allowed=False,
            auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
        ),
    )
    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=44.65,
            current_price=132.6,
            selected_side="CE",
            is_trade_allowed=False,
            auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
        ),
    )

    assert "NIFTY" in gateway.state["positions"]
    assert captured[0]["_auto_trend_conversion_gate_family"] == "allowed_sync_lost"


def test_auto_trend_conversion_1436_ce_side_conflict_window_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=42.10,
            current_price=145.3,
            is_trade_allowed=False,
            auto_gate_reasons=["side_conflict_delta_lt_2.0"],
        ),
    )
    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=46.20,
            current_price=149.9,
            selected_side="CE",
            is_trade_allowed=False,
            auto_gate_reasons=["side_conflict_delta_lt_2.0"],
        ),
    )

    assert "NIFTY" in gateway.state["positions"]
    assert captured[0]["_auto_trend_conversion_gate_family"] == "side_conflict"


def test_auto_trend_conversion_uses_tick_overlay_confirmation_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    first = _trend_signal(
        side="CE",
        conf_pct=42.10,
        current_price=145.3,
        is_trade_allowed=False,
        auto_gate_reasons=["side_conflict_delta_lt_2.0"],
    )
    first.update(
        {
            "ce_tick_volume_delta": 120.0,
            "pe_tick_volume_delta": 8.0,
            "contract_tick_flow_age_sec": 1.0,
            "contract_total_buy_qty": 1400,
            "contract_total_sell_qty": 280,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        }
    )
    second = _trend_signal(
        side="CE",
        conf_pct=46.40,
        current_price=151.7,
        selected_side="CE",
        is_trade_allowed=False,
        auto_gate_reasons=["side_conflict_delta_lt_2.0"],
    )
    second.update(
        {
            "ce_tick_volume_delta": 155.0,
            "pe_tick_volume_delta": 5.0,
            "contract_tick_flow_age_sec": 1.0,
            "contract_total_buy_qty": 1800,
            "contract_total_sell_qty": 240,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        }
    )

    gateway._apply_auto_trade("NIFTY", first)
    gateway._apply_auto_trade("NIFTY", second)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_conversion_used"] is True
    assert captured[0]["_auto_trend_conversion_tick_overlay_status"] in {
        "WEAK_CONFIRM",
        "CONFIRM",
        "STRONG_CONFIRM",
    }
    assert captured[0]["_auto_trend_conversion_tick_overlay_confirms_side"] is True


def test_auto_trend_conversion_tick_overlay_oppose_keeps_window_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    seed = _trend_signal(
        side="PE",
        conf_pct=40.50,
        current_price=138.2,
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )
    seed.update(
        {
            "pe_tick_volume_delta": 90.0,
            "ce_tick_volume_delta": 0.0,
            "contract_tick_flow_age_sec": 1.0,
            "contract_total_buy_qty": 900,
            "contract_total_sell_qty": 200,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        }
    )
    oppose = _trend_signal(
        side="PE",
        conf_pct=43.25,
        current_price=141.9,
        selected_side="PE",
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )
    oppose.update(
        {
            "pe_tick_volume_delta": 12.0,
            "ce_tick_volume_delta": 180.0,
            "contract_tick_flow_age_sec": 1.0,
            "contract_total_buy_qty": 120,
            "contract_total_sell_qty": 820,
            "contract_tick_flow_source": "DHAN_WS_LIVE",
        }
    )

    gateway._apply_auto_trade("NIFTY", seed)
    gateway._apply_auto_trade("NIFTY", oppose)

    assert "NIFTY" not in gateway.state["positions"]
    assert not captured
    assert "NIFTY" in gateway._auto_trend_conversion_windows


def test_auto_trend_conversion_missing_tick_remains_non_blocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=42.75,
            current_price=130.0,
            is_trade_allowed=False,
            auto_gate_reasons=["side_conflict_delta_lt_2.0"],
        ),
    )
    gateway._apply_auto_trade(
        "NIFTY",
        _trend_signal(
            side="CE",
            conf_pct=45.90,
            current_price=135.6,
            selected_side="CE",
            is_trade_allowed=False,
            auto_gate_reasons=["side_conflict_delta_lt_2.0"],
        ),
    )

    assert "NIFTY" in gateway.state["positions"]
    assert captured[0]["_auto_trend_conversion_used"] is True


def test_attach_composite_confidence_applies_tick_overlay_bonus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    gateway.state["market"]["NIFTY"] = {
        "symbol": "NIFTY",
        "bias": "CE",
        "selected_side": "CE",
        "expiry": "2026-03-24",
        "strike": 23150.0,
        "ce_tick_volume_delta": 160.0,
        "pe_tick_volume_delta": 5.0,
        "contract_tick_flow_age_sec": 1.0,
        "contract_total_buy_qty": 1800,
        "contract_total_sell_qty": 240,
        "contract_tick_flow_source": "DHAN_WS_LIVE",
    }
    signal = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-24",
        "adjusted_strike": 23150.0,
        "blast_probability": 0.41,
        "is_trade_allowed": True,
        "_signal_refreshed_at_ts": datetime.now().timestamp(),
    }
    out = gateway._attach_composite_confidence(
        "NIFTY",
        signal,
        freshness={"symbol_data_age_sec": {"NIFTY": 0.0}, "symbol_lag_days": {"NIFTY": 0}},
    )

    assert out["tick_overlay_status"] in {"CONFIRM", "STRONG_CONFIRM", "WEAK_CONFIRM"}
    assert out["tick_overlay_confirms_side"] is True
    assert float(out["tick_overlay_bonus_pct"]) > 0.0


def test_auto_trend_conversion_nifty_atm_corr_window_passes_after_micro_confirmation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    gateway.state["config"]["auto_trade_relaxed_index_virtual_enabled"] = True
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    first = _trend_signal(
        side="CE",
        conf_pct=42.4,
        current_price=121.5,
        is_trade_allowed=False,
    )
    first["auto_quality_pass"] = True
    first["entry_block_reason"] = "signal_not_allowed"
    first["threshold_pass_breakdown"] = {
        "direction": True,
        "spike": True,
        "score": True,
        "min_gain": False,
        "rr_ratio": False,
        "max_stop_pct": True,
    }
    first["atm_corr_gate_reasons"] = ["atm_obv_corr_too_weak"]
    first["_candidate_selection_conf_pct"] = 39.8

    second = _trend_signal(
        side="CE",
        conf_pct=44.8,
        current_price=126.0,
        selected_side="CE",
        is_trade_allowed=False,
    )
    second["auto_quality_pass"] = True
    second["entry_block_reason"] = "signal_not_allowed"
    second["threshold_pass_breakdown"] = dict(first["threshold_pass_breakdown"])
    second["atm_corr_gate_reasons"] = ["atm_obv_corr_too_weak"]
    second["_candidate_selection_conf_pct"] = 40.5

    gateway._apply_auto_trade("NIFTY", first)
    assert "NIFTY" not in gateway.state["positions"]
    assert "NIFTY" in gateway._auto_trend_conversion_windows
    assert gateway._auto_trend_conversion_windows["NIFTY"]["gate_family"] == "atm_corr"

    gateway._apply_auto_trade("NIFTY", second)

    assert "NIFTY" in gateway.state["positions"]
    assert captured
    assert captured[0]["_auto_trend_conversion_gate_family"] == "atm_corr"
    assert captured[0]["_auto_trend_atm_corr_bypassed"] is True


def test_auto_trend_conversion_banknifty_atm_corr_stays_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    gateway.state["config"]["auto_trade_relaxed_index_virtual_enabled"] = True
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    signal = {
        "symbol": "BANKNIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 55000.0,
        "current_price": 612.0,
        "blast_probability": 0.48,
        "selection_confidence_pct": 48.0,
        "composite_confidence_pct": 49.0,
        "_selected_selection_conf_pct": 48.0,
        "_candidate_selection_conf_pct": 43.0,
        "feed_quality_grade": "GREEN",
        "ce_live_quote_fresh": True,
        "ce_live_quote_age_sec": 1.0,
        "auto_quality_pass": True,
        "atm_corr_gate_reasons": ["atm_obv_corr_too_weak"],
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": False,
            "rr_ratio": False,
            "max_stop_pct": True,
        },
        "entry_block_reason": "signal_not_allowed",
        "is_trade_allowed": False,
        "target_gain_%": 4.0,
        "stoploss_%": -0.25,
    }

    gateway._apply_auto_trade("BANKNIFTY", signal)

    assert "BANKNIFTY" not in gateway.state["positions"]
    assert "BANKNIFTY" not in gateway._auto_trend_conversion_windows
    assert not captured


def test_auto_trend_conversion_nifty_atm_corr_requires_selection_lead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    gateway.state["config"]["auto_trade_relaxed_index_virtual_enabled"] = True
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    signal = _trend_signal(
        side="PE",
        conf_pct=42.2,
        current_price=133.5,
        is_trade_allowed=False,
    )
    signal["auto_quality_pass"] = True
    signal["entry_block_reason"] = "signal_not_allowed"
    signal["threshold_pass_breakdown"] = {
        "direction": True,
        "spike": True,
        "score": True,
        "min_gain": False,
        "rr_ratio": False,
        "max_stop_pct": True,
    }
    signal["atm_corr_gate_reasons"] = ["atm_obv_corr_too_weak"]
    signal["_candidate_selection_conf_pct"] = 41.0

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" not in gateway.state["positions"]
    assert "NIFTY" not in gateway._auto_trend_conversion_windows
    assert not captured


def test_auto_trend_conversion_persistent_null_state_hard_fails_until_new_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    seed = _trend_signal(
        side="PE",
        conf_pct=38.60,
        current_price=141.2,
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )
    gateway._apply_auto_trade("NIFTY", seed)
    gateway._auto_trend_conversion_windows["NIFTY"]["expires_at_ts"] = 1.0

    confirm = _trend_signal(
        side="PE",
        conf_pct=42.20,
        current_price=144.8,
        is_trade_allowed=False,
        auto_gate_reasons=["allowed_sync_lost:live_sync_contract_ticks<2"],
    )
    gateway._apply_auto_trade("NIFTY", confirm)

    assert "NIFTY" not in gateway.state["positions"]
    assert not captured
    assert "NIFTY" in gateway._auto_trend_conversion_windows
    assert gateway._auto_trend_conversion_windows["NIFTY"]["seed_count"] == 1


def test_auto_trend_conversion_1345_ce_blind_entry_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway, captured = _prepare_auto_trend_gateway(monkeypatch)
    monkeypatch.setattr(gateway, "_live_sync_entry_check", lambda *args, **kwargs: (True, ""))

    signal = _trend_signal(
        side="CE",
        conf_pct=46.5,
        current_price=165.75,
        selected_side="CE",
        is_trade_allowed=False,
        auto_gate_reasons=["late_session_lt_30m_left"],
    )

    gateway._apply_auto_trade("NIFTY", signal)

    assert "NIFTY" not in gateway.state["positions"]
    assert not captured
    assert "NIFTY" not in gateway._auto_trend_conversion_windows


def test_selected_contract_signal_like_from_row_prefers_selected_contract_key_over_stale_option_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    signal_like = gateway._selected_contract_signal_like_from_row(
        {
            "symbol": "BANKNIFTY",
            "selected_side": "PE",
            "option_type": "CE",
            "bias": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|54800",
            "expiry": "2026-03-30",
            "strike": 54800.0,
        }
    )

    assert signal_like == {
        "symbol": "BANKNIFTY",
        "option_type": "PE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 54800.0,
    }


def test_paired_contract_signal_like_from_row_flips_side_from_selected_contract_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    signal_like = gateway._paired_contract_signal_like_from_row(
        {
            "symbol": "BANKNIFTY",
            "selected_side": "PE",
            "option_type": "CE",
            "bias": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|54800",
            "expiry": "2026-03-30",
            "strike": 54800.0,
        }
    )

    assert signal_like == {
        "symbol": "BANKNIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 54800.0,
    }


def test_dhan_ws_option_subscription_map_uses_selected_side_instead_of_stale_option_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selected_side": "PE",
            "option_type": "CE",
            "bias": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|54800",
            "expiry": "2026-03-30",
            "strike": 54800.0,
        }
    }
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(
        live_gateway_module,
        "dhan_resolve_option_security_id",
        lambda **kwargs: ("12345", "NSE_FNO", ""),
    )

    mapping = gateway._dhan_ws_option_subscription_map(max_contracts=4)
    expected_key = gateway._contract_key(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 54800.0,
        }
    )
    paired_key = gateway._contract_key(
        {
            "symbol": "BANKNIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 54800.0,
        }
    )

    assert expected_key in mapping
    assert paired_key in mapping
    assert list(mapping).index(expected_key) < list(mapping).index(paired_key)


def test_upstox_ws_option_subscription_map_uses_selected_side_instead_of_stale_option_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "RELIANCE": {
            "symbol": "RELIANCE",
            "selected_side": "PE",
            "option_type": "CE",
            "bias": "PE",
            "selected_contract_key": "RELIANCE|PE|2026-03-30|1420",
            "expiry": "2026-03-30",
            "strike": 1420.0,
        }
    }
    captured: list[dict] = []

    def _fake_candidates(signal_like: dict) -> list[str]:
        captured.append(dict(signal_like))
        return [f"NSE_FO|{signal_like['option_type']}"]

    monkeypatch.setattr(gateway, "_upstox_option_instrument_candidates", _fake_candidates)

    mapping = gateway._upstox_ws_option_subscription_map(max_contracts=4)

    assert mapping == {
        "NSE_FO|PE": "NSE_FO|PE",
        "NSE_FO|CE": "NSE_FO|CE",
    }
    assert captured
    assert [entry["option_type"] for entry in captured[:2]] == ["PE", "CE"]


def test_dhan_ws_option_subscription_map_adds_guard_issue_atm_candidates_for_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-24|23650",
            "expiry": "2026-03-24",
            "strike": 23650.0,
            "atm_strike": 23300.0,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_contract_drift_gt_5_after_45s",
        }
    }
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(
        live_gateway_module,
        "dhan_resolve_option_security_id",
        lambda **kwargs: (str(int(kwargs["strike"])), "NSE_FNO", ""),
    )

    mapping = gateway._dhan_ws_option_subscription_map(max_contracts=6)

    expected_keys = {
        "NIFTY|PE|2026-03-24|23650",
        "NIFTY|CE|2026-03-24|23650",
        "NIFTY|PE|2026-03-24|23300",
        "NIFTY|PE|2026-03-24|23250",
        "NIFTY|PE|2026-03-24|23350",
    }
    assert expected_keys.issubset(set(mapping))


def test_dhan_ws_option_subscription_map_prioritizes_paired_side_before_guard_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-24|23650",
            "expiry": "2026-03-24",
            "strike": 23650.0,
            "atm_strike": 23300.0,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_contract_drift_gt_5_after_45s",
        }
    }
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(
        live_gateway_module,
        "dhan_resolve_option_security_id",
        lambda **kwargs: (str(int(kwargs["strike"])), "NSE_FNO", ""),
    )

    mapping = gateway._dhan_ws_option_subscription_map(max_contracts=2)

    assert list(mapping) == [
        "NIFTY|PE|2026-03-24|23650",
        "NIFTY|CE|2026-03-24|23650",
    ]


def test_dhan_ws_option_subscription_map_reserves_shadow_selected_bundle_before_guard_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-24|23650",
            "expiry": "2026-03-24",
            "strike": 23650.0,
            "atm_strike": 23300.0,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_contract_drift_gt_5_after_45s",
        }
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 4, 8, 10, 0, 0))
    monkeypatch.setattr(
        gateway,
        "_shadow_execution_snapshot",
        lambda compact=False: {
            "active_session_date": "2026-04-08",
            "symbols": ["BANKNIFTY"],
            "latest_session_by_symbol": {
                "BANKNIFTY": {
                    "ce_shadow_strike": 55000.0,
                    "ce_shadow_expiry": "2026-03-30",
                    "pe_shadow_strike": 55000.0,
                    "pe_shadow_expiry": "2026-03-30",
                }
            },
            "symbol_statuses": {"BANKNIFTY": {"status": "stale"}},
        },
    )
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(
        live_gateway_module,
        "dhan_resolve_option_security_id",
        lambda **kwargs: (f"{kwargs['symbol']}-{kwargs['option_type']}-{int(float(kwargs['strike']))}", "NSE_FNO", ""),
    )

    mapping = gateway._dhan_ws_option_subscription_map(max_contracts=4)

    assert list(mapping) == [
        "NIFTY|PE|2026-03-24|23650",
        "NIFTY|CE|2026-03-24|23650",
        "BANKNIFTY|CE|2026-03-30|55000",
        "BANKNIFTY|PE|2026-03-30|55000",
    ]
    assert gateway.state["learning"]["dhan_ws_shadow_reserved_option_count"] == 2
    assert gateway.state["learning"]["dhan_ws_shadow_reserved_symbol_count"] == 1


def test_dhan_ws_option_subscription_map_keeps_bse_fno_contract_for_sensex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "SENSEX": {
            "symbol": "SENSEX",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "selected_contract_key": "SENSEX|CE|2026-04-02|72000",
            "expiry": "2026-04-02",
            "strike": 72000.0,
        }
    }
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(
        live_gateway_module,
        "dhan_resolve_option_security_id",
        lambda **kwargs: ("1101138", "BSE_FNO", ""),
    )

    mapping = gateway._dhan_ws_option_subscription_map(max_contracts=2)

    assert mapping["SENSEX|CE|2026-04-02|72000"] == {
        "exchange_segment": "BSE_FNO",
        "security_id": "1101138",
    }


def test_fetch_option_live_multi_meta_accepts_cached_bse_fno_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["provider_priority"] = ["dhan"]
    gateway.state["config"]["dhan"]["websocket_enabled"] = False
    gateway._dhan_option_security_cache["SENSEX|CE|2026-04-02|72000"] = "BSE_FNO:1101138"

    captured = {}

    def _fake_fetch_dhan_ltp(**kwargs):
        captured.update(kwargs)
        return 936.85, ""

    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: False)
    monkeypatch.setattr(live_gateway_module, "fetch_dhan_ltp", _fake_fetch_dhan_ltp)

    ltp, src = gateway._fetch_option_live_multi_meta(
        {
            "symbol": "SENSEX",
            "option_type": "CE",
            "selected_expiry": "2026-04-02",
            "adjusted_strike": 72000.0,
        }
    )

    assert ltp == pytest.approx(936.85)
    assert src == "DHAN_LIVE"
    assert captured["exchange_segment"] == "BSE_FNO"
    assert captured["security_id"] == "1101138"


def test_fetch_option_live_multi_meta_prefers_http_refresh_over_ws_hold_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["provider_priority"] = ["dhan"]
    gateway.state["config"]["dhan"]["websocket_enabled"] = True
    gateway._dhan_option_security_cache["NIFTY|PE|2026-04-07|22850"] = "NSE_FNO:12345"
    gateway._dhan_ws_last_refresh_ts = time.time()

    class _FakeWsFeed:
        def has_lookup(self, contract_key: str) -> bool:
            return True

        def get_quote(self, contract_key: str, max_age_sec: float = 0.0):
            if float(max_age_sec) <= 4.0:
                return {}, "", None
            return {"price": 332.0}, "DHAN_WS_LIVE", 9.0

    monkeypatch.setattr(gateway, "_dhan_ws_feed", _FakeWsFeed())
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: None)
    monkeypatch.setattr(live_gateway_module, "fetch_dhan_ltp", lambda **kwargs: (338.5, ""))

    ltp, src = gateway._fetch_option_live_multi_meta(
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-04-07",
            "adjusted_strike": 22850.0,
            "_prefer_live_refresh_over_hold": True,
        }
    )

    assert ltp == pytest.approx(338.5)
    assert src == "DHAN_LIVE"


def test_analysis_scores_signature_includes_reference_date(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_freshness_reference_date", lambda now_dt=None: date(2026, 4, 1))

    signature = gateway._analysis_scores_signature({})

    assert "REF|2026-04-01" in signature


def test_upstox_ws_option_subscription_map_adds_guard_issue_atm_candidates_for_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "selected_contract_key": "BANKNIFTY|CE|2026-03-30|55000",
            "expiry": "2026-03-30",
            "strike": 55000.0,
            "atm_strike": 53800.0,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_strike_stretch_gt_7",
        }
    }
    captured: list[dict] = []

    def _fake_candidates(signal_like: dict) -> list[str]:
        captured.append(dict(signal_like))
        strike = int(float(signal_like["adjusted_strike"]))
        return [f"NSE_FO|{strike}"]

    monkeypatch.setattr(gateway, "_upstox_option_instrument_candidates", _fake_candidates)

    mapping = gateway._upstox_ws_option_subscription_map(max_contracts=6)

    assert {
        "NSE_FO|55000",
        "NSE_FO|53800",
        "NSE_FO|53700",
        "NSE_FO|53900",
    }.issubset(set(mapping))
    assert {int(float(item["adjusted_strike"])) for item in captured} >= {55000, 53800, 53700, 53900}


def test_upstox_ws_option_subscription_map_reserves_shadow_selected_bundle_before_guard_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-24|23650",
            "expiry": "2026-03-24",
            "strike": 23650.0,
            "atm_strike": 23300.0,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_contract_drift_gt_5_after_45s",
        }
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 4, 8, 10, 0, 0))
    monkeypatch.setattr(
        gateway,
        "_shadow_execution_snapshot",
        lambda compact=False: {
            "active_session_date": "2026-04-08",
            "symbols": ["BANKNIFTY"],
            "latest_session_by_symbol": {
                "BANKNIFTY": {
                    "ce_shadow_strike": 55000.0,
                    "ce_shadow_expiry": "2026-03-30",
                    "pe_shadow_strike": 55000.0,
                    "pe_shadow_expiry": "2026-03-30",
                }
            },
            "symbol_statuses": {"BANKNIFTY": {"status": "stale"}},
        },
    )
    monkeypatch.setattr(
        gateway,
        "_upstox_option_instrument_candidates",
        lambda signal_like: [
            "NSE_FO|"
            + str(signal_like["symbol"])
            + "|"
            + str(signal_like["option_type"])
            + "|"
            + str(int(float(signal_like["adjusted_strike"])))
        ],
    )

    mapping = gateway._upstox_ws_option_subscription_map(max_contracts=4)

    assert list(mapping) == [
        "NSE_FO|NIFTY|PE|23650",
        "NSE_FO|NIFTY|CE|23650",
        "NSE_FO|BANKNIFTY|CE|55000",
        "NSE_FO|BANKNIFTY|PE|55000",
    ]
    assert gateway.state["learning"]["upstox_ws_shadow_reserved_option_count"] == 2
    assert gateway.state["learning"]["upstox_ws_shadow_reserved_symbol_count"] == 1


def test_upstox_ws_option_subscription_map_does_not_backfill_stale_cache_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {})
    gateway._upstox_option_instrument_cache["OLD|CE|2026-03-30|1"] = "NSE_FO|STALE"
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "selected_contract_key": "NIFTY|CE|2026-03-30|23150",
            "expiry": "2026-03-30",
            "strike": 23150.0,
        }
    }

    monkeypatch.setattr(
        gateway,
        "_upstox_option_instrument_candidates",
        lambda signal_like: [f"NSE_FO|{signal_like['option_type']}|{int(float(signal_like['adjusted_strike']))}"],
    )

    mapping = gateway._upstox_ws_option_subscription_map(max_contracts=6)

    assert "NSE_FO|STALE" not in mapping
    assert set(mapping) == {"NSE_FO|CE|23150", "NSE_FO|PE|23150"}


def test_shadow_subscription_signal_likes_ignore_prior_session_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_now_local", lambda now_dt=None: datetime(2026, 4, 8, 10, 0, 0))
    monkeypatch.setattr(
        gateway,
        "_shadow_execution_snapshot",
        lambda compact=False: {
            "active_session_date": "2026-04-07",
            "latest_session_by_symbol": {
                "NIFTY": {
                    "ce_shadow_strike": 24050.0,
                    "ce_shadow_expiry": "2026-04-13",
                    "pe_shadow_strike": 24050.0,
                    "pe_shadow_expiry": "2026-04-13",
                }
            },
            "symbol_statuses": {"NIFTY": {"status": "stale"}},
        },
    )

    assert gateway._shadow_subscription_signal_likes() == []


def test_guard_issue_subscription_signal_likes_rejects_wrong_scale_index_guard_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    out = gateway._guard_issue_subscription_signal_likes(
        {
            "symbol": "SENSEX",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "expiry": "2026-04-09",
            "strike": 72400.0,
            "atm_strike": 5300.0,
            "underlying": 5269.35,
            "post_guard_no_safe_contract": True,
            "selection_status": "NO_SAFE_CONTRACT|index_moneyness_steps_gte_5",
        }
    )

    assert out == []
    assert gateway.state["learning"]["ws_guard_scale_invalid_count"] >= 1
    assert gateway.state["learning"]["ws_guard_scale_invalid_last_symbol"] == "SENSEX"
    assert "index_guard_scale_invalid" in str(gateway.state["learning"]["ws_guard_scale_invalid_last_reason"])


def test_guard_issue_subscription_signal_likes_include_stock_pair_contracts_on_pair_truth_issue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    out = gateway._guard_issue_subscription_signal_likes(
        {
            "symbol": "KOTAKBANK",
            "selected_contract_key": "KOTAKBANK|PE|2026-04-28|360",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "selected_expiry": "2026-04-28",
            "expiry": "2026-04-28",
            "selected_strike": 360.0,
            "strike": 360.0,
            "live_side_balance_issue": True,
            "live_side_balance_class": "ONE_SIDED",
            "pair_state_gate_reason": "pair_truth_issue",
        }
    )

    keys = {gateway._contract_key(signal_like) for signal_like in out}
    assert keys == {
        "KOTAKBANK|PE|2026-04-28|360",
        "KOTAKBANK|CE|2026-04-28|360",
    }


def test_sensex_underlying_plausibility_rejects_wrong_scale_when_db_reference_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    monkeypatch.setattr(gateway, "_db_latest_underlying", lambda symbol: None)

    assert gateway._is_plausible_underlying_price("SENSEX", 5269.35) is False
    assert gateway._is_plausible_underlying_price("SENSEX", 74627.6) is True


def test_force_option_ws_refresh_runs_on_guard_issue_with_throttle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))

    row = {
        "symbol": "NIFTY",
        "selected_side": "PE",
        "bias": "PE",
        "option_type": "PE",
        "expiry": "2026-03-24",
        "strike": 23650.0,
        "atm_strike": 23300.0,
        "post_guard_no_safe_contract": True,
        "selection_status": "NO_SAFE_CONTRACT|index_contract_drift_gt_5_after_45s",
    }

    first = gateway._maybe_force_option_ws_refresh_on_guard_issue(row)
    second = gateway._maybe_force_option_ws_refresh_on_guard_issue(row)

    assert first is True
    assert second is False
    assert calls == []
    assert gateway._option_ws_refresh_requested is True
    assert gateway._option_ws_refresh_force is True
    assert str(gateway._option_ws_refresh_last_reason).startswith("guard_issue:")


def test_force_option_ws_refresh_stock_pair_issue_ignores_bundle_ready_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))
    gateway._dhan_ws_feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={
            "KOTAKBANK|PE|2026-04-28|360": {"exchange_segment": "NSE_FNO", "security_id": "11"},
            "KOTAKBANK|CE|2026-04-28|360": {"exchange_segment": "NSE_FNO", "security_id": "12"},
        },
    )

    row = {
        "symbol": "KOTAKBANK",
        "selected_contract_key": "KOTAKBANK|PE|2026-04-28|360",
        "selected_side": "PE",
        "bias": "PE",
        "option_type": "PE",
        "selected_expiry": "2026-04-28",
        "expiry": "2026-04-28",
        "selected_strike": 360.0,
        "strike": 360.0,
        "live_side_balance_issue": True,
        "live_side_balance_class": "ONE_SIDED",
        "pair_state_gate_reason": "pair_truth_issue",
    }

    first = gateway._maybe_force_option_ws_refresh_on_guard_issue(row)
    second = gateway._maybe_force_option_ws_refresh_on_guard_issue(row)

    assert first is True
    assert second is False
    assert calls == []
    assert gateway._option_ws_refresh_requested is True
    assert gateway._option_ws_refresh_force is True
    assert str(gateway._option_ws_refresh_last_reason).startswith("guard_issue:")
    assert gateway.state["learning"]["option_ws_guard_force_bundle_ready_count"] >= 1


def test_force_option_ws_refresh_runs_only_when_selection_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))
    gateway._dhan_ws_feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={
            "NIFTY|CE|2026-03-17|23150": {"exchange_segment": "NSE_FNO", "security_id": "11"},
            "NIFTY|PE|2026-03-17|23150": {"exchange_segment": "NSE_FNO", "security_id": "12"},
        },
    )

    changed = gateway._maybe_force_option_ws_refresh_on_selection_change(
        {
            "selected_contract_key": "NIFTY|PE|2026-03-17|23150",
            "selected_side": "PE",
        },
        {
            "selected_contract_key": "NIFTY|CE|2026-03-17|23150",
            "selected_side": "CE",
        },
    )
    unchanged = gateway._maybe_force_option_ws_refresh_on_selection_change(
        {
            "selected_contract_key": "NIFTY|CE|2026-03-17|23150",
            "selected_side": "CE",
        },
        {
            "selected_contract_key": "NIFTY|CE|2026-03-17|23150",
            "selected_side": "CE",
        },
    )

    assert changed is False
    assert unchanged is False
    assert calls == []
    assert gateway._option_ws_refresh_requested is False
    assert gateway._option_ws_refresh_force is False
    assert gateway.state["learning"]["option_ws_selection_skip_bundle_ready_count"] >= 1


def test_force_option_ws_refresh_runs_for_new_bundle_when_not_already_subscribed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))

    changed = gateway._maybe_force_option_ws_refresh_on_selection_change(
        {
            "selected_contract_key": "NIFTY|PE|2026-03-17|23150",
            "selected_side": "PE",
        },
        {
            "symbol": "NIFTY",
            "selected_contract_key": "NIFTY|CE|2026-03-17|23200",
            "selected_side": "CE",
        },
    )

    assert changed is True
    assert calls == []
    assert gateway._option_ws_refresh_requested is True
    assert gateway._option_ws_refresh_force is True
    assert str(gateway._option_ws_refresh_last_reason).startswith("selection_change:")


def test_queued_option_ws_refresh_runs_in_background_without_sync_main_thread_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))

    async def _run() -> None:
        queued = gateway._queue_option_ws_refresh(force=True, reason="test")
        assert queued is True
        task = gateway._option_ws_refresh_task
        assert task is not None
        await task

    asyncio.run(_run())

    assert calls == ["dhan:True", "upstox:True"]
    assert gateway._option_ws_refresh_task is None
    assert gateway._option_ws_refresh_requested is False
    assert gateway._option_ws_refresh_force is False


def test_preopen_ws_bootstrap_runs_in_background_without_unfreezing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "PREOPEN")
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.append(f"dhan:{force}"))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.append(f"upstox:{force}"))

    async def _run() -> None:
        queued = gateway._queue_preopen_ws_bootstrap(force=True, reason="startup_preopen")
        assert queued is True
        task = gateway._preopen_ws_bootstrap_task
        assert task is not None
        await task

    asyncio.run(_run())

    assert calls == ["dhan:True", "upstox:True"]
    assert gateway._preopen_ws_bootstrap_task is None
    assert gateway._preopen_ws_bootstrap_requested is False
    assert gateway._preopen_ws_bootstrap_force is False


def test_preopen_ws_bootstrap_throttles_loop_requeue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "PREOPEN")
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)

    async def _run_active_task_check() -> None:
        task = asyncio.create_task(asyncio.sleep(10))
        gateway._preopen_ws_bootstrap_task = task
        queued = gateway._queue_preopen_ws_bootstrap(force=False, reason="preopen_step")
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        gateway._preopen_ws_bootstrap_task = None
        assert queued is False
        assert gateway._preopen_ws_bootstrap_requested is False

    asyncio.run(_run_active_task_check())

    gateway._preopen_ws_bootstrap_last_started_ts = time.time()
    queued_recent = gateway._queue_preopen_ws_bootstrap(force=False, reason="preopen_step")
    assert queued_recent is False
    assert gateway._preopen_ws_bootstrap_requested is False


def test_preopen_step_requests_ws_bootstrap_while_keeps_prediction_loop_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "bias": "PE",
            "confidence": 41.8,
            "close_snapshot_bootstrapped": True,
        }
    }
    queue_calls: list[tuple[bool, str]] = []

    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "PREOPEN")
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_sync_config_from_shared_token_cache", lambda force=False: False)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_write_live_health_snapshot", lambda **kwargs: None)
    monkeypatch.setattr(gateway, "_maybe_schedule_live_meta_refresh", lambda now_ts=None: None)
    monkeypatch.setattr(gateway, "_bootstrap_market_from_close_snapshot", lambda: None)
    monkeypatch.setattr(gateway, "_persist_market_close_snapshot", lambda **kwargs: None)
    monkeypatch.setattr(
        gateway,
        "_queue_preopen_ws_bootstrap",
        lambda force=False, reason="": queue_calls.append((bool(force), str(reason))) or True,
    )

    before = dict(gateway.state["market"]["NIFTY"])
    asyncio.run(gateway.step())

    assert gateway.state["market"]["NIFTY"] == before
    assert queue_calls == [(False, "preopen_step")]
    assert gateway.state["learning"]["prediction_loop_mode"] == "DISABLED"
    assert gateway.state["learning"]["prediction_last_skip_reason"] == "preopen_review_runtime"
    assert gateway.state["learning"]["off_market_state_frozen"] is False


def test_guard_seed_option_meta_queues_refresh_without_sync_ws_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    queue_calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)
    monkeypatch.setattr(
        gateway,
        "_dhan_ws_refresh",
        lambda force=False: pytest.fail("_dhan_ws_refresh should not run on guard-seed sync path"),
    )
    monkeypatch.setattr(
        gateway,
        "_queue_option_ws_refresh",
        lambda force=False, reason="": queue_calls.append(str(reason)) or True,
    )
    gateway._dhan_ws_feed = None

    meta = gateway._maybe_cache_option_quote_meta_from_ws(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22850.0,
        },
        max_age_sec=8.0,
    )

    assert meta == {}
    assert any(str(reason).startswith("guard_seed_meta:") for reason in queue_calls)


def test_option_flow_metrics_queue_refresh_without_sync_ws_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    queue_calls: list[str] = []

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)
    monkeypatch.setattr(
        gateway,
        "_dhan_ws_refresh",
        lambda force=False: pytest.fail("_dhan_ws_refresh should not run on option-flow sync path"),
    )
    monkeypatch.setattr(
        gateway,
        "_queue_option_ws_refresh",
        lambda force=False, reason="": queue_calls.append(str(reason)) or True,
    )
    gateway._dhan_ws_feed = None

    row = {
        "symbol": "NIFTY",
        "contract_source": "DB_FALLBACK",
    }

    gateway._apply_option_flow_metrics_to_row(
        "NIFTY",
        row,
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22850.0,
        },
        "NIFTY|CE|2026-03-30|22850",
    )

    assert any(str(reason).startswith("option_meta:") or str(reason).startswith("option_flow_meta:") for reason in queue_calls)


def test_dhan_ws_refresh_force_requests_resubscribe_even_when_subscription_set_is_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan"]["underlying_security_ids"] = {"NIFTY": "IDX_I:13"}
    gateway.state["config"]["dhan"]["websocket_option_quotes_enabled"] = False

    class _Feed:
        def __init__(self) -> None:
            self.resubscribe_calls = 0

        def update_credentials(self, **kwargs) -> None:
            pass

        def update_enforce_full_mode(self, enforce_full_mode: bool) -> None:
            pass

        def update_mode(self, mode: str) -> None:
            pass

        def update_max_age(self, max_age_sec: float) -> None:
            pass

        def update_instruments(self, lookup_to_instrument: dict) -> None:
            pass

        def request_resubscribe(self) -> None:
            self.resubscribe_calls += 1

    feed = _Feed()
    gateway._dhan_ws_feed = feed
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(gateway, "_dhan_ws_target_symbols", lambda: ["NIFTY"])

    gateway._dhan_ws_refresh(force=True)

    assert feed.resubscribe_calls == 1


def test_upstox_ws_refresh_force_requests_resubscribe_even_when_subscription_set_is_same(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["upstox"]["underlying_instruments"] = {"NIFTY": "NSE_INDEX|Nifty 50"}
    gateway.state["config"]["upstox"]["websocket_option_quotes_enabled"] = False

    class _Feed:
        def __init__(self) -> None:
            self.resubscribe_calls = 0

        def update_credentials(self, **kwargs) -> None:
            pass

        def update_enforce_full_mode(self, enforce_full_mode: bool) -> None:
            pass

        def update_mode(self, mode: str) -> None:
            pass

        def update_max_age(self, max_age_sec: float) -> None:
            pass

        def update_instruments(self, symbol_to_instrument: dict) -> None:
            pass

        def request_resubscribe(self) -> None:
            self.resubscribe_calls += 1

    feed = _Feed()
    gateway._upstox_ws_feed = feed
    monkeypatch.setattr(gateway, "_upstox_creds", lambda: ("api", "token"))
    monkeypatch.setattr(gateway, "_upstox_ws_target_symbols", lambda: ["NIFTY"])

    gateway._upstox_ws_refresh(force=True)

    assert feed.resubscribe_calls == 1


def test_upstox_ws_refresh_enforces_full_mode_even_when_ltpc_is_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["upstox"]["underlying_instruments"] = {"NIFTY": "NSE_INDEX|Nifty 50"}
    gateway.state["config"]["upstox"]["websocket_mode"] = "ltpc"
    gateway.state["config"]["upstox"]["websocket_enforce_full_mode"] = True
    gateway.state["config"]["upstox"]["websocket_option_quotes_enabled"] = True
    gateway.state["config"]["upstox"]["websocket_auto_promote_option_quotes"] = True

    class _Feed:
        def __init__(self) -> None:
            self.modes: list[str] = []

        def update_credentials(self, **kwargs) -> None:
            pass

        def update_enforce_full_mode(self, enforce_full_mode: bool) -> None:
            pass

        def update_mode(self, mode: str) -> None:
            self.modes.append(str(mode))

        def update_max_age(self, max_age_sec: float) -> None:
            pass

        def update_instruments(self, symbol_to_instrument: dict) -> None:
            pass

        def request_resubscribe(self) -> None:
            pass

    feed = _Feed()
    gateway._upstox_ws_feed = feed
    monkeypatch.setattr(gateway, "_upstox_creds", lambda: ("api", "token"))
    monkeypatch.setattr(gateway, "_upstox_ws_target_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(
        gateway,
        "_upstox_ws_option_subscription_map",
        lambda max_contracts: {"NSE_FO|OPT": "NSE_FO|OPT"},
    )

    gateway._upstox_ws_refresh(force=False)

    assert feed.modes[-1] == "full"
    assert gateway.state["learning"]["upstox_ws_mode"] == "full"
    assert gateway.state["learning"]["upstox_ws_requested_mode"] == "ltpc"
    assert gateway.state["learning"]["upstox_ws_enforce_full_mode"] is True


def test_upstox_ws_refresh_records_relevance_metrics_without_stale_cache_fill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["upstox"]["underlying_instruments"] = {"NIFTY": "NSE_INDEX|Nifty 50"}
    gateway.state["config"]["upstox"]["websocket_option_quotes_enabled"] = True
    gateway.state["config"]["upstox"]["websocket_option_max_contracts"] = 4
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "selected_contract_key": "NIFTY|CE|2026-03-30|23150",
            "expiry": "2026-03-30",
            "strike": 23150.0,
        }
    }

    class _Feed:
        def __init__(self) -> None:
            self.symbols: dict[str, str] = {}

        def update_credentials(self, **kwargs) -> None:
            pass

        def update_enforce_full_mode(self, enforce_full_mode: bool) -> None:
            pass

        def update_mode(self, mode: str) -> None:
            pass

        def update_max_age(self, max_age_sec: float) -> None:
            pass

        def update_instruments(self, symbol_to_instrument: dict) -> None:
            self.symbols = dict(symbol_to_instrument)

        def request_resubscribe(self) -> None:
            pass

        def snapshot(self) -> dict:
            return {
                "enabled": True,
                "connected": True,
                "symbols_subscribed": sorted(self.symbols.keys()),
                "instruments_subscribed": sorted(self.symbols.values()),
                "latest_prices": {},
            }

        def has_symbol(self, symbol: str) -> bool:
            return str(symbol or "").strip().upper() in self.symbols

    feed = _Feed()
    gateway._upstox_ws_feed = feed
    monkeypatch.setattr(gateway, "_upstox_creds", lambda: ("api", "token"))
    monkeypatch.setattr(gateway, "_upstox_ws_target_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(
        gateway,
        "_upstox_option_instrument_candidates",
        lambda signal_like: [f"NSE_FO|{signal_like['option_type']}|{int(float(signal_like['adjusted_strike']))}"],
    )

    gateway._upstox_ws_refresh(force=False)
    health = gateway._upstox_ws_health()

    assert gateway.state["learning"]["upstox_ws_option_subscribed_count"] == 2
    assert gateway.state["learning"]["upstox_ws_stale_cache_fill_count"] == 0
    assert health["option_subscribed_count"] == 2
    assert health["stale_cache_fill_count"] == 0


def test_live_side_balance_prefers_fresher_selected_base_contract_over_stale_side_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    now = datetime.now()
    row = {
        "bias": "PE",
        "expiry": "2026-03-17",
        "strike": 23150.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": now.isoformat(),
        "contract_ltp": 71.75,
        "pe_contract_source_live": "DHAN_WS_LIVE",
        "pe_contract_updated_at_live": (now - timedelta(seconds=180)).isoformat(),
        "pe_contract_ltp_live": 69.5,
    }

    snap = gateway._live_side_balance_snapshot(
        "NIFTY",
        row=row,
        signal={
            "option_type": "PE",
            "selected_expiry": "2026-03-17",
            "adjusted_strike": 23150.0,
        },
    )

    assert snap["pe_fresh"] is True
    assert "pe_live_missing_or_stale" not in list(snap.get("reasons") or [])


def test_dhan_feed_prunes_removed_lookup_quotes_from_snapshot() -> None:
    feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={"NIFTY": {"exchange_segment": "IDX_I", "security_id": "13"}},
    )
    now_ts = datetime.now().timestamp()
    feed._latest = {
        "NIFTY": (23000.0, now_ts, "DHAN_WS_LIVE"),
        "NIFTY|PE|2026-03-17|23150": (71.75, now_ts - 300.0, "DHAN_WS_LIVE"),
    }
    feed._latest_quote = {
        "NIFTY": {"price": 23000.0, "ts": now_ts, "source": "DHAN_WS_LIVE"},
        "NIFTY|PE|2026-03-17|23150": {"price": 71.75, "ts": now_ts - 300.0, "source": "DHAN_WS_LIVE"},
    }

    feed.update_instruments({"NIFTY": {"exchange_segment": "IDX_I", "security_id": "13"}})
    snap = feed.snapshot()

    assert list((snap.get("latest_prices") or {}).keys()) == ["NIFTY"]
    assert "NIFTY|PE|2026-03-17|23150" not in feed._latest
    assert "NIFTY|PE|2026-03-17|23150" not in feed._latest_quote


def test_dhan_feed_idle_reconnect_waits_for_first_message() -> None:
    assert (
        DhanWebsocketFeed._should_reconnect_for_idle(
            now_ts=120.0,
            connected_at_ts=0.0,
            last_msg_ts=0.0,
            stale_reconnect_sec=20.0,
        )
        is False
    )
    assert (
        DhanWebsocketFeed._should_reconnect_for_idle(
            now_ts=120.0,
            connected_at_ts=10.0,
            last_msg_ts=0.0,
            stale_reconnect_sec=20.0,
        )
        is False
    )
    assert (
        DhanWebsocketFeed._should_reconnect_for_idle(
            now_ts=120.0,
            connected_at_ts=10.0,
            last_msg_ts=80.0,
            stale_reconnect_sec=20.0,
        )
        is True
    )


def test_dhan_feed_connect_retry_delay_slows_down_on_429() -> None:
    delay = DhanWebsocketFeed._connect_retry_delay_sec(
        "DHAN_WS_CONNECT_ERR:InvalidStatus:server rejected WebSocket connection: HTTP 429",
        3.0,
    )

    assert delay >= 45.0
    assert DhanWebsocketFeed._connect_retry_delay_sec("other", 3.0) == pytest.approx(3.0)


def test_dhan_feed_accepts_bse_fno_instrument_lookup() -> None:
    feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={},
    )

    feed.update_instruments(
        {
            "SENSEX|CE|2026-04-02|72000": {
                "exchange_segment": "BSE_FNO",
                "security_id": "1101138",
            }
        }
    )

    assert feed.has_lookup("SENSEX|CE|2026-04-02|72000") is True
    snap = feed.snapshot()
    assert snap["instruments_subscribed"] == ["BSE_FNO:1101138"]


def test_dhan_feed_full_mode_subscriptions_keep_idx_i_on_quote_packets() -> None:
    feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={
            "NIFTY": {"exchange_segment": "IDX_I", "security_id": "13"},
            "BANKNIFTY|CE|2026-04-28|55100": {
                "exchange_segment": "NSE_FNO",
                "security_id": "87723",
            },
        },
        mode="full",
        enforce_full_mode=True,
    )

    packets = [json.loads(payload) for payload in feed._subscription_packets()]

    assert {int(packet["RequestCode"]) for packet in packets} == {17, 21}
    idx_packet = next(packet for packet in packets if int(packet["RequestCode"]) == 17)
    full_packet = next(packet for packet in packets if int(packet["RequestCode"]) == 21)
    assert idx_packet["InstrumentList"] == [{"ExchangeSegment": "IDX_I", "SecurityId": "13"}]
    assert full_packet["InstrumentList"] == [{"ExchangeSegment": "NSE_FNO", "SecurityId": "87723"}]


def test_live_gateway_defaults_include_sensex_in_primary_websocket_symbol_sets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    assert "SENSEX" in list((gateway.state.get("config", {}).get("dhan", {}) or {}).get("websocket_symbols", []))
    assert "SENSEX" in list((gateway.state.get("config", {}).get("upstox", {}) or {}).get("websocket_symbols", []))


def test_dhan_feed_get_quote_maps_total_buy_sell_qty_to_tbq_tsq() -> None:
    feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={"BANKNIFTY|CE|2026-03-30|50800": {"exchange_segment": "NSE_FNO", "security_id": "12345"}},
    )
    feed._latest_quote["BANKNIFTY|CE|2026-03-30|50800"] = {
        "price": 254.85,
        "ts": datetime.now().timestamp(),
        "source": "DHAN_WS_LIVE",
        "total_buy_qty": 1800,
        "total_sell_qty": 2100,
        "volume": 9500,
        "oi": 405660,
    }

    quote, src, age = feed.get_quote("BANKNIFTY|CE|2026-03-30|50800", max_age_sec=30.0)

    assert quote is not None
    assert src == "DHAN_WS_LIVE"
    assert age is not None
    assert quote["tbq"] == pytest.approx(1800.0)
    assert quote["tsq"] == pytest.approx(2100.0)
    assert quote["oi"] == pytest.approx(405660.0)


def test_dhan_feed_full_packet_extracts_top_book_depth() -> None:
    raw = bytearray(162)
    raw[0] = 8
    struct.pack_into("<I", raw, 4, 12345)
    struct.pack_into("<f", raw, 8, 254.85)
    struct.pack_into("<H", raw, 12, 35)
    struct.pack_into("<i", raw, 14, 1_717_076_800)
    struct.pack_into("<f", raw, 18, 253.40)
    struct.pack_into("<I", raw, 22, 95_500)
    struct.pack_into("<I", raw, 26, 2_100)
    struct.pack_into("<I", raw, 30, 1_800)
    struct.pack_into("<I", raw, 34, 405_660)
    struct.pack_into("<I", raw, 38, 406_000)
    struct.pack_into("<I", raw, 42, 404_200)
    struct.pack_into("<f", raw, 46, 248.0)
    struct.pack_into("<f", raw, 50, 249.5)
    struct.pack_into("<f", raw, 54, 257.1)
    struct.pack_into("<f", raw, 58, 244.8)
    struct.pack_into("<I", raw, 62, 120)
    struct.pack_into("<I", raw, 66, 145)
    struct.pack_into("<H", raw, 70, 3)
    struct.pack_into("<H", raw, 72, 4)
    struct.pack_into("<f", raw, 74, 254.75)
    struct.pack_into("<f", raw, 78, 255.10)

    security_id, parsed = DhanWebsocketFeed._parse_binary(bytes(raw))

    assert security_id == "12345"
    assert parsed["price"] == pytest.approx(254.85)
    assert parsed["bid"] == pytest.approx(254.75)
    assert parsed["ask"] == pytest.approx(255.10)
    assert parsed["bid_qty"] == 120
    assert parsed["ask_qty"] == 145


def test_dhan_feed_market_depth_packet_code_3_extracts_top_book_depth() -> None:
    raw = bytearray(112)
    raw[0] = 3
    struct.pack_into("<I", raw, 4, 12345)
    struct.pack_into("<f", raw, 8, 254.85)
    struct.pack_into("<I", raw, 12, 120)
    struct.pack_into("<I", raw, 16, 145)
    struct.pack_into("<H", raw, 20, 3)
    struct.pack_into("<H", raw, 22, 4)
    struct.pack_into("<f", raw, 24, 254.75)
    struct.pack_into("<f", raw, 28, 255.10)

    security_id, parsed = DhanWebsocketFeed._parse_binary(bytes(raw))

    assert security_id == "12345"
    assert parsed["price"] == pytest.approx(254.85)
    assert parsed["bid"] == pytest.approx(254.75)
    assert parsed["ask"] == pytest.approx(255.10)
    assert parsed["bid_qty"] == 120
    assert parsed["ask_qty"] == 145


def test_dhan_feed_get_quote_exposes_top_book_depth_fields() -> None:
    feed = DhanWebsocketFeed(
        client_id="cid",
        access_token="token",
        lookup_to_instrument={"BANKNIFTY|CE|2026-03-30|50800": {"exchange_segment": "NSE_FNO", "security_id": "12345"}},
    )

    updates = feed._apply_fields(
        "12345",
        {
            "price": 254.85,
            "bid": 254.75,
            "ask": 255.10,
            "bid_qty": 120,
            "ask_qty": 145,
            "total_buy_qty": 1800,
            "total_sell_qty": 2100,
            "volume": 9500,
            "oi": 405660,
        },
        "DHAN_WS_LIVE",
    )

    quote, src, age = feed.get_quote("BANKNIFTY|CE|2026-03-30|50800", max_age_sec=30.0)

    assert updates == 1
    assert quote is not None
    assert src == "DHAN_WS_LIVE"
    assert age is not None
    assert quote["bid"] == pytest.approx(254.75)
    assert quote["ask"] == pytest.approx(255.10)
    assert quote["bid_qty"] == 120
    assert quote["ask_qty"] == 145
    assert quote["tbq"] == pytest.approx(1800.0)
    assert quote["tsq"] == pytest.approx(2100.0)


def test_option_quote_meta_prefers_dhan_when_ws_has_buyer_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway._option_quote_meta_cache.clear()
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_queue_option_ws_refresh_if_stale", lambda reason="": None)
    monkeypatch.setattr(gateway, "_upstox_option_instrument_candidates", lambda signal_like: ["NSE_FO|123"])

    class _DhanFeed:
        def get_quote(self, lookup_key: str, *, max_age_sec=None):
            return (
                {
                    "price": 254.85,
                    "volume": 9500.0,
                    "oi": 405660.0,
                    "bid": 254.75,
                    "ask": 255.10,
                    "bid_qty": 120,
                    "ask_qty": 145,
                    "tbq": 1800.0,
                    "tsq": 2100.0,
                },
                "DHAN_WS_LIVE",
                0.2,
            )

    class _UpstoxFeed:
        def get_quote(self, symbol: str, *, max_age_sec=None):
            return (
                {
                    "price": 254.90,
                    "volume": 9800.0,
                    "oi": 405660.0,
                    "bid": 254.70,
                    "ask": 255.15,
                    "bid_qty": 220,
                    "ask_qty": 245,
                    "tbq": 4200.0,
                    "tsq": 3900.0,
                    "iv": 16.4,
                    "delta": 0.41,
                    "theta": -2.3,
                },
                "UPSTOX_WS_LIVE",
                0.1,
            )

    gateway._dhan_ws_feed = _DhanFeed()
    gateway._upstox_ws_feed = _UpstoxFeed()

    signal_like = {
        "symbol": "BANKNIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 50800.0,
    }

    meta = gateway._maybe_cache_option_quote_meta_from_ws(signal_like, max_age_sec=5.0)

    assert meta["source"] == "DHAN_WS_LIVE"
    assert meta["bid"] == pytest.approx(254.75)
    assert meta["ask"] == pytest.approx(255.10)
    assert meta["tbq"] == pytest.approx(1800.0)
    assert meta["tsq"] == pytest.approx(2100.0)


def test_option_quote_meta_prefers_upstox_when_dhan_only_has_partial_ltp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway._option_quote_meta_cache.clear()
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_queue_option_ws_refresh_if_stale", lambda reason="": None)
    monkeypatch.setattr(gateway, "_upstox_option_instrument_candidates", lambda signal_like: ["NSE_FO|123"])

    class _DhanFeed:
        def get_quote(self, lookup_key: str, *, max_age_sec=None):
            return (
                {
                    "price": 254.85,
                    "volume": 9500.0,
                    "oi": 405660.0,
                    "tbq": 1800.0,
                    "tsq": 2100.0,
                },
                "DHAN_WS_LIVE",
                0.2,
            )

    class _UpstoxFeed:
        def get_quote(self, symbol: str, *, max_age_sec=None):
            return (
                {
                    "price": 254.90,
                    "volume": 9800.0,
                    "oi": 405660.0,
                    "bid": 254.75,
                    "ask": 255.10,
                    "bid_qty": 120,
                    "ask_qty": 145,
                    "tbq": 4200.0,
                    "tsq": 3900.0,
                    "iv": 16.4,
                    "delta": 0.41,
                    "theta": -2.3,
                },
                "UPSTOX_WS_LIVE",
                0.1,
            )

    gateway._dhan_ws_feed = _DhanFeed()
    gateway._upstox_ws_feed = _UpstoxFeed()

    signal_like = {
        "symbol": "BANKNIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 50800.0,
    }

    meta = gateway._maybe_cache_option_quote_meta_from_ws(signal_like, max_age_sec=5.0)

    assert meta["source"] == "UPSTOX_WS_LIVE"
    assert meta["bid"] == pytest.approx(254.75)
    assert meta["ask"] == pytest.approx(255.10)
    assert meta["tbq"] == pytest.approx(4200.0)
    assert meta["tsq"] == pytest.approx(3900.0)
    assert meta["iv"] == pytest.approx(16.4)
    assert meta["delta"] == pytest.approx(0.41)
    assert meta["theta"] == pytest.approx(-2.3)


def test_upstox_feed_prunes_removed_symbols_from_snapshot() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="api",
        access_token="token",
        symbol_to_instrument={"NIFTY": "NSE_INDEX|Nifty 50"},
    )
    now_ts = datetime.now().timestamp()
    feed._latest = {
        "NIFTY": (23000.0, now_ts, "UPSTOX_WS_LIVE"),
        "NSE_FO|108830": (71.75, now_ts - 300.0, "UPSTOX_WS_LIVE"),
    }
    feed._latest_quote = {
        "NIFTY": {"price": 23000.0, "ts": now_ts, "source": "UPSTOX_WS_LIVE"},
        "NSE_FO|108830": {"price": 71.75, "ts": now_ts - 300.0, "source": "UPSTOX_WS_LIVE"},
    }

    feed.update_instruments({"NIFTY": "NSE_INDEX|Nifty 50"})
    snap = feed.snapshot()

    assert list((snap.get("latest_prices") or {}).keys()) == ["NIFTY"]
    assert "NSE_FO|108830" not in feed._latest
    assert "NSE_FO|108830" not in feed._latest_quote


def test_upstox_feed_has_symbol_reports_current_subscription_membership() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="api",
        access_token="token",
        symbol_to_instrument={"NIFTY": "NSE_INDEX|Nifty 50", "NSE_FO|OPT": "NSE_FO|OPT"},
    )

    assert feed.has_symbol("NIFTY") is True
    assert feed.has_symbol("NSE_FO|OPT") is True
    assert feed.has_symbol("BANKNIFTY") is False


def test_option_quote_meta_uses_dhan_option_chain_when_ws_only_has_ltp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)

    class _DhanFeed:
        def get_quote(self, lookup_key: str, *, max_age_sec=None):
            return (
                {
                    "price": 68.6,
                    "volume": 245550.0,
                },
                "DHAN_WS_LIVE",
                0.1,
            )

    gateway._dhan_ws_feed = _DhanFeed()
    monkeypatch.setattr(
        live_gateway_module,
        "fetch_dhan_option_chain_contract_quote",
        lambda **kwargs: (
            {
                "price": 68.6,
                "volume": 245550.0,
                "oi": 180450.0,
                "iv": 13.25,
                "bid": 68.45,
                "ask": 68.8,
                "bid_qty": 1200,
                "ask_qty": 975,
                "delta": 0.44,
                "theta": -2.18,
                "gamma": 0.0014,
                "vega": 8.45,
            },
            "",
        ),
    )

    signal_like = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 22450.0,
    }

    meta = gateway._maybe_cache_option_quote_meta_from_ws(signal_like, max_age_sec=5.0)

    assert meta["source"] == "DHAN_CHAIN_LIVE"
    assert meta["bid"] == pytest.approx(68.45)
    assert meta["ask"] == pytest.approx(68.8)
    assert meta["bid_qty"] == 1200
    assert meta["ask_qty"] == 975
    assert meta["iv"] == pytest.approx(13.25)
    assert meta["delta"] == pytest.approx(0.44)
    assert meta["theta"] == pytest.approx(-2.18)


def test_dhan_option_chain_meta_reuses_recent_cached_buyer_context_without_refetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    signal_like = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 22450.0,
    }
    contract_key = gateway._contract_key(signal_like)
    gateway._option_quote_meta_cache[contract_key] = {
        "source": "DHAN_CHAIN_LIVE",
        "ts": time.time(),
        "price": 68.6,
        "bid": 68.45,
        "ask": 68.8,
        "bid_qty": 1200,
        "ask_qty": 975,
        "iv": 13.25,
        "delta": 0.44,
    }

    calls = {"count": 0}

    def _fake_fetch(**kwargs):
        calls["count"] += 1
        return {}, "SHOULD_NOT_FETCH"

    monkeypatch.setattr(live_gateway_module, "fetch_dhan_option_chain_contract_quote", _fake_fetch)

    meta = gateway._maybe_cache_dhan_option_chain_quote_meta(
        signal_like,
        contract_key=contract_key,
        max_age_sec=5.0,
    )

    assert calls["count"] == 0
    assert meta["source"] == "DHAN_CHAIN_LIVE"
    assert meta["bid"] == pytest.approx(68.45)
    assert meta["ask"] == pytest.approx(68.8)


def test_dhan_option_chain_meta_sets_cooldown_after_timeout_and_skips_immediate_refetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    current = {"ts": 1_000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["ts"])

    signal_like = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 22450.0,
    }
    contract_key = gateway._contract_key(signal_like)
    calls = {"count": 0}

    def _fake_fetch(**kwargs):
        calls["count"] += 1
        return None, "HTTPSConnectionPool(host='api.dhan.co', port=443): Read timed out."

    monkeypatch.setattr(live_gateway_module, "fetch_dhan_option_chain_contract_quote", _fake_fetch)

    meta1 = gateway._maybe_cache_dhan_option_chain_quote_meta(
        signal_like,
        contract_key=contract_key,
        max_age_sec=5.0,
    )
    meta2 = gateway._maybe_cache_dhan_option_chain_quote_meta(
        signal_like,
        contract_key=contract_key,
        max_age_sec=5.0,
    )

    assert meta1 == {}
    assert meta2 == {}
    assert calls["count"] == 1
    assert gateway._dhan_option_chain_fail_until[contract_key] == pytest.approx(1_035.0)

    current["ts"] += 36.0
    gateway._maybe_cache_dhan_option_chain_quote_meta(
        signal_like,
        contract_key=contract_key,
        max_age_sec=5.0,
    )

    assert calls["count"] == 2


def test_dhan_option_chain_meta_respects_global_min_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    gateway.state["config"]["dhan_option_chain_min_interval_sec"] = 3.2
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    current = {"ts": 1_000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["ts"])
    calls: list[str] = []

    def _fake_fetch(**kwargs):
        calls.append(f"{kwargs.get('symbol')}|{kwargs.get('option_type')}|{kwargs.get('strike')}")
        return (
            {
                "price": 68.6,
                "bid": 68.45,
                "ask": 68.8,
                "bid_qty": 1200,
                "ask_qty": 975,
                "oi": 245550.0,
                "iv": 16.4,
                "theta": -2.3,
            },
            "",
        )

    monkeypatch.setattr(live_gateway_module, "fetch_dhan_option_chain_contract_quote", _fake_fetch)

    meta1 = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22500.0,
        },
        contract_key="NIFTY|CE|2026-03-30|22500",
        max_age_sec=5.0,
    )
    meta2 = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 50800.0,
        },
        contract_key="BANKNIFTY|PE|2026-03-30|50800",
        max_age_sec=5.0,
    )

    assert meta1["source"] == "DHAN_CHAIN_LIVE"
    assert meta2 == {}
    assert calls == ["NIFTY|CE|22500.0"]

    current["ts"] = 1_004.0
    meta3 = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 50800.0,
        },
        contract_key="BANKNIFTY|PE|2026-03-30|50800",
        max_age_sec=5.0,
    )

    assert meta3["source"] == "DHAN_CHAIN_LIVE"
    assert calls == ["NIFTY|CE|22500.0", "BANKNIFTY|PE|50800.0"]


def test_dhan_option_chain_meta_skips_fetch_under_serving_stress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    gateway.state["config"]["dhan_option_chain_stress_busy_count_threshold"] = 2
    gateway.state["config"]["dhan_option_chain_stress_timeout_count_threshold"] = 2
    gateway.state["config"]["dhan_option_chain_stress_prediction_timeout_threshold"] = 2
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    current = {"ts": 1_000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["ts"])
    gateway._serving_events.extend(
        [
            (998.0, "ws_live_busy:compact"),
            (999.0, "api_state_busy:compact"),
        ]
    )

    called = {"count": 0}

    def _fake_fetch(**kwargs):
        called["count"] += 1
        return ({"price": 68.6, "bid": 68.45, "ask": 68.8}, "")

    monkeypatch.setattr(live_gateway_module, "fetch_dhan_option_chain_contract_quote", _fake_fetch)

    meta = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22500.0,
        },
        contract_key="NIFTY|CE|2026-03-30|22500",
        max_age_sec=5.0,
    )

    assert meta == {}
    assert called["count"] == 0
    assert gateway._dhan_option_chain_next_allowed_at == pytest.approx(1_020.0)


def test_dhan_option_chain_meta_rate_limit_sets_global_cooldown_without_429_error_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    current = {"ts": 1_000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["ts"])
    monkeypatch.setattr(
        live_gateway_module,
        "fetch_dhan_option_chain_contract_quote",
        lambda **kwargs: (None, "HTTP 429"),
    )

    meta = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22500.0,
        },
        contract_key="NIFTY|CE|2026-03-30|22500",
        max_age_sec=5.0,
    )

    assert meta == {}
    assert not any("dhan_option_chain_meta:HTTP 429" in msg for msg in gateway.state["errors"])
    assert gateway._provider_fail_until["dhan"] == pytest.approx(1_025.0)
    assert gateway._dhan_option_chain_fail_until["NIFTY|CE|2026-03-30|22500"] == pytest.approx(1_025.0)


def test_dhan_option_chain_meta_server_error_sets_global_transport_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))

    current = {"ts": 1_000.0}
    monkeypatch.setattr(live_gateway_module.time, "time", lambda: current["ts"])
    monkeypatch.setattr(
        live_gateway_module,
        "fetch_dhan_option_chain_contract_quote",
        lambda **kwargs: (None, "HTTP 502"),
    )

    meta = gateway._maybe_cache_dhan_option_chain_quote_meta(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 50800.0,
        },
        contract_key="BANKNIFTY|PE|2026-03-30|50800",
        max_age_sec=5.0,
    )

    assert meta == {}
    assert gateway._provider_fail_until["dhan"] == pytest.approx(1_035.0)
    assert gateway._dhan_option_chain_fail_until["BANKNIFTY|PE|2026-03-30|50800"] == pytest.approx(1_035.0)
    assert any("dhan_option_chain_meta:HTTP 502" in msg for msg in gateway.state["errors"])


def test_compact_error_tail_skips_dead_pid_duckdb_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["learning"] = {}
    monkeypatch.setattr(gateway, "_pid_is_alive", lambda pid: False)

    out = gateway._compact_error_tail(
        [
            "append_live_snapshot_duckdb:lock wait from PID 12345",
            "step_prediction_symbol:NIFTY:Timeout(10.0s)",
        ]
    )

    assert out == ["step_prediction_symbol:NIFTY:Timeout(10.0s)"]


def test_api_state_offloads_snapshot_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, object] = {}

    def _snapshot(*, compact: bool = False):
        called["compact"] = compact
        return {"compact": compact}

    class _FakeLoop:
        async def run_in_executor(self, executor, fn):
            called["executor"] = executor
            called["fn"] = fn
            return fn()

    fake_executor = object()
    monkeypatch.setattr(
        live_gateway_module,
        "gateway",
        SimpleNamespace(
            snapshot=_snapshot,
            _ensure_api_executor=lambda: fake_executor,
            _snapshot_build_state={},
            _api_state_failsafe_payload=lambda **kwargs: {"failsafe": True},
            state={"config": {}, "errors": deque(maxlen=10)},
        ),
    )
    monkeypatch.setattr(live_gateway_module.asyncio, "get_running_loop", lambda: _FakeLoop())

    out = asyncio.run(live_gateway_module.api_state(compact=True))

    assert called["compact"] is True
    assert called["executor"] is fake_executor
    assert out == {"compact": True}


def test_pred_executor_recycle_is_deferred_until_next_ensure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["config"] = {"prediction_parallel_workers": 2}
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(
        gateway,
        "_effective_runtime_tuning",
        lambda cfg: {"prediction_parallel_workers": 2, "mode": "normal"},
    )

    class _FakeExecutor:
        def __init__(self) -> None:
            self.shutdown_calls: list[tuple[bool, bool]] = []

        def shutdown(self, wait: bool = False, cancel_futures: bool = True) -> None:
            self.shutdown_calls.append((bool(wait), bool(cancel_futures)))

    old_executor = _FakeExecutor()
    gateway._pred_executor = old_executor
    gateway._pred_executor_workers = 2

    gateway._defer_pred_executor_recycle(reason="config_reload")

    assert old_executor.shutdown_calls == []
    assert gateway.state["learning"]["pred_executor_recycle_pending"] is True
    assert gateway.state["learning"]["pred_executor_recycle_reason"] == "config_reload"

    new_executor = gateway._ensure_pred_executor()

    assert old_executor.shutdown_calls == [(False, True)]
    assert new_executor is gateway._pred_executor
    assert new_executor is not old_executor
    assert gateway.state["learning"]["pred_executor_recycle_pending"] is False
    assert gateway.state["learning"]["pred_executor_last_recycle_reason"] == "config_reload"
    with contextlib.suppress(Exception):
        new_executor.shutdown(wait=False, cancel_futures=True)


def test_ws_live_offloads_snapshot_to_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, object] = {}

    def _snapshot(*, compact: bool = False):
        called["compact"] = compact
        return {"tick": 1}

    class _FakeLoop:
        async def run_in_executor(self, executor, fn):
            called["executor"] = executor
            called["fn"] = fn
            return fn()

    async def _fake_sleep(_sec: float) -> None:
        raise asyncio.CancelledError

    class _FakeWs:
        def __init__(self) -> None:
            self.headers = {}
            self.accepted = False
            self.payloads: list[dict] = []

        async def accept(self) -> None:
            self.accepted = True

        async def send_json(self, payload: dict) -> None:
            self.payloads.append(dict(payload))

    monkeypatch.setattr(live_gateway_module, "_live_panel_auth_enabled", lambda: False)
    monkeypatch.setattr(
        live_gateway_module,
        "gateway",
        SimpleNamespace(
            snapshot=_snapshot,
            _ensure_api_executor=lambda: "api-executor",
            _snapshot_build_state={},
            _api_state_failsafe_payload=lambda **kwargs: {"failsafe": True},
            state={"config": {}, "errors": deque(maxlen=10)},
            _effective_runtime_tuning=lambda cfg: {"ws_push_interval_sec": 0.1},
        ),
    )
    monkeypatch.setattr(live_gateway_module.asyncio, "get_running_loop", lambda: _FakeLoop())
    monkeypatch.setattr(live_gateway_module.asyncio, "sleep", _fake_sleep)

    ws = _FakeWs()
    asyncio.run(live_gateway_module.ws_live(ws))

    assert ws.accepted is True
    assert ws.payloads[0].get("kind") == "ws_heartbeat"
    assert ws.payloads[0].get("transport") == "ws"
    assert ws.payloads[1] == {"tick": 1}
    assert called["compact"] is True
    assert called["executor"] == "api-executor"


def test_ws_live_uses_failsafe_payload_when_stream_snapshot_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake_wait_for(_awaitable, timeout):
        raise asyncio.TimeoutError

    class _FakeLoop:
        def run_in_executor(self, executor, fn):
            return object()

    async def _fake_sleep(_sec: float) -> None:
        raise asyncio.CancelledError

    class _FakeWs:
        def __init__(self) -> None:
            self.headers = {}
            self.accepted = False
            self.payloads: list[dict] = []

        async def accept(self) -> None:
            self.accepted = True

        async def send_json(self, payload: dict) -> None:
            self.payloads.append(dict(payload))

    failsafe_payload = {"panel_meta": {"api_state_failsafe": True}}
    serving_events: list[str] = []
    monkeypatch.setattr(live_gateway_module, "_live_panel_auth_enabled", lambda: False)
    monkeypatch.setattr(live_gateway_module.asyncio, "get_running_loop", lambda: _FakeLoop())
    monkeypatch.setattr(live_gateway_module.asyncio, "wait_for", _fake_wait_for)
    monkeypatch.setattr(live_gateway_module.asyncio, "sleep", _fake_sleep)
    monkeypatch.setattr(
        live_gateway_module,
        "gateway",
        SimpleNamespace(
            snapshot=lambda **kwargs: {"tick": 1},
            _ensure_api_executor=lambda: "api-executor",
            _snapshot_build_state={},
            _api_state_failsafe_payload=lambda **kwargs: dict(failsafe_payload),
            _append_serving_event=lambda msg, **kwargs: serving_events.append(str(msg)),
            state={"config": {}, "errors": deque(maxlen=10)},
            _effective_runtime_tuning=lambda cfg: {"ws_push_interval_sec": 0.1},
        ),
    )

    ws = _FakeWs()
    asyncio.run(live_gateway_module.ws_live(ws))

    assert ws.accepted is True
    assert ws.payloads[0].get("kind") == "ws_heartbeat"
    assert ws.payloads[1] == failsafe_payload
    assert "ws_live_timeout:compact" in serving_events


def test_option_quote_meta_from_ws_skips_http_fetch_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway._dhan_ws_feed = None
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)
    monkeypatch.setattr(gateway, "_queue_option_ws_refresh_if_stale", lambda **kwargs: True)

    called = {"chain": 0}

    def _fail_chain(*args, **kwargs):
        called["chain"] += 1
        raise AssertionError("HTTP chain fetch should stay off the event loop")

    monkeypatch.setattr(gateway, "_maybe_cache_dhan_option_chain_quote_meta", _fail_chain)

    out = gateway._maybe_cache_option_quote_meta_from_ws(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-30",
            "adjusted_strike": 22500.0,
        },
        max_age_sec=8.0,
        allow_http_fetch=False,
    )

    assert out == {}
    assert called["chain"] == 0


def test_apply_option_flow_metrics_to_row_enriches_from_dhan_chain_when_ws_lacks_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["dhan_option_chain_selected_contract_enabled"] = True
    gateway.state["config"]["dhan_option_chain_min_interval_sec"] = 0.0
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)
    monkeypatch.setattr(gateway, "_dhan_creds", lambda: ("cid", "token", "https://api.dhan.co/v2"))
    monkeypatch.setattr(gateway, "_queue_option_ws_refresh_if_stale", lambda reason="": None)

    class _DhanFeed:
        def get_quote(self, lookup_key: str, *, max_age_sec=None):
            return (
                {
                    "price": 68.6,
                    "volume": 245550.0,
                },
                "DHAN_WS_LIVE",
                0.1,
            )

    def _fake_fetch(**kwargs):
        return (
            {
                "price": 68.6,
                "volume": 245550.0,
                "oi": 913425.0,
                "bid": 68.45,
                "ask": 68.8,
                "bid_qty": 1200,
                "ask_qty": 975,
                "delta": 0.41,
                "theta": -2.3,
                "gamma": 0.0123,
                "vega": 2.1,
                "rho": 0.4,
                "iv": 16.4,
            },
            "",
        )

    gateway._dhan_ws_feed = _DhanFeed()
    monkeypatch.setattr(live_gateway_module, "fetch_dhan_option_chain_contract_quote", _fake_fetch)

    row = {
        "symbol": "NIFTY",
        "contract_source": "DHAN_WS_LIVE",
        "contract_ltp": 68.6,
        "contract_updated_at": datetime.now().isoformat(),
        "quantity_freeze": 1800,
        "lot_size": 75,
    }
    signal_like = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "selected_expiry": "2026-03-30",
        "adjusted_strike": 22500.0,
    }

    gateway._apply_option_flow_metrics_to_row(
        "NIFTY",
        row,
        signal_like,
        "NIFTY|CE|2026-03-30|22500",
    )

    assert row["contract_bid_price"] == pytest.approx(68.45)
    assert row["contract_ask_price"] == pytest.approx(68.8)
    assert row["contract_bid_qty"] == 1200
    assert row["contract_ask_qty"] == 975
    assert row["contract_iv"] == pytest.approx(16.4)
    assert row["contract_theta"] == pytest.approx(-2.3)
    assert row["contract_gamma"] == pytest.approx(0.0123)
    assert row["contract_vega"] == pytest.approx(2.1)
    assert row["contract_rho"] == pytest.approx(0.4)
    assert row["contract_reality_grade"] == "A"
    assert row["contract_mark_mode"] == "BID_ASK_DEPTH_LIVE"
    assert row["contract_buyer_cost_note"] == "theta -2.30 · freeze 1800"


def test_prime_next_selected_contract_buyer_meta_rotates_unresolved_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_ts = time.time()
    gateway._option_quote_meta_cache["NIFTY|CE|2026-03-30|22500"] = {
        "source": "DHAN_CHAIN_LIVE",
        "ts": now_ts,
        "price": 68.6,
        "bid": 68.45,
        "ask": 68.8,
        "iv": 16.4,
    }
    rows = [
        {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "expiry": "2026-03-30",
            "strike": 22500.0,
            "selected_contract_key": "NIFTY|CE|2026-03-30|22500",
        },
        {
            "symbol": "BHARTIARTL",
            "selected_side": "PE",
            "expiry": "2026-04-28",
            "strike": 1800.0,
            "selected_contract_key": "BHARTIARTL|PE|2026-04-28|1800",
        },
        {
            "symbol": "AXISBANK",
            "selected_side": "PE",
            "expiry": "2026-04-28",
            "strike": 1160.0,
            "selected_contract_key": "AXISBANK|PE|2026-04-28|1160",
        },
    ]
    primed: list[str] = []

    def _fake_prime(signal_like, *, max_age_sec, allow_http_fetch):
        primed.append(str(signal_like.get("symbol")))
        return {}

    monkeypatch.setattr(gateway, "_maybe_cache_option_quote_meta_from_ws", _fake_prime)

    gateway._prime_next_selected_contract_buyer_meta(rows, max_age_sec=8.0)
    gateway._prime_next_selected_contract_buyer_meta(rows, max_age_sec=8.0)

    assert primed == ["BHARTIARTL", "AXISBANK"]


def test_snapshot_compact_reuses_cached_sidecars_without_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 7
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }
    gateway._snapshot_cache["compact"] = {
        "at": 0.0,
        "tick": 6,
        "ts": "older",
        "payload": {
            "shadow_execution": {"cached": "shadow"},
            "bootstrap": {"cached": "boot"},
            "buyer_boards": {"cached": "boards"},
            "buyer_flow_daily": {"cached": "flow", "session_date": "2026-03-30"},
            "analysis_scores": {"cached": "scores"},
            "stock_pressure_sidecar": {"cached": "pressure"},
            "option_chain_precursors": {"cached": "oi"},
            "option_chain_precursor_calibration": {"cached": "oi_cal"},
            "bottom_state_observer": {"cached": "bottom"},
            "bottom_state_live_observer": {"cached": "bottom_live"},
            "model_features": {"cached": "model"},
            "market_close_snapshot": {"cached": "close"},
            "panel_meta": {"cached": "meta"},
        },
    }
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_buyer_flow_effective_session_date", lambda now_dt=None: "2026-03-30")

    for method_name in (
        "_startup_bootstrap_snapshot",
        "_buyer_board_snapshot",
        "_analysis_scores_snapshot",
        "_stock_pressure_sidecar_snapshot",
        "_option_chain_precursor_snapshot",
        "_option_chain_precursor_calibration_snapshot",
        "_bottom_state_observer_snapshot",
        "_bottom_state_live_observer_snapshot",
        "_model_feature_snapshot",
        "_load_market_close_snapshot",
        "_query_data_freshness_snapshot",
    ):
        monkeypatch.setattr(gateway, method_name, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError(method_name)))

    panel_meta_calls: list[dict] = []

    def _build_panel_meta(**kwargs):
        panel_meta_calls.append(dict(kwargs))
        return {"built": "meta", "compact": kwargs.get("compact")}

    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_build_panel_meta", _build_panel_meta)
    monkeypatch.setattr(
        gateway,
        "_buyer_flow_daily_snapshot",
        lambda compact=False: (_ for _ in ()).throw(AssertionError("_buyer_flow_daily_snapshot")),
    )
    gateway._published_snapshot_cache["compact"] = {
        "at": time.time(),
        "input_signature": gateway._compact_snapshot_input_signature(),
        "payload": {
            "shadow_execution": {"published": "shadow"},
            "panel_meta": {"published": "meta"},
        },
    }

    payload = gateway.snapshot(compact=True)

    assert payload["shadow_execution"] == {"published": "shadow"}
    assert payload["panel_meta"] == {"published": "meta"}
    assert len(panel_meta_calls) == 0


def test_snapshot_compact_uses_recent_published_payload_while_build_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 5
    gateway.state["ts"] = "2026-03-30T10:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }
    gateway._snapshot_build_state["compact"] = {
        "in_progress": True,
        "started_at": time.time() - 1.0,
    }
    gateway._published_snapshot_cache["compact"] = {
        "at": time.time(),
        "input_signature": "stale_signature",
        "payload": {
            "shadow_execution": {"published": "shadow"},
            "panel_meta": {"published": "meta"},
        },
    }

    payload = gateway.snapshot(compact=True)

    assert payload["shadow_execution"] == {"published": "shadow"}
    assert payload["panel_meta"] == {"published": "meta"}


def test_snapshot_compact_rebuilds_buyer_flow_sidecar_when_cached_session_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 7
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }
    gateway._snapshot_cache["compact"] = {
        "at": 0.0,
        "tick": 6,
        "ts": "older",
        "payload": {
            "buyer_flow_daily": {"cached": "old_flow", "session_date": "2026-03-29"},
        },
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_flow_effective_session_date", lambda now_dt=None: "2026-03-30")
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact, "session_date": "2026-03-30"})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_snapshot", lambda **kwargs: {"built": "oi"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_calibration_snapshot", lambda **kwargs: {"built": "oi_cal"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {"built": "meta", "compact": kwargs.get("compact")})

    payload = gateway.snapshot(compact=True)

    assert payload["buyer_flow_daily"] == {"built": "flow", "compact": True, "session_date": "2026-03-30"}


def test_snapshot_compact_clears_stale_source_truth_tokens_from_market_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 11
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    now_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "SBIN": {
            "symbol": "SBIN",
            "trade": "WATCH",
            "selected_side": "PE",
            "bias": "PE",
            "option_type": "PE",
            "underlying": 767.1,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 24.6,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
            "contract_bid_price": 24.45,
            "contract_ask_price": 24.75,
            "pe_contract_ltp_live": 24.6,
            "pe_contract_source_live": "DHAN_WS_LIVE",
            "pe_contract_updated_at_live": now_iso,
            "source_alignment_tag": "AGREE",
            "source_alignment_truth_tier": "PAIR_FULL",
            "source_truth_reason": "source_truth_mixed_pair",
            "auto_gate_reasons": ["conf_below_45%", "source_truth_mixed_pair"],
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["SBIN"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_buyer_flow_effective_session_date", lambda now_dt=None: "2026-03-30")
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact, "session_date": "2026-03-30"})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_snapshot", lambda **kwargs: {"built": "oi"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_calibration_snapshot", lambda **kwargs: {"built": "oi_cal"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {"built": "meta", "compact": kwargs.get("compact")})

    payload = gateway.snapshot(compact=True)

    row = payload["market"]["SBIN"]
    assert row["source_alignment_tag"] == "AGREE"
    assert row["source_alignment_truth_tier"] in {"PAIR_FULL", "PAIR_PARTIAL"}
    assert row["source_truth_reason"] == ""
    assert row["auto_gate_reasons"] == ["conf_below_45%"]


def test_option_chain_precursor_snapshot_reads_latest_symbol_capture(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    derived_dir = tmp_path / "derived" / "date=2026-04-03"
    derived_dir.mkdir(parents=True)
    archive_path = derived_dir / "dhan_option_chain_precursors.jsonl"
    rows = [
        {
            "captured_at": "2026-04-03T11:10:00+05:30",
            "capture_date": "2026-04-03",
            "symbol": "NIFTY",
            "expiry": "2026-04-07",
            "expiry_rank": 1,
            "dte": 4,
            "precursor_state": "NEAR_AND_FAR_BUILD",
            "expiry_nearness_bucket": "dte_4_7",
            "near_atm_pos_oi_change": 2791490.0,
            "far_otm_pos_oi_change": 58723535.0,
            "far_otm_concentration": 0.098603,
            "near_atm_avg_spread_pct": 0.302944,
        },
        {
            "captured_at": "2026-04-03T11:10:00+05:30",
            "capture_date": "2026-04-03",
            "symbol": "NIFTY",
            "expiry": "2026-04-13",
            "expiry_rank": 2,
            "dte": 10,
            "precursor_state": "NEAR_AND_FAR_BUILD",
            "expiry_nearness_bucket": "dte_8p",
            "near_atm_pos_oi_change": 1018810.0,
            "far_otm_pos_oi_change": 7811115.0,
            "far_otm_concentration": 0.09975,
            "near_atm_avg_spread_pct": 1.422669,
        },
        {
            "captured_at": "2026-04-03T11:12:00+05:30",
            "capture_date": "2026-04-03",
            "symbol": "BANKNIFTY",
            "expiry": "2026-04-28",
            "expiry_rank": 1,
            "dte": 25,
            "precursor_state": "FAR_BUILD_ONLY",
            "expiry_nearness_bucket": "dte_8p",
            "near_atm_pos_oi_change": 0.0,
            "far_otm_pos_oi_change": 9500000.0,
            "far_otm_concentration": 0.071,
            "near_atm_avg_spread_pct": 1.95,
        },
    ]
    archive_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(live_gateway_module, "OPTION_CHAIN_ARCHIVE_DERIVED_DIR", tmp_path / "derived")

    payload = gateway._option_chain_precursor_snapshot(force=True)

    assert payload["available"] is True
    assert payload["summary"]["symbol_count"] == 2
    assert payload["by_symbol"]["NIFTY"]["rows"][0]["expiry"] == "2026-04-07"
    assert payload["by_symbol"]["NIFTY"]["rows"][0]["lottery_lane_label"] == "CONVEXITY LIVE"
    assert payload["by_symbol"]["BANKNIFTY"]["rows"][0]["lottery_lane_label"] in {"SPEC ONLY", "NO LOTTERY EDGE"}


def test_option_chain_precursor_snapshot_hydrates_lead_strike_meta_from_raw_archive(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    derived_dir = tmp_path / "derived" / "date=2026-04-03"
    raw_dir = tmp_path / "raw" / "date=2026-04-03"
    derived_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    derived_path = derived_dir / "dhan_option_chain_precursors.jsonl"
    raw_path = raw_dir / "dhan_option_chain_raw.jsonl"
    derived_path.write_text(
        json.dumps(
            {
                "captured_at": "2026-04-03T11:10:00+05:30",
                "capture_date": "2026-04-03",
                "symbol": "NIFTY",
                "expiry": "2026-04-07",
                "expiry_rank": 1,
                "dte": 4,
                "precursor_state": "NEAR_AND_FAR_BUILD",
                "expiry_nearness_bucket": "dte_4_7",
                "near_atm_pos_oi_change": 17000.0,
                "far_otm_pos_oi_change": 25000.0,
                "far_otm_concentration": 0.6,
                "near_atm_avg_spread_pct": 0.893121,
            }
        ) + "\n",
        encoding="utf-8",
    )
    raw_path.write_text(
        json.dumps(
            {
                "captured_at": "2026-04-03T11:10:00+05:30",
                "capture_date": "2026-04-03",
                "symbol": "NIFTY",
                "expiry": "2026-04-07",
                "underlying_scrip": "13",
                "underlying_seg": "IDX_I",
                "underlying_price": 22468.4,
                "strike_count": 5,
                "contract_count": 6,
                "source": "DHAN_OPTION_CHAIN_ARCHIVE",
                "chain": {
                    "last_price": 22468.4,
                    "oc": {
                        "22350": {"pe": {"oi": 205000, "previous_oi": 200000}},
                        "22450": {
                            "ce": {"oi": 210000, "previous_oi": 200000},
                            "pe": {"oi": 208000, "previous_oi": 205000},
                        },
                        "22550": {"ce": {"oi": 198000, "previous_oi": 194000}},
                        "22700": {"ce": {"oi": 97000, "previous_oi": 82000}},
                        "22200": {"pe": {"oi": 101000, "previous_oi": 91000}},
                    },
                },
            }
        ) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "OPTION_CHAIN_ARCHIVE_DERIVED_DIR", tmp_path / "derived")
    monkeypatch.setattr(live_gateway_module, "OPTION_CHAIN_ARCHIVE_RAW_DIR", tmp_path / "raw")

    payload = gateway._option_chain_precursor_snapshot(force=True)
    row = payload["by_symbol"]["NIFTY"]["rows"][0]

    assert row["near_atm_lead_side"] == "CE"
    assert row["near_atm_lead_strike"] == pytest.approx(22450.0)
    assert row["near_atm_lead_oi_change"] == pytest.approx(10000.0)
    assert row["far_otm_lead_side"] == "CE"
    assert row["far_otm_lead_strike"] == pytest.approx(22700.0)
    assert row["far_otm_lead_oi_change"] == pytest.approx(15000.0)


def test_option_chain_precursor_calibration_snapshot_reads_latest_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    artifact_dir = tmp_path / "research"
    artifact_dir.mkdir(parents=True)
    artifact_path = artifact_dir / "option_chain_precursor_outcomes_20260403_114930.json"
    artifact_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-04-03T11:49:30.695886",
                "coverage": {"outcome_rows": 384},
                "thresholds": {"next_day_big_move_p90_pct": {"INDEX": 1.3736}},
                "verdict_lines": ["test verdict"],
                "tables": {
                    "outcomes_by_precursor": [
                        {
                            "universe": "INDEX",
                            "expiry_bucket": "next",
                            "side": "PE",
                            "precursor_state": "NEAR_AND_FAR_BUILD",
                            "n": 34,
                            "hit_rate_1p5x": 23.5294,
                            "hit_rate_2p0x": 11.7647,
                        }
                    ],
                    "outcomes_by_lottery": [
                        {
                            "universe": "INDEX",
                            "expiry_bucket": "next",
                            "side": "PE",
                            "lottery_lane_label": "CONVEXITY WATCH",
                            "n": 31,
                            "hit_rate_1p5x": 21.0,
                        }
                    ],
                    "lottery_by_lane": [
                        {
                            "universe": "INDEX",
                            "expiry_bucket": "next",
                            "lottery_lane_label": "CONVEXITY WATCH",
                            "n": 31,
                            "hit_rate_10x": 12.9032,
                            "hit_rate_20x": 9.6774,
                        }
                    ],
                    "big_move_by_precursor": [
                        {
                            "universe": "INDEX",
                            "expiry_bucket": "front",
                            "precursor_state": "NEAR_AND_FAR_BUILD",
                            "n": 462,
                            "next_day_big_move_rate": 10.1732,
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "OPTION_CHAIN_PRECURSOR_OUTCOMES_ARTIFACT_DIR", artifact_dir)

    payload = gateway._option_chain_precursor_calibration_snapshot(force=True)

    assert payload["available"] is True
    assert payload["coverage"]["outcome_rows"] == 384
    assert payload["by_precursor_key"]["INDEX|NEXT|PE|NEAR_AND_FAR_BUILD"]["hit_rate_1p5x"] == pytest.approx(23.5294)
    assert payload["lottery_payout_by_key"]["INDEX|NEXT|CONVEXITY WATCH"]["hit_rate_20x"] == pytest.approx(9.6774)
    assert payload["big_move_by_key"]["INDEX|FRONT|NEAR_AND_FAR_BUILD"]["next_day_big_move_rate"] == pytest.approx(10.1732)


def test_bottom_state_observer_snapshot_reads_latest_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    artifact_path = tmp_path / "bottom_state_meta_v1_observer_payload_latest.json"
    artifact_path.write_text(
        json.dumps(
            {
                "generated_at": "2026-04-08T20:02:56",
                "mode": "observer_only",
                "score_name": "bottom_state_continuation_calibrated_prob_v1",
                "class_id": 3,
                "recommended_method": "beta_continuation",
                "recommended_threshold": 0.45,
                "test_calibration": {
                    "samples": 148649,
                    "log_loss": 0.0019,
                    "ece_10": 0.0005,
                },
                "test_selected_summary": {
                    "trades": 165,
                    "continuation_precision": 0.3212,
                    "success_rate_1p5x": 43.64,
                    "success_rate_2p0x": 33.94,
                    "mae_before_1p5x_median_pct": -10.9375,
                    "mean_score": 0.4742,
                },
                "fit_threshold_pick": {
                    "threshold": 0.45,
                    "trades": 260,
                },
                "notes": [
                    "Observer-only payload. Do not use directly for broker live autotrade.",
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "BOTTOM_STATE_OBSERVER_PAYLOAD_LATEST_PATH", artifact_path)

    payload = gateway._bottom_state_observer_snapshot(force=True)

    assert payload["available"] is True
    assert payload["score_name"] == "bottom_state_continuation_calibrated_prob_v1"
    assert payload["recommended_method"] == "beta_continuation"
    assert payload["recommended_threshold"] == pytest.approx(0.45)
    assert payload["summary"]["selected_trades"] == 165
    assert payload["summary"]["continuation_precision_pct"] == pytest.approx(32.12)
    assert payload["summary"]["success_rate_1p5x_pct"] == pytest.approx(43.64)
    assert payload["summary"]["success_rate_2p0x_pct"] == pytest.approx(33.94)
    assert payload["summary"]["mean_score_pct"] == pytest.approx(47.42)


def test_bottom_state_live_observer_row_scores_ready_when_pair_full_and_history_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now_ts = time.time()
    contract_key = "NIFTY|PE|2026-04-28|24000"
    row = {
        "symbol": "NIFTY",
        "selected_side": "PE",
        "bias": "PE",
        "option_type": "PE",
        "selected_contract_key": contract_key,
        "expiry": "2026-04-28",
        "strike": 24000.0,
        "contract_ltp": 118.0,
        "contract_volume": 5000.0,
        "contract_oi": 25000.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": datetime.now().isoformat(),
        "underlying": 23940.0,
        "underlying_source": "DHAN_WS_LIVE",
        "underlying_updated_at": datetime.now().isoformat(),
        "source_alignment_truth_tier": "PAIR_FULL",
        "threshold_pass_breakdown": {
            "direction": True,
            "spike": True,
            "score": True,
            "min_gain": True,
            "rr_ratio": True,
            "max_stop_pct": True,
        },
        "is_trade_allowed": True,
    }
    gateway._contract_ticks["NIFTY"] = [
        (now_ts - 360.0, contract_key, 92.0, "DHAN_WS_LIVE"),
        (now_ts - 300.0, contract_key, 94.5, "DHAN_WS_LIVE"),
        (now_ts - 240.0, contract_key, 96.0, "DHAN_WS_LIVE"),
        (now_ts - 180.0, contract_key, 101.0, "DHAN_WS_LIVE"),
        (now_ts - 120.0, contract_key, 108.0, "DHAN_WS_LIVE"),
        (now_ts - 60.0, contract_key, 114.0, "DHAN_WS_LIVE"),
    ]
    gateway._underlying_ticks["NIFTY"] = [
        (now_ts - 360.0, 23810.0, "DHAN_WS_LIVE"),
        (now_ts - 300.0, 23835.0, "DHAN_WS_LIVE"),
        (now_ts - 240.0, 23870.0, "DHAN_WS_LIVE"),
        (now_ts - 180.0, 23895.0, "DHAN_WS_LIVE"),
        (now_ts - 120.0, 23920.0, "DHAN_WS_LIVE"),
        (now_ts - 60.0, 23935.0, "DHAN_WS_LIVE"),
    ]
    bundle = {
        "available": True,
        "feature_columns": [
            "close",
            "vol",
            "oi",
            "days_to_expiry",
            "time_to_close_min",
            "contract_ret_1m_pct",
            "underlying_ret_1m_pct",
            "close_vs_ema8_pct",
            "flush_drawdown_10m_pct",
            "reclaim_from_low_5m_pct",
            "segment__INDEX",
            "option_type__PE",
            "expiry_bucket__4D_PLUS",
            "premium_bucket__100_PLUS",
        ],
        "recommended_method": "raw_identity",
        "recommended_threshold": 0.45,
        "class_id": 3,
        "calibration_spec": {"type": "identity"},
        "predict_row": lambda *_args, **_kwargs: np.asarray([0.05, 0.05, 0.10, 0.80], dtype=np.float32),
    }

    payload = gateway._bottom_state_live_observer_row(row, bundle=bundle)

    assert payload["available"] is True
    assert payload["verdict"] == "READY"
    assert payload["predicted_state"] == "CONTINUATION"
    assert payload["calibrated_prob_pct"] == pytest.approx(80.0)
    assert payload["raw_prob_pct"] == pytest.approx(80.0)
    assert payload["coverage_pct"] > 50.0
    assert payload["contract_bar_count"] >= 5
    assert payload["underlying_bar_count"] >= 5


def test_bottom_state_live_observer_row_marks_no_coverage_when_live_history_is_sparse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    contract_key = "BANKNIFTY|CE|2026-04-28|55000"
    row = {
        "symbol": "BANKNIFTY",
        "selected_side": "CE",
        "bias": "CE",
        "option_type": "CE",
        "selected_contract_key": contract_key,
        "expiry": "2026-04-28",
        "strike": 55000.0,
        "contract_ltp": 240.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": datetime.now().isoformat(),
        "underlying": 55120.0,
        "underlying_source": "DHAN_WS_LIVE",
        "underlying_updated_at": datetime.now().isoformat(),
        "source_alignment_truth_tier": "PAIR_FULL",
        "is_trade_allowed": True,
    }
    bundle = {
        "available": True,
        "feature_columns": ["close", "contract_ret_1m_pct", "underlying_ret_1m_pct", "close_vs_ema8_pct"],
        "recommended_method": "raw_identity",
        "recommended_threshold": 0.45,
        "class_id": 3,
        "calibration_spec": {"type": "identity"},
        "predict_row": lambda *_args, **_kwargs: np.asarray([0.10, 0.10, 0.10, 0.70], dtype=np.float32),
    }

    payload = gateway._bottom_state_live_observer_row(row, bundle=bundle)

    assert payload["available"] is False
    assert payload["verdict"] == "NO_COVERAGE"
    assert "coverage" in str(payload["note"]).lower() or "history" in str(payload["note"]).lower()


def test_bottom_state_live_observer_snapshot_summarizes_live_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {"symbol": "NIFTY"},
        "BANKNIFTY": {"symbol": "BANKNIFTY"},
    }
    monkeypatch.setattr(
        gateway,
        "_bottom_state_live_observer_bundle",
        lambda force=False: {
            "available": True,
            "score_name": "bottom_state_continuation_calibrated_prob_v1",
            "recommended_method": "beta_continuation",
            "recommended_threshold": 0.45,
        },
    )

    def _fake_row(row: dict, *, bundle=None) -> dict:
        symbol = str(row.get("symbol") or "")
        if symbol == "NIFTY":
            return {
                "symbol": "NIFTY",
                "segment": "INDEX",
                "selected_side": "PE",
                "available": True,
                "verdict": "READY",
                "predicted_state": "CONTINUATION",
                "calibrated_prob_pct": 62.5,
                "raw_prob_pct": 58.0,
                "truth_tier": "PAIR_FULL",
                "coverage_pct": 84.0,
                "contract_bar_count": 8,
                "underlying_bar_count": 8,
                "note": "pair-full reclaim",
            }
        return {
            "symbol": "BANKNIFTY",
            "segment": "INDEX",
            "selected_side": "CE",
            "available": False,
            "verdict": "NO_COVERAGE",
            "predicted_state": "",
            "calibrated_prob_pct": None,
            "raw_prob_pct": None,
            "truth_tier": "PAIR_FULL",
            "coverage_pct": 0.0,
            "contract_bar_count": 2,
            "underlying_bar_count": 2,
            "note": "history sparse",
        }

    monkeypatch.setattr(gateway, "_bottom_state_live_observer_row", _fake_row)

    payload = gateway._bottom_state_live_observer_snapshot(
        market=gateway.state["market"],
        compact=True,
        force=True,
    )

    assert payload["available"] is True
    assert payload["summary"]["rows_total"] == 2
    assert payload["summary"]["rows_ready"] == 1
    assert payload["summary"]["rows_no_coverage"] == 1
    assert payload["summary"]["best_symbol"] == "NIFTY"
    assert payload["rows"][0]["symbol"] == "NIFTY"


def test_snapshot_compact_builds_sidecars_when_cache_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 7
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_snapshot", lambda **kwargs: {"built": "oi"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_calibration_snapshot", lambda **kwargs: {"built": "oi_cal"})
    monkeypatch.setattr(gateway, "_bottom_state_observer_snapshot", lambda **kwargs: {"built": "bottom"})
    monkeypatch.setattr(gateway, "_bottom_state_live_observer_snapshot", lambda **kwargs: {"built": "bottom_live"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {"built": "meta", "compact": kwargs.get("compact")})

    payload = gateway.snapshot(compact=True)

    assert payload["shadow_execution"] == {"built": "shadow", "compact": True}
    assert payload["buyer_boards"] == {"built": "boards", "compact": True}
    assert payload["buyer_flow_daily"] == {"built": "flow", "compact": True}
    assert payload["analysis_scores"] == {"built": "scores", "compact": True}
    assert payload["stock_pressure_sidecar"] == {"built": "pressure"}
    assert payload["option_chain_precursors"] == {"built": "oi"}
    assert payload["option_chain_precursor_calibration"] == {"built": "oi_cal"}
    assert payload["bottom_state_observer"] == {"built": "bottom"}
    assert payload["bottom_state_live_observer"] == {"built": "bottom_live"}
    assert payload["model_features"] == {"built": "model"}
    assert payload["panel_meta"] == {"built": "meta", "compact": True}


def test_snapshot_compact_rebuilds_market_sensitive_sidecars_on_signature_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 9
    gateway.state["ts"] = "2026-03-30T12:05:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "ce_confidence_selection": 11.2,
            "pe_confidence_selection": 8.7,
            "confidence": 44.0,
            "underlying": 22500.0,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }
    gateway._snapshot_cache["compact"] = {
        "at": time.time(),
        "tick": 8,
        "ts": "older",
        "input_signature": "stale_signature",
        "payload": {
            "buyer_boards": {"cached": "boards"},
            "buyer_flow_daily": {"cached": "flow", "session_date": "2026-03-30"},
            "analysis_scores": {"cached": "scores"},
            "stock_pressure_sidecar": {"cached": "pressure"},
            "bottom_state_live_observer": {"cached": "bottom_live"},
            "option_chain_precursors": {"cached": "oi"},
            "option_chain_precursor_calibration": {"cached": "oi_cal"},
            "bottom_state_observer": {"cached": "bottom"},
            "model_features": {"cached": "model"},
            "bootstrap": {"cached": "boot"},
            "market_close_snapshot": {"cached": "close"},
        },
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_buyer_flow_effective_session_date", lambda now_dt=None: "2026-03-30")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_analysis_scores_with_live_meta_continuity", lambda payload, **kwargs: dict(payload))
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {"built": "meta", "compact": kwargs.get("compact")})

    calls = {"boards": 0, "pressure": 0, "bottom_live": 0}

    def _buyer_board_snapshot(**kwargs):
        calls["boards"] += 1
        return {"built": "boards", "compact": kwargs.get("compact")}

    def _stock_pressure_sidecar_snapshot(**kwargs):
        calls["pressure"] += 1
        return {"built": "pressure"}

    def _bottom_state_live_observer_snapshot(**kwargs):
        calls["bottom_live"] += 1
        return {"built": "bottom_live"}

    monkeypatch.setattr(gateway, "_buyer_board_snapshot", _buyer_board_snapshot)
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", _stock_pressure_sidecar_snapshot)
    monkeypatch.setattr(gateway, "_bottom_state_live_observer_snapshot", _bottom_state_live_observer_snapshot)

    payload = gateway.snapshot(compact=True, prefer_published=False)

    assert calls["boards"] == 1
    assert calls["pressure"] == 1
    assert calls["bottom_live"] == 1
    assert payload["buyer_boards"] == {"built": "boards", "compact": True}
    assert payload["stock_pressure_sidecar"] == {"built": "pressure"}
    assert payload["bottom_state_live_observer"] == {"built": "bottom_live"}
    # Session-date keyed lanes can still safely reuse compact cache.
    assert payload["buyer_flow_daily"] == {"cached": "flow", "session_date": "2026-03-30"}


def test_snapshot_compact_enriches_selected_contract_truth_from_runtime_quote_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 8
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    stale_iso = (datetime.now() - timedelta(seconds=40)).isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": stale_iso,
            "underlying_updated_at": stale_iso,
            "lot_size": 50,
            "quantity_freeze": 1800,
        }
    }
    ckey = gateway._market_row_selected_contract_key(gateway.state["market"]["NIFTY"])
    gateway._option_quote_meta_cache[ckey] = {
        "source": "UPSTOX_WS_LIVE",
        "ts": time.time(),
        "price": 141.15,
        "volume": 9800.0,
        "oi": 405660.0,
        "bid": 141.0,
        "ask": 141.25,
        "bid_qty": 120,
        "ask_qty": 145,
        "tbq": 4200.0,
        "tsq": 3900.0,
        "iv": 16.4,
        "delta": 0.41,
        "theta": -2.3,
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(
        gateway,
        "_dhan_ws_health",
        lambda: {"connected": False},
    )
    monkeypatch.setattr(
        gateway,
        "_upstox_ws_health",
        lambda: {"connected": True, "last_message_at": datetime.now().isoformat()},
    )
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})

    payload = gateway.snapshot(compact=True)

    rec = payload["market"]["NIFTY"]
    assert rec["contract_source"] == "UPSTOX_WS_LIVE"
    assert rec["contract_bid_price"] == pytest.approx(141.0)
    assert rec["contract_ask_price"] == pytest.approx(141.25)
    assert rec["contract_reality_grade"] == "A"
    assert rec["contract_buyer_cost_note"] == "theta -2.30 · freeze 1800"
    assert payload["panel_meta"]["market"]["execution_latency"]["execution_safe"] is True
    assert payload["panel_meta"]["market"]["execution_latency"]["fresh_live_contract_rows"] == 1


def test_selected_contract_runtime_quote_snapshot_prefers_same_provider_as_underlying(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    row = {
        "symbol": "NIFTY",
        "selected_side": "CE",
        "bias": "CE",
        "option_type": "CE",
        "expiry": "2026-03-30",
        "strike": 22550.0,
        "underlying": 22500.0,
        "underlying_source": "UPSTOX_WS_LIVE",
        "underlying_updated_at": now_iso,
        "contract_ltp": 141.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": now_iso,
        "ce_contract_ltp_live": 141.15,
        "ce_contract_source_live": "UPSTOX_WS_LIVE",
        "ce_contract_updated_at_live": now_iso,
    }

    quote = gateway._selected_contract_runtime_quote_snapshot(row, max_age_sec=8.0, allow_hold=False)

    assert quote["source"] == "UPSTOX_WS_LIVE"
    assert quote["provider_match"] is True
    assert quote["price"] == pytest.approx(141.15)


def test_overlay_selected_contract_runtime_truth_preserves_buyer_meta_when_price_source_lacks_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    now_iso = datetime.now().isoformat()
    contract_key = "NIFTY|CE|2026-03-30|22550"
    row = {
        "symbol": "NIFTY",
        "selected_side": "CE",
        "bias": "CE",
        "option_type": "CE",
        "expiry": "2026-03-30",
        "strike": 22550.0,
        "underlying": 22500.0,
        "underlying_source": "UPSTOX_WS_LIVE",
        "underlying_updated_at": now_iso,
        "contract_ltp": 141.0,
        "contract_source": "UPSTOX_WS_LIVE",
        "contract_updated_at": now_iso,
        "ce_contract_ltp_live": 141.15,
        "ce_contract_source_live": "UPSTOX_WS_LIVE",
        "ce_contract_updated_at_live": now_iso,
        "selected_contract_key": contract_key,
    }
    gateway._option_quote_meta_cache[contract_key] = {
        "source": "DHAN_CHAIN_LIVE",
        "ts": time.time(),
        "price": 141.1,
        "bid": 141.0,
        "ask": 141.25,
        "bid_qty": 120,
        "ask_qty": 145,
        "oi": 405660.0,
        "iv": 16.4,
        "theta": -2.3,
        "gamma": 0.0123,
        "vega": 2.1,
    }

    gateway._overlay_selected_contract_runtime_truth(row, max_age_sec=8.0)

    assert row["contract_source"] == "UPSTOX_WS_LIVE"
    assert row["contract_bid_price"] == pytest.approx(141.0)
    assert row["contract_ask_price"] == pytest.approx(141.25)
    assert row["contract_iv"] == pytest.approx(16.4)
    assert row["contract_theta"] == pytest.approx(-2.3)
    assert row["contract_mark_mode"] == "BID_ASK_DEPTH_LIVE"
    assert row["contract_reality_grade"] == "A"
    assert row["contract_tick_flow_source"] == "DHAN_CHAIN_LIVE"


def test_snapshot_compact_enriches_underlying_truth_from_runtime_ws_feed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 9
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    stale_iso = (datetime.now() - timedelta(seconds=45)).isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
            "underlying_source": "DB_FALLBACK",
            "underlying_updated_at": stale_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": stale_iso,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }

    class _DhanFeed:
        def get_price(self, lookup_key: str, *, max_age_sec=None):
            return 22542.25, "DHAN_WS_LIVE", 0.3

    gateway._dhan_ws_feed = _DhanFeed()

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: False)
    monkeypatch.setattr(
        gateway,
        "_dhan_ws_health",
        lambda: {"connected": True, "last_message_at": datetime.now().isoformat()},
    )
    monkeypatch.setattr(
        gateway,
        "_upstox_ws_health",
        lambda: {"connected": False},
    )
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})

    payload = gateway.snapshot(compact=True)

    rec = payload["market"]["NIFTY"]
    assert rec["underlying"] == pytest.approx(22542.25)
    assert rec["underlying_source"] == "DHAN_WS_LIVE"
    assert rec["underlying_age_sec"] == pytest.approx(0.3, abs=0.8)
    assert rec["underlying_updated_at"] != stale_iso
    assert payload["panel_meta"]["market"]["live_underlying_fresh_rows"] == 1
    assert payload["panel_meta"]["market"]["underlying_quote_min_age_sec"] is not None
    assert payload["panel_meta"]["market"]["underlying_quote_min_age_sec"] <= 1.0


def test_snapshot_compact_exposes_source_truth_tier_and_pair_age_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 10
    gateway.state["ts"] = "2026-03-30T12:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    underlying_iso = (datetime.now() - timedelta(seconds=1)).isoformat()
    contract_iso = (datetime.now() - timedelta(seconds=5)).isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "trade": "WATCH",
            "confidence": 44.0,
            "underlying": 22500.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": underlying_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": contract_iso,
        }
    }
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-03-30"},
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"connected": True})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"connected": False})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})

    payload = gateway.snapshot(compact=True)

    rec = payload["market"]["NIFTY"]
    assert rec["source_alignment_tag"] == "AGREE"
    assert rec["source_alignment_truth_tier"] == "LTP_ONLY"
    assert rec["source_alignment_pair_age_gap_sec"] == pytest.approx(4.0, abs=1.5)
    assert rec["underlying_age_sec"] == pytest.approx(1.0, abs=1.0)
    assert rec["contract_age_sec"] == pytest.approx(5.0, abs=1.5)


def test_operator_nest_summary_builds_ce_support_reclaim_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        symbol="NIFTY",
        ce_conf=58.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=118.0,
    )
    row.update(
        {
            "underlying": 22500.0,
            "observer_hint_label": "SUPPORT_BELOW_VACUUM",
            "mechanics_session_regime": "OPEN_DRIVE",
            "mechanics_selected_side_alignment_signed": 0.34,
            "observer_selected_side_power_pct": 66.0,
            "observer_support_reclaim_advantage_pct": 74.0,
            "observer_demand_bounce_power_pct": 72.0,
            "observer_pe_breakdown_pressure_pct": 24.0,
            "observer_vacuum_above_support_pct": 69.0,
            "observer_vacuum_zone_edge_pct": 63.0,
            "observer_support_break_risk_pct": 28.0,
            "observer_zone_no_power_risk_pct": 24.0,
            "observer_one_side_thin_risk_pct": 12.0,
            "observer_stale_quote_risk_pct": 8.0,
            "path_confidence_pct": 68.0,
            "execution_confidence_pct": 66.0,
            "risk_confidence_pct": 64.0,
            "target_confidence_1p5x_pct": 63.0,
            "target_confidence_2p0x_pct": 41.0,
            "mechanics_fragility_pct": 24.0,
            "mechanics_execution_friction_pct": 22.0,
            "mechanics_impact_depth_stress_pct": 27.0,
            "observer_support_anchor_price": 22482.0,
            "observer_resistance_anchor_price": 22576.0,
            "nearest_liquidity_above": 22542.0,
            "next_liquidity_above": 22608.0,
            "nearest_liquidity_below": 22458.0,
            "next_liquidity_below": 22408.0,
            "observer_contract_support_anchor_price": 138.5,
            "observer_contract_support_anchor_strength_pct": 71.0,
            "observer_contract_support_anchor_break_risk_pct": 26.0,
            "observer_contract_support_anchor_rr_1p5x": 1.38,
            "observer_contract_support_anchor_rr_2p0x": 1.82,
        }
    )

    nest = gateway._operator_nest_summary(row)

    assert nest["available"] is True
    assert nest["day_bias"]["state"] == "UP_AUCTION"
    assert nest["day_bias"]["side_bias"] == "CE_ONLY"
    assert nest["day_bias"]["location_state"] == "SUPPORT"
    assert nest["scenario"]["primary_case_label"] == "SUPPORT_HOLD"
    assert nest["action"]["verdict"] == "BUY_CE"
    assert nest["action"]["trigger_label"] == "DEFENDED_SUPPORT_RECLAIM"
    assert nest["action"]["target_1_price"] == pytest.approx(22542.0)
    assert nest["levels"]["ladder"][0]["price"] == pytest.approx(138.5)


def test_operator_nest_summary_builds_pe_support_break_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        symbol="NIFTY",
        ce_conf=43.0,
        pe_conf=61.0,
        selected_side="PE",
        selected_ltp=148.0,
        ce_ltp=109.0,
        pe_ltp=148.0,
    )
    row.update(
        {
            "underlying": 22496.0,
            "observer_hint_label": "PE_BREAKDOWN_PRESSURE",
            "mechanics_session_regime": "OPEN_DRIVE",
            "mechanics_selected_side_alignment_signed": 0.33,
            "observer_selected_side_power_pct": 68.0,
            "observer_support_reclaim_advantage_pct": 24.0,
            "observer_demand_bounce_power_pct": 22.0,
            "observer_pe_breakdown_pressure_pct": 78.0,
            "observer_vacuum_above_support_pct": 28.0,
            "observer_vacuum_zone_edge_pct": 34.0,
            "observer_support_break_risk_pct": 73.0,
            "observer_zone_no_power_risk_pct": 20.0,
            "observer_one_side_thin_risk_pct": 11.0,
            "observer_stale_quote_risk_pct": 7.0,
            "path_confidence_pct": 67.0,
            "execution_confidence_pct": 64.0,
            "risk_confidence_pct": 62.0,
            "target_confidence_1p5x_pct": 66.0,
            "target_confidence_2p0x_pct": 44.0,
            "mechanics_fragility_pct": 61.0,
            "mechanics_execution_friction_pct": 54.0,
            "mechanics_impact_depth_stress_pct": 59.0,
            "observer_support_anchor_price": 22484.0,
            "observer_resistance_anchor_price": 22542.0,
            "nearest_liquidity_above": 22518.0,
            "next_liquidity_above": 22558.0,
            "nearest_liquidity_below": 22446.0,
            "next_liquidity_below": 22398.0,
            "observer_contract_support_anchor_price": 144.0,
            "observer_contract_support_anchor_strength_pct": 58.0,
            "observer_contract_support_anchor_break_risk_pct": 63.0,
            "observer_contract_support_anchor_rr_1p5x": 1.33,
            "observer_contract_support_anchor_rr_2p0x": 1.74,
        }
    )

    nest = gateway._operator_nest_summary(row)

    assert nest["available"] is True
    assert nest["day_bias"]["state"] == "DOWN_AUCTION"
    assert nest["day_bias"]["side_bias"] == "PE_ONLY"
    assert nest["day_bias"]["location_state"] == "SUPPORT"
    assert nest["scenario"]["primary_case_label"] == "SUPPORT_BREAK"
    assert nest["action"]["verdict"] == "BUY_PE"
    assert nest["action"]["trigger_label"] == "SUPPORT_CRACK_CONTINUATION"
    assert nest["action"]["target_1_price"] == pytest.approx(22446.0)


def test_snapshot_compact_includes_operator_nest_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["tick"] = 15
    gateway.state["ts"] = "2026-04-28T11:00:00"
    gateway.state["running"] = True
    gateway.state["config"] = {"performance_mode": "normal"}
    row = _opening_row(
        symbol="NIFTY",
        ce_conf=58.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=118.0,
    )
    row.update(
        {
            "underlying": 22500.0,
            "observer_hint_label": "SUPPORT_BELOW_VACUUM",
            "mechanics_selected_side_alignment_signed": 0.34,
            "observer_support_reclaim_advantage_pct": 74.0,
            "observer_demand_bounce_power_pct": 72.0,
            "observer_pe_breakdown_pressure_pct": 24.0,
            "observer_vacuum_above_support_pct": 69.0,
            "observer_vacuum_zone_edge_pct": 63.0,
            "observer_support_break_risk_pct": 28.0,
            "observer_zone_no_power_risk_pct": 24.0,
            "observer_one_side_thin_risk_pct": 12.0,
            "observer_stale_quote_risk_pct": 8.0,
            "path_confidence_pct": 68.0,
            "execution_confidence_pct": 66.0,
            "risk_confidence_pct": 64.0,
            "target_confidence_1p5x_pct": 63.0,
            "target_confidence_2p0x_pct": 41.0,
            "mechanics_fragility_pct": 24.0,
            "mechanics_execution_friction_pct": 22.0,
            "mechanics_impact_depth_stress_pct": 27.0,
            "observer_support_anchor_price": 22482.0,
            "observer_resistance_anchor_price": 22576.0,
            "nearest_liquidity_above": 22542.0,
            "next_liquidity_above": 22608.0,
            "nearest_liquidity_below": 22458.0,
            "next_liquidity_below": 22408.0,
            "observer_contract_support_anchor_price": 138.5,
            "observer_contract_support_anchor_strength_pct": 71.0,
            "observer_contract_support_anchor_break_risk_pct": 26.0,
            "observer_contract_support_anchor_rr_1p5x": 1.38,
            "observer_contract_support_anchor_rr_2p0x": 1.82,
        }
    )
    gateway.state["market"] = {"NIFTY": row}
    gateway._data_freshness_cache = {
        "at": time.time(),
        "payload": {"intraday_max_date": "2026-04-28"},
    }

    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_board_min_confidence_pct", lambda cfg=None: 0.0)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_redacted_config", lambda cfg: dict(cfg))
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_shadow_execution_snapshot", lambda compact=False: {"built": "shadow", "compact": compact})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"built": "boot"})
    monkeypatch.setattr(gateway, "_buyer_board_snapshot", lambda **kwargs: {"built": "boards", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_buyer_flow_daily_snapshot", lambda compact=False: {"built": "flow", "compact": compact})
    monkeypatch.setattr(gateway, "_analysis_scores_snapshot", lambda **kwargs: {"built": "scores", "compact": kwargs.get("compact")})
    monkeypatch.setattr(gateway, "_analysis_scores_with_live_meta_continuity", lambda payload, **kwargs: dict(payload))
    monkeypatch.setattr(gateway, "_stock_pressure_sidecar_snapshot", lambda **kwargs: {"built": "pressure"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_snapshot", lambda **kwargs: {"built": "oi"})
    monkeypatch.setattr(gateway, "_option_chain_precursor_calibration_snapshot", lambda **kwargs: {"built": "oi_cal"})
    monkeypatch.setattr(gateway, "_bottom_state_observer_snapshot", lambda **kwargs: {"built": "bottom"})
    monkeypatch.setattr(gateway, "_bottom_state_live_observer_snapshot", lambda **kwargs: {"built": "bottom_live"})
    monkeypatch.setattr(gateway, "_model_feature_snapshot", lambda force=False: {"built": "model"})
    monkeypatch.setattr(gateway, "_build_panel_meta", lambda **kwargs: {"built": "meta", "compact": kwargs.get("compact")})

    payload = gateway.snapshot(compact=True, prefer_published=False)

    assert payload["market"]["NIFTY"]["operator_nest"]["available"] is True
    assert payload["market"]["NIFTY"]["operator_nest"]["action"]["verdict"] == "BUY_CE"


def test_health_snapshot_prefers_recent_live_health_file(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    health_path = tmp_path / "live_health.json"
    health_path.write_text(
        json.dumps(
            {
                "checked_at": datetime.now().isoformat(),
                "market_session_phase": "MARKET",
                "performance_mode": "normal",
                "prediction_loop_mode": "MARKET",
                "errors_count": 1,
                "stale_symbols_count": 0,
                "dhan_ws": {"connected": True},
                "upstox_ws": {"connected": True},
                "runtime_tuning": {"performance_mode": "normal"},
                "config_flags": {"performance_mode": "normal"},
                "live_feed": {"rows_today": 10},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_HEALTH_PATH", health_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: (_ for _ in ()).throw(AssertionError("should_not_hydrate")))

    payload = gateway.health_snapshot()

    assert payload["market_session_phase"] == "MARKET"
    assert payload["performance_mode"] == "normal"


def test_write_live_health_exposes_snapshot_writer_state(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["learning"].update(
        {
            "live_last_snapshot_scan_at": "2026-05-18T15:10:00+05:30",
            "live_last_snapshot_at": "2026-05-18T15:10:00+05:30",
            "live_last_snapshot_candidate_rows": 11,
            "live_last_snapshot_records_prepared": 22,
            "live_rows_written": 220,
            "live_rows_written_duckdb": 198,
            "live_last_snapshot_skip_reason": "",
            "live_last_snapshot_file_error": "",
            "live_last_snapshot_duckdb_error": "duckdb_config_conflict_fallback_file_only",
        }
    )
    captured: dict = {}

    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda now_dt=None: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_aggregate_feed_quality_health", lambda: {})
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda symbol, freshness=None: "")
    monkeypatch.setattr(gateway, "_error_backlog_snapshot", lambda now_ts=None, cfg=None: {"count": 0})
    monkeypatch.setattr(gateway, "_serving_backlog_snapshot", lambda now_ts=None, cfg=None: {})
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_hybrid_sequence_buffer_status", lambda freshness=None: {})
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {})
    monkeypatch.setattr(gateway, "_atomic_write_json", lambda path, payload, ensure_ascii=True: captured.update(payload))

    gateway._write_live_health_snapshot(
        now_ts=time.time(),
        freshness={
            "intraday_max_date": "2026-05-18",
            "intraday_max_ts": "2026-05-18 15:10:00",
            "intraday_data_age_sec": 12.0,
            "symbol_data_age_sec": {"NIFTY": 12.0},
        },
        force=True,
    )

    writer = captured["live_snapshot_writer"]
    assert writer["last_snapshot_at"] == "2026-05-18T15:10:00+05:30"
    assert writer["candidate_rows"] == 11
    assert writer["records_prepared"] == 22
    assert writer["rows_written_file_total"] == 220
    assert writer["rows_written_duckdb_total"] == 198
    assert writer["duckdb_error"] == "duckdb_config_conflict_fallback_file_only"


def test_api_state_failsafe_payload_uses_recent_cached_snapshot_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway._snapshot_cache["compact"] = {
        "at": time.time(),
        "tick": 11,
        "ts": "2026-04-01T10:30:00",
        "payload": {
            "ts": "2026-04-01T10:30:00",
            "market": {"NIFTY": {"symbol": "NIFTY"}},
            "learning": {"existing": True},
            "panel_meta": {"snapshot_mode": "cached"},
        },
    }

    payload = gateway._api_state_failsafe_payload(compact=True, reason="snapshot_timeout:compact")

    assert payload["learning"]["api_state_failsafe"] is True
    assert payload["learning"]["api_state_failsafe_reason"] == "snapshot_timeout:compact"
    assert payload["panel_meta"]["api_state_failsafe"] is True
    assert payload["panel_meta"]["api_state_failsafe_reason"] == "snapshot_timeout:compact"
    assert payload["panel_meta"]["snapshot_mode"] == "cached"


def test_api_state_failsafe_payload_uses_recent_published_snapshot_when_cache_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway._published_snapshot_cache["compact"] = {
        "at": time.time(),
        "input_signature": "older_signature",
        "payload": {
            "ts": "2026-04-01T10:30:00",
            "market": {"NIFTY": {"symbol": "NIFTY"}},
            "learning": {"published": True},
            "panel_meta": {"snapshot_mode": "published_cached"},
        },
    }

    payload = gateway._api_state_failsafe_payload(compact=True, reason="snapshot_timeout:compact")

    assert payload["market"]["NIFTY"]["symbol"] == "NIFTY"
    assert payload["learning"]["api_state_failsafe"] is True
    assert payload["learning"]["api_state_failsafe_reason"] == "snapshot_timeout:compact"
    assert payload["panel_meta"]["api_state_failsafe"] is True
    assert payload["panel_meta"]["snapshot_mode"] == "published_cached"


def test_api_state_failsafe_payload_builds_live_minimal_payload_from_health_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    health_path = tmp_path / "live_health.json"
    health_path.write_text(
        json.dumps(
            {
                "checked_at": "2026-04-01T10:31:00+05:30",
                "ts": "2026-04-01T10:31:00+05:30",
                "market_open_now": True,
                "market_session_phase": "MARKET",
                "prediction_loop_mode": "MARKET",
                "dhan_ws": {"connected": True, "symbols_subscribed": ["NIFTY"]},
                "upstox_ws": {"connected": False},
                "data_freshness": {"freshness_reference_date": "2026-03-30"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_HEALTH_PATH", health_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["running"] = True
    gateway.state["tick"] = 14
    gateway.state["ts"] = "2026-04-01T10:31:01+05:30"
    gateway.state["config"] = {"symbols": ["NIFTY"]}
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "underlying": 22895.0,
            "confidence": 46.0,
            "strike": 22950.0,
        }
    }
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})

    payload = gateway._api_state_failsafe_payload(compact=True, reason="snapshot_build_busy:compact:3.20s")

    assert payload["panel_meta"]["snapshot_mode"] == "api_failsafe_live"
    assert payload["panel_meta"]["api_state_failsafe"] is True
    assert payload["runtime_health"]["dhan_ws"]["connected"] is True
    assert payload["runtime_health"]["upstox_ws"]["connected"] is False
    assert payload["market"]["NIFTY"]["symbol"] == "NIFTY"
    assert payload["bottom_state_observer"] == {}
    assert payload["bottom_state_live_observer"] == {}
    assert payload["learning"]["api_state_failsafe_reason"] == "snapshot_build_busy:compact:3.20s"


def test_api_state_failsafe_payload_includes_operator_nest_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["running"] = True
    gateway.state["tick"] = 14
    gateway.state["ts"] = "2026-04-28T11:01:00+05:30"
    gateway.state["config"] = {"symbols": ["NIFTY"]}
    row = _opening_row(
        symbol="NIFTY",
        ce_conf=58.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=118.0,
    )
    row.update(
        {
            "underlying": 22500.0,
            "observer_hint_label": "SUPPORT_BELOW_VACUUM",
            "mechanics_selected_side_alignment_signed": 0.34,
            "observer_support_reclaim_advantage_pct": 74.0,
            "observer_demand_bounce_power_pct": 72.0,
            "observer_pe_breakdown_pressure_pct": 24.0,
            "observer_vacuum_above_support_pct": 69.0,
            "observer_vacuum_zone_edge_pct": 63.0,
            "observer_support_break_risk_pct": 28.0,
            "observer_zone_no_power_risk_pct": 24.0,
            "observer_one_side_thin_risk_pct": 12.0,
            "observer_stale_quote_risk_pct": 8.0,
            "path_confidence_pct": 68.0,
            "execution_confidence_pct": 66.0,
            "risk_confidence_pct": 64.0,
            "target_confidence_1p5x_pct": 63.0,
            "target_confidence_2p0x_pct": 41.0,
            "mechanics_fragility_pct": 24.0,
            "mechanics_execution_friction_pct": 22.0,
            "mechanics_impact_depth_stress_pct": 27.0,
            "observer_support_anchor_price": 22482.0,
            "observer_resistance_anchor_price": 22576.0,
            "nearest_liquidity_above": 22542.0,
            "next_liquidity_above": 22608.0,
            "nearest_liquidity_below": 22458.0,
            "next_liquidity_below": 22408.0,
            "observer_contract_support_anchor_price": 138.5,
            "observer_contract_support_anchor_strength_pct": 71.0,
            "observer_contract_support_anchor_break_risk_pct": 26.0,
            "observer_contract_support_anchor_rr_1p5x": 1.38,
            "observer_contract_support_anchor_rr_2p0x": 1.82,
        }
    )
    gateway.state["market"] = {"NIFTY": row}
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_provider_global_cooldown_snapshot", lambda: {})

    payload = gateway._api_state_failsafe_payload(compact=True, reason="snapshot_build_busy:compact:3.20s")

    assert payload["market"]["NIFTY"]["operator_nest"]["available"] is True
    assert payload["market"]["NIFTY"]["operator_nest"]["scenario"]["primary_case_label"] == "SUPPORT_HOLD"


def test_compact_snapshot_input_signature_ignores_error_churn(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["market"] = {"NIFTY": {"symbol": "NIFTY"}}
    gateway.state["positions"] = {"NIFTY": {"ltp": 101.0}}
    gateway.state["closed_trades"] = [{"symbol": "NIFTY", "closed_at": "2026-04-01T10:00:00", "side": "CE"}]
    sig_before = gateway._compact_snapshot_input_signature()

    gateway.state["errors"].append("step_prediction_symbol:NIFTY:Timeout(10.0s):predict_compute")
    gateway.state["errors"].append("api_state_timeout:compact")
    sig_after = gateway._compact_snapshot_input_signature()

    assert sig_after == sig_before


def test_serving_backlog_snapshot_tracks_recent_serving_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now_ts = time.time()
    gateway._append_serving_event("api_state_timeout:compact", at_ts=now_ts - 2.0)
    gateway._append_serving_event("ws_live_timeout:compact", at_ts=now_ts - 1.0)
    gateway._append_serving_event("api_state_busy:compact", at_ts=now_ts - 0.5)

    snap = gateway._serving_backlog_snapshot(now_ts=now_ts)

    assert snap["count"] == 3
    assert snap["timeout_count_recent"] == 2
    assert snap["api_state_timeout_count_recent"] == 1
    assert snap["ws_live_timeout_count_recent"] == 1
    assert snap["busy_count_recent"] == 1
    assert "ws_live_timeout:compact" in snap["tail"]


def test_health_snapshot_rebuilds_when_recent_live_health_file_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    health_path = tmp_path / "live_health.json"
    health_path.write_text(
        json.dumps(
            {
                "checked_at": datetime.now().isoformat(),
                "market_session_phase": "MARKET",
                "performance_mode": "normal",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_HEALTH_PATH", health_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_hydrate_sync_status_from_disk", lambda: None)
    monkeypatch.setattr(gateway, "_data_freshness_snapshot", lambda: {})
    monkeypatch.setattr(gateway, "_aggregate_feed_quality_health", lambda: {})
    monkeypatch.setattr(gateway, "_effective_runtime_tuning", lambda cfg: {"mode": "normal", "active": False})
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_provider_priority_env_override", None, raising=False)
    monkeypatch.setattr(
        gateway,
        "_serving_backlog_snapshot",
        lambda now_ts=None, cfg=None: {
            "count": 2,
            "tail_count": 2,
            "tail": ["api_state_timeout:compact", "ws_live_timeout:compact"],
            "latest_event": "ws_live_timeout:compact",
            "window_sec": 300.0,
            "recent_count": 2,
            "timeout_count_recent": 2,
            "api_state_timeout_count_recent": 1,
            "ws_live_timeout_count_recent": 1,
            "busy_count_recent": 0,
        },
    )
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"connected": True})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"connected": True})
    monkeypatch.setattr(gateway, "_startup_bootstrap_snapshot", lambda: {"ready": True})
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")

    payload = gateway.health_snapshot()

    assert payload["prediction_loop_mode"] == "MARKET"
    assert payload["errors_count"] == 0
    assert payload["serving_backlog"]["timeout_count_recent"] == 2
    assert payload["dhan_ws"] == {"connected": True}
    assert payload["upstox_ws"] == {"connected": True}


def test_panel_error_capture_snapshot_surfaces_collector_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    capture_path = tmp_path / "live_panel_error_capture_latest.json"
    capture_path.write_text(
        json.dumps(
            {
                "capture_name": "live_panel_error_capture",
                "finished": True,
                "stop_reason": "market_closed_session",
                "sample_errors": 0,
                "event_count": 3,
                "events": [
                    {
                        "ts": "2026-05-28T07:29:05.237543",
                        "source": "file:last_sync_status.json",
                        "level": "WARN",
                        "message": "stale_sync_artifact:last_sync_status",
                    },
                    {
                        "ts": "2026-05-28T07:29:05.237571",
                        "source": "file:last_sync_status_live.json",
                        "level": "WARN",
                        "message": "stale_sync_artifact:last_sync_status_live",
                    },
                    {
                        "ts": "2026-05-28T07:29:05.237576",
                        "source": "collector",
                        "level": "INFO",
                        "message": "capture_finished:market_closed_session",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "LIVE_PANEL_ERROR_CAPTURE_LATEST_PATH", capture_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)

    payload = gateway._panel_error_capture_snapshot(now_ts=time.time())

    assert payload["available"] is True
    assert payload["tail_count"] == 3
    assert payload["warning_count"] == 2
    assert payload["stale_sync_artifact_count"] == 2
    assert payload["latest_issue"]["message"] == "capture_finished:market_closed_session"


def test_error_backlog_snapshot_exposes_timeout_and_compact_timeout_signals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["errors"] = deque(
        [
            "step_prediction_symbol:NIFTY:Timeout(10.0s):predict_compute",
            "ws_live_timeout:compact",
        ],
        maxlen=gateway._max_errors,
    )
    monkeypatch.setattr(
        gateway,
        "_recent_prediction_timeout_pressure",
        lambda **kwargs: {
            "timeout_count": 1,
            "window_sec": 180.0,
            "source": "event_window",
            "symbol_counts": {"NIFTY": 1},
            "dominant_reason": "predict_compute",
        },
    )

    payload = gateway._error_backlog_snapshot()

    assert payload["count"] == 2
    assert payload["capped"] is False
    assert payload["prediction_timeout_count_recent"] == 1
    assert payload["prediction_timeout_symbols_recent"] == ["NIFTY"]
    assert payload["prediction_timeout_dominant_reason"] == "predict_compute"
    assert payload["ws_compact_timeout_in_tail"] is True
    assert payload["ws_compact_timeout_count_tail"] == 1


def test_prediction_timeout_tail_parser_accepts_timeout_error_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["errors"] = deque(
        [
            "step_prediction_symbol:NIFTY:TimeoutError:",
            "step_prediction_symbol:BANKNIFTY:TimeoutError:",
        ],
        maxlen=gateway._max_errors,
    )
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY", "BANKNIFTY", "SENSEX"])

    assert gateway._is_step_prediction_timeout_error("step_prediction_symbol:NIFTY:TimeoutError:")
    assert gateway._parse_prediction_timeout_error("step_prediction_symbol:NIFTY:TimeoutError:") == (
        "NIFTY",
        "timeout",
    )

    pressure = gateway._recent_prediction_timeout_pressure(now_ts=time.time())

    assert pressure["source"] == "error_tail_fallback"
    assert pressure["timeout_count"] == 2
    assert pressure["symbol_counts"] == {"NIFTY": 1, "BANKNIFTY": 1}
    assert pressure["dominant_reason"] == "timeout"


def test_compact_ws_health_snapshot_marks_connected_no_valid_quotes() -> None:
    payload = LiveGateway._compact_ws_health_snapshot(
        {
            "enabled": True,
            "connected": True,
            "mode": "full",
            "message_count": 42,
            "quote_update_count": 0,
            "latest_prices_count": 0,
            "last_error": "UPSTOX_WS_FULL_ENFORCED_NO_VALID_QUOTES",
        }
    )

    assert payload["health_state"] == "CONNECTED_NO_VALID_QUOTES"
    assert payload["health_tone"] == "warn"
    assert payload["payload_valid"] is False


def test_execution_latency_snapshot_uses_runtime_quote_cache_when_row_timestamp_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    stale_iso = (datetime.now() - timedelta(seconds=40)).isoformat()
    row = {
        "symbol": "NIFTY",
        "selected_side": "CE",
        "bias": "CE",
        "option_type": "CE",
        "expiry": "2026-03-30",
        "strike": 22550.0,
        "contract_ltp": 141.0,
        "contract_source": "DHAN_WS_LIVE",
        "contract_updated_at": stale_iso,
        "underlying_updated_at": stale_iso,
    }

    class _DhanFeed:
        def get_quote(self, lookup_key: str, *, max_age_sec=None):
            return (
                {"price": 141.2},
                "DHAN_WS_LIVE",
                0.2,
            )

    gateway._dhan_ws_feed = _DhanFeed()
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    snap = gateway._execution_latency_snapshot(
        rows=[row],
        runtime_health={
            "dhan_ws": {"connected": True, "last_message_at": datetime.now().isoformat()},
            "upstox_ws": {"connected": False},
        },
        market_open_now=True,
    )

    assert snap["execution_safe"] is True
    assert snap["reason"] == ""
    assert snap["fresh_live_contract_rows"] == 1
    assert snap["live_contract_rows"] == 1


def test_reset_bias_stuck_state_clears_targeted_index_symbol_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selection_status": "SAME_CONTRACT_REFRESH",
            "same_contract_refresh_count": 8,
        },
        "RELIANCE": {
            "symbol": "RELIANCE",
            "selection_status": "SAME_CONTRACT_REFRESH",
            "same_contract_refresh_count": 5,
        },
    }
    gateway._last_signal_cache["NIFTY"] = {"option_type": "CE"}
    gateway._last_signal_cache["RELIANCE"] = {"option_type": "PE"}
    gateway._signal_seq_by_symbol["NIFTY"] = 11
    gateway._auto_trend_conversion_windows["NIFTY"] = {"side": "CE"}
    gateway._pred_next_due["NIFTY"] = 999.0
    gateway._weak_side_until["NIFTY"] = 1000.0
    gateway._weak_side_hits["NIFTY"] = 2
    gateway._reversal_diag_state_by_symbol["NIFTY"] = {"last": "CE"}

    result = gateway.reset_bias_stuck_state(["NIFTY", "RELIANCE"], index_only=True)

    assert result["reset_symbols"] == ["NIFTY"]
    assert result["skipped_non_index"] == ["RELIANCE"]
    assert "NIFTY" not in gateway._last_signal_cache
    assert "NIFTY" not in gateway._auto_trend_conversion_windows
    assert gateway._pred_next_due["NIFTY"] == 0.0
    assert gateway.state["market"]["NIFTY"]["selection_status"] == "MANUAL_BIAS_RESET_PENDING"
    assert gateway.state["market"]["NIFTY"]["selection_anchor_reset_reason"] == "MANUAL_BIAS_RESET"
    assert gateway.state["market"]["NIFTY"]["same_contract_refresh_count"] == 0
    assert gateway.state["market"]["RELIANCE"]["selection_status"] == "SAME_CONTRACT_REFRESH"


def test_reset_bias_stuck_state_skips_symbols_with_open_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["positions"] = {"BANKNIFTY": {"symbol": "BANKNIFTY", "option_type": "PE"}}
    gateway.state["market"] = {
        "BANKNIFTY": {
            "symbol": "BANKNIFTY",
            "selection_status": "SAME_CONTRACT_REFRESH",
            "same_contract_refresh_count": 9,
        }
    }
    gateway._last_signal_cache["BANKNIFTY"] = {"option_type": "PE"}

    result = gateway.reset_bias_stuck_state(["BANKNIFTY"], index_only=True, skip_open_positions=True)

    assert result["reset_symbols"] == []
    assert result["skipped_open_positions"] == ["BANKNIFTY"]
    assert "BANKNIFTY" in gateway._last_signal_cache
    assert gateway.state["market"]["BANKNIFTY"]["selection_status"] == "SAME_CONTRACT_REFRESH"


def test_api_control_reset_index_bias_runs_targeted_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "selection_status": "SAME_CONTRACT_REFRESH",
            "same_contract_refresh_count": 4,
        }
    }
    gateway._last_signal_cache["NIFTY"] = {"option_type": "CE"}
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    calls = {"dhan": 0, "upstox": 0, "contract": 0, "pred": 0}

    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: calls.__setitem__("dhan", calls["dhan"] + int(bool(force))))
    monkeypatch.setattr(gateway, "_upstox_ws_refresh", lambda force=False: calls.__setitem__("upstox", calls["upstox"] + int(bool(force))))

    async def _fake_refresh_market_contract_ltp() -> None:
        calls["contract"] += 1

    async def _fake_run_prediction_cycle() -> None:
        calls["pred"] += 1

    monkeypatch.setattr(gateway, "_refresh_market_contract_ltp", _fake_refresh_market_contract_ltp)
    monkeypatch.setattr(gateway, "_run_prediction_cycle", _fake_run_prediction_cycle)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "reset_index_bias", "symbols": ["NIFTY"], "index_only": True, "skip_open_positions": True}
        )
    )

    assert out["ok"] is True
    assert out["status"] == "bias_reset_completed"
    assert out["reset_symbols"] == ["NIFTY"]
    assert calls == {"dhan": 1, "upstox": 1, "contract": 1, "pred": 1}


def test_api_control_open_manual_virtual_trade_can_open_opposite_live_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=52.0,
            pe_conf=61.0,
            selected_side="PE",
            selected_ltp=148.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is True
    assert out["status"] == "manual_virtual_opened"
    pos = gateway.state["positions"]["NIFTY"]
    assert pos["option_type"] == "CE"
    assert pos["manual_virtual_mode"] is True
    assert pos["strategy_mode"] == "MANUAL_VIRTUAL_DESK"
    assert pos["decision_engine"] == "MANUAL_VIRTUAL_DESK"


def test_emergency_cool_suppresses_cold_stock_prediction_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["performance_mode"] = "emergency_cool"
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            ce_conf=41.0,
            pe_conf=39.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=138.0,
        ),
        "BANKNIFTY": _opening_row(
            symbol="BANKNIFTY",
            strike=52000.0,
            ce_conf=37.0,
            pe_conf=35.0,
            selected_side="PE",
            selected_ltp=410.0,
            ce_ltp=405.0,
            pe_ltp=410.0,
        ),
        "RELIANCE": _opening_row(
            symbol="RELIANCE",
            strike=1410.0,
            ce_conf=43.0,
            pe_conf=40.0,
            selected_side="CE",
            selected_ltp=13.05,
            ce_ltp=13.05,
            pe_ltp=9.0,
        ),
    }
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY", "BANKNIFTY", "RELIANCE"])
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")

    due_symbols = gateway._prediction_priority_symbols(now_ts=datetime.now().timestamp())

    assert due_symbols == ["NIFTY", "BANKNIFTY"]


def test_low_cpu_keeps_issue_auto_backfill_enabled_when_config_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["performance_mode"] = "low_cpu"
    gateway.state["config"]["issue_auto_backfill_enabled"] = True

    tuning = gateway._effective_runtime_tuning(gateway.state["config"])

    assert tuning["mode"] == "low_cpu"
    assert tuning["issue_auto_backfill_enabled"] is True
    assert tuning["issue_auto_backfill_interval_sec"] >= 420.0


def test_effective_runtime_tuning_applies_warm_timeout_relief_without_mode_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(
        gateway,
        "_active_symbols",
        lambda: ["NIFTY", "BANKNIFTY", "RELIANCE", "ICICIBANK", "HDFCBANK", "SBIN"],
    )
    now_ts = time.time()
    for sym in ("NIFTY", "ICICIBANK", "HDFCBANK"):
        gateway._record_prediction_timeout_event(sym, at_ts=now_ts)

    tuning = gateway._effective_runtime_tuning(gateway.state["config"])
    relief = tuning["prediction_timeout_relief"]

    assert tuning["mode"] == "normal"
    assert relief["active"] is True
    assert relief["level"] == "warm"
    assert tuning["pred_sync_sec"] == pytest.approx(12.0)
    assert tuning["prediction_batch_size"] == 3
    assert tuning["prediction_timeout_cooldown_sec"] == pytest.approx(22.0)


def test_effective_runtime_tuning_applies_hot_timeout_relief_without_cold_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(
        gateway,
        "_active_symbols",
        lambda: [
            "NIFTY",
            "BANKNIFTY",
            "RELIANCE",
            "ICICIBANK",
            "HDFCBANK",
            "SBIN",
            "AXISBANK",
            "KOTAKBANK",
        ],
    )
    now_ts = time.time()
    for sym in ("NIFTY", "BANKNIFTY", "ICICIBANK", "HDFCBANK", "SBIN", "RELIANCE"):
        gateway._record_prediction_timeout_event(sym, at_ts=now_ts)

    tuning = gateway._effective_runtime_tuning(gateway.state["config"])
    relief = tuning["prediction_timeout_relief"]
    batch_size, timeout_sec = gateway._prediction_cycle_budget(
        "MARKET",
        symbol_count=8,
        timeout_ratio=float(relief["pressure"]["timeout_ratio"]),
    )

    assert tuning["mode"] == "normal"
    assert relief["active"] is True
    assert relief["level"] == "hot"
    assert tuning["pred_sync_sec"] == pytest.approx(14.0)
    assert tuning["prediction_batch_size"] == 2
    assert tuning["prediction_timeout_cooldown_sec"] == pytest.approx(
        min(float(gateway.state["config"]["prediction_timeout_cooldown_sec"]), 35.0)
    )
    assert batch_size == 2
    assert timeout_sec >= float(gateway.state["config"]["prediction_call_timeout_sec"])


def test_recent_prediction_timeout_pressure_recovers_after_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY", "BANKNIFTY", "RELIANCE"])
    gateway._record_prediction_timeout_event("NIFTY", at_ts=100.0)
    gateway._record_prediction_timeout_event("BANKNIFTY", at_ts=110.0)

    pressure = gateway._recent_prediction_timeout_pressure(
        now_ts=400.0,
        cfg={"prediction_timeout_pressure_window_sec": 180.0},
    )
    relief = gateway._prediction_timeout_relief(
        {
            "prediction_timeout_auto_relief_enabled": True,
            "prediction_timeout_pressure_window_sec": 180.0,
            "prediction_timeout_relief_warm_count": 3,
            "prediction_timeout_relief_warm_unique_symbols": 2,
            "prediction_timeout_relief_hot_count": 6,
            "prediction_timeout_relief_hot_unique_symbols": 4,
        }
    )

    assert pressure["active"] is False
    assert pressure["timeout_count"] == 0
    assert relief["active"] is False


def test_recent_prediction_timeout_pressure_tracks_reason_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(gateway, "_active_symbols", lambda: ["NIFTY", "BANKNIFTY", "RELIANCE"])
    now_ts = time.time()
    gateway._record_prediction_timeout_event("NIFTY", at_ts=now_ts, reason="Timeout(10.0s):pair_refresh_wait")
    gateway._record_prediction_timeout_event("BANKNIFTY", at_ts=now_ts, reason="Timeout(10.0s):pair_truth_wait")
    gateway._record_prediction_timeout_event("RELIANCE", at_ts=now_ts, reason="Timeout(10.0s):pair_refresh_wait")

    pressure = gateway._recent_prediction_timeout_pressure(
        now_ts=now_ts,
        cfg={"prediction_timeout_pressure_window_sec": 180.0},
    )

    assert pressure["timeout_count"] == 3
    assert pressure["reason_counts"]["pair_refresh_wait"] == 2
    assert pressure["reason_counts"]["pair_truth_wait"] == 1
    assert pressure["dominant_reason"] == "pair_refresh_wait"


def test_daily_learning_summary_includes_prediction_timeout_breakdown(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = datetime(2026, 4, 6, 15, 35, 0)
            if tz is not None:
                return base.replace(tzinfo=tz)
            return base

    monkeypatch.setattr(live_gateway_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(live_gateway_module, "TRADE_LEARNING_DAILY_PATH", tmp_path / "live_trade_learning_daily.json")
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["closed_trades"] = [
        {
            "symbol": "NIFTY",
            "opened_at": "2026-04-06T10:32:00+05:30",
            "closed_at": "2026-04-06T10:48:00+05:30",
            "entry_price": 120.0,
            "pnl": 250.0,
        },
        {
            "symbol": "BANKNIFTY",
            "opened_at": "2026-04-06T13:05:00+05:30",
            "closed_at": "2026-04-06T13:22:00+05:30",
            "entry_price": 210.0,
            "pnl": -125.0,
        },
    ]
    now_ts = time.time()
    gateway._record_prediction_timeout_event("NIFTY", at_ts=now_ts, reason="Timeout(10.0s):pair_refresh_wait")
    gateway._record_prediction_timeout_event("RELIANCE", at_ts=now_ts, reason="Timeout(10.0s):source_truth_mixed")

    gateway._refresh_daily_learning_summary()

    summary = gateway.state["learning"]["daily_summary"]
    timeout_summary = summary["prediction_timeout_summary"]
    assert summary["trade_count"] == 2
    assert timeout_summary["timeout_count"] == 2
    assert timeout_summary["reason_counts"]["pair_refresh_wait"] == 1
    assert timeout_summary["reason_counts"]["source_truth_mixed"] == 1
    assert timeout_summary["active"] is True


def test_daily_learning_summary_preserves_opening_window_pair_truth_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = datetime(2026, 4, 7, 16, 5, 0)
            if tz is not None:
                return base.replace(tzinfo=tz)
            return base

    monkeypatch.setattr(live_gateway_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(live_gateway_module, "TRADE_LEARNING_DAILY_PATH", tmp_path / "live_trade_learning_daily.json")
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.state["learning"]["opening_window_pair_truth_summary"] = {
        "scope": "opening_window_pair_truth_v1",
        "session_date": "2026-04-07",
        "window_label": "09:15-10:30",
        "samples": 12,
        "max_one_sided_live_rows": 7,
        "max_pair_truth_fail_rows": 9,
        "max_source_mixed_rows": 5,
        "top_one_sided_symbols": [{"symbol": "NIFTY", "samples": 8}],
    }

    gateway._refresh_daily_learning_summary()

    summary = gateway.state["learning"]["daily_summary"]
    opening = summary["opening_window_pair_truth_summary"]
    assert opening["session_date"] == "2026-04-07"
    assert opening["samples"] == 12
    assert opening["max_one_sided_live_rows"] == 7
    assert opening["max_pair_truth_fail_rows"] == 9
    assert opening["max_source_mixed_rows"] == 5
    assert opening["top_one_sided_symbols"] == [{"symbol": "NIFTY", "samples": 8}]


def test_daily_learning_summary_restores_opening_window_pair_truth_from_existing_daily_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    class _FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            base = datetime(2026, 4, 7, 16, 10, 0)
            if tz is not None:
                return base.replace(tzinfo=tz)
            return base

    daily_path = tmp_path / "live_trade_learning_daily.json"
    daily_path.write_text(
        json.dumps(
            {
                "summary_date": "2026-04-07",
                "opening_window_pair_truth_summary": {
                    "scope": "opening_window_pair_truth_v1",
                    "session_date": "2026-04-07",
                    "samples": 6,
                    "max_one_sided_live_rows": 4,
                    "top_one_sided_symbols": [{"symbol": "BANKNIFTY", "samples": 3}],
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(live_gateway_module, "datetime", _FixedDateTime)
    monkeypatch.setattr(live_gateway_module, "TRADE_LEARNING_DAILY_PATH", daily_path)
    gateway = _gateway_for_runtime_safety(monkeypatch)

    gateway._refresh_daily_learning_summary()

    opening = gateway.state["learning"]["daily_summary"]["opening_window_pair_truth_summary"]
    assert opening["session_date"] == "2026-04-07"
    assert opening["samples"] == 6
    assert opening["max_one_sided_live_rows"] == 4
    assert opening["top_one_sided_symbols"] == [{"symbol": "BANKNIFTY", "samples": 3}]


def test_classify_prediction_timeout_reason_prefers_pair_truth_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    reason = gateway._classify_prediction_timeout_reason(
        "BANKNIFTY",
        {
            "symbol": "BANKNIFTY",
            "live_side_balance_class": "PAIR",
            "live_side_balance_pair_issue": True,
        },
        timeout_sec=10.0,
    )

    assert reason == "Timeout(10.0s):pair_truth_wait"


def test_classify_prediction_timeout_reason_prefers_buyer_context_wait_for_ltp_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    now_iso = datetime.now().isoformat()

    reason = gateway._classify_prediction_timeout_reason(
        "NIFTY",
        {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "bias": "CE",
            "option_type": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "underlying": 22500.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": now_iso,
            "contract_ltp": 141.0,
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": now_iso,
        },
        timeout_sec=10.0,
    )

    assert reason == "Timeout(10.0s):buyer_context_wait"


def test_run_prediction_cycle_skips_symbol_predict_compute_on_pair_wait_timeout_pressure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["prediction_pair_wait_skip_enabled"] = True
    gateway.state["config"]["prediction_pair_wait_skip_timeout_count"] = 1
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "bias": "CE",
            "selected_side": "CE",
            "entry_block_reason": "source_truth_mixed_pair",
            "source_alignment_truth_tier": "MIXED_PAIR",
            "source_alignment_tag": "MIXED",
            "live_side_balance_pair_issue": True,
            "live_side_balance_class": "PAIR",
        }
    }
    gateway._record_prediction_timeout_event(
        "NIFTY",
        at_ts=time.time(),
        reason="Timeout(10.0s):source_truth_mixed",
    )
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_priority_symbols", lambda now_ts=None: ["NIFTY"])
    monkeypatch.setattr(gateway, "_symbol_batch", lambda symbols, batch_size, cursor_attr=None: list(symbols))
    monkeypatch.setattr(gateway, "_prediction_cycle_budget", lambda *args, **kwargs: (1, 10.0))
    monkeypatch.setattr(gateway, "_ensure_pred_executor", lambda: None)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_mark_prediction_due", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_annotate_live_side_balance_row", lambda *args, **kwargs: {})
    monkeypatch.setattr(gateway, "_annotate_row_source_truth", lambda row: {})
    monkeypatch.setattr(gateway, "_refresh_source_truth_auto_gate_reasons", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_sanitize_market_row_side_metrics", lambda _sym, row: row)

    calls = {"count": 0}

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        calls["count"] += 1
        return {}

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

    asyncio.run(gateway._run_prediction_cycle())

    row_after = gateway.state["market"]["NIFTY"]
    assert calls["count"] == 0
    assert row_after["prediction_wait_skip_active"] is True
    assert row_after["prediction_wait_skip_reason"] == "source_truth_mixed_pair"
    assert row_after["prediction_wait_skip_timeout_count"] >= 1
    assert not any(str(err).startswith("step_prediction_symbol:NIFTY") for err in gateway.state.get("errors", []))


def test_run_prediction_cycle_does_not_skip_pair_wait_when_position_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["prediction_pair_wait_skip_enabled"] = True
    gateway.state["config"]["prediction_pair_wait_skip_timeout_count"] = 1
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "trade": "AVOID",
            "bias": "CE",
            "selected_side": "CE",
            "entry_block_reason": "source_truth_mixed_pair",
            "source_alignment_truth_tier": "MIXED_PAIR",
            "source_alignment_tag": "MIXED",
            "live_side_balance_pair_issue": True,
            "live_side_balance_class": "PAIR",
        }
    }
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "entry_price": 100.0,
        }
    }
    gateway._record_prediction_timeout_event(
        "NIFTY",
        at_ts=time.time(),
        reason="Timeout(10.0s):source_truth_mixed",
    )
    monkeypatch.setattr(gateway, "_prediction_loop_mode", lambda: "MARKET")
    monkeypatch.setattr(gateway, "_prediction_priority_symbols", lambda now_ts=None: ["NIFTY"])
    monkeypatch.setattr(gateway, "_symbol_batch", lambda symbols, batch_size, cursor_attr=None: list(symbols))
    monkeypatch.setattr(gateway, "_prediction_cycle_budget", lambda *args, **kwargs: (1, 10.0))
    monkeypatch.setattr(gateway, "_ensure_pred_executor", lambda: None)
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    monkeypatch.setattr(gateway, "_mark_prediction_due", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_annotate_live_side_balance_row", lambda *args, **kwargs: {})
    monkeypatch.setattr(gateway, "_annotate_row_source_truth", lambda row: {})
    monkeypatch.setattr(gateway, "_refresh_source_truth_auto_gate_reasons", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_sanitize_market_row_side_metrics", lambda _sym, row: row)

    calls = {"count": 0}

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        calls["count"] += 1
        return {}

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

    asyncio.run(gateway._run_prediction_cycle())

    row_after = gateway.state["market"]["NIFTY"]
    assert calls["count"] == 1
    assert row_after["prediction_wait_skip_active"] is False
    assert row_after["prediction_wait_skip_reason"] == ""
    assert row_after["prediction_wait_skip_timeout_count"] == 0


def test_manual_virtual_trade_uses_official_stock_lot_size_and_defaults_to_one_lot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "SBIN": _opening_row(
            symbol="SBIN",
            expiry="2026-03-30",
            strike=1030.0,
            ce_conf=52.0,
            pe_conf=41.0,
            selected_side="CE",
            selected_ltp=35.10,
            ce_ltp=35.10,
            pe_ltp=3.35,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "SBIN", "side": "CE"}
        )
    )

    assert out["ok"] is True
    pos = gateway.state["positions"]["SBIN"]
    assert pos["lot_size"] == 750
    assert pos["lots"] == 1
    assert pos["qty"] == 750
    assert pos["quantity_freeze"] == 22500
    assert pos["contract_truth_complete"] is True
    assert pos["contract_truth_source"] == "virtual_contract_truth_file"
    assert pos["manual_virtual_requested_lots"] == 1
    assert pos["manual_virtual_requested_lots_clamped"] is False
    assert pos["manual_virtual_reliability_grade"] == "A"


def test_manual_virtual_trade_accepts_custom_lots_and_clamps_to_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(
        gateway,
        "_resolve_virtual_contract_truth",
        lambda *args, **kwargs: {
            "lot_size": 75,
            "quantity_freeze": 1800,
            "exchange": "NSE",
            "source": "TEST_CONTRACT_TRUTH",
            "complete": True,
            "freeze_known": True,
            "note": "fixture",
            "max_lots_by_freeze": 24,
        },
    )
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE", "lots": 99}
        )
    )

    assert out["ok"] is True
    pos = gateway.state["positions"]["NIFTY"]
    assert pos["lot_size"] == 65
    assert pos["quantity_freeze"] == 1800
    assert pos["dynamic_risk"]["max_lots_by_freeze"] == 27
    assert pos["dynamic_risk"]["max_lots_by_risk"] == 7
    assert pos["lots"] == 7
    assert pos["qty"] == 455
    assert pos["manual_virtual_requested_lots"] == 99
    assert pos["manual_virtual_requested_lots_clamped"] is True
    assert pos["manual_virtual_reliability_grade"] == "A"


def test_manual_virtual_trade_records_full_charge_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is True
    pos = gateway.state["positions"]["NIFTY"]
    assert pos["virtual_charge_model_version"] == "india_option_cost_v1"
    assert pos["entry_charges_total"] > pos["entry_brokerage_paid"]
    assert pos["entry_charge_breakdown"]["brokerage"] == pytest.approx(20.0)
    assert pos["entry_charge_breakdown"]["stamp_duty"] > 0.0
    assert pos["entry_charge_breakdown"]["gst"] > 0.0
    assert pos["mark_to_close_charges_total"] > 0.0
    assert pos["mark_to_close_charge_breakdown"]["stt"] > 0.0


def test_virtual_fill_engine_prefers_ask_touch_and_applies_depth_walk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    fill = gateway._virtual_fill_execution(
        100.0,
        300,
        "BUY",
        context={
            "contract_bid_price": 99.5,
            "contract_ask_price": 100.5,
            "contract_bid_qty": 100,
            "contract_ask_qty": 100,
            "lot_size": 50,
        },
    )

    assert fill["used_bid_ask"] is True
    assert fill["fill_mode"] == "ASK_TOUCH_DEPTH_WALK"
    assert fill["base_quote_price"] == pytest.approx(100.5)
    assert float(fill["depth_walk_pct"]) > 0.0
    assert float(fill["exec_price"]) > 100.5


def test_virtual_fill_engine_slices_on_freeze_and_touch_depth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    fill = gateway._virtual_fill_execution_sliced(
        100.0,
        5000,
        "BUY",
        context={
            "contract_bid_price": 99.5,
            "contract_ask_price": 100.5,
            "contract_bid_qty": 900,
            "contract_ask_qty": 900,
            "lot_size": 50,
            "quantity_freeze": 1800,
        },
    )

    assert fill["sliced"] is True
    assert fill["slice_count"] == 6
    assert fill["order_count"] == 6
    assert fill["slice_qty_limit"] == 900
    assert fill["slice_sizes"] == [900, 900, 900, 900, 900, 500]
    assert "FREEZE" in fill["slice_reasons"]
    assert "TOUCH_DEPTH" in fill["slice_reasons"]
    assert float(fill["exec_price"]) > 100.5


def test_virtual_mtm_pnl_uses_full_close_now_charge_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    pos = {
        "entry_price": 100.0,
        "qty": 50,
        "entry_charges_total": 31.25,
        "contract_exchange": "NSE",
    }

    mtm = gateway._virtual_mtm_pnl(pos, 110.0)
    exit_exec = gateway._effective_exit_price(110.0)
    exit_breakdown = gateway._virtual_charge_breakdown(exit_exec, 50, "SELL", "NSE")
    expected = round((float(exit_exec) - 100.0) * 50.0 - 31.25 - float(exit_breakdown["total"]), 2)

    assert mtm == pytest.approx(expected)
    assert pos["mark_to_close_charges_total"] == pytest.approx(float(exit_breakdown["total"]))


def test_virtual_mtm_pnl_manual_virtual_ignores_stale_dislocated_book(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    pos = {
        "entry_price": 100.0,
        "qty": 50,
        "entry_charges_total": 31.25,
        "contract_exchange": "NSE",
        "manual_virtual_mode": True,
        "contract_bid_price": 80.0,
        "contract_ask_price": 81.0,
        "contract_bid_qty": 900,
        "contract_ask_qty": 900,
        "contract_tbq": 1800.0,
        "contract_tsq": 1800.0,
    }

    mtm = gateway._virtual_mtm_pnl(pos, 110.0)
    exit_exec = gateway._effective_exit_price(110.0)
    exit_breakdown = gateway._virtual_charge_breakdown(exit_exec, 50, "SELL", "NSE")
    expected = round((float(exit_exec) - 100.0) * 50.0 - 31.25 - float(exit_breakdown["total"]), 2)

    assert mtm == pytest.approx(expected)
    assert pos["manual_virtual_mark_to_close_book_ignored"] is True
    assert pos["manual_virtual_mark_to_close_book_ignored_reason"] == "stale_book_dislocation"
    assert pos["manual_virtual_mark_to_close_book_mid_gap_pct"] > 12.0
    assert pos["mark_to_close_fill_mode"] == "LTP_PLUS_SPREAD"


def test_manual_virtual_trade_uses_freeze_slicing_not_freeze_clamp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["capital_per_trade"] = 10_000_000.0
    gateway.state["config"]["risk_per_trade_pct"] = 100.0
    row = _opening_row(
        symbol="NIFTY",
        expiry="2026-03-30",
        strike=22550.0,
        ce_conf=55.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=148.0,
    )
    row["contract_bid_price"] = 140.5
    row["contract_ask_price"] = 141.0
    row["contract_bid_qty"] = 2600
    row["contract_ask_qty"] = 2600
    gateway.state["market"] = {"NIFTY": row}
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE", "lots": 30}
        )
    )

    assert out["ok"] is True
    pos = gateway.state["positions"]["NIFTY"]
    assert pos["dynamic_risk"]["max_lots_by_freeze"] == 27
    assert pos["lots"] == 30
    assert pos["qty"] == 1950
    assert pos["manual_virtual_requested_lots_clamped"] is False
    assert pos["entry_sliced"] is True
    assert pos["entry_slice_count"] == 2
    assert pos["entry_order_count"] == 2
    assert pos["entry_slice_qty_limit"] == 1755
    assert pos["entry_slice_sizes"] == [1755, 195]
    assert pos["entry_charge_breakdown"]["order_count"] == 2
    assert pos["entry_charge_breakdown"]["brokerage"] == pytest.approx(40.0)
    assert "FREEZE" in pos["entry_slice_reasons"]
    assert pos["manual_virtual_reliability_grade"] == "A"


def test_manual_virtual_trade_blocks_during_preopen_review_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_market_session_phase", lambda: "PREOPEN")
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: False)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "market_preopen_review_only"
    row = gateway.state["market"]["NIFTY"]
    assert row["entry_block_reason"] == "signal_not_allowed"
    assert row["manual_virtual_entry_block_reason"] == "market_preopen_review_only"


def test_auto_trade_entry_guard_reason_blocks_when_execution_latency_is_unsafe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["auto_trade_entry_start_hhmm"] = "00:00"
    stale_iso = (datetime.now() - timedelta(seconds=40)).isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": stale_iso,
            "underlying_updated_at": stale_iso,
        }
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"connected": False})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"connected": False})

    reason = gateway._auto_trade_entry_guard_reason()

    assert reason == "execution_transport_stale"


def test_auto_trade_entry_guard_reason_uses_symbol_scope_when_other_symbols_are_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["auto_trade_entry_start_hhmm"] = "00:00"
    gateway.state["config"]["execution_latency_stale_row_ratio"] = 0.4
    stale_iso = (datetime.now() - timedelta(seconds=40)).isoformat()
    fresh_iso = datetime.now().isoformat()
    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": fresh_iso,
            "underlying_updated_at": fresh_iso,
        },
        "RELIANCE": {
            "symbol": "RELIANCE",
            "contract_source": "DHAN_WS_LIVE",
            "contract_updated_at": stale_iso,
            "underlying_updated_at": stale_iso,
        },
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_market_hard_stop_reason", lambda: "")
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"connected": True, "last_message_at": fresh_iso})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"connected": True, "last_message_at": fresh_iso})

    global_snap = gateway._execution_latency_snapshot(
        rows=[gateway.state["market"]["NIFTY"], gateway.state["market"]["RELIANCE"]],
        runtime_health={
            "dhan_ws": {"connected": True, "last_message_at": fresh_iso},
            "upstox_ws": {"connected": True, "last_message_at": fresh_iso},
        },
        market_open_now=True,
    )
    assert global_snap["reason"] == "execution_quote_latency_burst"

    reason = gateway._auto_trade_entry_guard_reason(symbol="NIFTY")

    assert reason == ""


def test_manual_virtual_trade_blocks_when_execution_latency_guard_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    stale_iso = (datetime.now() - timedelta(seconds=40)).isoformat()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    gateway.state["market"]["NIFTY"]["contract_updated_at"] = stale_iso
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(gateway, "_dhan_ws_health", lambda: {"connected": False})
    monkeypatch.setattr(gateway, "_upstox_ws_health", lambda: {"connected": False})

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "execution_transport_stale"


def test_manual_virtual_trade_blocks_when_same_day_context_is_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)
    monkeypatch.setattr(
        gateway,
        "_stale_trade_block_reason",
        lambda symbol=None, freshness=None: "data_stale_intraday_age_5100s",
    )

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "data_stale_intraday_age_5100s"
    assert gateway.state["positions"] == {}
    row_after = gateway.state["market"]["NIFTY"]
    assert row_after["manual_virtual_entry_block_reason"] == "data_stale_intraday_age_5100s"


def test_manual_virtual_trade_blocks_when_contract_truth_has_no_lot_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "FAKESYM": _opening_row(
            symbol="FAKESYM",
            expiry="2026-03-30",
            strike=123.0,
            ce_conf=52.0,
            pe_conf=49.0,
            selected_side="CE",
            selected_ltp=11.0,
            ce_ltp=11.0,
            pe_ltp=10.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "FAKESYM", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "manual_virtual_missing_lot_size"
    assert gateway.state["positions"] == {}


def test_manual_virtual_position_ignores_selected_signal_repricing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=52.0,
            pe_conf=61.0,
            selected_side="PE",
            selected_ltp=148.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    opened = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert opened["ok"] is True
    initial_ltp = float(gateway.state["positions"]["NIFTY"]["ltp"])
    signal = _trend_signal(
        side="PE",
        conf_pct=70.0,
        current_price=148.0,
        selected_side="PE",
        is_trade_allowed=False,
    )

    gateway._apply_auto_trade("NIFTY", signal, allow_live_fetch=False)

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["option_type"] == "CE"
    assert pos["manual_virtual_mode"] is True
    assert pos["ltp"] == pytest.approx(initial_ltp)
    assert gateway.state["closed_trades"] == []


def test_api_control_open_manual_virtual_trade_blocks_thin_contract_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        ce_conf=49.0,
        pe_conf=47.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=148.0,
    )
    row["live_side_balance_issue"] = True
    row["live_side_balance_class"] = "THIN"
    gateway.state["market"] = {"NIFTY": row}
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "manual_virtual_thin_contract_truth"
    assert gateway.state["positions"] == {}
    row_after = gateway.state["market"]["NIFTY"]
    assert row_after["entry_block_reason"] == "signal_not_allowed"
    assert row_after["manual_virtual_entry_block_reason"] == "manual_virtual_thin_contract_truth"


def test_api_control_open_manual_virtual_trade_blocks_one_sided_contract_truth_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        ce_conf=49.0,
        pe_conf=47.0,
        selected_side="CE",
        selected_ltp=141.0,
        ce_ltp=141.0,
        pe_ltp=148.0,
    )
    row["live_side_balance_issue"] = True
    row["live_side_balance_class"] = "ONE_SIDED"
    gateway.state["market"] = {"NIFTY": row}
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    out = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )

    assert out["ok"] is False
    assert out["error"] == "manual_virtual_thin_contract_truth"
    assert gateway.state["positions"] == {}


def test_api_control_close_manual_virtual_trade_closes_existing_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    opened = asyncio.run(
        live_gateway_module.api_control(
            {"action": "open_manual_virtual_trade", "symbol": "NIFTY", "side": "CE"}
        )
    )
    assert opened["ok"] is True
    assert "NIFTY" in gateway.state["positions"]
    row_after_open = gateway.state["market"]["NIFTY"]
    assert row_after_open.get("manual_virtual_entry_block_reason", "") == ""

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (155.0, "DHAN_WS_LIVE")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

    closed = asyncio.run(
        live_gateway_module.api_control(
            {"action": "close_manual_virtual_trade", "symbol": "NIFTY"}
        )
    )

    assert closed["ok"] is True
    assert closed["status"] == "manual_virtual_closed"
    assert "NIFTY" not in gateway.state["positions"]
    trade = gateway.state["closed_trades"][-1]
    assert trade["decision_engine"] == "MANUAL_VIRTUAL_DESK"
    assert trade["entry_charges_total"] > trade["entry_brokerage_paid"]
    assert trade["exit_charges_total"] > 0.0
    assert trade["charges_total"] == pytest.approx(
        float(trade["entry_charges_total"]) + float(trade["exit_charges_total"])
    )
    assert trade["exit_charge_breakdown"]["stt"] > 0.0


def test_market_close_auto_exit_closes_intraday_manual_virtual_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=155.0,
            ce_ltp=155.0,
            pe_ltp=148.0,
        )
    }
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "entry_price_quote": 141.0,
            "ltp": 141.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "target_price": 180.0,
            "stop_price": 130.0,
            "manual_virtual_mode": True,
            "contract_exchange": "NSE",
            "entry_charges_total": 10.0,
            "entry_charge_breakdown": {"brokerage": 10.0, "total": 10.0},
        }
    }

    closed = gateway._auto_close_intraday_positions_on_market_close()

    assert closed == 1
    assert gateway.state["positions"] == {}
    trade = gateway.state["closed_trades"][-1]
    assert trade["exit_reason"] == "MARKET_CLOSE_AUTO_EXIT"
    assert trade["decision_engine"] == "MANUAL_VIRTUAL_DESK"


def test_market_close_auto_exit_preserves_long_term_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "ltp": 155.0,
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "target_price": 220.0,
            "stop_price": 120.0,
            "long_term_mode": True,
            "trade_horizon": "LONG_TERM",
            "contract_exchange": "NSE",
        }
    }

    closed = gateway._auto_close_intraday_positions_on_market_close()

    assert closed == 0
    assert "NIFTY" in gateway.state["positions"]


def test_refresh_open_positions_ltp_skips_market_fallback_for_manual_opposite_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=52.0,
            pe_conf=61.0,
            selected_side="PE",
            selected_ltp=148.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "entry_price_quote": 141.0,
            "ltp": 141.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 130.0,
            "target_price": 160.0,
            "manual_virtual_mode": True,
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (None, "")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)
    monkeypatch.setattr(gateway, "_db_latest_contract_price", lambda *args, **kwargs: None)

    asyncio.run(gateway._refresh_open_positions_ltp())

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["ltp"] == pytest.approx(141.0)
    assert pos["ltp_source"] == "MANUAL_ENTRY"
    assert pos["manual_virtual_quote_reliability"] == "STALE HOLD"
    assert pos["manual_virtual_reliability_grade"] == "D"


def test_refresh_open_positions_ltp_keeps_market_fallback_for_matching_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=145.0,
            ce_ltp=145.0,
            pe_ltp=148.0,
        )
    }
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "entry_price_quote": 141.0,
            "ltp": 141.0,
            "ltp_source": "ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 130.0,
            "target_price": 160.0,
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (None, "")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)
    monkeypatch.setattr(gateway, "_db_latest_contract_price", lambda *args, **kwargs: None)

    asyncio.run(gateway._refresh_open_positions_ltp())

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["ltp"] == pytest.approx(145.0)
    assert pos["ltp_source"] == "MARKET_FALLBACK"


def test_refresh_open_positions_ltp_manual_virtual_ignores_db_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "entry_price_quote": 141.0,
            "ltp": 141.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 130.0,
            "target_price": 160.0,
            "manual_virtual_mode": True,
            "manual_virtual_last_live_ltp": 141.0,
            "manual_virtual_last_live_source": "DHAN_WS_LIVE",
            "manual_virtual_last_live_at": datetime.now().isoformat(),
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (199.0, "DB_FALLBACK")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

    asyncio.run(gateway._refresh_open_positions_ltp())

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["ltp"] == pytest.approx(141.0)
    assert pos["ltp_source"] == "MANUAL_ENTRY"
    assert pos["manual_virtual_quote_reliability"] == "STALE HOLD"
    assert pos["manual_virtual_reliability_grade"] == "D"


def test_refresh_open_positions_ltp_manual_virtual_exact_live_refreshes_contract_reality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        ce_conf=55.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=110.0,
        ce_ltp=110.0,
        pe_ltp=101.0,
    )
    row["contract_bid_price"] = 109.0
    row["contract_ask_price"] = 110.0
    row["contract_bid_qty"] = 320
    row["contract_ask_qty"] = 280
    row["contract_tbq"] = 900.0
    row["contract_tsq"] = 840.0
    gateway.state["market"] = {"NIFTY": row}
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 100.0,
            "entry_price_quote": 100.0,
            "ltp": 100.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 90.0,
            "target_price": 160.0,
            "contract_exchange": "NSE",
            "contract_bid_price": 92.0,
            "contract_ask_price": 93.0,
            "contract_bid_qty": 10,
            "contract_ask_qty": 10,
            "manual_virtual_mode": True,
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (110.0, "DHAN_WS_LIVE")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)
    monkeypatch.setattr(gateway, "_manual_virtual_adjust_position", lambda pos: None)
    monkeypatch.setattr(gateway, "_manual_virtual_close_if_needed", lambda *args, **kwargs: None)

    asyncio.run(gateway._refresh_open_positions_ltp())

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["contract_bid_price"] == pytest.approx(109.0)
    assert pos["contract_ask_price"] == pytest.approx(110.0)
    assert pos["contract_bid_qty"] == 320
    assert pos["contract_ask_qty"] == 280
    assert pos["ltp"] == pytest.approx(110.0)
    assert pos["ltp_source"] == "DHAN_WS_LIVE"
    assert pos["manual_virtual_quote_reliability"] == "LIVE EXACT"
    assert pos["mtm_pnl"] > 0.0


def test_refresh_open_positions_ltp_manual_virtual_exact_live_uses_quote_meta_when_row_book_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    row = _opening_row(
        ce_conf=55.0,
        pe_conf=42.0,
        selected_side="CE",
        selected_ltp=110.0,
        ce_ltp=110.0,
        pe_ltp=101.0,
    )
    row["contract_bid_price"] = None
    row["contract_ask_price"] = None
    row["contract_bid_qty"] = None
    row["contract_ask_qty"] = None
    gateway.state["market"] = {"NIFTY": row}
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 100.0,
            "entry_price_quote": 100.0,
            "ltp": 100.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 90.0,
            "target_price": 160.0,
            "contract_exchange": "NSE",
            "contract_bid_price": 92.0,
            "contract_ask_price": 93.0,
            "contract_bid_qty": 10,
            "contract_ask_qty": 10,
            "manual_virtual_mode": True,
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (110.0, "UPSTOX_LIVE")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)
    monkeypatch.setattr(
        gateway,
        "_recent_option_quote_meta",
        lambda contract_key, max_age_sec: {
            "price": 110.0,
            "source": "UPSTOX_LIVE",
            "age_sec": 0.5,
            "bid": 109.0,
            "ask": 110.0,
            "bid_qty": 320,
            "ask_qty": 280,
            "tbq": 900.0,
            "tsq": 840.0,
        },
    )
    monkeypatch.setattr(gateway, "_manual_virtual_adjust_position", lambda pos: None)
    monkeypatch.setattr(gateway, "_manual_virtual_close_if_needed", lambda *args, **kwargs: None)

    asyncio.run(gateway._refresh_open_positions_ltp())

    pos = gateway.state["positions"]["NIFTY"]
    assert pos["contract_bid_price"] == pytest.approx(109.0)
    assert pos["contract_ask_price"] == pytest.approx(110.0)
    assert pos["contract_bid_qty"] == 320
    assert pos["contract_ask_qty"] == 280
    assert pos["contract_tbq"] == pytest.approx(900.0)
    assert pos["contract_tsq"] == pytest.approx(840.0)
    assert pos["mtm_pnl"] > 0.0


def test_manual_virtual_quote_state_assigns_match_grade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    pos = {
        "contract_truth_complete": True,
        "manual_virtual_review_only": False,
    }

    gateway._manual_virtual_update_quote_state(
        pos,
        145.0,
        "MARKET_FALLBACK",
        note="Matching market row contract live quote",
    )

    assert pos["manual_virtual_quote_reliability"] == "LIVE MATCH"
    assert pos["manual_virtual_reliability_grade"] == "B"


def test_manual_virtual_close_position_rejects_unreliable_exit_quote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["positions"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "option_type": "CE",
            "expiry": "2026-03-24",
            "strike": 22550.0,
            "contract_key": "NIFTY|CE|2026-03-24|22550",
            "entry_price": 141.0,
            "entry_price_quote": 141.0,
            "ltp": 141.0,
            "ltp_source": "MANUAL_ENTRY",
            "qty": 50,
            "opened_at": datetime.now().isoformat(),
            "stop_price": 130.0,
            "target_price": 160.0,
            "manual_virtual_mode": True,
        }
    }

    async def _fake_thread_call_with_timeout(*args, **kwargs):
        return (199.0, "DB_FALLBACK")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

    ok, reason = asyncio.run(gateway._manual_virtual_close_position("NIFTY"))

    assert ok is False
    assert reason == "manual_virtual_exit_quote_unreliable"
    assert gateway.state["closed_trades"] == []


def test_manual_virtual_position_uses_buyer_trail_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    pos = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "entry_price_quote": 100.0,
        "ltp": 140.0,
        "high_ltp": 160.0,
        "low_ltp": 100.0,
        "qty": 50,
        "stop_price": 94.0,
        "target_price": 112.0,
        "trail_active": False,
        "manual_virtual_mode": True,
    }

    gateway._auto_adjust_position(pos, signal=_trend_signal(side="PE", conf_pct=70.0, current_price=180.0))

    assert pos["trail_active"] is True
    assert pos["stop_price"] > 100.0
    assert pos["target_price"] >= 200.0
    assert pos["manual_virtual_peak_gain_pct"] == pytest.approx(60.0)
    assert pos["manual_virtual_primary_done"] is True
    assert pos["manual_virtual_stage"] == "RUNNER_TO_2X"


def test_manual_virtual_open_position_uses_dedicated_buyer_risk_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    monkeypatch.setattr(
        gateway,
        "_resolve_virtual_contract_truth",
        lambda *args, **kwargs: {
            "lot_size": 75,
            "quantity_freeze": 1800,
            "exchange": "NSE",
            "source": "TEST_CONTRACT_TRUTH",
            "complete": True,
            "freeze_known": True,
            "note": "fixture",
            "max_lots_by_freeze": 24,
        },
    )
    monkeypatch.setattr(gateway, "_stale_trade_block_reason", lambda *args, **kwargs: "")
    gateway.state["market"] = {
        "NIFTY": _opening_row(
            symbol="NIFTY",
            expiry="2026-03-30",
            strike=22550.0,
            ce_conf=55.0,
            pe_conf=42.0,
            selected_side="CE",
            selected_ltp=141.0,
            ce_ltp=141.0,
            pe_ltp=148.0,
        )
    }
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda now_dt=None: True)

    ok, reason, pos = gateway._manual_virtual_open_position("NIFTY", "CE", requested_lots=1)

    assert ok is True
    assert reason == ""
    assert pos is not None
    assert pos["manual_virtual_manager_mode"] == "BUYER_TRAIL_EXACT_LIVE"
    assert pos["target_price"] >= float(pos["entry_price"]) * 1.50
    assert pos["stop_price"] < (float(pos["entry_price"]) * 0.95)
    assert pos["manual_virtual_exit_plan"]["warmup_target_pct"] == pytest.approx(20.0)
    assert pos["manual_virtual_exit_plan"]["post_primary_trail_gap_pct"] == pytest.approx(12.0)
    assert pos["manual_virtual_exit_plan"]["primary_target_pct"] == pytest.approx(50.0)
    assert pos["manual_virtual_exit_plan"]["secondary_target_pct"] == pytest.approx(100.0)


def test_apply_live_target_policy_uses_nifty_regime_target_for_short_dte_otm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_target_policy_enabled"] = True
    gateway.state["config"]["live_target_policy_mode"] = "nifty_dte_moneyness_ladder_v1"
    gateway.state["config"]["live_target_gain_mult"] = 1.25

    out = gateway._apply_live_target_policy(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "target_gain_%": 4.0,
            "model_stoploss_%": -6.0,
            "selected_expiry": "2026-03-17",
            "signal_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "OTM",
            "adjusted_strike": 23150.0,
            "underlying_price": 23100.0,
        }
    )

    assert out["target_gain_%"] == pytest.approx(50.0)
    assert out["rr_ratio"] == pytest.approx(50.0 / 6.0)
    assert out["live_target_regime_key"] == "SHORT_DTE_OTM_1P5X_TO_2P0X"
    assert out["live_target_regime_dte_bucket"] == "1DTE"
    assert out["live_target_regime_moneyness_label"] == "OTM"
    assert out["live_target_primary_target_pct"] == pytest.approx(50.0)
    assert out["live_target_secondary_target_pct"] == pytest.approx(100.0)


def test_apply_live_target_policy_falls_back_to_dynamic_clip_for_non_nifty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["live_target_policy_enabled"] = True
    gateway.state["config"]["live_target_policy_mode"] = "nifty_dte_moneyness_ladder_v1"
    gateway.state["config"]["live_target_gain_mult"] = 1.25

    out = gateway._apply_live_target_policy(
        {
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "target_gain_%": 8.0,
            "model_stoploss_%": -4.0,
            "selected_expiry": "2026-03-17",
            "signal_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "OTM",
        }
    )

    assert out["target_gain_%"] == pytest.approx(10.0)
    assert "live_target_regime_key" not in out


def test_manual_virtual_exit_plan_uses_nifty_short_dte_otm_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    plan = gateway._manual_virtual_exit_plan(
        entry_price=100.0,
        option_type="PE",
        qty=150,
        lot_size=75,
        context={
            "symbol": "NIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-03-17",
            "signal_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "OTM",
        },
    )

    assert plan["warmup_target_pct"] == pytest.approx(20.0)
    assert plan["warmup_lock_pct"] == pytest.approx(8.0)
    assert plan["primary_target_pct"] == pytest.approx(50.0)
    assert plan["secondary_target_pct"] == pytest.approx(100.0)
    assert plan["post_primary_trail_gap_pct"] == pytest.approx(15.0)


def test_manual_virtual_exit_plan_uses_conservative_nifty_targets_outside_short_dte_otm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    plan = gateway._manual_virtual_exit_plan(
        entry_price=100.0,
        option_type="CE",
        qty=150,
        lot_size=75,
        context={
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-24",
            "signal_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "ITM",
        },
    )

    assert plan["warmup_target_pct"] == pytest.approx(10.0)
    assert plan["warmup_lock_pct"] == pytest.approx(4.0)
    assert plan["primary_target_pct"] == pytest.approx(20.0)
    assert plan["secondary_target_pct"] == pytest.approx(30.0)
    assert plan["post_primary_trail_gap_pct"] == pytest.approx(8.0)


def test_bottom_continuation_profile_uses_nifty_regime_priors_when_context_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()

    profile = gateway._bottom_continuation_profile(
        {
            "symbol": "NIFTY",
            "option_type": "CE",
            "selected_expiry": "2026-03-24",
            "signal_updated_at": "2026-03-16T10:00:00+05:30",
            "moneyness_label": "ITM",
            "selection_confidence_pct": 62.0,
            "contract_tradeability_score": 82.0,
            "contract_tradeability_grade": "B",
            "source_alignment_truth_tier": "PAIR_FULL",
            "live_side_balance_class": "OK",
            "feed_quality_grade": "GREEN",
            "auto_quality_pass": True,
            "threshold_pass_breakdown": {
                "direction": True,
                "spike": True,
                "score": True,
            },
        }
    )

    assert profile["manual_primary_target_pct"] == pytest.approx(20.0)
    assert profile["manual_secondary_target_pct"] == pytest.approx(30.0)
    assert profile["warmup_target_pct"] == pytest.approx(10.0)
    assert profile["objective_label"] == "NIFTY_BASE_1P2X_TO_1P3X"


def test_manual_virtual_position_books_partial_at_primary_target_when_multi_lot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    pos = {
        "symbol": "NIFTY",
        "option_type": "CE",
        "entry_price": 100.0,
        "entry_price_quote": 100.0,
        "ltp": 150.0,
        "high_ltp": 150.0,
        "low_ltp": 100.0,
        "qty": 130,
        "entry_qty": 130,
        "lot_size": 65,
        "lots": 2,
        "stop_price": 94.0,
        "target_price": 150.0,
        "trail_active": False,
        "manual_virtual_mode": True,
        "decision_engine": "MANUAL_VIRTUAL_DESK",
        "contract_exchange": "NSE",
        "entry_charges_total": 10.0,
        "entry_charge_breakdown": {"brokerage": 10.0, "total": 10.0},
    }

    gateway._auto_adjust_position(pos, signal=_trend_signal(side="CE", conf_pct=70.0, current_price=150.0))

    assert pos["manual_virtual_primary_done"] is True
    assert pos["manual_virtual_primary_booked"] is True
    assert pos["manual_virtual_primary_booked_qty"] == 65
    assert pos["qty"] == 65
    assert pos["lots"] == 1
    assert pos["target_price"] >= 200.0
    assert gateway.state["closed_trades"][-1]["decision_engine"] == "MANUAL_VIRTUAL_DESK"


def test_api_config_refreshes_effective_issue_auto_backfill_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)
    gateway.load_config()
    gateway.state["effective_issue_auto_backfill_enabled"] = False
    gateway.state["effective_issue_auto_backfill_interval_sec"] = 900.0
    gateway.state["config"]["issue_auto_backfill_enabled"] = False
    gateway.state["config"]["issue_auto_backfill_interval_sec"] = 900.0
    monkeypatch.setattr(live_gateway_module, "gateway", gateway)

    result = asyncio.run(
        live_gateway_module.api_config(
            {
                "performance_mode": "normal",
                "issue_auto_backfill_enabled": True,
                "issue_auto_backfill_market_open_only": True,
                "issue_auto_backfill_interval_sec": 300.0,
                "issue_auto_backfill_backfill_days": 2,
            }
        )
    )

    assert result["ok"] is True
    assert gateway.state["config"]["performance_mode"] == "normal"
    assert gateway.state["config"]["issue_auto_backfill_enabled"] is True
    assert gateway.state["config"]["issue_auto_backfill_interval_sec"] == pytest.approx(300.0)
    assert gateway.state["effective_issue_auto_backfill_enabled"] is True
    assert gateway.state["effective_issue_auto_backfill_interval_sec"] == pytest.approx(300.0)


def test_redacted_config_masks_top_level_broker_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_runtime_safety(monkeypatch)

    redacted = gateway._redacted_config(
        {
            "dhan": {
                "client_id": "1110480081",
                "access_token": "nested-dhan-token-secret",
                "postback_url": "nested-postback-secret",
            },
            "dhan_client_id": "1110480081",
            "dhan_access_token": "top-level-dhan-token-secret",
            "dhan_postback_url": "top-level-postback-secret",
            "upstox_api_secret": "top-level-upstox-secret",
            "upstox_access_token": "top-level-upstox-token",
        }
    )

    encoded = json.dumps(redacted, sort_keys=True)
    assert "nested-dhan-token-secret" not in encoded
    assert "top-level-dhan-token-secret" not in encoded
    assert "top-level-postback-secret" not in encoded
    assert "top-level-upstox-secret" not in encoded
    assert "top-level-upstox-token" not in encoded
    assert redacted["dhan"]["access_token"].startswith("nes***")
    assert redacted["dhan_access_token"].startswith("top***")
