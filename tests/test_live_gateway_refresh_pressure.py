from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta

import pytest

import live_gateway as live_gateway_module
from live_gateway import LiveGateway


@pytest.fixture(autouse=True)
def _isolate_runtime_trade_paths(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(live_gateway_module, "TRADE_LOG_PATH", tmp_path / "live_trade_log.jsonl")
    monkeypatch.setattr(live_gateway_module, "TRADE_LEARNING_PATH", tmp_path / "live_trade_learning.csv")
    monkeypatch.setattr(live_gateway_module, "POSITIONS_PATH", tmp_path / "live_open_positions.json")


def _gateway_for_refresh_pressure(monkeypatch: pytest.MonkeyPatch) -> LiveGateway:
    gateway = LiveGateway()
    monkeypatch.setattr(gateway, "_sync_config_from_shared_token_cache", lambda force=True: False)
    monkeypatch.setattr(gateway, "_apply_duckdb_read_mode_policy", lambda: None)
    monkeypatch.setattr(gateway, "_resolve_symbols", lambda: [])
    monkeypatch.setattr(gateway, "_active_symbols", lambda: [])
    monkeypatch.setattr(gateway, "save_config", lambda: None)
    return gateway


def test_refresh_market_dual_side_live_quotes_sets_generic_cooldown_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_refresh_pressure(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_quote_priority_symbols", lambda: ["RELIANCE"])
    monkeypatch.setattr(gateway, "_record_contract_tick", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_fast_option_quote_from_ws_cache", lambda *args, **kwargs: (None, ""))

    async def _fake_thread_call_with_timeout(fn, *args, **kwargs):
        return TimeoutError()

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _fake_thread_call_with_timeout)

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
    ckey = "RELIANCE|PE|2026-03-30|1420"

    asyncio.run(
        gateway._refresh_market_dual_side_live_quotes(
            timeout_sec=0.05,
            bootstrap_timeout_sec=0.05,
        )
    )

    assert gateway._contract_fail_until[ckey] > time.time()


def test_refresh_market_contract_ltp_uses_fast_ws_meta_before_thread_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_refresh_pressure(monkeypatch)
    gateway.load_config()
    now = datetime.now()
    fresh_iso = (now - timedelta(seconds=2)).isoformat()
    monkeypatch.setattr(gateway, "_is_market_open_now", lambda: True)
    monkeypatch.setattr(gateway, "_quote_priority_symbols", lambda: ["NIFTY"])
    monkeypatch.setattr(gateway, "_record_contract_tick", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_apply_option_flow_metrics_to_row", lambda *args, **kwargs: None)
    monkeypatch.setattr(gateway, "_fast_option_quote_from_ws_cache", lambda *args, **kwargs: (205.8, "DHAN_WS_LIVE"))

    async def _unexpected_thread_call(fn, *args, **kwargs):
        raise AssertionError("thread fetch should be skipped when fast ws/meta quote exists")

    monkeypatch.setattr(gateway, "_thread_call_with_timeout", _unexpected_thread_call)

    gateway.state["market"] = {
        "NIFTY": {
            "symbol": "NIFTY",
            "bias": "CE",
            "expiry": "2026-03-30",
            "strike": 22550.0,
            "contract_ltp": 198.4,
            "contract_source": "DB_FALLBACK",
            "contract_updated_at": fresh_iso,
            "underlying": 22542.0,
            "underlying_source": "DHAN_WS_LIVE",
            "underlying_updated_at": fresh_iso,
            "ce_contract_ltp_live": 198.4,
            "ce_contract_source_live": "DB_FALLBACK",
            "ce_contract_updated_at_live": fresh_iso,
        }
    }

    asyncio.run(gateway._refresh_market_contract_ltp())

    row = gateway.state["market"]["NIFTY"]
    assert row["contract_ltp"] == pytest.approx(205.8)
    assert row["contract_source"] == "DHAN_WS_LIVE"


def test_fetch_option_live_multi_meta_honors_generic_contract_cooldown_with_recent_ws_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway = _gateway_for_refresh_pressure(monkeypatch)
    gateway.load_config()
    gateway.state["config"]["provider_priority"] = ["dhan", "db"]
    contract_key = "NIFTY|PE|2026-04-07|22850"
    gateway._contract_fail_until[contract_key] = time.time() + 30.0
    gateway._cache_option_quote_meta(contract_key, {"price": 118.2}, "DHAN_WS_LIVE")

    monkeypatch.setattr(
        gateway,
        "_maybe_cache_option_quote_meta_from_ws",
        lambda *args, **kwargs: {"price": 118.2, "source": "DHAN_WS_LIVE"},
    )
    monkeypatch.setattr(
        live_gateway_module,
        "fetch_dhan_ltp",
        lambda **kwargs: pytest.fail("provider HTTP fetch should not run during generic cooldown"),
    )

    ltp, src = gateway._fetch_option_live_multi_meta(
        {
            "symbol": "NIFTY",
            "option_type": "PE",
            "selected_expiry": "2026-04-07",
            "adjusted_strike": 22850.0,
            "current_price": 117.0,
        }
    )

    assert ltp == pytest.approx(118.2)
    assert src == "DHAN_WS_LIVE"
