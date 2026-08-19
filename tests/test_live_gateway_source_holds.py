from __future__ import annotations

import time

import pytest

from live_gateway import LiveGateway


def _gateway_for_source_tests() -> LiveGateway:
    gateway = LiveGateway()
    gateway.load_config()
    gateway.state["config"]["contract_live_hold_max_age_sec"] = 45.0
    return gateway


def test_hold_source_normalization_stays_live() -> None:
    assert LiveGateway._normalize_live_source("DHAN_WS_LIVE_HOLD_HOLD") == "DHAN_WS_LIVE_HOLD"
    assert LiveGateway._is_live_source("DHAN_WS_LIVE_HOLD_HOLD") is True
    assert LiveGateway._holdify_live_source("DHAN_WS_LIVE") == "DHAN_WS_LIVE_HOLD"
    assert LiveGateway._holdify_live_source("DHAN_WS_LIVE_HOLD") == "DHAN_WS_LIVE_HOLD"


def test_option_flow_metrics_promote_ws_hold_price(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    monkeypatch.setattr(gateway, "_maybe_cache_dhan_ws_option_meta", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gateway,
        "_recent_option_quote_meta",
        lambda *args, **kwargs: {
            "source": "DHAN_WS_LIVE_HOLD",
            "ts": time.time(),
            "volume": 304500.0,
            "oi": 205100.0,
            "age_sec": 6.0,
        },
    )
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_dhan_ws_refresh", lambda force=False: None)

    class _Feed:
        def get_price(self, lookup_key: str, *, max_age_sec: float | None = None):
            return 36.3, "DHAN_WS_LIVE", 16.0

    gateway._dhan_ws_feed = _Feed()
    row = {
        "contract_source": "DB_FALLBACK",
        "contract_ltp": 50.9,
    }

    gateway._apply_option_flow_metrics_to_row(
        "ICICIBANK",
        row,
        {"option_type": "CE"},
        "ICICIBANK|CE|2026-03-30|1260",
    )

    assert row["contract_source"] == "DHAN_WS_LIVE_HOLD"
    assert row["contract_ltp"] == pytest.approx(36.3)
    assert row["contract_volume"] == pytest.approx(304500.0)
    assert row["contract_oi"] == pytest.approx(205100.0)
    assert row["contract_tick_flow_source"] == "DHAN_WS_LIVE_HOLD"


def test_option_flow_metrics_promote_fresher_dhan_live_over_upstox_live(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    monkeypatch.setattr(gateway, "_maybe_cache_dhan_ws_option_meta", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gateway,
        "_recent_option_quote_meta",
        lambda *args, **kwargs: {
            "price": 41.2,
            "source": "DHAN_WS_LIVE",
            "ts": time.time(),
            "age_sec": 0.5,
            "volume": 305000.0,
            "oi": 205500.0,
        },
    )

    row = {
        "contract_source": "UPSTOX_WS_LIVE",
        "contract_ltp": 39.8,
        "contract_updated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 6.0)),
    }

    gateway._apply_option_flow_metrics_to_row(
        "RELIANCE",
        row,
        {"option_type": "CE"},
        "RELIANCE|CE|2026-03-30|1260",
    )

    assert row["contract_source"] == "DHAN_WS_LIVE"
    assert row["contract_ltp"] == pytest.approx(41.2)
    assert row["contract_volume"] == pytest.approx(305000.0)
    assert row["contract_oi"] == pytest.approx(205500.0)


def test_option_flow_metrics_keep_fresh_upstox_live_over_stale_dhan_hold(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    monkeypatch.setattr(gateway, "_maybe_cache_dhan_ws_option_meta", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        gateway,
        "_recent_option_quote_meta",
        lambda *args, **kwargs: {
            "price": 38.7,
            "source": "DHAN_WS_LIVE_HOLD",
            "ts": time.time() - 16.0,
            "age_sec": 16.0,
            "volume": 120500.0,
            "oi": 90500.0,
        },
    )

    row = {
        "contract_source": "UPSTOX_WS_LIVE",
        "contract_ltp": 39.4,
        "contract_updated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 1.0)),
    }

    gateway._apply_option_flow_metrics_to_row(
        "ICICIBANK",
        row,
        {"option_type": "PE"},
        "ICICIBANK|PE|2026-03-30|1260",
    )

    assert row["contract_source"] == "UPSTOX_WS_LIVE"
    assert row["contract_ltp"] == pytest.approx(39.4)
    assert row["contract_tick_flow_source"] == "DHAN_WS_LIVE_HOLD"


def test_fetch_underlying_live_prefers_same_provider_ws_lane(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_provider_priority", lambda route_key="": ["dhan", "upstox", "db"])
    monkeypatch.setattr(gateway, "_provider_on_global_cooldown", lambda provider: False)

    def _fake_ws_only(provider: str, symbol: str):
        calls.append(f"{provider}:{symbol}")
        if provider == "dhan":
            return 1418.5, "DHAN_WS_LIVE"
        pytest.fail(f"unexpected provider lookup: {provider}")

    monkeypatch.setattr(gateway, "_fetch_underlying_provider_ws_only", _fake_ws_only)

    px, src = gateway._fetch_underlying_live("RELIANCE", preferred_source="DHAN_WS_LIVE")

    assert px == pytest.approx(1418.5)
    assert src == "DHAN_WS_LIVE"
    assert calls == ["dhan:RELIANCE"]


def test_fetch_underlying_live_uses_same_provider_ws_during_global_cooldown(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    calls: list[str] = []

    monkeypatch.setattr(gateway, "_provider_priority", lambda route_key="": ["dhan", "upstox", "db"])
    monkeypatch.setattr(gateway, "_provider_on_global_cooldown", lambda provider: provider == "dhan")

    def _fake_ws_only(provider: str, symbol: str):
        calls.append(f"{provider}:{symbol}")
        if provider == "dhan":
            return 23502.5, "DHAN_WS_LIVE"
        return 23490.0, "UPSTOX_LIVE"

    monkeypatch.setattr(gateway, "_fetch_underlying_provider_ws_only", _fake_ws_only)

    px, src = gateway._fetch_underlying_live("NIFTY", preferred_source="DHAN_WS_LIVE")

    assert px == pytest.approx(23502.5)
    assert src == "DHAN_WS_LIVE"
    assert calls == ["dhan:NIFTY"]


def test_underlying_runtime_quote_skips_degraded_upstox_lane(monkeypatch) -> None:
    gateway = _gateway_for_source_tests()
    now_ts = time.time()
    row = {
        "symbol": "AXISBANK",
        "contract_source": "DHAN_WS_LIVE",
        "underlying": 1325.9,
        "underlying_source": "UPSTOX_LIVE",
        "underlying_updated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now_ts - 1.0)),
    }

    class _DhanFeed:
        def get_price(self, symbol: str, *, max_age_sec: float | None = None):
            assert symbol == "AXISBANK"
            return 1326.4, "DHAN_WS_LIVE", 0.2

    class _UpstoxFeed:
        def get_price(self, symbol: str, *, max_age_sec: float | None = None):
            return 1325.95, "UPSTOX_LIVE", 0.1

    gateway._dhan_ws_feed = _DhanFeed()
    gateway._upstox_ws_feed = _UpstoxFeed()
    monkeypatch.setattr(gateway, "_dhan_ws_enabled", lambda: True)
    monkeypatch.setattr(gateway, "_upstox_ws_enabled", lambda: True)
    monkeypatch.setattr(
        gateway,
        "_dhan_ws_health",
        lambda: {
            "enabled": True,
            "connected": True,
            "quote_update_count": 12,
            "latest_prices_count": 11,
            "health_state": "LIVE_QUOTES",
        },
    )
    monkeypatch.setattr(
        gateway,
        "_upstox_ws_health",
        lambda: {
            "enabled": True,
            "connected": True,
            "quote_update_count": 0,
            "latest_prices_count": 0,
            "health_state": "CONNECTED_NO_VALID_QUOTES",
        },
    )

    snap = gateway._underlying_runtime_quote_snapshot(row, max_age_sec=8.0)

    assert snap["source"] == "DHAN_WS_LIVE"
    assert snap["price"] == pytest.approx(1326.4)


def test_recent_underlying_hold_prefers_same_provider_source() -> None:
    gateway = _gateway_for_source_tests()
    now_ts = time.time()
    gateway._underlying_ticks["RELIANCE"] = [
        (now_ts - 5.0, 1416.0, "DHAN_WS_LIVE"),
        (now_ts - 2.0, 1418.5, "UPSTOX_WS_LIVE"),
    ]

    px, ts, src = gateway._recent_live_underlying_hold(
        "RELIANCE",
        max_age_sec=15.0,
        preferred_source="DHAN_WS_LIVE",
    )

    assert px == pytest.approx(1416.0)
    assert ts == pytest.approx(now_ts - 5.0)
    assert src == "DHAN_WS_LIVE"
