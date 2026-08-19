from __future__ import annotations

import pytest

from utils.upstox_ws_feed import UpstoxWebsocketFeed


def test_extract_quote_from_json_row_reads_bid_ask_depth_oi_and_greeks() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="",
        access_token="",
        symbol_to_instrument={},
    )
    row = {
        "ltpc": {"ltp": 123.45},
        "fullFeed": {
            "eFeedDetails": {
                "vtt": 1200,
                "oi": 45000,
                "tbq": 15000,
                "tsq": 13000,
                "changeOi": -125.5,
            },
            "optionGreeks": {
                "iv": 14.2,
                "delta": 0.45,
                "theta": -2.1,
                "gamma": 0.01,
                "vega": 5.2,
                "rho": 0.4,
            },
            "marketLevel": {
                "bids": [{"bidP": 123.4, "bidQ": 500}],
                "asks": [{"askP": 123.6, "askQ": 650}],
            },
        },
    }

    quote = feed._extract_quote_from_json_row(row)

    assert quote is not None
    assert quote["price"] == pytest.approx(123.45)
    assert quote["volume"] == pytest.approx(1200.0)
    assert quote["oi"] == pytest.approx(45000.0)
    assert quote["bid"] == pytest.approx(123.4)
    assert quote["ask"] == pytest.approx(123.6)
    assert quote["bid_qty"] == pytest.approx(500.0)
    assert quote["ask_qty"] == pytest.approx(650.0)
    assert quote["tbq"] == pytest.approx(15000.0)
    assert quote["tsq"] == pytest.approx(13000.0)
    assert quote["change_oi"] == pytest.approx(-125.5)
    assert quote["iv"] == pytest.approx(14.2)
    assert quote["delta"] == pytest.approx(0.45)
    assert quote["theta"] == pytest.approx(-2.1)
    assert quote["gamma"] == pytest.approx(0.01)
    assert quote["vega"] == pytest.approx(5.2)
    assert quote["rho"] == pytest.approx(0.4)


def test_extract_quote_from_json_row_supports_flat_fallback_fields() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="",
        access_token="",
        symbol_to_instrument={},
    )
    row = {
        "ltpc": {"ltp": 85.0},
        "bid": 84.95,
        "ask": 85.1,
        "bid_qty": 250,
        "ask_qty": 275,
        "tbq": 3200,
        "tsq": 3000,
        "oi": 12000,
        "iv": 18.5,
        "delta": -0.32,
        "theta": -1.4,
        "change_oi": 45,
    }

    quote = feed._extract_quote_from_json_row(row)

    assert quote is not None
    assert quote["price"] == pytest.approx(85.0)
    assert quote["bid"] == pytest.approx(84.95)
    assert quote["ask"] == pytest.approx(85.1)
    assert quote["bid_qty"] == pytest.approx(250.0)
    assert quote["ask_qty"] == pytest.approx(275.0)
    assert quote["tbq"] == pytest.approx(3200.0)
    assert quote["tsq"] == pytest.approx(3000.0)
    assert quote["oi"] == pytest.approx(12000.0)
    assert quote["iv"] == pytest.approx(18.5)
    assert quote["delta"] == pytest.approx(-0.32)
    assert quote["theta"] == pytest.approx(-1.4)
    assert quote["change_oi"] == pytest.approx(45.0)


def test_get_quote_preserves_rich_depth_and_greeks_fields() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="",
        access_token="",
        symbol_to_instrument={"NSE_FO|123": "NSE_FO|123"},
    )
    feed._latest_quote["NSE_FO|123"] = {
        "price": 85.0,
        "ts": 9999999999.0,
        "source": "UPSTOX_WS_LIVE",
        "volume": 1200.0,
        "oi": 12000.0,
        "iv": 18.5,
        "bid": 84.95,
        "ask": 85.10,
        "bid_qty": 250,
        "ask_qty": 275,
        "tbq": 3200.0,
        "tsq": 3000.0,
        "delta": -0.32,
        "theta": -1.4,
        "gamma": 0.02,
        "vega": 5.5,
        "rho": 0.4,
        "change_oi": 45.0,
    }

    quote, src, age = feed.get_quote("NSE_FO|123", max_age_sec=10_000_000_000.0)

    assert src == "UPSTOX_WS_LIVE"
    assert age is not None
    assert quote is not None
    assert quote["bid"] == pytest.approx(84.95)
    assert quote["ask"] == pytest.approx(85.10)
    assert quote["bid_qty"] == pytest.approx(250.0)
    assert quote["ask_qty"] == pytest.approx(275.0)
    assert quote["tbq"] == pytest.approx(3200.0)
    assert quote["tsq"] == pytest.approx(3000.0)
    assert quote["delta"] == pytest.approx(-0.32)
    assert quote["theta"] == pytest.approx(-1.4)
    assert quote["gamma"] == pytest.approx(0.02)
    assert quote["vega"] == pytest.approx(5.5)
    assert quote["rho"] == pytest.approx(0.4)
    assert quote["change_oi"] == pytest.approx(45.0)


def test_upstox_feed_enforce_full_mode_keeps_mode_full() -> None:
    feed = UpstoxWebsocketFeed(
        api_key="api",
        access_token="token",
        symbol_to_instrument={"NIFTY": "NSE_INDEX|Nifty 50"},
        mode="ltpc",
        enforce_full_mode=True,
    )

    feed.update_mode("ltpc")
    snap = feed.snapshot()

    assert snap["mode"] == "full"
    assert snap["enforce_full_mode"] is True
    assert snap["force_ltpc_mode"] is False
