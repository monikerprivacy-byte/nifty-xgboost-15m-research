from __future__ import annotations

import utils.live_market as live_market_module


def test_upstox_resolve_underlying_instrument_key_uses_bse_master_for_sensex(monkeypatch) -> None:
    seen: list[str] = []

    def _fake_fetch(*, exchange: str = "NSE", force_refresh: bool = False):
        seen.append(str(exchange))
        if str(exchange).upper() == "BSE":
            return (
                [
                    {
                        "instrument_key": "BSE_INDEX|SENSEX",
                        "segment": "BSE_INDEX",
                        "instrument_type": "INDEX",
                        "trading_symbol": "SENSEX",
                    }
                ],
                "",
            )
        return ([], "")

    monkeypatch.setattr(live_market_module, "upstox_fetch_instruments_master", _fake_fetch)

    key, err = live_market_module.upstox_resolve_underlying_instrument_key("SENSEX")

    assert err == ""
    assert key == "BSE_INDEX|SENSEX"
    assert seen == ["BSE"]


def test_upstox_resolve_underlying_instrument_key_keeps_nse_master_for_nifty(monkeypatch) -> None:
    seen: list[str] = []

    def _fake_fetch(*, exchange: str = "NSE", force_refresh: bool = False):
        seen.append(str(exchange))
        if str(exchange).upper() == "NSE":
            return (
                [
                    {
                        "instrument_key": "NSE_INDEX|NIFTY50",
                        "segment": "NSE_INDEX",
                        "instrument_type": "INDEX",
                        "trading_symbol": "NIFTY 50",
                    }
                ],
                "",
            )
        return ([], "")

    monkeypatch.setattr(live_market_module, "upstox_fetch_instruments_master", _fake_fetch)

    key, err = live_market_module.upstox_resolve_underlying_instrument_key("NIFTY")

    assert err == ""
    assert key == "NSE_INDEX|NIFTY50"
    assert seen == ["NSE"]


def test_upstox_resolve_option_instrument_key_uses_bse_fo_for_sensex(monkeypatch) -> None:
    seen: list[str] = []

    def _fake_fetch(*, exchange: str = "NSE", force_refresh: bool = False):
        seen.append(str(exchange))
        if str(exchange).upper() == "BSE":
            return (
                [
                    {
                        "instrument_key": "BSE_FO|SENSEX|2026-04-09|72400|CE",
                        "segment": "BSE_FO",
                        "underlying_symbol": "SENSEX",
                        "trading_symbol": "SENSEX 09 APR 72400 CE",
                        "option_type": "CE",
                        "expiry": "2026-04-09",
                        "strike_price": 72400.0,
                    }
                ],
                "",
            )
        return ([], "")

    monkeypatch.setattr(live_market_module, "upstox_fetch_instruments_master", _fake_fetch)

    key, err = live_market_module.upstox_resolve_option_instrument_key(
        "SENSEX",
        "CE",
        "2026-04-09",
        72400.0,
    )

    assert err == ""
    assert key == "BSE_FO|SENSEX|2026-04-09|72400|CE"
    assert seen == ["BSE"]
