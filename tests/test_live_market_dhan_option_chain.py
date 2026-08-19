from __future__ import annotations

import utils.live_market as live_market_module


def test_dhan_fetch_instruments_master_accepts_bse_fno(monkeypatch) -> None:
    class _Resp:
        status_code = 200
        text = "SECURITY_ID,UNDERLYING_SYMBOL,SM_EXPIRY_DATE\n1101138,SENSEX,2026-04-02\n"

    monkeypatch.setattr(live_market_module.requests, "get", lambda *args, **kwargs: _Resp())

    rows, err = live_market_module.dhan_fetch_instruments_master(
        client_id="cid",
        access_token="token",
        segment="BSE_FNO",
        api_base_url="https://api.dhan.co/v2",
        force_refresh=True,
    )

    assert err == ""
    assert rows is not None
    assert rows[0]["UNDERLYING_SYMBOL"] == "SENSEX"


def test_fetch_dhan_option_chain_contract_quote_parses_bid_ask_iv_and_greeks(monkeypatch) -> None:
    live_market_module._DHAN_OPTION_CHAIN_CACHE.clear()
    live_market_module._DHAN_OPTION_CHAIN_RATE_LIMIT_UNTIL.clear()

    monkeypatch.setattr(
        live_market_module,
        "dhan_resolve_underlying_security_id",
        lambda **kwargs: ("13", "IDX_I", ""),
    )

    class _Resp:
        status_code = 200
        content = b'{"status":"success"}'

        @staticmethod
        def json():
            return {
                "data": {
                    "last_price": 22468.4,
                    "oc": {
                        "22450.000000": {
                            "ce": {
                                "average_price": 62.15,
                                "implied_volatility": 13.25,
                                "last_price": 68.6,
                                "oi": 180450,
                                "security_id": 998877,
                                "top_bid_price": 68.45,
                                "top_bid_quantity": 1200,
                                "top_ask_price": 68.8,
                                "top_ask_quantity": 975,
                                "volume": 245550,
                                "greeks": {
                                    "delta": 0.44,
                                    "theta": -2.18,
                                    "gamma": 0.0014,
                                    "vega": 8.45,
                                },
                            }
                        }
                    },
                },
                "status": "success",
            }

    monkeypatch.setattr(live_market_module.requests, "post", lambda *args, **kwargs: _Resp())

    quote, err = live_market_module.fetch_dhan_option_chain_contract_quote(
        client_id="cid",
        access_token="token",
        symbol="NIFTY",
        option_type="CE",
        expiry="2026-03-30",
        strike=22450.0,
        api_base_url="https://api.dhan.co/v2",
    )

    assert err == ""
    assert quote is not None
    assert quote["price"] == 68.6
    assert quote["bid"] == 68.45
    assert quote["ask"] == 68.8
    assert quote["bid_qty"] == 1200
    assert quote["ask_qty"] == 975
    assert quote["oi"] == 180450
    assert quote["iv"] == 13.25
    assert quote["delta"] == 0.44
    assert quote["theta"] == -2.18
    assert quote["gamma"] == 0.0014
    assert quote["vega"] == 8.45
    assert quote["atp"] == 62.15
    assert quote["underlying_price"] == 22468.4


def test_dhan_resolve_option_security_id_supports_bse_fno_for_sensex(monkeypatch) -> None:
    seen_segments = []

    def _fake_fetch_master(*, segment, **kwargs):
        seen_segments.append(segment)
        if segment == "BSE_FNO":
            return (
                [
                    {
                        "SECURITY_ID": "1101138",
                        "OPTION_TYPE": "CE",
                        "SM_EXPIRY_DATE": "2026-04-02",
                        "STRIKE_PRICE": "72000",
                        "UNDERLYING_SYMBOL": "SENSEX",
                        "SEM_TRADING_SYMBOL": "SENSEX02APR72000CE",
                    }
                ],
                "",
            )
        return ([], "")

    monkeypatch.setattr(live_market_module, "dhan_fetch_instruments_master", _fake_fetch_master)

    sid, seg, err = live_market_module.dhan_resolve_option_security_id(
        client_id="cid",
        access_token="token",
        symbol="SENSEX",
        option_type="CE",
        expiry="2026-04-02",
        strike=72000.0,
        api_base_url="https://api.dhan.co/v2",
    )

    assert err == ""
    assert sid == "1101138"
    assert seg == "BSE_FNO"
    assert seen_segments[0] == "BSE_FNO"
