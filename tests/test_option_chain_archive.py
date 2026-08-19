from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import utils.option_chain_archive as archive_module


def _sample_chain() -> dict:
    return {
        "last_price": 22468.4,
        "oc": {
            "22350": {
                "pe": {
                    "oi": 205000,
                    "previous_oi": 200000,
                    "top_bid_price": 48.2,
                    "top_ask_price": 49.0,
                    "top_bid_quantity": 1200,
                    "top_ask_quantity": 1150,
                    "implied_volatility": 16.5,
                    "volume": 110000,
                    "last_price": 48.6,
                    "greeks": {"delta": -0.38, "theta": -1.45, "gamma": 0.0012, "vega": 5.8, "rho": -0.9},
                }
            },
            "22450": {
                "ce": {
                    "oi": 210000,
                    "previous_oi": 200000,
                    "top_bid_price": 68.4,
                    "top_ask_price": 68.8,
                    "top_bid_quantity": 1500,
                    "top_ask_quantity": 1300,
                    "implied_volatility": 13.2,
                    "volume": 245550,
                    "last_price": 68.6,
                    "greeks": {"delta": 0.44, "theta": -2.18, "gamma": 0.0014, "vega": 8.45, "rho": 1.22},
                },
                "pe": {
                    "oi": 208000,
                    "previous_oi": 205000,
                    "top_bid_price": 53.5,
                    "top_ask_price": 54.1,
                    "top_bid_quantity": 1225,
                    "top_ask_quantity": 1180,
                    "implied_volatility": 14.1,
                    "volume": 180000,
                    "last_price": 53.8,
                    "greeks": {"delta": -0.43, "theta": -1.96, "gamma": 0.0013, "vega": 7.95, "rho": -1.05},
                },
            },
            "22550": {
                "ce": {
                    "oi": 198000,
                    "previous_oi": 194000,
                    "top_bid_price": 41.8,
                    "top_ask_price": 42.4,
                    "top_bid_quantity": 980,
                    "top_ask_quantity": 1040,
                    "implied_volatility": 14.7,
                    "volume": 132500,
                    "last_price": 42.0,
                    "greeks": {"delta": 0.36, "theta": -1.62, "gamma": 0.0011, "vega": 6.2, "rho": 0.94},
                }
            },
            "22700": {
                "ce": {
                    "oi": 97000,
                    "previous_oi": 82000,
                    "top_bid_price": 18.6,
                    "top_ask_price": 19.4,
                    "top_bid_quantity": 720,
                    "top_ask_quantity": 810,
                    "implied_volatility": 17.8,
                    "volume": 98500,
                    "last_price": 19.0,
                    "greeks": {"delta": 0.21, "theta": -0.88, "gamma": 0.0007, "vega": 4.3, "rho": 0.55},
                }
            },
            "22200": {
                "pe": {
                    "oi": 101000,
                    "previous_oi": 91000,
                    "top_bid_price": 15.2,
                    "top_ask_price": 15.8,
                    "top_bid_quantity": 660,
                    "top_ask_quantity": 705,
                    "implied_volatility": 18.4,
                    "volume": 86500,
                    "last_price": 15.5,
                    "greeks": {"delta": -0.19, "theta": -0.76, "gamma": 0.0006, "vega": 3.9, "rho": -0.44},
                }
            },
        },
    }


def test_resolve_dhan_chain_expiries_prefers_future_unique_expiries(monkeypatch) -> None:
    seen_segments: list[str] = []

    def _fake_fetch_master(*, segment, **kwargs):
        seen_segments.append(segment)
        if segment == "BSE_FNO":
            return (
                [
                    {"UNDERLYING_SYMBOL": "SENSEX", "SM_EXPIRY_DATE": "2026-04-09"},
                    {"UNDERLYING_SYMBOL": "SENSEX", "SM_EXPIRY_DATE": "2026-04-02"},
                    {"UNDERLYING_SYMBOL": "SENSEX", "SM_EXPIRY_DATE": "2026-03-26"},
                ],
                "",
            )
        return (
            [
                {"UNDERLYING_SYMBOL": "SENSEX", "SM_EXPIRY_DATE": "2026-04-09"},
                {"UNDERLYING_SYMBOL": "SENSEX", "SM_EXPIRY_DATE": "2026-04-16"},
            ],
            "",
        )

    monkeypatch.setattr(archive_module, "dhan_fetch_instruments_master", _fake_fetch_master)

    expiries, err = archive_module.resolve_dhan_chain_expiries(
        client_id="cid",
        access_token="token",
        symbol="SENSEX",
        api_base_url="https://api.dhan.co/v2",
        max_expiries=2,
        as_of_date=date(2026, 4, 1),
    )

    assert err == ""
    assert expiries == ["2026-04-02", "2026-04-09"]
    assert seen_segments[0] == "BSE_FNO"


def test_derive_chain_precursor_features_reports_near_and_far_build() -> None:
    features = archive_module.derive_chain_precursor_features(
        symbol="NIFTY",
        expiry="2026-04-09",
        chain_data=_sample_chain(),
        captured_at=datetime(2026, 4, 3, 9, 20, 0, tzinfo=archive_module.MARKET_TZ),
    )

    assert features["precursor_state"] == "NEAR_AND_FAR_BUILD"
    assert features["expiry_nearness_bucket"] == "dte_4_7"
    assert features["near_atm_pos_oi_change"] == 17000.0
    assert features["far_otm_pos_oi_change"] == 25000.0
    assert features["far_otm_concentration"] == 0.6
    assert features["near_atm_lead_side"] == "CE"
    assert features["near_atm_lead_strike"] == 22450.0
    assert features["near_atm_lead_oi_change"] == 10000.0
    assert features["far_otm_lead_side"] == "CE"
    assert features["far_otm_lead_strike"] == 22700.0
    assert features["far_otm_lead_oi_change"] == 15000.0
    assert features["near_atm_avg_iv"] is not None
    assert features["near_atm_avg_spread_pct"] is not None


def test_run_archive_once_writes_raw_and_derived_jsonl(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "live_gateway_config.json"
    output_base = tmp_path / "option_chain_archive"
    config_path.write_text(
        json.dumps(
            {
                "symbols": ["NIFTY", "SENSEX"],
                "dhan": {
                    "client_id": "1110480081",
                    "access_token": "token",
                    "api_base_url": "https://api.dhan.co/v2",
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        archive_module,
        "dhan_resolve_underlying_security_id",
        lambda **kwargs: ("13", "IDX_I", "") if kwargs.get("symbol") == "NIFTY" else ("", "", "not enabled"),
    )
    monkeypatch.setattr(
        archive_module,
        "resolve_dhan_chain_expiries",
        lambda **kwargs: (["2026-04-09", "2026-04-16"], "") if kwargs.get("symbol") == "NIFTY" else ([], "no expiries"),
    )
    monkeypatch.setattr(archive_module, "fetch_dhan_option_chain", lambda **kwargs: (_sample_chain(), ""))

    summary = archive_module.run_archive_once(
        config_path=config_path,
        output_base=output_base,
        captured_at=datetime(2026, 4, 3, 10, 5, 0, tzinfo=archive_module.MARKET_TZ),
    )

    raw_path = output_base / "raw" / "date=2026-04-03" / "dhan_option_chain_raw.jsonl"
    derived_path = output_base / "derived" / "date=2026-04-03" / "dhan_option_chain_precursors.jsonl"

    assert summary["status"] == "ok"
    assert summary["raw_records_written"] == 2
    assert summary["derived_records_written"] == 2
    assert summary["error_count"] == 1
    assert raw_path.exists()
    assert derived_path.exists()

    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    derived_rows = [json.loads(line) for line in derived_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    assert raw_rows[0]["symbol"] == "NIFTY"
    assert raw_rows[0]["source"] == "DHAN_OPTION_CHAIN_ARCHIVE"
    assert raw_rows[0]["contract_count"] > 0
    assert derived_rows[0]["underlying_scrip"] == "13"
    assert derived_rows[0]["underlying_seg"] == "IDX_I"
    assert derived_rows[0]["expiry_rank"] == 1
    assert derived_rows[0]["precursor_state"] == "NEAR_AND_FAR_BUILD"
    assert derived_rows[0]["near_atm_lead_side"] == "CE"
    assert derived_rows[0]["far_otm_lead_strike"] == 22700.0


def test_run_archive_once_retries_http_429_once(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "live_gateway_config.json"
    output_base = tmp_path / "option_chain_archive"
    config_path.write_text(
        json.dumps(
            {
                "symbols": ["NIFTY"],
                "dhan": {
                    "client_id": "1110480081",
                    "access_token": "token",
                    "api_base_url": "https://api.dhan.co/v2",
                },
            }
        ),
        encoding="utf-8",
    )

    calls = {"count": 0}
    sleeps: list[float] = []

    monkeypatch.setattr(archive_module, "dhan_resolve_underlying_security_id", lambda **kwargs: ("13", "IDX_I", ""))
    monkeypatch.setattr(archive_module, "resolve_dhan_chain_expiries", lambda **kwargs: (["2026-04-09"], ""))

    def _fake_fetch(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return None, "HTTP 429"
        return _sample_chain(), ""

    monkeypatch.setattr(archive_module, "fetch_dhan_option_chain", _fake_fetch)
    monkeypatch.setattr(archive_module.time, "sleep", lambda sec: sleeps.append(float(sec)))

    summary = archive_module.run_archive_once(
        config_path=config_path,
        output_base=output_base,
        captured_at=datetime(2026, 4, 3, 10, 15, 0, tzinfo=archive_module.MARKET_TZ),
        retry_429_sec=3.0,
        chain_sleep_sec=0.25,
    )

    assert summary["status"] == "ok"
    assert summary["raw_records_written"] == 1
    assert summary["derived_records_written"] == 1
    assert calls["count"] == 2
    assert sleeps == [3.0, 0.25]
