from __future__ import annotations

from datetime import datetime, date
from pathlib import Path
import sys

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import sandbox_ultra_hybrid_signal_capture_tuner as tuner


def test_signal_capture_adds_pressure_efficiency_fields() -> None:
    df = pl.DataFrame(
        {
            "symbol": ["NIFTY", "NIFTY", "NIFTY"],
            "option_type": ["CE", "CE", "CE"],
            "strike": [23000.0, 23000.0, 23000.0],
            "expiry_date": [date(2026, 3, 26), date(2026, 3, 26), date(2026, 3, 26)],
            "date": [date(2026, 3, 20), date(2026, 3, 20), date(2026, 3, 20)],
            "ts": [
                datetime(2026, 3, 20, 9, 15),
                datetime(2026, 3, 20, 9, 30),
                datetime(2026, 3, 20, 9, 45),
            ],
            "open": [100.0, 110.0, 108.0],
            "high": [112.0, 113.0, 109.0],
            "low": [99.0, 104.0, 98.0],
            "close": [111.0, 105.0, 99.0],
            "vol": [1000.0, 1400.0, 1900.0],
        }
    )

    out = tuner._augment_signal_capture_features(df, intraday_mode=True).sort("ts")
    cols = set(out.columns)
    assert "signal_range_to_body" in cols
    assert "signal_directional_pressure" in cols
    assert "signal_wick_skew" in cols
    assert "signal_force_efficiency" in cols

    rows = out.select(
        [
            "signal_range_to_body",
            "signal_directional_pressure",
            "signal_wick_skew",
            "signal_force_efficiency",
        ]
    ).to_dicts()

    assert rows[0]["signal_directional_pressure"] > 0.0
    assert rows[0]["signal_wick_skew"] >= 0.0
    assert rows[1]["signal_force_efficiency"] < 0.0
    assert rows[2]["signal_directional_pressure"] < 0.0
    assert rows[2]["signal_range_to_body"] > 1.0


def test_relation_features_add_peer_and_sector_context() -> None:
    ts0 = datetime(2026, 3, 20, 9, 15)
    ts1 = datetime(2026, 3, 20, 9, 30)
    df = pl.DataFrame(
        {
            "symbol": [
                "HDFCBANK",
                "ICICIBANK",
                "RELIANCE",
                "HDFCBANK",
                "ICICIBANK",
                "RELIANCE",
            ],
            "underlying_price": [1000.0, 2000.0, 3000.0, 1015.0, 2010.0, 2970.0],
            "date": [date(2026, 3, 20)] * 6,
            "ts": [ts0, ts0, ts0, ts1, ts1, ts1],
        }
    )

    out = tuner._augment_relation_features(df, intraday_mode=True).sort(["symbol", "ts"])
    cols = set(out.columns)
    assert "relation_peer_return_spread" in cols
    assert "relation_peer_sign_opp" in cols
    assert "relation_bank_nonbank_divergence" in cols
    assert "relation_sector_peer_spread" in cols

    hdfc = out.filter((pl.col("symbol") == "HDFCBANK") & (pl.col("ts") == ts1)).to_dicts()[0]
    icici = out.filter((pl.col("symbol") == "ICICIBANK") & (pl.col("ts") == ts1)).to_dicts()[0]
    reliance = out.filter((pl.col("symbol") == "RELIANCE") & (pl.col("ts") == ts1)).to_dicts()[0]

    assert hdfc["relation_underlying_ret_1"] > 0.0
    assert icici["relation_sector_peer_spread"] < 0.0
    assert hdfc["relation_bank_nonbank_divergence"] > 0.0
    assert reliance["relation_peer_sign_opp"] == 1.0
    assert reliance["relation_peer_return_spread"] < 0.0


def test_challenger_feature_cols_include_new_research_features() -> None:
    cols = tuner._challenger_feature_cols(["ce_force_index", "pe_force_index"])
    assert "ce_signal_force_efficiency" in cols
    assert "pe_signal_range_to_body" in cols
    assert "ce_relation_peer_return_spread" in cols
    assert "pe_relation_bank_nonbank_divergence" in cols
