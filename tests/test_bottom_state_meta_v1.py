from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from build_bottom_state_meta_v1 import (
    BOTTOM_STATE_LABEL_TO_ID,
    build_bottom_state_meta_v1,
    build_bottom_state_meta_v1_frame,
)


def _contract_rows(
    *,
    symbol: str,
    option_type: str,
    expiry: str,
    strike: float,
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    underlying: list[float] | None = None,
    start: datetime = datetime(2026, 3, 24, 9, 15),
    source: str = "dhan_api_1m_180d",
) -> pd.DataFrame:
    highs = highs or [x * 1.01 for x in closes]
    lows = lows or [x * 0.99 for x in closes]
    underlying = underlying or [strike] * len(closes)
    rows = []
    for idx, close in enumerate(closes):
        rows.append(
            {
                "ts": start + timedelta(minutes=idx),
                "trade_date": start.date(),
                "symbol": symbol,
                "segment": "INDEX" if symbol in {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY", "BANKEX"} else "STOCK",
                "strike": float(strike),
                "option_type": option_type,
                "expiry_date": datetime.fromisoformat(expiry).date(),
                "open": float(closes[max(0, idx - 1)]),
                "high": float(highs[idx]),
                "low": float(lows[idx]),
                "close": float(close),
                "vol": float(1000 + idx * 10),
                "oi": float(5000 + idx * 20),
                "underlying_price": float(underlying[idx]),
                "source": source,
                "contract_key": f"{symbol}|{option_type}|{expiry}|{strike}|{start.date().isoformat()}",
            }
        )
    return pd.DataFrame(rows)


def test_bottom_state_frame_marks_flush_reclaim_and_continuation_for_stock_path() -> None:
    frame = _contract_rows(
        symbol="HDFCBANK",
        option_type="CE",
        expiry="2026-03-27",
        strike=1800.0,
        closes=[120.0, 100.0, 80.0, 86.0, 92.0, 118.0, 126.0],
        highs=[121.0, 101.0, 81.0, 87.0, 95.0, 120.0, 128.0],
        lows=[118.0, 98.0, 79.0, 83.0, 88.0, 111.0, 120.0],
    )
    out = build_bottom_state_meta_v1_frame(frame)

    flush_row = out.iloc[2].to_dict()
    continuation_row = out.iloc[3].to_dict()

    assert flush_row["bottom_state_label_v1"] == "FLUSH"
    assert continuation_row["reclaim_seed_v1"] is True
    assert continuation_row["bottom_state_label_v1"] == "CONTINUATION"
    assert continuation_row["hit_1p3x_session"] is True
    assert continuation_row["bottom_state_label_id_v1"] == BOTTOM_STATE_LABEL_TO_ID["CONTINUATION"]


def test_bottom_state_frame_marks_reclaim_without_continuation_when_future_extension_fails() -> None:
    frame = _contract_rows(
        symbol="ICICIBANK",
        option_type="PE",
        expiry="2026-03-27",
        strike=1200.0,
        closes=[100.0, 88.0, 72.0, 80.0, 82.0, 84.0, 85.0],
        highs=[101.0, 89.0, 73.0, 81.0, 83.0, 85.0, 86.0],
        lows=[99.0, 86.0, 71.0, 78.0, 80.0, 82.0, 83.0],
    )
    out = build_bottom_state_meta_v1_frame(frame)

    reclaim_row = out.iloc[3].to_dict()
    assert reclaim_row["reclaim_seed_v1"] is True
    assert reclaim_row["hit_1p3x_session"] is False
    assert reclaim_row["bottom_state_label_v1"] == "RECLAIM"


def test_build_bottom_state_meta_v1_smoke_writes_summary_and_optional_table(tmp_path: Path) -> None:
    db_path = tmp_path / "bottom_meta.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE intraday_options_data (
                ts TIMESTAMP,
                date DATE,
                symbol VARCHAR,
                strike DOUBLE,
                option_type VARCHAR,
                expiry_date DATE,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                vol DOUBLE,
                oi DOUBLE,
                underlying_price DOUBLE,
                source VARCHAR
            )
            """
        )
        stock_rows = _contract_rows(
            symbol="HDFCBANK",
            option_type="CE",
            expiry="2026-03-27",
            strike=1800.0,
            closes=[120.0, 100.0, 80.0, 86.0, 92.0, 118.0, 126.0],
            highs=[121.0, 101.0, 81.0, 87.0, 95.0, 120.0, 128.0],
            lows=[118.0, 98.0, 79.0, 83.0, 88.0, 111.0, 120.0],
        )
        index_rows = _contract_rows(
            symbol="NIFTY",
            option_type="PE",
            expiry="2026-03-27",
            strike=23000.0,
            closes=[200.0, 170.0, 130.0, 140.0, 160.0, 195.0, 220.0],
            highs=[202.0, 172.0, 132.0, 143.0, 165.0, 200.0, 225.0],
            lows=[198.0, 165.0, 128.0, 136.0, 154.0, 188.0, 210.0],
            underlying=[23050.0, 23020.0, 22960.0, 22980.0, 23010.0, 23040.0, 23090.0],
        )
        all_rows = pd.concat([stock_rows, index_rows], ignore_index=True).copy()
        all_rows["date"] = all_rows["trade_date"]
        payload = all_rows.drop(columns=["segment", "contract_key", "trade_date"])
        con.register("bottom_meta_seed", payload)
        con.execute(
            """
            INSERT INTO intraday_options_data (
                ts, date, symbol, strike, option_type, expiry_date, open, high, low, close, vol, oi, underlying_price, source
            )
            SELECT
                ts, date, symbol, strike, option_type, expiry_date, open, high, low, close, vol, oi, underlying_price, source
            FROM bottom_meta_seed
            """
        )
    finally:
        con.close()

    frame, report = build_bottom_state_meta_v1(
        db_path=db_path,
        src_table="intraday_options_data",
        out_table="bottom_state_meta_v1",
        apply=True,
    )

    assert not frame.empty
    assert report["rows"] == len(frame)
    assert "CONTINUATION" in report["label_counts"]
    assert any(row["segment"] == "INDEX" for row in report["by_segment"])
    assert "expiry_bucket" in frame.columns
    assert "same_day_expiry_flag" in frame.columns
    con2 = duckdb.connect(str(db_path), read_only=True)
    try:
        rows = con2.execute("SELECT COUNT(*) FROM bottom_state_meta_v1").fetchone()[0]
    finally:
        con2.close()
    assert int(rows) == len(frame)
