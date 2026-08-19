from __future__ import annotations

from datetime import date, datetime, timedelta

import duckdb
import pandas as pd

from operator_clean.mtf_rvol_mechanics import MTF_RVOL_FEATURE_COLUMNS, attach_mtf_rvol_mechanics


def _seed_mechanics_db(path: str) -> None:
    con = duckdb.connect(path)
    try:
        con.execute(
            """
            CREATE TABLE underlying_intraday_data_15m (
                ts TIMESTAMP,
                date DATE,
                symbol VARCHAR,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                vol DOUBLE,
                oi DOUBLE,
                source VARCHAR
            )
            """
        )
        con.execute(
            """
            CREATE TABLE underlying_intraday_data_60m (
                ts TIMESTAMP,
                date DATE,
                symbol VARCHAR,
                open DOUBLE,
                high DOUBLE,
                low DOUBLE,
                close DOUBLE,
                vol DOUBLE,
                oi DOUBLE,
                source VARCHAR,
                source_row_count INTEGER
            )
            """
        )
        rows_15m: list[tuple[object, ...]] = []
        rows_1h: list[tuple[object, ...]] = []
        start = date(2026, 4, 1)
        for d in range(5):
            session = start + timedelta(days=d)
            day_open = 22000.0 + d * 20.0
            for idx, minute in enumerate((0, 15, 30, 45)):
                ts = datetime.combine(session, datetime.min.time()) + timedelta(hours=9, minutes=15 + minute)
                open_px = day_open + idx * 3.0
                close_px = open_px + 2.0 + d * 0.5
                high_px = close_px + 1.5
                low_px = open_px - 1.0
                vol = 1000.0 + d * 120.0 + idx * 80.0
                rows_15m.append((ts, session, "NIFTY", open_px, high_px, low_px, close_px, vol, 0.0, "unit"))
            for idx, minute in enumerate((0, 60)):
                ts = datetime.combine(session, datetime.min.time()) + timedelta(hours=9, minutes=15 + minute)
                open_px = day_open + idx * 6.0
                close_px = open_px + 4.0 + d * 0.7
                high_px = close_px + 2.0
                low_px = open_px - 1.2
                vol = 5000.0 + d * 300.0 + idx * 250.0
                rows_1h.append((ts, session, "NIFTY", open_px, high_px, low_px, close_px, vol, 0.0, "unit", 4))
        con.executemany("INSERT INTO underlying_intraday_data_15m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_15m)
        con.executemany("INSERT INTO underlying_intraday_data_60m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", rows_1h)
    finally:
        con.close()


def test_attach_mtf_rvol_mechanics_adds_expected_columns(tmp_path) -> None:
    db_path = str(tmp_path / "mtf_mech.duckdb")
    _seed_mechanics_db(db_path)
    frame = pd.DataFrame(
        [
            {
                "session_date": date(2026, 4, 5),
                "event_ts": datetime(2026, 4, 5, 9, 45),
                "symbol": "NIFTY",
                "regime_4h_is_partial": 0.0,
                "sponsor_1h_is_partial": 1.0,
                "anchor_15m_is_partial": 0.0,
                "trigger_1m_is_partial": 0.0,
            }
        ]
    )

    out = attach_mtf_rvol_mechanics(frame, db_path=db_path, symbols=["NIFTY"], lookback_days=10)

    assert set(MTF_RVOL_FEATURE_COLUMNS).issubset(out.columns)
    for col in MTF_RVOL_FEATURE_COLUMNS:
        value = float(out.loc[0, col])
        if col.endswith("_signed"):
            assert -1.0 <= value <= 1.0
        else:
            assert 0.0 <= value <= 1.0

    assert out.loc[0, "mtf_developing_share"] == 0.25
    assert out.loc[0, "mtf_confirmed_share"] == 0.75
    assert out.loc[0, "same_time_rvol_15m_norm"] > 0.0
    assert out.loc[0, "volume_clock_15m_norm"] >= 0.0
    assert out.loc[0, "power_15m_signed"] != 0.0


def test_attach_mtf_rvol_mechanics_falls_back_to_defaults_when_tables_missing(tmp_path) -> None:
    db_path = str(tmp_path / "missing.duckdb")
    duckdb.connect(db_path).close()
    frame = pd.DataFrame(
        [
            {
                "session_date": date(2026, 4, 5),
                "event_ts": datetime(2026, 4, 5, 9, 45),
                "symbol": "NIFTY",
            }
        ]
    )

    out = attach_mtf_rvol_mechanics(frame, db_path=db_path, symbols=["NIFTY"], lookback_days=10)

    assert set(MTF_RVOL_FEATURE_COLUMNS).issubset(out.columns)
    assert out.loc[0, "mtf_confirmed_share"] == 1.0
    assert out.loc[0, "mtf_developing_share"] == 0.0
