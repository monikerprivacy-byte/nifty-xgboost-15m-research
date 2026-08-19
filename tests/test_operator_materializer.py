from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import sys

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.operator_materializer import _build_contract_quality, materialize_operator_state_tables


def _create_source_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE intraday_options_data (
            ts TIMESTAMP NOT NULL,
            date DATE,
            symbol VARCHAR NOT NULL,
            strike DOUBLE NOT NULL,
            option_type VARCHAR NOT NULL,
            expiry_date DATE NOT NULL,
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
    con.execute(
        """
        CREATE TABLE intraday_options_data_60m (
            ts TIMESTAMP NOT NULL,
            date DATE,
            symbol VARCHAR NOT NULL,
            strike DOUBLE NOT NULL,
            option_type VARCHAR NOT NULL,
            expiry_date DATE NOT NULL,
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
    con.execute(
        """
        CREATE TABLE options_data (
            date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            strike DOUBLE NOT NULL,
            option_type VARCHAR NOT NULL,
            open DOUBLE,
            high DOUBLE,
            low DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            oi_change DOUBLE,
            expiry_date DATE NOT NULL,
            raw_expiry DATE,
            final_expiry DATE,
            minutes_to_expiry DOUBLE,
            underlying_price DOUBLE
        )
        """
    )
    con.execute(
        """
        CREATE TABLE intraday_option_rolling_data (
            ts TIMESTAMP NOT NULL,
            date DATE,
            symbol VARCHAR NOT NULL,
            option_type VARCHAR NOT NULL,
            interval_min INTEGER NOT NULL,
            expiry_flag VARCHAR,
            expiry_code INTEGER,
            strike DOUBLE,
            iv DOUBLE,
            spot DOUBLE,
            source VARCHAR NOT NULL
        )
        """
    )


def _seed_uptrend_dataset(con: duckdb.DuckDBPyConnection) -> None:
    expiry = date(2026, 4, 30)
    start_day = date(2026, 4, 1)
    for day_idx in range(5):
        trade_day = start_day + timedelta(days=day_idx)
        underlying = 22000.0 + day_idx * 110.0
        for side, close_px, vol, oi in (
            ("CE", 100.0 + day_idx * 6.0, 1200.0 + day_idx * 120.0, 5200.0 + day_idx * 220.0),
            ("PE", 95.0 - day_idx * 3.0, 900.0 + day_idx * 50.0, 4800.0 + day_idx * 110.0),
        ):
            con.execute(
                "INSERT INTO options_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    trade_day,
                    "NIFTY",
                    22000.0,
                    side,
                    close_px - 2.0,
                    close_px + 3.0,
                    close_px - 4.0,
                    close_px,
                    vol,
                    oi,
                    50.0,
                    expiry,
                    expiry,
                    expiry,
                    0.0,
                    underlying,
                ],
            )

    base_ts = datetime(2026, 4, 5, 9, 15)
    for idx in range(8):
        ts_15m = base_ts + timedelta(minutes=15 * idx)
        trade_day = ts_15m.date()
        underlying = 22000.0 + idx * 22.0
        for side, close_px, vol, oi, iv in (
            ("CE", 100.0 + idx * 3.5, 220.0 + idx * 35.0, 5200.0 + idx * 55.0, 18.0 + idx * 0.2),
            ("PE", 96.0 - idx * 1.5, 140.0 + idx * 12.0, 5000.0 + idx * 15.0, 19.5 - idx * 0.1),
        ):
            con.execute(
                "INSERT INTO intraday_options_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ts_15m,
                    trade_day,
                    "NIFTY",
                    22000.0,
                    side,
                    expiry,
                    close_px - 1.0,
                    close_px + 1.5,
                    close_px - 1.5,
                    close_px,
                    vol,
                    oi,
                    underlying,
                    "dhan_api_15m_today",
                ],
            )
            con.execute(
                "INSERT INTO intraday_option_rolling_data VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ts_15m,
                    trade_day,
                    "NIFTY",
                    side,
                    15,
                    "WEEKLY",
                    1,
                    22000.0,
                    iv,
                    underlying,
                    "dhan_api_15m_today",
                ],
            )

    for idx in range(4):
        ts_60m = base_ts + timedelta(minutes=60 * idx)
        trade_day = ts_60m.date()
        underlying = 22000.0 + idx * 60.0
        for side, close_px, vol, oi in (
            ("CE", 101.0 + idx * 7.0, 780.0 + idx * 90.0, 5300.0 + idx * 80.0),
            ("PE", 94.0 - idx * 3.5, 480.0 + idx * 50.0, 5050.0 + idx * 25.0),
        ):
            con.execute(
                "INSERT INTO intraday_options_data_60m VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    ts_60m,
                    trade_day,
                    "NIFTY",
                    22000.0,
                    side,
                    expiry,
                    close_px - 2.0,
                    close_px + 2.0,
                    close_px - 2.5,
                    close_px,
                    vol,
                    oi,
                    underlying,
                    "dhan_api_60m_today",
                ],
            )


def test_materialize_operator_state_tables_builds_first_pass_operator_plane(tmp_path) -> None:
    db_path = tmp_path / "operator_plane.duckdb"
    with duckdb.connect(str(db_path)) as con:
        _create_source_tables(con)
        _seed_uptrend_dataset(con)

    summary = materialize_operator_state_tables(
        db_path=db_path,
        start_date="2026-04-01",
        end_date="2026-04-05",
        symbols="NIFTY",
    )
    assert summary["ok"] is True
    assert summary["tables"]["operator_underlying_15m"]["rows_upserted"] == 8
    assert summary["tables"]["operator_underlying_60m"]["rows_upserted"] == 4
    assert summary["tables"]["operator_contract_quality"]["rows_upserted"] == 16
    assert summary["tables"]["operator_side_score_snapshot"]["rows_upserted"] == 8

    with duckdb.connect(str(db_path), read_only=True) as con:
        latest = con.execute(
            """
            SELECT active_side, ce_gate_state, pe_gate_state, ce_trade_score_final, pe_trade_score_final, setup_label
            FROM operator_side_score_snapshot
            ORDER BY event_ts DESC
            LIMIT 1
            """
        ).fetchone()
        assert latest is not None
        assert latest[0] == "CE"
        assert latest[1] == "ALLOW"
        assert float(latest[3]) > float(latest[4])
        contract_quality = con.execute(
            "SELECT contract_quality_band FROM operator_contract_quality WHERE side = 'CE' ORDER BY contract_ts DESC LIMIT 1"
        ).fetchone()
        assert contract_quality is not None
        assert contract_quality[0] in {"GOOD", "STRONG"}


def test_contract_quality_caps_stock_low_premium_decay_risk() -> None:
    frame = duckdb.query(
        """
        SELECT *
        FROM (
            VALUES
              (TIMESTAMP '2026-05-22 10:00:00', DATE '2026-05-22', 'KOTAKBANK', 'CE', 385.0, DATE '2026-05-26', 4.50, 250000.0, 100000.0, 385.0, 18.0, 0.001, 4.0),
              (TIMESTAMP '2026-05-22 10:00:00', DATE '2026-05-22', 'NIFTY', 'CE', 25000.0, DATE '2026-05-22', 12.00, 250000.0, 100000.0, 25000.0, 18.0, 0.001, 0.0)
        ) AS t(contract_ts, session_date, symbol, side, strike, expiry, mid_price, volume, oi, underlying_price, iv, moneyness_distance, dte_days)
        """
    ).fetchdf()

    out = _build_contract_quality(frame, datetime(2026, 5, 22, 10, 1))
    by_symbol = {str(row.symbol): row for row in out.itertuples(index=False)}

    assert by_symbol["KOTAKBANK"].contract_quality_score <= 44.0
    assert by_symbol["KOTAKBANK"].contract_quality_band == "WEAK"
    assert by_symbol["NIFTY"].contract_quality_score <= 64.0
