from __future__ import annotations

from datetime import date, time
from pathlib import Path

import duckdb
import auto_backfill_readiness as mod


def test_latest_completed_trading_day_skips_weekend() -> None:
    got = mod.latest_completed_trading_day(
        end_date=date(2026, 5, 17),
        today=date(2026, 5, 17),
        now_time=time(12, 0),
    )

    assert got == date(2026, 5, 15)


def test_latest_completed_trading_day_before_close_uses_previous_session() -> None:
    got = mod.latest_completed_trading_day(
        end_date=date(2026, 5, 18),
        today=date(2026, 5, 18),
        now_time=time(9, 30),
    )

    assert got == date(2026, 5, 15)


def test_latest_completed_trading_day_after_close_keeps_today() -> None:
    got = mod.latest_completed_trading_day(
        end_date=date(2026, 5, 18),
        today=date(2026, 5, 18),
        now_time=time(16, 0),
    )

    assert got == date(2026, 5, 18)


def _build_low_bar_db(path: Path, *, duplicate: bool = False) -> None:
    con = duckdb.connect(str(path))
    try:
        con.execute(
            """
            create table intraday_options_data (
              symbol varchar,
              strike double,
              option_type varchar,
              expiry_date date,
              ts timestamp,
              close double
            )
            """
        )
        con.execute(
            """
            create table intraday_options_data_60m (
              symbol varchar,
              strike double,
              option_type varchar,
              expiry_date date,
              ts timestamp,
              close double
            )
            """
        )
        con.execute(
            """
            insert into intraday_options_data values
              ('BANKNIFTY', 53800, 'CE', date '2026-07-28', timestamp '2026-05-15 15:15:00', 100),
              ('BANKNIFTY', 53800, 'CE', date '2026-07-28', timestamp '2026-05-15 15:20:00', 101),
              ('BANKNIFTY', 53800, 'CE', date '2026-07-28', timestamp '2026-05-15 15:29:00', 102)
            """
        )
        if duplicate:
            con.execute(
                """
                insert into intraday_options_data values
                  ('BANKNIFTY', 53800, 'CE', date '2026-07-28', timestamp '2026-05-15 15:29:00', 102)
                """
            )
        con.execute(
            """
            insert into intraday_options_data
            select 'NIFTY', 25000, 'PE', date '2026-05-26',
                   timestamp '2026-05-15 09:15:00' + (i * interval '5 minutes'),
                   50 + i
            from range(0, 76) t(i)
            """
        )
        con.execute(
            """
            insert into intraday_options_data_60m values
              ('BANKNIFTY', 53800, 'CE', date '2026-07-28', timestamp '2026-05-15 15:15:00', 100),
              ('NIFTY', 25000, 'PE', date '2026-05-26', timestamp '2026-05-15 15:15:00', 50)
            """
        )
    finally:
        con.close()


def test_quarantine_low_bar_contracts_moves_only_below_floor_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _build_low_bar_db(db_path)

    result = mod.quarantine_low_bar_contracts(
        db_path=db_path,
        session_date=date(2026, 5, 15),
        symbols=["NIFTY", "BANKNIFTY"],
        expected_15m_bars=25,
        min_market_close_hhmm="15:15",
        max_low_contracts=10,
        max_low_rows=500,
        audit_dir=tmp_path / "audit",
        apply=True,
    )

    assert result["status"] == "QUARANTINED"
    assert result["rows_quarantined"] == 3
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        remaining_banknifty = con.execute(
            "select count(*) from intraday_options_data where symbol = 'BANKNIFTY'"
        ).fetchone()[0]
        remaining_nifty = con.execute(
            "select count(*) from intraday_options_data where symbol = 'NIFTY'"
        ).fetchone()[0]
        quarantined = con.execute(
            f"select count(*) from {mod.LOW_BAR_QUARANTINE_TABLE}"
        ).fetchone()[0]
    finally:
        con.close()
    assert remaining_banknifty == 0
    assert remaining_nifty == 76
    assert quarantined == 3


def test_quarantine_low_bar_contracts_rejects_duplicate_session(tmp_path: Path) -> None:
    db_path = tmp_path / "test.duckdb"
    _build_low_bar_db(db_path, duplicate=True)

    result = mod.quarantine_low_bar_contracts(
        db_path=db_path,
        session_date=date(2026, 5, 15),
        symbols=["NIFTY", "BANKNIFTY"],
        expected_15m_bars=25,
        min_market_close_hhmm="15:15",
        max_low_contracts=10,
        max_low_rows=500,
        audit_dir=tmp_path / "audit",
        apply=True,
    )

    assert result["status"] == "UNSAFE"
    assert "duplicate_groups_15m_session:1" in result["safety_errors"]
