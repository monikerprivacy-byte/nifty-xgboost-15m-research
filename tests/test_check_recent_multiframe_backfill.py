from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb

import check_recent_multiframe_backfill as mod


def _seed_db(db_path: Path) -> None:
    with duckdb.connect(str(db_path)) as con:
        con.execute("create table options_data(date date, symbol varchar, source varchar)")
        con.execute("create table intraday_options_data(ts timestamp, symbol varchar, source varchar)")
        con.execute("create table intraday_options_data_60m(ts timestamp, symbol varchar, source varchar)")
        con.execute(
            "insert into options_data values "
            "('2026-03-12', 'NIFTY', 'seed')"
        )
        con.execute(
            "insert into intraday_options_data values "
            "('2026-03-12 15:29:00', 'NIFTY', 'seed_15m')"
        )
        con.execute(
            "insert into intraday_options_data_60m values "
            "('2026-03-12 15:15:00', 'NIFTY', 'seed_60m')"
        )


def test_parse_date_tolerates_extra_day_zero_padding() -> None:
    assert mod._parse_date("2026-04-010") == date(2026, 4, 10)


def test_evaluate_skips_non_trading_days_without_missing_data_failures(tmp_path: Path) -> None:
    primary = tmp_path / "primary.duckdb"
    research = tmp_path / "research.duckdb"
    shadow = tmp_path / "shadow.duckdb"
    _seed_db(primary)
    _seed_db(research)
    _seed_db(shadow)

    result = mod.evaluate(
        primary_db=primary,
        research_1m_db=research,
        shadow_db=shadow,
        start_date=date(2026, 3, 15),
        end_date=date(2026, 3, 15),
        primary_15m_source_prefix="",
        primary_60m_source_prefix="",
        research_1m_source_prefix="",
        allow_primary_lock_fallback=False,
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "missing_options_data_dates:['2026-03-15']" not in result["errors"]
    assert "missing_primary_60m_dates:['2026-03-15']" not in result["errors"]
    assert "expected_trading_dates=[]" in result["metrics"]
    assert "skipped_non_trading_dates:['2026-03-15']" in result["warnings"]


def test_evaluate_falls_back_to_shadow_when_primary_locked(
    tmp_path: Path,
    monkeypatch,
) -> None:
    primary = tmp_path / "primary.duckdb"
    research = tmp_path / "research.duckdb"
    shadow = tmp_path / "shadow.duckdb"
    _seed_db(primary)
    _seed_db(research)
    _seed_db(shadow)

    real_connect = mod.duckdb.connect

    def fake_connect(path: str, read_only: bool = False):
        if str(path) == str(primary) and read_only:
            raise duckdb.IOException("IO Error: Could not set lock on file")
        return real_connect(path, read_only=read_only)

    monkeypatch.setattr(mod.duckdb, "connect", fake_connect)

    result = mod.evaluate(
        primary_db=primary,
        research_1m_db=research,
        shadow_db=shadow,
        start_date=date(2026, 3, 12),
        end_date=date(2026, 3, 12),
        primary_15m_source_prefix="",
        primary_60m_source_prefix="",
        research_1m_source_prefix="",
        allow_primary_lock_fallback=True,
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert any("primary_db_source=shadow_snapshot_fallback" == m for m in result["metrics"])
    assert any(w.startswith("primary_db_locked_using_shadow_snapshot:") for w in result["warnings"])
    assert "shadow_snapshot_used_as_primary_compare_basis" in result["warnings"]


def test_evaluate_raises_without_lock_fallback(tmp_path: Path, monkeypatch) -> None:
    primary = tmp_path / "primary.duckdb"
    research = tmp_path / "research.duckdb"
    shadow = tmp_path / "shadow.duckdb"
    _seed_db(primary)
    _seed_db(research)
    _seed_db(shadow)

    real_connect = mod.duckdb.connect

    def fake_connect(path: str, read_only: bool = False):
        if str(path) == str(primary) and read_only:
            raise duckdb.IOException("IO Error: Could not set lock on file")
        return real_connect(path, read_only=read_only)

    monkeypatch.setattr(mod.duckdb, "connect", fake_connect)

    try:
        mod.evaluate(
            primary_db=primary,
            research_1m_db=research,
            shadow_db=shadow,
            start_date=date(2026, 3, 12),
            end_date=date(2026, 3, 12),
            primary_15m_source_prefix="",
            primary_60m_source_prefix="",
            research_1m_source_prefix="",
            allow_primary_lock_fallback=False,
        )
    except duckdb.IOException:
        pass
    else:
        raise AssertionError("expected primary lock without fallback to raise duckdb.IOException")


def test_evaluate_relaxes_current_day_missing_eod_and_60m_when_enabled(tmp_path: Path) -> None:
    primary = tmp_path / "primary.duckdb"
    research = tmp_path / "research.duckdb"
    shadow = tmp_path / "shadow.duckdb"
    with duckdb.connect(str(primary)) as con:
        con.execute("create table options_data(date date, symbol varchar, source varchar)")
        con.execute("create table intraday_options_data(ts timestamp, symbol varchar, source varchar)")
        con.execute("create table intraday_options_data_60m(ts timestamp, symbol varchar, source varchar)")
        con.execute(
            "insert into intraday_options_data values "
            "('2026-03-16 15:29:00', 'NIFTY', 'seed_15m')"
        )
    _seed_db(research)
    _seed_db(shadow)

    result = mod.evaluate(
        primary_db=primary,
        research_1m_db=research,
        shadow_db=shadow,
        start_date=date(2026, 3, 15),
        end_date=date(2026, 3, 16),
        primary_15m_source_prefix="",
        primary_60m_source_prefix="",
        research_1m_source_prefix="",
        allow_primary_lock_fallback=False,
        allow_current_day_incomplete=True,
        today=date(2026, 3, 16),
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "missing_options_data_dates:['2026-03-16']" not in result["errors"]
    assert "missing_primary_60m_dates:['2026-03-16']" not in result["errors"]
    assert "current_day_missing_options_data_relaxed:['2026-03-16']" in result["warnings"]
    assert "current_day_missing_primary_60m_relaxed:['2026-03-16']" in result["warnings"]
