from __future__ import annotations

import json
from pathlib import Path

import duckdb

from utils.live_dump_reader import discover_session_dates, load_session_rows


def test_load_session_rows_auto_prefers_archive_parquet(tmp_path: Path) -> None:
    archive_dir = tmp_path / "data" / "live_market_archive" / "date=2026-03-13" / "session=market"
    archive_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = archive_dir / "part-000.parquet"

    conn = duckdb.connect()
    try:
        conn.execute(
            f"""
            COPY (
              SELECT
                '2026-03-13T09:15:00+05:30'::VARCHAR AS ts_iso,
                'NIFTY'::VARCHAR AS symbol,
                1741837500::DOUBLE AS ts,
                'CE'::VARCHAR AS side,
                23300::DOUBLE AS strike
            )
            TO '{str(parquet_path).replace("'", "''")}'
            (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()

    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({"ts_iso": "2026-03-13T09:16:00+05:30", "symbol": "SBIN", "ts": 1741837560}) + "\n",
        encoding="utf-8",
    )

    source, rows = load_session_rows("2026-03-13", root=tmp_path)

    assert source.kind == "archive_parquet"
    assert source.auto_resolved is True
    assert len(rows) == 1
    assert rows[0]["symbol"] == "NIFTY"


def test_load_session_rows_auto_falls_back_to_snapshot_jsonl(tmp_path: Path) -> None:
    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        "\n".join(
            [
                json.dumps({"ts_iso": "2026-03-13T09:15:00", "symbol": "NIFTY", "ts": 1741837500}),
                json.dumps({"ts_iso": "2026-03-14T09:15:00", "symbol": "NIFTY", "ts": 1741923900}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    source, rows = load_session_rows("2026-03-13", root=tmp_path)

    assert source.kind == "snapshot_jsonl"
    assert source.row_count == 1
    assert len(rows) == 1
    assert rows[0]["symbol"] == "NIFTY"


def test_load_session_rows_supports_explicit_parquet_input(tmp_path: Path) -> None:
    parquet_path = tmp_path / "rows.parquet"
    conn = duckdb.connect()
    try:
        conn.execute(
            f"""
            COPY (
              SELECT
                '2026-03-13T10:00:00+05:30'::VARCHAR AS ts_iso,
                'RELIANCE'::VARCHAR AS symbol,
                1741840800::DOUBLE AS ts,
                'PE'::VARCHAR AS side,
                1400::DOUBLE AS strike
            )
            TO '{str(parquet_path).replace("'", "''")}'
            (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()

    source, rows = load_session_rows("2026-03-13", explicit_input=parquet_path, root=tmp_path)

    assert source.kind == "explicit_parquet"
    assert source.auto_resolved is False
    assert len(rows) == 1
    assert rows[0]["symbol"] == "RELIANCE"


def test_load_session_rows_parquet_filters_by_session_date_from_ts_fallback(tmp_path: Path) -> None:
    parquet_path = tmp_path / "rows.parquet"
    conn = duckdb.connect()
    try:
        conn.execute(
            f"""
            COPY (
              SELECT
                NULL::VARCHAR AS ts_iso,
                'RELIANCE'::VARCHAR AS symbol,
                1773376200::DOUBLE AS ts
              UNION ALL
              SELECT
                NULL::VARCHAR AS ts_iso,
                'SBIN'::VARCHAR AS symbol,
                1773462600::DOUBLE AS ts
            )
            TO '{str(parquet_path).replace("'", "''")}'
            (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()

    source, rows = load_session_rows("2026-03-13", explicit_input=parquet_path, root=tmp_path)

    assert source.kind == "explicit_parquet"
    assert len(rows) == 1
    assert rows[0]["symbol"] == "RELIANCE"


def test_load_session_rows_supports_explicit_jsonl_input(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "rows.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"ts_iso": "2026-03-13T10:00:00+05:30", "symbol": "RELIANCE", "ts": 1741840800}),
                json.dumps({"ts_iso": "2026-03-14T10:00:00+05:30", "symbol": "SBIN", "ts": 1741927200}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    source, rows = load_session_rows("2026-03-13", explicit_input=jsonl_path, root=tmp_path)

    assert source.kind == "explicit_jsonl"
    assert source.auto_resolved is False
    assert len(rows) == 1
    assert rows[0]["symbol"] == "RELIANCE"


def test_discover_session_dates_merges_archive_snapshot_and_legacy(tmp_path: Path) -> None:
    archive_dir = tmp_path / "data" / "live_market_archive" / "date=2026-03-13" / "session=market"
    archive_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = archive_dir / "part-000.parquet"

    conn = duckdb.connect()
    try:
        conn.execute(
            f"""
            COPY (
              SELECT
                '2026-03-13T09:15:00+05:30'::VARCHAR AS ts_iso,
                'NIFTY'::VARCHAR AS symbol,
                1741837500::DOUBLE AS ts
            )
            TO '{str(parquet_path).replace("'", "''")}'
            (FORMAT PARQUET)
            """
        )
    finally:
        conn.close()

    snapshot_path = tmp_path / "data" / "live_intraday_snapshots.jsonl"
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(
        json.dumps({"ts_iso": "2026-03-14T09:15:00+05:30", "symbol": "SBIN", "ts": 1741923900}) + "\n",
        encoding="utf-8",
    )

    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    legacy_path = logs_dir / "live_market_dump_20260315_153000.jsonl"
    legacy_path.write_text(
        json.dumps({"ts_iso": "2026-03-15T09:15:00+05:30", "symbol": "RELIANCE", "ts": 1742010300}) + "\n",
        encoding="utf-8",
    )

    dates = discover_session_dates(root=tmp_path, min_date="2026-03-14")

    assert dates == ["2026-03-14", "2026-03-15"]
