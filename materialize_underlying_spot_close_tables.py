#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "nifty_options_master.duckdb"


def _table_names(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute("show tables").fetchall()
    return {str(r[0]) for r in rows}


def _create_from_query(con: duckdb.DuckDBPyConnection, table_name: str, query: str) -> None:
    con.execute(f"CREATE OR REPLACE TABLE {table_name} AS {query}")


def _choose_queries(existing: Iterable[str]) -> Dict[str, str]:
    tables = set(existing)
    if "underlying_intraday_data_15m" in tables:
        q15 = """
            SELECT
                ts,
                CAST(date AS DATE) AS date,
                symbol,
                CAST(close AS DOUBLE) AS spot_close,
                1 AS source_row_count
            FROM underlying_intraday_data_15m
        """
    else:
        q15 = """
            SELECT
                ts,
                CAST(ts AS DATE) AS date,
                symbol,
                MEDIAN(CAST(underlying_price AS DOUBLE)) AS spot_close,
                COUNT(*) AS source_row_count
            FROM intraday_options_data
            WHERE underlying_price IS NOT NULL
              AND underlying_price > 0
            GROUP BY 1, 2, 3
        """

    if "underlying_intraday_data_60m" in tables:
        q60 = """
            SELECT
                ts,
                CAST(date AS DATE) AS date,
                symbol,
                CAST(close AS DOUBLE) AS spot_close,
                CAST(COALESCE(source_row_count, 1) AS BIGINT) AS source_row_count
            FROM underlying_intraday_data_60m
        """
    else:
        q60 = """
            SELECT
                ts,
                CAST(ts AS DATE) AS date,
                symbol,
                MEDIAN(CAST(underlying_price AS DOUBLE)) AS spot_close,
                COUNT(*) AS source_row_count
            FROM intraday_options_data_60m
            WHERE underlying_price IS NOT NULL
              AND underlying_price > 0
            GROUP BY 1, 2, 3
        """

    if "underlying_eod_data" in tables:
        qeod = """
            SELECT
                CAST(date AS DATE) AS date,
                symbol,
                CAST(close AS DOUBLE) AS spot_close,
                CAST(COALESCE(source_row_count, 1) AS BIGINT) AS source_row_count
            FROM underlying_eod_data
        """
    else:
        qeod = """
            SELECT
                date,
                symbol,
                MEDIAN(CAST(underlying_price AS DOUBLE)) AS spot_close,
                COUNT(*) AS source_row_count
            FROM options_data
            WHERE underlying_price IS NOT NULL
              AND underlying_price > 0
            GROUP BY 1, 2
        """
    return {"15m": q15, "60m": q60, "eod": qeod}


SUMMARY_QUERIES = {
    "spot_close_15m": """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT symbol) AS symbols,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM underlying_spot_close_15m
    """,
    "spot_close_60m": """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT symbol) AS symbols,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM underlying_spot_close_60m
    """,
    "spot_close_eod": """
        SELECT
            COUNT(*) AS rows,
            COUNT(DISTINCT symbol) AS symbols,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM underlying_spot_close_eod
    """,
    "spot_close_15m_by_symbol": """
        SELECT
            symbol,
            COUNT(*) AS rows,
            COUNT(DISTINCT date) AS days,
            MIN(date) AS min_date,
            MAX(date) AS max_date
        FROM underlying_spot_close_15m
        GROUP BY 1
        ORDER BY 1
    """,
}


def _fetch_one(con: duckdb.DuckDBPyConnection, sql: str) -> Dict[str, Any]:
    row = con.execute(sql).fetchone()
    cols = [d[0] for d in con.description]
    return {str(col): row[idx] for idx, col in enumerate(cols)} if row is not None else {}


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize standalone spot-close tables from native underlying tables or embedded underlying_price fields.")
    ap.add_argument("--db-path", default=str(DEFAULT_DB))
    args = ap.parse_args()

    db_path = Path(str(args.db_path)).expanduser()
    con = duckdb.connect(str(db_path))
    try:
        queries = _choose_queries(_table_names(con))
        _create_from_query(con, "underlying_spot_close_15m", queries["15m"])
        _create_from_query(con, "underlying_spot_close_60m", queries["60m"])
        _create_from_query(con, "underlying_spot_close_eod", queries["eod"])

        summary = {name: _fetch_one(con, sql) for name, sql in SUMMARY_QUERIES.items() if name != "spot_close_15m_by_symbol"}
        by_symbol = con.execute(SUMMARY_QUERIES["spot_close_15m_by_symbol"]).fetchdf().to_dict(orient="records")
        payload = {"db_path": str(db_path), "summary": summary, "spot_close_15m_by_symbol": by_symbol}
        print(json.dumps(payload, ensure_ascii=True, default=str, indent=2))
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
