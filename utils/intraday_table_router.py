from __future__ import annotations

import os
from pathlib import Path

import duckdb

from settings import DB_PATH, INTRADAY_TABLE_NAME


def _table_exists(table_name: str) -> bool:
    t = str(table_name or "").strip()
    if not t:
        return False
    db = Path(str(DB_PATH)).expanduser().resolve()
    if not db.exists():
        return False
    try:
        with duckdb.connect(str(db), read_only=True) as con:
            row = con.execute(
                """
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE table_name = ?
                """,
                [t],
            ).fetchone()
        return bool(int((row or [0])[0] or 0) > 0)
    except Exception:
        return False


def intraday_research_table() -> str:
    """
    Preferred intraday table for research/training/evaluation scripts.
    Priority:
    1) INTRADAY_RESEARCH_TABLE env override (if exists)
    2) intraday_options_data_curated (if exists)
    3) settings.INTRADAY_TABLE_NAME (raw live table)
    """
    env_table = str(os.getenv("INTRADAY_RESEARCH_TABLE", "") or "").strip()
    if env_table and _table_exists(env_table):
        return env_table
    curated = "intraday_options_data_curated"
    if _table_exists(curated):
        return curated
    return str(INTRADAY_TABLE_NAME)
