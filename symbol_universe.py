"""
symbol_universe.py
Shared symbol-universe helpers for configurable F&O operation.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

import duckdb

from settings import (
    CUSTOM_SYMBOL_UNIVERSE,
    DB_PATH,
    DB_TABLE_NAME,
    INDEX_SYMBOLS,
    SYMBOL_UNIVERSE_MODE,
)


def _normalize_symbols(symbols: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = str(raw or "").strip().upper()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def load_symbols_from_db(
    db_path: str = DB_PATH,
    table_name: str = DB_TABLE_NAME,
    min_rows: int = 1,
    limit: int = 500,
) -> List[str]:
    conn = None
    try:
        conn = duckdb.connect(db_path, read_only=True)
        rows = conn.execute(
            f"""
            SELECT symbol, COUNT(*) AS c
            FROM {table_name}
            WHERE symbol IS NOT NULL
              AND TRIM(CAST(symbol AS VARCHAR)) <> ''
              AND option_type IN ('CE', 'PE')
            GROUP BY symbol
            HAVING COUNT(*) >= ?
            ORDER BY c DESC, symbol ASC
            LIMIT ?
            """,
            [max(1, int(min_rows)), max(1, int(limit))],
        ).fetchall()
        return _normalize_symbols([r[0] for r in rows if r and r[0] is not None])
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def resolve_symbol_universe(
    configured_symbols: Sequence[str] | None = None,
    fallback_symbols: Sequence[str] | None = None,
    use_db: bool = True,
    min_rows: int = 1,
    limit: int = 500,
) -> List[str]:
    explicit = _normalize_symbols(configured_symbols or [])
    if explicit:
        return explicit

    mode = str(SYMBOL_UNIVERSE_MODE or "").strip().upper()
    custom = _normalize_symbols(CUSTOM_SYMBOL_UNIVERSE or [])

    if mode == "CUSTOM_LIST" and custom:
        if use_db:
            db_limit = max(int(limit), max(1000, len(custom) * 5))
            from_db_set = set(load_symbols_from_db(min_rows=min_rows, limit=db_limit))
            if from_db_set:
                filtered = [s for s in custom if s in from_db_set]
                if filtered:
                    return filtered
        return custom

    if use_db:
        from_db = load_symbols_from_db(min_rows=min_rows, limit=limit)
        if from_db:
            return from_db

    fallback = _normalize_symbols(fallback_symbols or INDEX_SYMBOLS)
    return fallback if fallback else ["NIFTY"]
