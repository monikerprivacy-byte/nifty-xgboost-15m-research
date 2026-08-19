#!/usr/bin/env python3
"""
Repair intraday OHLC integrity in DuckDB.

Fixes:
1) Re-labels `upstox_api_15m` rows that are minute-aligned but not 15m-aligned to `upstox_api_1m`.
2) Removes source-interval misaligned rows (`*_15m` not on 15m boundary, `*_1m` with non-zero seconds).
3) Removes non-positive/invalid OHLC rows.
4) Repairs OHLC envelope (`high >= max(open, close)`, `low <= min(open, close)`).

Always emits a JSON + Markdown report in `logs/`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"
DEFAULT_TABLE = "intraday_options_data"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _fetch_one(conn: duckdb.DuckDBPyConnection, sql: str) -> int:
    row = conn.execute(sql).fetchone()
    if not row:
        return 0
    return int(row[0] or 0)


def _source_top(conn: duckdb.DuckDBPyConnection, table: str, limit: int = 20) -> List[Tuple[str, int]]:
    rows = conn.execute(
        f"""
        SELECT CAST(source AS VARCHAR) AS source, COUNT(*) AS n
        FROM {table}
        GROUP BY 1
        ORDER BY n DESC
        LIMIT {int(max(1, limit))}
        """
    ).fetchall()
    out: List[Tuple[str, int]] = []
    for src, n in rows:
        out.append((str(src or ""), int(n or 0)))
    return out


def _collect_stats(conn: duckdb.DuckDBPyConnection, table: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    stats["rows_total"] = _fetch_one(conn, f"SELECT COUNT(*) FROM {table}")
    stats["source_top"] = _source_top(conn, table=table, limit=20)
    stats["misaligned_15m"] = _fetch_one(
        conn,
        f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%'
          AND (
              EXTRACT(SECOND FROM ts) <> 0
              OR MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
          )
        """,
    )
    stats["misaligned_1m"] = _fetch_one(
        conn,
        f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%'
          AND EXTRACT(SECOND FROM ts) <> 0
        """,
    )
    stats["upstox_api_15m_not_15m_boundary"] = _fetch_one(
        conn,
        f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), ''))) = 'UPSTOX_API_15M'
          AND EXTRACT(SECOND FROM ts) = 0
          AND MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
        """,
    )
    stats["invalid_ohlc_non_positive_or_null"] = _fetch_one(
        conn,
        f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE ts IS NULL
           OR symbol IS NULL
           OR strike IS NULL
           OR option_type IS NULL
           OR expiry_date IS NULL
           OR open IS NULL
           OR high IS NULL
           OR low IS NULL
           OR close IS NULL
           OR open <= 0
           OR high <= 0
           OR low <= 0
           OR close <= 0
        """,
    )
    stats["ohlc_envelope_break"] = _fetch_one(
        conn,
        f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE open > 0
          AND high > 0
          AND low > 0
          AND close > 0
          AND (
              high < GREATEST(open, close)
              OR low > LEAST(open, close)
              OR high < low
          )
        """,
    )
    return stats


def _repair(conn: duckdb.DuckDBPyConnection, table: str, apply: bool) -> Dict[str, int]:
    actions: Dict[str, int] = {}

    q_relabel = f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), ''))) = 'UPSTOX_API_15M'
          AND EXTRACT(SECOND FROM ts) = 0
          AND MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
    """
    actions["relabel_upstox_15m_to_1m"] = _fetch_one(conn, q_relabel)
    if apply and actions["relabel_upstox_15m_to_1m"] > 0:
        conn.execute(
            f"""
            UPDATE {table}
               SET source = 'upstox_api_1m'
             WHERE UPPER(TRIM(COALESCE(CAST(source AS VARCHAR), ''))) = 'UPSTOX_API_15M'
               AND EXTRACT(SECOND FROM ts) = 0
               AND MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
            """
        )

    q_drop_misaligned = f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE (
                UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%'
                AND (
                    EXTRACT(SECOND FROM ts) <> 0
                    OR MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
                )
              )
           OR (
                UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%'
                AND EXTRACT(SECOND FROM ts) <> 0
              )
    """
    actions["delete_interval_misaligned"] = _fetch_one(conn, q_drop_misaligned)
    if apply and actions["delete_interval_misaligned"] > 0:
        conn.execute(
            f"""
            DELETE FROM {table}
            WHERE (
                    UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%'
                    AND (
                        EXTRACT(SECOND FROM ts) <> 0
                        OR MOD(EXTRACT(MINUTE FROM ts), 15) <> 0
                    )
                  )
               OR (
                    UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%'
                    AND EXTRACT(SECOND FROM ts) <> 0
                  )
            """
        )

    q_drop_invalid = f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE ts IS NULL
           OR symbol IS NULL
           OR strike IS NULL
           OR option_type IS NULL
           OR expiry_date IS NULL
           OR open IS NULL
           OR high IS NULL
           OR low IS NULL
           OR close IS NULL
           OR open <= 0
           OR high <= 0
           OR low <= 0
           OR close <= 0
    """
    actions["delete_invalid_ohlc"] = _fetch_one(conn, q_drop_invalid)
    if apply and actions["delete_invalid_ohlc"] > 0:
        conn.execute(
            f"""
            DELETE FROM {table}
            WHERE ts IS NULL
               OR symbol IS NULL
               OR strike IS NULL
               OR option_type IS NULL
               OR expiry_date IS NULL
               OR open IS NULL
               OR high IS NULL
               OR low IS NULL
               OR close IS NULL
               OR open <= 0
               OR high <= 0
               OR low <= 0
               OR close <= 0
            """
        )

    q_fix_envelope = f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE open > 0
          AND high > 0
          AND low > 0
          AND close > 0
          AND (
              high < GREATEST(open, close)
              OR low > LEAST(open, close)
          )
    """
    actions["repair_ohlc_envelope"] = _fetch_one(conn, q_fix_envelope)
    if apply and actions["repair_ohlc_envelope"] > 0:
        conn.execute(
            f"""
            UPDATE {table}
               SET high = GREATEST(high, open, close),
                   low = LEAST(low, open, close)
             WHERE open > 0
               AND high > 0
               AND low > 0
               AND close > 0
               AND (
                   high < GREATEST(open, close)
                   OR low > LEAST(open, close)
               )
            """
        )

    q_drop_inverted = f"""
        SELECT COUNT(*)
        FROM {table}
        WHERE open > 0
          AND high > 0
          AND low > 0
          AND close > 0
          AND high < low
    """
    actions["delete_inverted_hl_after_repair"] = _fetch_one(conn, q_drop_inverted)
    if apply and actions["delete_inverted_hl_after_repair"] > 0:
        conn.execute(
            f"""
            DELETE FROM {table}
            WHERE open > 0
              AND high > 0
              AND low > 0
              AND close > 0
              AND high < low
            """
        )

    return actions


def _as_md(report: Dict[str, Any]) -> str:
    before = report.get("before", {}) or {}
    after = report.get("after", {}) or {}
    actions = report.get("actions", {}) or {}
    lines: List[str] = []
    lines.append("# Intraday OHLC Integrity Repair")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Apply mode: `{bool(report.get('apply'))}`")
    lines.append(f"- DB path: `{report.get('db_path')}`")
    lines.append(f"- Table: `{report.get('table')}`")
    lines.append("")
    lines.append("## Actions")
    for k in [
        "relabel_upstox_15m_to_1m",
        "delete_interval_misaligned",
        "delete_invalid_ohlc",
        "repair_ohlc_envelope",
        "delete_inverted_hl_after_repair",
    ]:
        lines.append(f"- {k}: `{int(actions.get(k, 0) or 0)}`")
    lines.append("")
    lines.append("## Before vs After")
    for key in [
        "rows_total",
        "misaligned_15m",
        "misaligned_1m",
        "upstox_api_15m_not_15m_boundary",
        "invalid_ohlc_non_positive_or_null",
        "ohlc_envelope_break",
    ]:
        lines.append(f"- {key}: `{before.get(key)}` -> `{after.get(key)}`")
    lines.append("")
    lines.append("## Top Sources (After)")
    for src, n in (after.get("source_top") or [])[:15]:
        lines.append(f"- `{src}`: `{n}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Repair intraday OHLC integrity in DuckDB.")
    ap.add_argument("--db-path", default=str(DEFAULT_DB), help="DuckDB database path.")
    ap.add_argument("--table", default=DEFAULT_TABLE, help="Target intraday table.")
    ap.add_argument("--apply", action="store_true", help="Apply changes. Default is dry-run.")
    args = ap.parse_args()

    db_path = str(Path(str(args.db_path)).expanduser().resolve())
    table = str(args.table or DEFAULT_TABLE).strip()
    if not table:
        raise SystemExit("table is required")

    with duckdb.connect(db_path, read_only=False) as conn:
        before = _collect_stats(conn, table=table)
        if args.apply:
            conn.execute("BEGIN TRANSACTION")
        actions = _repair(conn, table=table, apply=bool(args.apply))
        if args.apply:
            conn.execute("COMMIT")
        after = _collect_stats(conn, table=table)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "apply": bool(args.apply),
        "db_path": db_path,
        "table": table,
        "actions": actions,
        "before": before,
        "after": after,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _ts()
    js = LOGS_DIR / f"intraday_ohlc_integrity_repair_{stamp}.json"
    md = LOGS_DIR / f"intraday_ohlc_integrity_repair_{stamp}.md"
    latest_js = LOGS_DIR / "intraday_ohlc_integrity_repair_latest.json"
    latest_md = LOGS_DIR / "intraday_ohlc_integrity_repair_latest.md"

    blob = json.dumps(report, indent=2, ensure_ascii=True)
    js.write_text(blob, encoding="utf-8")
    md.write_text(_as_md(report), encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")
    latest_md.write_text(_as_md(report), encoding="utf-8")

    print(json.dumps({"report_json": str(js), "report_md": str(md), "apply": bool(args.apply)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
