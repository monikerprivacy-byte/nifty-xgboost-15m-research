#!/usr/bin/env python3
"""
Build a curated intraday dataset table from raw intraday_options_data.

The curated table applies:
- strict interval tagging + timestamp alignment
- OHLC positivity + envelope correction
- premium-aware extreme-wick exclusion
- contract-day coverage minimums (1m / 15m)

Raw source table is not modified.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import duckdb


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _build_sql(
    src_table: str,
    min_1m_bars: int,
    min_15m_bars: int,
    wick_ref_px_max: float,
    wick_range_pct_min: float,
) -> str:
    return f"""
    WITH base AS (
        SELECT
            ts,
            DATE(ts) AS date,
            symbol,
            strike,
            option_type,
            expiry_date,
            open,
            GREATEST(high, open, close) AS high,
            LEAST(low, open, close) AS low,
            close,
            vol,
            oi,
            underlying_price,
            source,
            UPPER(COALESCE(CAST(source AS VARCHAR), '')) AS source_u,
            CASE
                WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%' THEN 1
                WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%' THEN 15
                ELSE NULL
            END AS interval_min
        FROM {src_table}
    ),
    flagged AS (
        SELECT
            *,
            CASE
                WHEN ts IS NULL OR symbol IS NULL OR strike IS NULL OR option_type IS NULL OR expiry_date IS NULL THEN 0
                ELSE 1
            END AS f_required,
            CASE WHEN interval_min IS NULL THEN 0 ELSE 1 END AS f_interval_known,
            CASE
                WHEN interval_min = 1 AND EXTRACT(SECOND FROM ts) = 0 THEN 1
                WHEN interval_min = 15 AND EXTRACT(SECOND FROM ts) = 0 AND MOD(EXTRACT(MINUTE FROM ts), 15) = 0 THEN 1
                ELSE 0
            END AS f_aligned,
            CASE WHEN open > 0 AND high > 0 AND low > 0 AND close > 0 AND high >= low THEN 1 ELSE 0 END AS f_ohlc_pos,
            LEAST(open, close) AS ref_px,
            ((high - low) / NULLIF(LEAST(open, close), 0)) AS range_pct
        FROM base
    ),
    pre_clean AS (
        SELECT *
        FROM flagged
        WHERE f_required = 1
          AND f_interval_known = 1
          AND f_aligned = 1
          AND f_ohlc_pos = 1
          AND NOT (
              ref_px <= {float(wick_ref_px_max)}
              AND range_pct >= {float(wick_range_pct_min)}
          )
    ),
    cov AS (
        SELECT
            source,
            date,
            symbol,
            strike,
            option_type,
            expiry_date,
            interval_min,
            COUNT(*) AS bars_day
        FROM pre_clean
        GROUP BY 1,2,3,4,5,6,7
    ),
    final AS (
        SELECT p.*
        FROM pre_clean p
        JOIN cov c
          ON p.source = c.source
         AND p.date = c.date
         AND p.symbol = c.symbol
         AND p.strike = c.strike
         AND p.option_type = c.option_type
         AND p.expiry_date = c.expiry_date
        WHERE (c.interval_min = 1 AND c.bars_day >= {int(max(1, min_1m_bars))})
           OR (c.interval_min = 15 AND c.bars_day >= {int(max(1, min_15m_bars))})
    )
    SELECT
        ts,
        date,
        symbol,
        strike,
        option_type,
        expiry_date,
        open,
        high,
        low,
        close,
        vol,
        oi,
        underlying_price,
        source
    FROM final
    """


def _source_counts(conn: duckdb.DuckDBPyConnection, table_name: str) -> List[Dict[str, Any]]:
    rows = conn.execute(
        f"""
        SELECT source, COUNT(*) AS n
        FROM {table_name}
        GROUP BY 1
        ORDER BY n DESC
        """
    ).fetchall()
    return [{"source": str(src or ""), "rows": int(n or 0)} for src, n in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description="Build curated intraday dataset table.")
    ap.add_argument("--db-path", default=str(DEFAULT_DB), help="DuckDB path")
    ap.add_argument("--src-table", default="intraday_options_data", help="Source table")
    ap.add_argument("--out-table", default="intraday_options_data_curated", help="Curated output table")
    ap.add_argument("--min-1m-bars", type=int, default=300, help="Min bars per contract-day for 1m")
    ap.add_argument("--min-15m-bars", type=int, default=20, help="Min bars per contract-day for 15m")
    ap.add_argument("--wick-ref-px-max", type=float, default=1.0, help="Low premium threshold for wick filter")
    ap.add_argument("--wick-range-pct-min", type=float, default=8.0, help="Extreme wick threshold")
    ap.add_argument("--apply", action="store_true", help="Create/replace curated table")
    args = ap.parse_args()

    db_path = str(Path(str(args.db_path)).expanduser().resolve())
    src_table = str(args.src_table).strip()
    out_table = str(args.out_table).strip()
    if not src_table or not out_table:
        raise SystemExit("src-table and out-table are required")

    sql_curated = _build_sql(
        src_table=src_table,
        min_1m_bars=int(args.min_1m_bars),
        min_15m_bars=int(args.min_15m_bars),
        wick_ref_px_max=float(args.wick_ref_px_max),
        wick_range_pct_min=float(args.wick_range_pct_min),
    )

    with duckdb.connect(db_path, read_only=False) as conn:
        src_rows = int(conn.execute(f"SELECT COUNT(*) FROM {src_table}").fetchone()[0] or 0)
        src_by_source = _source_counts(conn, src_table)

        curated_rows = int(conn.execute(f"SELECT COUNT(*) FROM ({sql_curated})").fetchone()[0] or 0)
        curated_by_source = conn.execute(
            f"""
            SELECT source, COUNT(*) AS n
            FROM ({sql_curated})
            GROUP BY 1
            ORDER BY n DESC
            """
        ).fetchall()
        curated_by_source_out = [{"source": str(src or ""), "rows": int(n or 0)} for src, n in curated_by_source]

        if bool(args.apply):
            conn.execute(f"CREATE OR REPLACE TABLE {out_table} AS {sql_curated}")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{out_table}_core "
                f"ON {out_table} (symbol, option_type, expiry_date, ts)"
            )

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": db_path,
        "src_table": src_table,
        "out_table": out_table,
        "apply": bool(args.apply),
        "params": {
            "min_1m_bars": int(args.min_1m_bars),
            "min_15m_bars": int(args.min_15m_bars),
            "wick_ref_px_max": float(args.wick_ref_px_max),
            "wick_range_pct_min": float(args.wick_range_pct_min),
        },
        "rows": {
            "src_rows": src_rows,
            "curated_rows": curated_rows,
            "retention_pct": round(100.0 * float(curated_rows) / float(max(1, src_rows)), 4),
        },
        "src_by_source": src_by_source,
        "curated_by_source": curated_by_source_out,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()
    js = LOGS_DIR / f"intraday_curated_build_{tag}.json"
    latest_js = LOGS_DIR / "intraday_curated_build_latest.json"
    md = LOGS_DIR / f"intraday_curated_build_{tag}.md"
    latest_md = LOGS_DIR / "intraday_curated_build_latest.md"

    blob = json.dumps(report, indent=2, ensure_ascii=True)
    js.write_text(blob, encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Intraday Curated Build")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- Apply mode: `{report['apply']}`")
    lines.append(f"- Source table: `{src_table}`")
    lines.append(f"- Curated table: `{out_table}`")
    lines.append("")
    lines.append("## Rows")
    lines.append(f"- Source rows: `{src_rows}`")
    lines.append(f"- Curated rows: `{curated_rows}`")
    lines.append(f"- Retention: `{report['rows']['retention_pct']}%`")
    lines.append("")
    lines.append("## Curated By Source")
    for row in curated_by_source_out:
        lines.append(f"- `{row['source']}`: `{row['rows']}`")
    lines.append("")
    md_text = "\n".join(lines)
    md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(json.dumps({"report_json": str(js), "report_md": str(md), "apply": bool(args.apply)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
