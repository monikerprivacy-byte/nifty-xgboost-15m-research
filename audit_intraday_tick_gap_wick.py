#!/usr/bin/env python3
"""
Audit intraday data for interval alignment, tick-gap sparsity, and wick outliers.
Writes JSON + Markdown reports to logs/.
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
DEFAULT_TABLE = "intraday_options_data"


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(conn: duckdb.DuckDBPyConnection, table: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {}

    report["rows_total"] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] or 0)
    report["source_top"] = [
        {"source": str(src or ""), "rows": int(n or 0)}
        for src, n in conn.execute(
            f"""
            SELECT CAST(source AS VARCHAR) AS source, COUNT(*) AS n
            FROM {table}
            GROUP BY 1
            ORDER BY n DESC
            LIMIT 20
            """
        ).fetchall()
    ]

    align_rows = conn.execute(
        f"""
        WITH base AS (
            SELECT
                CAST(source AS VARCHAR) AS source,
                ts,
                CASE
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%' THEN 1
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%' THEN 15
                    ELSE NULL
                END AS iv
            FROM {table}
            WHERE source IS NOT NULL
        )
        SELECT
            source,
            COUNT(*) AS rows_total,
            SUM(CASE WHEN iv = 1 AND EXTRACT(SECOND FROM ts) <> 0 THEN 1 ELSE 0 END) AS bad_1m_sec,
            SUM(CASE WHEN iv = 15 AND (EXTRACT(SECOND FROM ts) <> 0 OR MOD(EXTRACT(MINUTE FROM ts), 15) <> 0) THEN 1 ELSE 0 END) AS bad_15m_align
        FROM base
        WHERE iv IS NOT NULL
        GROUP BY 1
        ORDER BY rows_total DESC
        """
    ).fetchall()
    report["alignment_by_source"] = [
        {
            "source": str(src or ""),
            "rows_total": int(n or 0),
            "bad_1m_sec": int(b1 or 0),
            "bad_15m_align": int(b15 or 0),
        }
        for src, n, b1, b15 in align_rows
    ]

    quality_rows = conn.execute(
        f"""
        WITH b AS (
            SELECT
                CAST(source AS VARCHAR) AS source,
                open, high, low, close,
                GREATEST(open, close) AS oc_max,
                LEAST(open, close) AS oc_min
            FROM {table}
            WHERE open > 0 AND high > 0 AND low > 0 AND close > 0
        )
        SELECT
            source,
            COUNT(*) AS rows_total,
            SUM(CASE WHEN high < oc_max OR low > oc_min OR high < low THEN 1 ELSE 0 END) AS bad_ohlc,
            SUM(CASE WHEN ((high - low) / NULLIF(oc_min, 0)) >= 1 THEN 1 ELSE 0 END) AS range_ge_100pct,
            SUM(CASE WHEN ((high - low) / NULLIF(oc_min, 0)) >= 2 THEN 1 ELSE 0 END) AS range_ge_200pct,
            SUM(CASE WHEN ((high - low) / NULLIF(oc_min, 0)) >= 5 THEN 1 ELSE 0 END) AS range_ge_500pct,
            SUM(CASE WHEN ((high - low) / NULLIF(oc_min, 0)) >= 8 THEN 1 ELSE 0 END) AS range_ge_800pct,
            QUANTILE_CONT((high - low) / NULLIF(oc_min, 0), 0.95) AS q95_range_pct,
            QUANTILE_CONT((high - low) / NULLIF(oc_min, 0), 0.99) AS q99_range_pct
        FROM b
        GROUP BY 1
        ORDER BY rows_total DESC
        """
    ).fetchall()
    report["candle_quality_by_source"] = [
        {
            "source": str(src or ""),
            "rows_total": int(n or 0),
            "bad_ohlc": int(bad or 0),
            "range_ge_100pct": int(r1 or 0),
            "range_ge_200pct": int(r2 or 0),
            "range_ge_500pct": int(r5 or 0),
            "range_ge_800pct": int(r8 or 0),
            "q95_range_pct": float(q95 or 0.0),
            "q99_range_pct": float(q99 or 0.0),
        }
        for src, n, bad, r1, r2, r5, r8, q95, q99 in quality_rows
    ]

    sparsity_rows = conn.execute(
        f"""
        WITH tagged AS (
            SELECT
                CAST(source AS VARCHAR) AS source,
                CASE
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%' THEN 1
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%' THEN 15
                    ELSE NULL
                END AS iv,
                DATE(ts) AS d,
                symbol, strike, option_type, expiry_date
            FROM {table}
            WHERE source IS NOT NULL
        ),
        per_contract_day AS (
            SELECT source, iv, d, symbol, strike, option_type, expiry_date, COUNT(*) AS bars
            FROM tagged
            WHERE iv IS NOT NULL
            GROUP BY 1,2,3,4,5,6,7
        )
        SELECT
            source,
            iv,
            COUNT(*) AS contract_days,
            AVG(bars) AS avg_bars,
            QUANTILE_CONT(bars, 0.10) AS p10_bars,
            QUANTILE_CONT(bars, 0.50) AS p50_bars,
            QUANTILE_CONT(bars, 0.90) AS p90_bars,
            SUM(CASE WHEN iv = 1 AND bars < 300 THEN 1 ELSE 0 END) AS sparse_1m_lt_300,
            SUM(CASE WHEN iv = 15 AND bars < 20 THEN 1 ELSE 0 END) AS sparse_15m_lt_20
        FROM per_contract_day
        GROUP BY 1,2
        ORDER BY contract_days DESC
        """
    ).fetchall()
    report["contract_day_sparsity"] = [
        {
            "source": str(src or ""),
            "interval_minutes": int(iv or 0),
            "contract_days": int(cd or 0),
            "avg_bars": float(avg or 0.0),
            "p10_bars": float(p10 or 0.0),
            "p50_bars": float(p50 or 0.0),
            "p90_bars": float(p90 or 0.0),
            "sparse_1m_lt_300": int(s1 or 0),
            "sparse_15m_lt_20": int(s15 or 0),
        }
        for src, iv, cd, avg, p10, p50, p90, s1, s15 in sparsity_rows
    ]

    outliers = conn.execute(
        f"""
        SELECT
            ts, symbol, strike, option_type, expiry_date, source,
            open, high, low, close,
            ((high - low) / NULLIF(LEAST(open, close), 0)) AS range_pct
        FROM {table}
        WHERE open > 0
          AND high > 0
          AND low > 0
          AND close > 0
          AND ((high - low) / NULLIF(LEAST(open, close), 0)) >= 8
        ORDER BY range_pct DESC
        LIMIT 50
        """
    ).fetchall()
    report["extreme_outlier_samples"] = [
        {
            "ts": str(ts),
            "symbol": str(sym or ""),
            "strike": float(strike or 0.0),
            "option_type": str(opt or ""),
            "expiry_date": str(exp),
            "source": str(src or ""),
            "open": float(o or 0.0),
            "high": float(h or 0.0),
            "low": float(l or 0.0),
            "close": float(c or 0.0),
            "range_pct": float(rp or 0.0),
        }
        for ts, sym, strike, opt, exp, src, o, h, l, c, rp in outliers
    ]

    return report


def _as_md(report: Dict[str, Any], db_path: str, table: str) -> str:
    lines: List[str] = []
    lines.append("# Intraday Tick-Gap + Wick Audit")
    lines.append("")
    lines.append(f"- Generated: `{datetime.now().isoformat(timespec='seconds')}`")
    lines.append(f"- DB path: `{db_path}`")
    lines.append(f"- Table: `{table}`")
    lines.append(f"- Rows total: `{int(report.get('rows_total', 0) or 0)}`")
    lines.append("")
    lines.append("## Alignment")
    for row in (report.get("alignment_by_source") or [])[:20]:
        lines.append(
            f"- `{row['source']}` rows={row['rows_total']} bad_1m_sec={row['bad_1m_sec']} bad_15m_align={row['bad_15m_align']}"
        )
    lines.append("")
    lines.append("## Sparsity")
    for row in (report.get("contract_day_sparsity") or [])[:20]:
        iv = row.get("interval_minutes")
        lines.append(
            f"- `{row['source']}` iv={iv} contract_days={row['contract_days']} avg={row['avg_bars']:.2f} p10={row['p10_bars']:.2f} p50={row['p50_bars']:.2f} p90={row['p90_bars']:.2f} sparse_1m_lt_300={row['sparse_1m_lt_300']} sparse_15m_lt_20={row['sparse_15m_lt_20']}"
        )
    lines.append("")
    lines.append("## Candle Quality")
    for row in (report.get("candle_quality_by_source") or [])[:20]:
        lines.append(
            f"- `{row['source']}` bad_ohlc={row['bad_ohlc']} q95={row['q95_range_pct']:.4f} q99={row['q99_range_pct']:.4f} ge100={row['range_ge_100pct']} ge200={row['range_ge_200pct']} ge500={row['range_ge_500pct']} ge800={row['range_ge_800pct']}"
        )
    lines.append("")
    lines.append("## Extreme Samples")
    for row in (report.get("extreme_outlier_samples") or [])[:15]:
        lines.append(
            f"- `{row['ts']}` `{row['source']}` {row['symbol']} {row['strike']} {row['option_type']} O={row['open']} H={row['high']} L={row['low']} C={row['close']} range_pct={row['range_pct']:.4f}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit intraday tick-gaps and wick outliers.")
    ap.add_argument("--db-path", default=str(DEFAULT_DB), help="DuckDB database path.")
    ap.add_argument("--table", default=DEFAULT_TABLE, help="Table name.")
    args = ap.parse_args()

    db_path = str(Path(str(args.db_path)).expanduser().resolve())
    table = str(args.table or DEFAULT_TABLE).strip()
    if not table:
        raise SystemExit("table is required")

    with duckdb.connect(db_path, read_only=True) as conn:
        report = _run(conn, table=table)

    out: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": db_path,
        "table": table,
        **report,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()
    js = LOGS_DIR / f"intraday_tick_gap_wick_audit_{tag}.json"
    md = LOGS_DIR / f"intraday_tick_gap_wick_audit_{tag}.md"
    latest_js = LOGS_DIR / "intraday_tick_gap_wick_audit_latest.json"
    latest_md = LOGS_DIR / "intraday_tick_gap_wick_audit_latest.md"

    blob = json.dumps(out, indent=2, ensure_ascii=True)
    js.write_text(blob, encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")
    md_text = _as_md(out, db_path=db_path, table=table)
    md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(json.dumps({"report_json": str(js), "report_md": str(md)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
