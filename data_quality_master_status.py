#!/usr/bin/env python3
"""
Consolidated data-quality status for intraday option dataset.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import duckdb


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _table_quality(conn: duckdb.DuckDBPyConnection, table: str) -> Dict[str, Any]:
    rows = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] or 0)
    bad = conn.execute(
        f"""
        WITH b AS (
            SELECT
                ts,
                source,
                open, high, low, close,
                CASE
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%' THEN 1
                    WHEN UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%15M%' THEN 15
                    ELSE NULL
                END AS iv,
                GREATEST(open, close) AS oc_max,
                LEAST(open, close) AS oc_min
            FROM {table}
        )
        SELECT
            SUM(CASE WHEN iv = 1 AND EXTRACT(SECOND FROM ts) <> 0 THEN 1 ELSE 0 END) AS bad_1m_align,
            SUM(CASE WHEN iv = 15 AND (EXTRACT(SECOND FROM ts) <> 0 OR MOD(EXTRACT(MINUTE FROM ts), 15) <> 0) THEN 1 ELSE 0 END) AS bad_15m_align,
            SUM(CASE WHEN open <= 0 OR high <= 0 OR low <= 0 OR close <= 0 OR high < oc_max OR low > oc_min OR high < low THEN 1 ELSE 0 END) AS bad_ohlc
        FROM b
        """
    ).fetchone()
    src_rows = conn.execute(
        f"""
        SELECT source, COUNT(*) AS n
        FROM {table}
        GROUP BY 1
        ORDER BY n DESC
        """
    ).fetchall()
    return {
        "table": table,
        "rows": rows,
        "bad_1m_align": int(bad[0] or 0),
        "bad_15m_align": int(bad[1] or 0),
        "bad_ohlc": int(bad[2] or 0),
        "source_rows": [{"source": str(s or ""), "rows": int(n or 0)} for s, n in src_rows],
    }


def main() -> None:
    repair = _read_json(LOGS_DIR / "intraday_ohlc_integrity_repair_latest.json")
    audit = _read_json(LOGS_DIR / "intraday_tick_gap_wick_audit_latest.json")
    deep = _read_json(LOGS_DIR / "deep_intraday_contamination_research_latest.json")
    xverify = _read_json(LOGS_DIR / "duckdb_broker_cross_verify_latest.json")
    curated = _read_json(LOGS_DIR / "intraday_curated_build_latest.json")

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        raw_q = _table_quality(conn, "intraday_options_data")
        curated_q = _table_quality(conn, "intraday_options_data_curated") if conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name='intraday_options_data_curated'"
        ).fetchone()[0] else {}

    summary = (xverify.get("summary") or {}) if isinstance(xverify, dict) else {}
    coverage = float(summary.get("expected_provider_verification_coverage_pct_local", 0.0) or 0.0)
    probable_issue = bool(summary.get("probable_data_issue", False))

    blockers: List[str] = []
    if int(curated_q.get("bad_1m_align", 0) or 0) > 0 or int(curated_q.get("bad_15m_align", 0) or 0) > 0:
        blockers.append("Curated table still has interval alignment issues.")
    if int(curated_q.get("bad_ohlc", 0) or 0) > 0:
        blockers.append("Curated table still has OHLC integrity issues.")
    if coverage <= 0.0:
        blockers.append("Cross-broker live verification coverage is 0% (infra/API connectivity issue).")
    if probable_issue and coverage > 0.0:
        blockers.append("Cross-broker verified mismatch indicates possible data issue.")

    status = "USABLE_WITH_EXTERNAL_VERIFY_PENDING" if not blockers or (len(blockers) == 1 and "coverage is 0%" in blockers[0]) else "NOT_READY"

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": status,
        "blockers": blockers,
        "raw_quality": raw_q,
        "curated_quality": curated_q,
        "latest_reports": {
            "repair_generated_at": repair.get("generated_at"),
            "audit_generated_at": audit.get("generated_at"),
            "deep_generated_at": deep.get("generated_at"),
            "cross_verify_generated_at": xverify.get("generated_at"),
            "curated_generated_at": curated.get("generated_at"),
        },
        "cross_verify_summary": summary,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    js = LOGS_DIR / f"data_quality_master_status_{ts}.json"
    md = LOGS_DIR / f"data_quality_master_status_{ts}.md"
    latest_js = LOGS_DIR / "data_quality_master_status_latest.json"
    latest_md = LOGS_DIR / "data_quality_master_status_latest.md"

    blob = json.dumps(report, indent=2, ensure_ascii=True)
    js.write_text(blob, encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Data Quality Master Status")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- Status: `{status}`")
    lines.append("")
    lines.append("## Curated Quality")
    lines.append(f"- rows: `{curated_q.get('rows', 0)}`")
    lines.append(f"- bad_1m_align: `{curated_q.get('bad_1m_align', 0)}`")
    lines.append(f"- bad_15m_align: `{curated_q.get('bad_15m_align', 0)}`")
    lines.append(f"- bad_ohlc: `{curated_q.get('bad_ohlc', 0)}`")
    lines.append("")
    lines.append("## Cross Verify")
    lines.append(f"- verification_coverage_pct_local: `{summary.get('expected_provider_verification_coverage_pct_local', 0)}%`")
    lines.append(f"- fetch_fail_infra_samples: `{summary.get('expected_provider_fetch_fail_infra_samples', 0)}`")
    lines.append(f"- fetch_fail_other_samples: `{summary.get('expected_provider_fetch_fail_other_samples', 0)}`")
    lines.append(f"- probable_data_issue: `{summary.get('probable_data_issue', False)}`")
    lines.append("")
    lines.append("## Blockers")
    if blockers:
        for b in blockers:
            lines.append(f"- {b}")
    else:
        lines.append("- None")
    lines.append("")
    md_text = "\n".join(lines)
    md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(json.dumps({"report_json": str(js), "report_md": str(md)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
