#!/usr/bin/env python3
"""
Deep contamination research for intraday option data.

Outputs:
- logs/deep_intraday_contamination_research_<ts>.json
- logs/deep_intraday_contamination_research_<ts>.md
- latest pointers in logs/*_latest.{json,md}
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


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _one_min_authenticity(conn: duckdb.DuckDBPyConnection, table: str) -> List[Dict[str, Any]]:
    q = f"""
    WITH src AS (
        SELECT
            source,
            ts,
            date(ts) AS d,
            symbol,
            strike,
            option_type,
            expiry_date,
            LAG(ts) OVER (
                PARTITION BY source, date(ts), symbol, strike, option_type, expiry_date
                ORDER BY ts
            ) AS prev_ts
        FROM {table}
        WHERE source IN ('HYBRID_MSTOCK_1M','HYBRID_UPSTOX_1M','HYBRID_FYERS_1M','upstox_api_1m')
    ),
    edge AS (
        SELECT
            source,
            date_diff('minute', prev_ts, ts) AS gap_min
        FROM src
        WHERE prev_ts IS NOT NULL
    ),
    day_g AS (
        SELECT
            source,
            d,
            symbol,
            strike,
            option_type,
            expiry_date,
            COUNT(*) FILTER (WHERE prev_ts IS NOT NULL) AS edge_n,
            QUANTILE_CONT(date_diff('minute', prev_ts, ts), 0.5) FILTER (WHERE prev_ts IS NOT NULL) AS med_gap,
            AVG(CASE WHEN date_diff('minute', prev_ts, ts) = 1 THEN 1.0 ELSE 0.0 END) FILTER (WHERE prev_ts IS NOT NULL) AS one_ratio
        FROM src
        GROUP BY 1,2,3,4,5,6
    ),
    day_s AS (
        SELECT
            source,
            COUNT(*) AS contract_days,
            SUM(CASE WHEN edge_n >= 20 AND med_gap >= 15 THEN 1 ELSE 0 END) AS strong_suspect,
            SUM(CASE WHEN edge_n >= 5 AND med_gap >= 15 THEN 1 ELSE 0 END) AS soft_suspect
        FROM day_g
        GROUP BY 1
    ),
    base AS (
        SELECT
            source,
            COUNT(*) AS rows_total,
            SUM(CASE WHEN MOD(EXTRACT(MINUTE FROM ts), 15) <> 0 THEN 1 ELSE 0 END) AS rows_non15_min,
            SUM(CASE WHEN EXTRACT(SECOND FROM ts) <> 0 THEN 1 ELSE 0 END) AS rows_bad_second
        FROM src
        GROUP BY 1
    ),
    edge_s AS (
        SELECT
            source,
            COUNT(*) AS edges,
            SUM(CASE WHEN gap_min = 1 THEN 1 ELSE 0 END) AS gap_1,
            SUM(CASE WHEN gap_min = 15 THEN 1 ELSE 0 END) AS gap_15,
            SUM(CASE WHEN gap_min > 15 THEN 1 ELSE 0 END) AS gap_gt_15,
            QUANTILE_CONT(gap_min, 0.5) AS p50_gap,
            QUANTILE_CONT(gap_min, 0.9) AS p90_gap
        FROM edge
        GROUP BY 1
    )
    SELECT
        b.source,
        b.rows_total,
        b.rows_non15_min,
        b.rows_bad_second,
        e.edges,
        e.gap_1,
        e.gap_15,
        e.gap_gt_15,
        e.p50_gap,
        e.p90_gap,
        d.contract_days,
        d.strong_suspect,
        d.soft_suspect
    FROM base b
    LEFT JOIN edge_s e USING (source)
    LEFT JOIN day_s d USING (source)
    ORDER BY b.rows_total DESC
    """
    out: List[Dict[str, Any]] = []
    for (
        source,
        rows_total,
        rows_non15_min,
        rows_bad_second,
        edges,
        gap_1,
        gap_15,
        gap_gt_15,
        p50_gap,
        p90_gap,
        contract_days,
        strong_suspect,
        soft_suspect,
    ) in conn.execute(q).fetchall():
        rows_total_i = int(rows_total or 0)
        edges_i = int(edges or 0)
        contract_days_i = int(contract_days or 0)
        out.append(
            {
                "source": str(source or ""),
                "rows_total": rows_total_i,
                "rows_non15_min": int(rows_non15_min or 0),
                "pct_rows_non15_min": round(
                    100.0 * float(rows_non15_min or 0) / float(rows_total_i or 1),
                    4,
                ),
                "rows_bad_second": int(rows_bad_second or 0),
                "edges": edges_i,
                "gap_1": int(gap_1 or 0),
                "gap_15": int(gap_15 or 0),
                "gap_gt_15": int(gap_gt_15 or 0),
                "pct_gap_1": round(100.0 * float(gap_1 or 0) / float(edges_i or 1), 4),
                "pct_gap_15": round(100.0 * float(gap_15 or 0) / float(edges_i or 1), 4),
                "p50_gap": float(p50_gap or 0.0),
                "p90_gap": float(p90_gap or 0.0),
                "contract_days": contract_days_i,
                "strong_suspect_contract_days": int(strong_suspect or 0),
                "soft_suspect_contract_days": int(soft_suspect or 0),
                "strong_suspect_pct": round(
                    100.0 * float(strong_suspect or 0) / float(contract_days_i or 1),
                    4,
                ),
            }
        )
    return out


def _mstock_suspects(conn: duckdb.DuckDBPyConnection, table: str) -> List[Dict[str, Any]]:
    q = f"""
    WITH b AS (
      SELECT
          date(ts) AS d,
          symbol,
          strike,
          option_type,
          expiry_date,
          ts,
          LAG(ts) OVER (
              PARTITION BY date(ts), symbol, strike, option_type, expiry_date
              ORDER BY ts
          ) AS prev_ts
      FROM {table}
      WHERE source = 'HYBRID_MSTOCK_1M'
    ),
    g AS (
      SELECT
          d,
          symbol,
          strike,
          option_type,
          expiry_date,
          date_diff('minute', prev_ts, ts) AS gap_min
      FROM b
      WHERE prev_ts IS NOT NULL
    )
    SELECT
        d,
        symbol,
        strike,
        option_type,
        expiry_date,
        COUNT(*) AS edge_n,
        QUANTILE_CONT(gap_min, 0.5) AS med_gap,
        QUANTILE_CONT(gap_min, 0.9) AS p90_gap,
        AVG(CASE WHEN gap_min = 1 THEN 1.0 ELSE 0.0 END) AS one_ratio,
        MIN(gap_min) AS min_gap,
        MAX(gap_min) AS max_gap
    FROM g
    GROUP BY 1,2,3,4,5
    HAVING QUANTILE_CONT(gap_min, 0.5) >= 15
    ORDER BY edge_n DESC, d
    LIMIT 50
    """
    rows = conn.execute(q).fetchall()
    out: List[Dict[str, Any]] = []
    for d, sym, strike, opt, exp, edge_n, med_gap, p90_gap, one_ratio, min_gap, max_gap in rows:
        out.append(
            {
                "date": str(d),
                "symbol": str(sym or ""),
                "strike": float(strike or 0.0),
                "option_type": str(opt or ""),
                "expiry_date": str(exp),
                "edge_n": int(edge_n or 0),
                "med_gap": float(med_gap or 0.0),
                "p90_gap": float(p90_gap or 0.0),
                "one_ratio": float(one_ratio or 0.0),
                "min_gap": int(min_gap or 0),
                "max_gap": int(max_gap or 0),
            }
        )
    return out


def _wick_research(conn: duckdb.DuckDBPyConnection, table: str) -> Dict[str, Any]:
    summary_q = f"""
    WITH e AS (
      SELECT
          source,
          ts,
          date(ts) AS d,
          expiry_date,
          LEAST(open, close) AS ref_px,
          ((high - low) / NULLIF(LEAST(open, close), 0)) AS range_pct,
          date_diff('day', date(ts), expiry_date) AS dte
      FROM {table}
      WHERE source IN ('upstox_api_15m','upstox_15m_180d_fast')
        AND open > 0 AND high > 0 AND low > 0 AND close > 0
        AND ((high - low) / NULLIF(LEAST(open, close), 0)) >= 8
    )
    SELECT
        source,
        COUNT(*) AS n_extreme,
        SUM(CASE WHEN d = expiry_date THEN 1 ELSE 0 END) AS on_expiry,
        SUM(CASE WHEN dte BETWEEN 0 AND 1 THEN 1 ELSE 0 END) AS dte_0_1,
        SUM(CASE WHEN ref_px <= 0.1 THEN 1 ELSE 0 END) AS ref_le_0_1,
        SUM(CASE WHEN ref_px <= 0.5 THEN 1 ELSE 0 END) AS ref_le_0_5,
        SUM(CASE WHEN ref_px <= 1.0 THEN 1 ELSE 0 END) AS ref_le_1_0,
        QUANTILE_CONT(ref_px, 0.5) AS ref_p50,
        QUANTILE_CONT(ref_px, 0.9) AS ref_p90
    FROM e
    GROUP BY 1
    ORDER BY n_extreme DESC
    """
    rows = conn.execute(summary_q).fetchall()
    summary: List[Dict[str, Any]] = []
    for source, n, on_exp, dte01, r01, r05, r10, p50, p90 in rows:
        n_i = int(n or 0)
        summary.append(
            {
                "source": str(source or ""),
                "n_extreme": n_i,
                "on_expiry": int(on_exp or 0),
                "on_expiry_pct": round(100.0 * float(on_exp or 0) / float(n_i or 1), 2),
                "dte_0_1": int(dte01 or 0),
                "dte_0_1_pct": round(100.0 * float(dte01 or 0) / float(n_i or 1), 2),
                "ref_le_0_1": int(r01 or 0),
                "ref_le_0_5": int(r05 or 0),
                "ref_le_1_0": int(r10 or 0),
                "ref_p50": float(p50 or 0.0),
                "ref_p90": float(p90 or 0.0),
            }
        )

    cluster_q = f"""
    WITH e AS (
      SELECT
          source,
          ts,
          ((high - low) / NULLIF(LEAST(open, close), 0)) AS range_pct
      FROM {table}
      WHERE source IN ('upstox_api_15m','upstox_15m_180d_fast')
        AND open > 0 AND high > 0 AND low > 0 AND close > 0
        AND ((high - low) / NULLIF(LEAST(open, close), 0)) >= 8
    )
    SELECT
        source,
        ts,
        COUNT(*) AS n_extreme,
        QUANTILE_CONT(range_pct, 0.5) AS med_range_pct,
        MAX(range_pct) AS max_range_pct
    FROM e
    GROUP BY 1,2
    ORDER BY n_extreme DESC, ts
    LIMIT 30
    """
    clusters = [
        {
            "source": str(src or ""),
            "ts": str(ts),
            "n_extreme": int(n or 0),
            "med_range_pct": float(med or 0.0),
            "max_range_pct": float(mx or 0.0),
        }
        for src, ts, n, med, mx in conn.execute(cluster_q).fetchall()
    ]

    return {"extreme_summary": summary, "cluster_by_timestamp": clusters}


def _ohlcdata_timebase(conn: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    patterns = {
        "legacy_2025": "OhlcData/2025/**/*.parquet",
        "legacy_2026": "OhlcData/2026/**/*.parquet",
        "velocity_mock_1m": "OhlcData/velocity_v2/mock/1m/**/*.parquet",
        "velocity_mock_15m": "OhlcData/velocity_v2/mock/15m/**/*.parquet",
    }
    for key, pat in patterns.items():
        q = f"""
        SELECT
            EXTRACT(SECOND FROM TRY_CAST(Datetime AS TIMESTAMP)) AS sec,
            COUNT(*) AS n
        FROM read_parquet('{pat}')
        WHERE TRY_CAST(Datetime AS TIMESTAMP) IS NOT NULL
        GROUP BY 1
        ORDER BY n DESC, sec
        """
        try:
            rows = conn.execute(q).fetchall()
            total = int(sum(int(r[1] or 0) for r in rows))
            out[key] = {
                "rows_total": total,
                "second_distribution": [{"second": int(sec or 0), "rows": int(n or 0)} for sec, n in rows],
            }
        except Exception as e:
            out[key] = {"error": str(e)}
    return out


def _render_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Deep Intraday Contamination Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- DB: `{report.get('db_path')}`")
    lines.append(f"- Table: `{report.get('table')}`")
    lines.append("")
    lines.append("## 1m Authenticity Check")
    for row in report.get("one_minute_authenticity", []):
        lines.append(
            f"- `{row['source']}` rows={row['rows_total']} non15min={row['pct_rows_non15_min']}% gap1={row['pct_gap_1']}% gap15={row['pct_gap_15']}% strong_suspect_days={row['strong_suspect_contract_days']}/{row['contract_days']}"
        )
    lines.append("")
    lines.append("## mStock Suspect Contract-Days")
    sus = report.get("mstock_suspects", [])
    if not sus:
        lines.append("- No mStock 1m contract-day with median gap >= 15 found.")
    else:
        for row in sus[:20]:
            lines.append(
                f"- {row['date']} {row['symbol']} {row['strike']} {row['option_type']} exp={row['expiry_date']} edge_n={row['edge_n']} med_gap={row['med_gap']} one_ratio={row['one_ratio']:.3f} min_gap={row['min_gap']} max_gap={row['max_gap']}"
            )
    lines.append("")
    lines.append("## Extreme Wick Research")
    for row in (report.get("wick_research", {}) or {}).get("extreme_summary", []):
        lines.append(
            f"- `{row['source']}` n={row['n_extreme']} expiry%={row['on_expiry_pct']} dte0_1%={row['dte_0_1_pct']} ref<=0.5={row['ref_le_0_5']} ref_p50={row['ref_p50']}"
        )
    lines.append("")
    lines.append("## OhlcData Timebase")
    for key, val in (report.get("ohlcdata_timebase", {}) or {}).items():
        if "error" in val:
            lines.append(f"- `{key}` error: {val['error']}")
            continue
        dist = val.get("second_distribution", [])
        top = ", ".join([f"{x['second']}s:{x['rows']}" for x in dist[:4]])
        lines.append(f"- `{key}` rows={val.get('rows_total',0)} top_seconds=[{top}]")
    lines.append("")
    lines.append("## Recommendations")
    for rec in report.get("recommendations", []):
        lines.append(f"- {rec}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Deep intraday contamination research.")
    p.add_argument("--db-path", default=str(DEFAULT_DB), help="DuckDB path")
    p.add_argument("--table", default=DEFAULT_TABLE, help="Intraday table")
    args = p.parse_args()

    db_path = str(Path(str(args.db_path)).expanduser().resolve())
    table = str(args.table or DEFAULT_TABLE).strip()
    if not table:
        raise SystemExit("table is required")

    with duckdb.connect(db_path, read_only=True) as conn:
        one_min = _one_min_authenticity(conn, table=table)
        mstock_sus = _mstock_suspects(conn, table=table)
        wick = _wick_research(conn, table=table)
        ohlc_tb = _ohlcdata_timebase(conn)

    recs = [
        "Treat HYBRID_MSTOCK_1M as genuine 1m lane; reject only sparse contract-days, not full source.",
        "Add contract-day coverage gate before research/training: 1m require >=300 bars (or >=80 for half-day mode), 15m require >=20 bars.",
        "Apply premium-aware wick gate for 15m: if min(open,close)<=1.0 and range_pct>=8, exclude from model features.",
        "Keep strict source/interval gating in training (15m only _15M sources + minute%15==0).",
        "For legacy OhlcData 2025/2026, always aggregate 15s candles to 1m first; never use as native 1m directly.",
        "Run daily audit_intraday_tick_gap_wick.py + this deep research script and block training when red flags exceed threshold.",
    ]

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": db_path,
        "table": table,
        "one_minute_authenticity": one_min,
        "mstock_suspects": mstock_sus,
        "wick_research": wick,
        "ohlcdata_timebase": ohlc_tb,
        "recommendations": recs,
    }

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tag = _stamp()
    js = LOGS_DIR / f"deep_intraday_contamination_research_{tag}.json"
    md = LOGS_DIR / f"deep_intraday_contamination_research_{tag}.md"
    latest_js = LOGS_DIR / "deep_intraday_contamination_research_latest.json"
    latest_md = LOGS_DIR / "deep_intraday_contamination_research_latest.md"

    blob = json.dumps(report, indent=2, ensure_ascii=True)
    js.write_text(blob, encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")
    md_text = _render_md(report)
    md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(json.dumps({"report_json": str(js), "report_md": str(md)}, ensure_ascii=True))


if __name__ == "__main__":
    main()
