#!/usr/bin/env python3
"""
Feed-side deep study: last-5-min volume signature before large 5m option-price move.

Sources used from intraday research table:
- HYBRID_UPSTOX_1M
- HYBRID_FYERS_1M
- LIVE_GATEWAY
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from utils.intraday_table_router import intraday_research_table

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOG_DIR = ROOT / "logs"


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _load_feed_1m(con: duckdb.DuckDBPyConnection, table_name: str) -> pd.DataFrame:
    q = """
    SELECT
        CAST(date AS DATE) AS trade_date,
        date_trunc('minute', ts) AS minute_ts,
        symbol,
        source,
        AVG(underlying_price) AS underlying_price,
        SUM(CASE WHEN option_type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN option_type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(COALESCE(vol, 0)) AS total_vol,
        SUM(CASE WHEN option_type='CE' THEN 1 ELSE 0 END) AS ce_rows,
        SUM(CASE WHEN option_type='PE' THEN 1 ELSE 0 END) AS pe_rows,
        SUM(COALESCE(close, 0) * COALESCE(NULLIF(vol, 0), 1)) / NULLIF(SUM(COALESCE(NULLIF(vol, 0), 1)), 0) AS option_px_wavg
    FROM {table_name}
    WHERE symbol IN ('NIFTY', 'BANKNIFTY')
      AND source IN ('HYBRID_UPSTOX_1M', 'HYBRID_FYERS_1M', 'LIVE_GATEWAY')
    GROUP BY 1,2,3,4
    ORDER BY 1,2,3,4
    """
    df = con.execute(q.format(table_name=table_name)).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for _, g in df.groupby(["trade_date", "symbol", "source"], sort=True):
        g = g.sort_values("minute_ts").copy()
        g["option_ret_1m_pct"] = (g["option_px_wavg"] / g["option_px_wavg"].shift(1) - 1.0) * 100.0
        g["future_5m_option_abs_move_pct"] = (
            (g["option_px_wavg"].shift(-5) / g["option_px_wavg"] - 1.0).abs() * 100.0
        )

        # Feed volume fields are treated as per-minute bar volume in this table.
        g["last1_vol"] = g["total_vol"].shift(1)
        g["prev4_vol_mean"] = g["total_vol"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_vol_vs_prev4"] = g["last1_vol"] / (g["prev4_vol_mean"] + 1.0)

        g["pre5_vol_mean"] = g["total_vol"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_vol_sd"] = g["total_vol"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_vol_cv"] = g["pre5_vol_sd"] / (g["pre5_vol_mean"] + 1.0)
        g["pre5_vol_up_count"] = (g["total_vol"].diff() > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()

        g["abs_imbalance"] = (g["ce_vol"] - g["pe_vol"]).abs() / (g["ce_vol"] + g["pe_vol"] + 1.0)
        g["pre5_abs_imbalance_mean"] = g["abs_imbalance"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_two_sided_ratio"] = ((g["ce_rows"] > 0) & (g["pe_rows"] > 0)).astype(float).shift(1).rolling(
            5, min_periods=5
        ).mean()

        g["pre5_option_rv"] = g["option_ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        out.append(g)
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _lift(mask: pd.Series, event: pd.Series, future_abs: pd.Series) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(event.mean())
    hit = float(event[m].mean())
    return {
        "signals": n,
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(hit / base) if base > 0 else None,
        "avg_future_abs_move": _round(float(future_abs[m].mean())),
    }


def _best_robust_threshold(
    s: pd.Series, event: pd.Series, min_signals: int = 80
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for q in [0.60, 0.70, 0.80, 0.90, 0.95]:
        t = float(s.quantile(q))
        m = s >= t
        n = int(m.sum())
        if n == 0:
            continue
        hit = float(event[m].mean())
        rows.append(
            {
                "tail": "high",
                "quantile": _round(q, 2),
                "threshold": _round(t),
                "signals": n,
                "event_rate": _round(hit),
                "lift": _round(hit / float(event.mean())) if float(event.mean()) > 0 else None,
            }
        )
    for q in [0.40, 0.30, 0.20, 0.10, 0.05]:
        t = float(s.quantile(q))
        m = s <= t
        n = int(m.sum())
        if n == 0:
            continue
        hit = float(event[m].mean())
        rows.append(
            {
                "tail": "low",
                "quantile": _round(q, 2),
                "threshold": _round(t),
                "signals": n,
                "event_rate": _round(hit),
                "lift": _round(hit / float(event.mean())) if float(event.mean()) > 0 else None,
            }
        )
    rows = sorted(rows, key=lambda r: (r.get("lift") or 0.0), reverse=True)
    robust = [r for r in rows if int(r["signals"]) >= min_signals]
    return {"best_overall": rows[0] if rows else None, "best_robust": robust[0] if robust else None}


def _study(df: pd.DataFrame, q: float = 0.95) -> Dict[str, Any]:
    valid = df.dropna(
        subset=[
            "future_5m_option_abs_move_pct",
            "pre5_vol_mean",
            "pre5_vol_cv",
            "pre5_abs_imbalance_mean",
            "last1_vol_vs_prev4",
            "pre5_vol_up_count",
            "pre5_option_rv",
        ]
    ).copy()
    if valid.empty:
        return {"sample_rows": 0}

    thr = float(valid["future_5m_option_abs_move_pct"].quantile(q))
    valid["event"] = valid["future_5m_option_abs_move_pct"] >= thr

    rule_stats = {
        "last1_vol_burst_gt_1p6": _lift(
            valid["last1_vol_vs_prev4"] > 1.6, valid["event"], valid["future_5m_option_abs_move_pct"]
        ),
        "pre5_vol_up_count_ge_4": _lift(
            valid["pre5_vol_up_count"] >= 4, valid["event"], valid["future_5m_option_abs_move_pct"]
        ),
        "low_cv_regime": _lift(valid["pre5_vol_cv"] <= valid["pre5_vol_cv"].quantile(0.10), valid["event"], valid["future_5m_option_abs_move_pct"]),
        "low_imbalance_regime": _lift(
            valid["pre5_abs_imbalance_mean"] <= valid["pre5_abs_imbalance_mean"].quantile(0.10),
            valid["event"],
            valid["future_5m_option_abs_move_pct"],
        ),
    }

    source_rows = []
    for (symbol, source), g in valid.groupby(["symbol", "source"], sort=True):
        two_sided = float(g["pre5_two_sided_ratio"].mean())
        source_rows.append(
            {
                "symbol": symbol,
                "source": source,
                "rows": int(len(g)),
                "dates": int(g["trade_date"].nunique()),
                "baseline_event_rate": _round(float(g["event"].mean())),
                "mean_pre5_vol": _round(float(g["pre5_vol_mean"].mean())),
                "mean_pre5_cv": _round(float(g["pre5_vol_cv"].mean())),
                "mean_pre5_abs_imbalance": _round(float(g["pre5_abs_imbalance_mean"].mean())),
                "mean_two_sided_ratio": _round(two_sided),
            }
        )

    sweep = {
        f: _best_robust_threshold(valid[f], valid["event"], min_signals=80)
        for f in [
            "pre5_vol_mean",
            "pre5_vol_cv",
            "pre5_abs_imbalance_mean",
            "last1_vol_vs_prev4",
            "pre5_vol_up_count",
            "pre5_option_rv",
        ]
    }

    return {
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()),
        "period_start": str(valid["trade_date"].min()),
        "period_end": str(valid["trade_date"].max()),
        "event_threshold_future_5m_option_abs_pct": _round(thr),
        "baseline_event_rate": _round(float(valid["event"].mean())),
        "rule_stats": rule_stats,
        "best_robust_thresholds": sweep,
        "source_summary": source_rows,
    }


def _render_md(report: Dict[str, Any]) -> str:
    s = report["study"]
    lines: List[str] = []
    lines.append("# Feed 1m Last-5-Min Signature Research")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at']}`")
    lines.append(f"- DB: `{report['db_path']}`")
    lines.append(f"- Table: `{report.get('intraday_table')}`")
    lines.append(f"- Rows: `{s.get('sample_rows', 0)}` | Days: `{s.get('sample_days', 0)}`")
    lines.append(f"- Event threshold (future 5m option abs, p95): `{s.get('event_threshold_future_5m_option_abs_pct')}`%")
    lines.append(f"- Baseline event rate: `{s.get('baseline_event_rate')}`")
    lines.append("")
    lines.append("## Rule Stats")
    for k, v in s.get("rule_stats", {}).items():
        if int(v.get("signals", 0)) == 0:
            lines.append(f"- `{k}`: no signals")
        else:
            lines.append(
                f"- `{k}`: signals={v.get('signals')} | event_rate={v.get('event_rate')} | "
                f"lift={v.get('lift')} | avg_future_abs_move={v.get('avg_future_abs_move')}%"
            )
    lines.append("")
    lines.append("## Best Robust Thresholds")
    for f, v in s.get("best_robust_thresholds", {}).items():
        b = v.get("best_robust")
        if not b:
            lines.append(f"- `{f}`: no robust threshold")
            continue
        lines.append(
            f"- `{f}`: tail={b['tail']} q={b['quantile']} thr={b['threshold']} signals={b['signals']} lift={b['lift']}"
        )
    lines.append("")
    lines.append("## Source Summary")
    for r in s.get("source_summary", []):
        lines.append(
            f"- `{r['symbol']} | {r['source']}` rows={r['rows']} dates={r['dates']} "
            f"event_rate={r['baseline_event_rate']} two_sided={r['mean_two_sided_ratio']}"
        )
    return "\n".join(lines)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    intraday_table = intraday_research_table()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        feed = _load_feed_1m(con, intraday_table)
    finally:
        con.close()

    features = _build_features(feed)
    study = _study(features, q=0.95)
    report = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(DB_PATH),
        "intraday_table": intraday_table,
        "study": study,
        "note": [
            "Target is option premium future 5m absolute move.",
            "Interpret source-wise because coverage shape differs by source.",
        ],
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_feed_1m_last5_signature_{ts}.json"
    out_md = LOG_DIR / f"sandbox_feed_1m_last5_signature_{ts}.md"
    latest_json = LOG_DIR / "sandbox_feed_1m_last5_signature_latest.json"
    latest_md = LOG_DIR / "sandbox_feed_1m_last5_signature_latest.md"

    out_json.write_text(json.dumps(report, indent=2))
    out_md.write_text(_render_md(report))
    latest_json.write_text(out_json.read_text())
    latest_md.write_text(out_md.read_text())

    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"SAMPLE_ROWS={study.get('sample_rows', 0)}")


if __name__ == "__main__":
    main()
