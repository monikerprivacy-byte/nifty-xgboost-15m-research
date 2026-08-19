#!/usr/bin/env python3
"""
Deep study: tiny candle + high volume as early signal of upcoming large move.

Data:
- Spot 1m from NIFTY 50 EQ (aggregated from OhlcData 15s rows).
- Option-chain volume (NIFTY CE/PE/FUT) aggregated to 1m.

Core question:
- Does a very small candle with elevated participation (volume flow) predict
  higher probability of a large move in next 3m/5m/10m?
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")
LOG_DIR = ROOT / "logs"


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


def _safe_corr(a: pd.Series, b: pd.Series) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    m = x.notna() & y.notna()
    if int(m.sum()) < 30:
        return None
    return float(x[m].corr(y[m]))


def _load_spot_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            CAST(Open AS DOUBLE) AS o,
            CAST(High AS DOUBLE) AS h,
            CAST(Low AS DOUBLE) AS l,
            CAST(Close AS DOUBLE) AS c
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name='NIFTY 50' AND Type='EQ'
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        arg_min(o, ts) AS open,
        max(h) AS high,
        min(l) AS low,
        arg_max(c, ts) AS close
    FROM raw
    GROUP BY 1,2
    ORDER BY 1,2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _load_opt_1m(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    q = f"""
    WITH raw AS (
        SELECT
            CAST(Datetime AS TIMESTAMP) AS ts,
            CAST(Datetime AS DATE) AS trade_date,
            Type,
            CAST(Volume AS DOUBLE) AS vol
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name='NIFTY' AND Type IN ('CE','PE','FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        SUM(CASE WHEN Type='CE' THEN COALESCE(vol,0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type='PE' THEN COALESCE(vol,0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type='FUT' THEN COALESCE(vol,0) ELSE 0 END) AS fut_vol
    FROM raw
    GROUP BY 1,2
    ORDER BY 1,2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for _, g in df.groupby("trade_date", sort=True):
        g = g.sort_values("minute_ts").copy()

        g["ret_1m_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        for h in [3, 5, 10]:
            g[f"future_{h}m_abs_move_pct"] = ((g["close"].shift(-h) / g["close"]) - 1.0).abs() * 100.0

        g["range_pct"] = (g["high"] - g["low"]) / g["open"].replace(0, np.nan) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / g["open"].replace(0, np.nan) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)

        # Convert likely cumulative option volumes to flow
        g["ce_flow"] = (g["ce_vol"] - g["ce_vol"].shift(1)).clip(lower=0)
        g["pe_flow"] = (g["pe_vol"] - g["pe_vol"].shift(1)).clip(lower=0)
        g["fut_flow"] = (g["fut_vol"] - g["fut_vol"].shift(1)).clip(lower=0)
        g["opt_flow"] = g["ce_flow"] + g["pe_flow"] + g["fut_flow"]

        g["abs_imbalance"] = (g["ce_flow"] - g["pe_flow"]).abs() / (g["ce_flow"] + g["pe_flow"] + 1.0)

        # Last completed candle features (t-1)
        g["last1_range_pct"] = g["range_pct"].shift(1)
        g["last1_body_pct"] = g["body_pct"].shift(1)
        g["last1_body_to_range"] = g["body_to_range"].shift(1)
        g["last1_close_loc"] = g["close_loc"].shift(1)
        g["last1_flow"] = g["opt_flow"].shift(1)

        # Last-5 window (t-5..t-1)
        g["pre5_range_mean"] = g["range_pct"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_body_mean"] = g["body_to_range"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_rv"] = g["ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_flow_mean"] = g["opt_flow"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_flow_sd"] = g["opt_flow"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_flow_cv"] = g["pre5_flow_sd"] / (g["pre5_flow_mean"] + 1.0)
        g["pre5_abs_imb_mean"] = g["abs_imbalance"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_flow_up_count"] = (g["opt_flow"].diff() > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()

        # Relative to trailing context
        g["range_ma30"] = g["range_pct"].rolling(30, min_periods=15).mean()
        g["flow_ma30"] = g["opt_flow"].rolling(30, min_periods=15).mean()
        g["flow_sd30"] = g["opt_flow"].rolling(30, min_periods=15).std()
        g["pre5_range_vs_30"] = g["pre5_range_mean"] / (g["range_ma30"].shift(1) + 1e-9)
        g["pre5_flow_z30"] = (g["pre5_flow_mean"] - g["flow_ma30"].shift(1)) / (g["flow_sd30"].shift(1) + 1e-9)

        out.append(g)
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    x["bucket_30m"] = pd.to_datetime(x["minute_ts"]).dt.floor("30min").dt.strftime("%H:%M")
    return x


def _lift(df: pd.DataFrame, event_col: str, target_col: str, mask: pd.Series) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    rate = float(df.loc[m, event_col].mean())
    return {
        "signals": n,
        "event_rate_when_signal": _round(rate),
        "baseline_event_rate": _round(base),
        "lift_vs_baseline": _round(rate / base) if base > 0 else None,
        "avg_future_abs_move_when_signal": _round(df.loc[m, target_col].mean()),
    }


def _matrix(
    df: pd.DataFrame,
    event_col: str,
    tiny_col: str,
    vol_col: str,
    min_signals: int = 200,
) -> Dict[str, Any]:
    tiny_qs = [0.10, 0.15, 0.20, 0.25, 0.30]
    vol_qs = [0.70, 0.80, 0.85, 0.90, 0.95]
    rows: List[Dict[str, Any]] = []
    base = float(df[event_col].mean())
    for tq in tiny_qs:
        t = float(df[tiny_col].quantile(tq))
        for vq in vol_qs:
            v = float(df[vol_col].quantile(vq))
            m = (df[tiny_col] <= t) & (df[vol_col] >= v)
            n = int(m.sum())
            if n < min_signals:
                continue
            r = float(df.loc[m, event_col].mean())
            rows.append(
                {
                    "tiny_q": _round(tq, 2),
                    "tiny_thr": _round(t),
                    "vol_q": _round(vq, 2),
                    "vol_thr": _round(v),
                    "signals": n,
                    "event_rate": _round(r),
                    "lift": _round(r / base) if base > 0 else None,
                }
            )
    rows = sorted(rows, key=lambda x: (x.get("lift") or 0.0), reverse=True)
    return {"best": rows[0] if rows else None, "rows": rows}


def _study_horizon(df: pd.DataFrame, horizon: int, q: float) -> Dict[str, Any]:
    target = f"future_{horizon}m_abs_move_pct"
    cols = [
        target,
        "last1_range_pct",
        "last1_body_pct",
        "last1_flow",
        "pre5_range_mean",
        "pre5_flow_mean",
        "pre5_flow_cv",
        "pre5_abs_imb_mean",
        "pre5_flow_up_count",
        "pre5_rv",
        "pre5_flow_z30",
        "pre5_range_vs_30",
    ]
    x = df.dropna(subset=cols).copy()
    if x.empty:
        return {"sample_rows": 0}

    thr = float(x[target].quantile(q))
    x["event"] = x[target] >= thr
    base = float(x["event"].mean())

    # Adaptive thresholds
    tiny_last1_range = float(x["last1_range_pct"].quantile(0.20))
    tiny_last1_body = float(x["last1_body_pct"].quantile(0.20))
    high_last1_flow = float(x["last1_flow"].quantile(0.80))
    high_pre5_flow = float(x["pre5_flow_mean"].quantile(0.80))
    low_pre5_cv = float(x["pre5_flow_cv"].quantile(0.20))
    low_pre5_imb = float(x["pre5_abs_imb_mean"].quantile(0.20))

    rules = {
        "tiny_last1_range_and_high_last1_flow": (x["last1_range_pct"] <= tiny_last1_range)
        & (x["last1_flow"] >= high_last1_flow),
        "tiny_last1_body_and_high_last1_flow": (x["last1_body_pct"] <= tiny_last1_body)
        & (x["last1_flow"] >= high_last1_flow),
        "tiny_pre5_range_and_high_pre5_flow": (x["pre5_range_mean"] <= float(x["pre5_range_mean"].quantile(0.20)))
        & (x["pre5_flow_mean"] >= high_pre5_flow),
        "tiny_pre5_range_high_flow_low_cv": (x["pre5_range_mean"] <= float(x["pre5_range_mean"].quantile(0.20)))
        & (x["pre5_flow_mean"] >= high_pre5_flow)
        & (x["pre5_flow_cv"] <= low_pre5_cv),
        "tiny_pre5_range_high_flow_pressure": (x["pre5_range_mean"] <= float(x["pre5_range_mean"].quantile(0.20)))
        & (x["pre5_flow_mean"] >= high_pre5_flow)
        & (x["pre5_rv"] >= float(x["pre5_rv"].quantile(0.60))),
        "pressure_with_flow": (x["pre5_rv"] >= float(x["pre5_rv"].quantile(0.60)))
        & (x["pre5_flow_up_count"] >= 4),
        "high_flow_low_cv_low_imbalance": (x["pre5_flow_mean"] >= high_pre5_flow)
        & (x["pre5_flow_cv"] <= low_pre5_cv)
        & (x["pre5_abs_imb_mean"] <= low_pre5_imb),
    }

    rule_stats = {k: _lift(x, "event", target, m) for k, m in rules.items()}

    # Compare vs control groups
    control_small_lowvol = (x["last1_range_pct"] <= tiny_last1_range) & (x["last1_flow"] <= float(x["last1_flow"].quantile(0.20)))
    control_big_highvol = (x["last1_range_pct"] >= float(x["last1_range_pct"].quantile(0.80))) & (
        x["last1_flow"] >= high_last1_flow
    )
    control = {
        "small_candle_low_volume": _lift(x, "event", target, control_small_lowvol),
        "big_candle_high_volume": _lift(x, "event", target, control_big_highvol),
    }

    # Matrix sweeps
    m1 = _matrix(x, "event", tiny_col="last1_range_pct", vol_col="last1_flow", min_signals=200)
    m2 = _matrix(x, "event", tiny_col="pre5_range_mean", vol_col="pre5_flow_mean", min_signals=200)

    # Feature contrasts
    e = x[x["event"]]
    n = x[~x["event"]]
    feature_diff = {}
    for c in [
        "last1_range_pct",
        "last1_body_pct",
        "last1_flow",
        "pre5_range_mean",
        "pre5_flow_mean",
        "pre5_flow_cv",
        "pre5_abs_imb_mean",
        "pre5_flow_up_count",
        "pre5_rv",
        "pre5_flow_z30",
        "pre5_range_vs_30",
    ]:
        em = float(e[c].mean()) if len(e) else np.nan
        nm = float(n[c].mean()) if len(n) else np.nan
        ratio = em / nm if nm not in (0, np.nan) else np.nan
        feature_diff[c] = {
            "event_mean": _round(em),
            "non_event_mean": _round(nm),
            "event_vs_non_ratio": _round(ratio) if not np.isnan(ratio) else None,
            "corr_with_future_abs_move": _round(_safe_corr(x[c], x[target])),
        }

    # Time clusters
    b = (
        x.groupby("bucket_30m")["event"]
        .agg(rows="count", event_rows="sum", event_rate="mean")
        .reset_index()
    )
    b = b[b["rows"] >= 40].sort_values(["event_rate", "event_rows"], ascending=[False, False]).head(10)
    top_buckets = [
        {
            "bucket_30m": str(r.bucket_30m),
            "rows": int(r.rows),
            "event_rows": int(r.event_rows),
            "event_rate": _round(r.event_rate),
        }
        for r in b.itertuples(index=False)
    ]

    return {
        "horizon_min": horizon,
        "quantile": _round(q, 2),
        "sample_rows": int(len(x)),
        "sample_days": int(x["trade_date"].nunique()),
        "event_threshold_future_abs_pct": _round(thr),
        "baseline_event_rate": _round(base),
        "adaptive_thresholds": {
            "tiny_last1_range_q20": _round(tiny_last1_range),
            "tiny_last1_body_q20": _round(tiny_last1_body),
            "high_last1_flow_q80": _round(high_last1_flow),
            "high_pre5_flow_q80": _round(high_pre5_flow),
            "low_pre5_flow_cv_q20": _round(low_pre5_cv),
            "low_pre5_abs_imb_q20": _round(low_pre5_imb),
        },
        "rule_stats": rule_stats,
        "control_groups": control,
        "matrix_last1_tiny_x_last1_flow": m1,
        "matrix_pre5_tiny_x_pre5_flow": m2,
        "feature_differences": feature_diff,
        "top_time_buckets": top_buckets,
    }


def _render_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Tiny Candle + High Volume Early Signal Research")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at']}`")
    lines.append(f"- Source: `{report['source_glob']}`")
    lines.append(f"- 1m rows: `{report['sample_rows']}` | days: `{report['sample_days']}`")
    lines.append("")

    for key in ["h3_p95", "h5_p95", "h10_p90"]:
        s = report["studies"][key]
        lines.append(f"## Study {key}")
        lines.append(
            f"- horizon: `{s['horizon_min']}m` | threshold: `{s['event_threshold_future_abs_pct']}%` | baseline: `{s['baseline_event_rate']}`"
        )
        lines.append("- Main rules:")
        for r in [
            "tiny_last1_range_and_high_last1_flow",
            "tiny_last1_body_and_high_last1_flow",
            "tiny_pre5_range_and_high_pre5_flow",
            "tiny_pre5_range_high_flow_low_cv",
            "tiny_pre5_range_high_flow_pressure",
            "pressure_with_flow",
            "high_flow_low_cv_low_imbalance",
        ]:
            v = s["rule_stats"].get(r, {})
            if int(v.get("signals", 0)) == 0:
                lines.append(f"- `{r}`: no signals")
            else:
                lines.append(
                    f"- `{r}`: signals={v.get('signals')} | event_rate={v.get('event_rate_when_signal')} | "
                    f"lift={v.get('lift_vs_baseline')} | avg_move={v.get('avg_future_abs_move_when_signal')}%"
                )
        m1 = s["matrix_last1_tiny_x_last1_flow"]["best"]
        m2 = s["matrix_pre5_tiny_x_pre5_flow"]["best"]
        lines.append("- Best matrix points:")
        if m1:
            lines.append(
                f"- `last1 tiny x last1 flow`: tiny_q={m1['tiny_q']} vol_q={m1['vol_q']} signals={m1['signals']} lift={m1['lift']}"
            )
        if m2:
            lines.append(
                f"- `pre5 tiny x pre5 flow`: tiny_q={m2['tiny_q']} vol_q={m2['vol_q']} signals={m2['signals']} lift={m2['lift']}"
            )
        lines.append("")

    lines.append("## Interpretation")
    lines.append("- This is an evidence test for tiny-candle + high-volume early signal, with controls and matrix sweeps.")
    lines.append("- Option volume is transformed to flow (minute delta) before pattern checks.")
    return "\n".join(lines)


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    try:
        spot = _load_spot_1m(con)
        opt = _load_opt_1m(con)
    finally:
        con.close()

    merged = spot.merge(opt, on=["trade_date", "minute_ts"], how="inner")
    feats = _prepare_features(merged)
    valid = feats.dropna(subset=["future_5m_abs_move_pct"]).copy()

    report = {
        "generated_at": datetime.now().isoformat(),
        "source_glob": OHLC_GLOB,
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()) if len(valid) else 0,
        "studies": {
            "h3_p95": _study_horizon(feats, horizon=3, q=0.95),
            "h5_p95": _study_horizon(feats, horizon=5, q=0.95),
            "h10_p90": _study_horizon(feats, horizon=10, q=0.90),
        },
        "notes": [
            "Tiny-candle hypothesis tested with adaptive quantile thresholds and control groups.",
            "Volume uses flow-delta to avoid cumulative-volume distortion.",
        ],
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_tiny_candle_high_volume_signal_{ts}.json"
    out_md = LOG_DIR / f"sandbox_tiny_candle_high_volume_signal_{ts}.md"
    latest_json = LOG_DIR / "sandbox_tiny_candle_high_volume_signal_latest.json"
    latest_md = LOG_DIR / "sandbox_tiny_candle_high_volume_signal_latest.md"

    out_json.write_text(json.dumps(report, indent=2))
    out_md.write_text(_render_md(report))
    latest_json.write_text(out_json.read_text())
    latest_md.write_text(out_md.read_text())

    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"SAMPLE_ROWS={report['sample_rows']}")
    print(f"SAMPLE_DAYS={report['sample_days']}")


if __name__ == "__main__":
    main()

