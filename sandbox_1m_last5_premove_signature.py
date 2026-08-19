#!/usr/bin/env python3
"""
Deep research: 1m last-5-min signature before big move.

Goal:
- Find whether last 5 minutes before a large move have distinct candle/volume structure.
- Quantify which pre-move patterns are materially different from normal minutes.

Data:
- Spot price: NIFTY 50 EQ from OhlcData parquet (15s -> 1m aggregate).
- Option flow: NIFTY CE/PE/FUT volume from OhlcData parquet (1m aggregate).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")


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


def _lift_stats(df: pd.DataFrame, event_col: str, target_col: str, mask: pd.Series) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    return {
        "signals": n,
        "event_rate_when_signal": _round(hit),
        "baseline_event_rate": _round(base),
        "lift_vs_baseline": _round(hit / base) if base > 0 else None,
        "avg_future_abs_move_when_signal": _round(df.loc[m, target_col].mean()),
    }


def _effect_size(event_vals: pd.Series, non_vals: pd.Series) -> Optional[float]:
    e = pd.to_numeric(event_vals, errors="coerce").dropna()
    n = pd.to_numeric(non_vals, errors="coerce").dropna()
    if len(e) < 20 or len(n) < 20:
        return None
    se = float(e.std(ddof=1))
    sn = float(n.std(ddof=1))
    if se == 0 and sn == 0:
        return None
    pooled = np.sqrt(((len(e) - 1) * (se**2) + (len(n) - 1) * (sn**2)) / (len(e) + len(n) - 2))
    if pooled == 0:
        return None
    return float((float(e.mean()) - float(n.mean())) / pooled)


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
        WHERE Name = 'NIFTY 50'
          AND Type = 'EQ'
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        arg_min(o, ts) AS open,
        max(h) AS high,
        min(l) AS low,
        arg_max(c, ts) AS close
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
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
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE', 'FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        SUM(CASE WHEN Type = 'CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type = 'PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type = 'FUT' THEN COALESCE(vol, 0) ELSE 0 END) AS fut_vol
    FROM raw
    GROUP BY 1, 2
    ORDER BY 1, 2
    """
    df = con.execute(q).fetchdf()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["minute_ts"] = pd.to_datetime(df["minute_ts"])
    return df


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    out: List[pd.DataFrame] = []
    for _, g in df.groupby("trade_date", sort=True):
        g = g.sort_values("minute_ts").copy()
        g["ret_1m_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        g["future_5m_ret_pct"] = (g["close"].shift(-5) / g["close"] - 1.0) * 100.0
        g["future_5m_abs_move_pct"] = g["future_5m_ret_pct"].abs()

        g["range_pct"] = (g["high"] - g["low"]) / g["open"].replace(0, np.nan) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / g["open"].replace(0, np.nan) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)
        g["upper_wick_share"] = (g["high"] - np.maximum(g["open"], g["close"])) / (
            (g["high"] - g["low"]) + 1e-9
        )
        g["lower_wick_share"] = (np.minimum(g["open"], g["close"]) - g["low"]) / (
            (g["high"] - g["low"]) + 1e-9
        )

        g["opt_total_vol"] = g["ce_vol"] + g["pe_vol"] + g["fut_vol"]

        # Many broker-chain volume fields are cumulative intraday.
        # Convert to minute flow (delta) for meaningful pre-move burst detection.
        g["ce_flow"] = (g["ce_vol"] - g["ce_vol"].shift(1)).clip(lower=0)
        g["pe_flow"] = (g["pe_vol"] - g["pe_vol"].shift(1)).clip(lower=0)
        g["fut_flow"] = (g["fut_vol"] - g["fut_vol"].shift(1)).clip(lower=0)
        g["opt_flow"] = g["ce_flow"] + g["pe_flow"] + g["fut_flow"]

        g["imbalance"] = (g["ce_flow"] - g["pe_flow"]) / (g["ce_flow"] + g["pe_flow"] + 1.0)
        g["abs_imbalance"] = g["imbalance"].abs()

        # Last completed candle (t-1) attributes
        g["last1_range_pct"] = g["range_pct"].shift(1)
        g["last1_body_to_range"] = g["body_to_range"].shift(1)
        g["last1_close_loc"] = g["close_loc"].shift(1)
        g["last1_upper_wick_share"] = g["upper_wick_share"].shift(1)
        g["last1_lower_wick_share"] = g["lower_wick_share"].shift(1)
        g["last1_vol"] = g["opt_flow"].shift(1)

        # Pre-5-minute window features (t-5...t-1)
        g["pre5_ret_sum"] = g["ret_1m_pct"].shift(1).rolling(5, min_periods=5).sum()
        g["pre5_abs_ret_sum"] = g["ret_1m_pct"].abs().shift(1).rolling(5, min_periods=5).sum()
        g["pre5_rv"] = g["ret_1m_pct"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_range_mean"] = g["range_pct"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_body_mean"] = g["body_to_range"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_close_loc_mean"] = g["close_loc"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_wick_dom_mean"] = (
            np.maximum(g["upper_wick_share"], g["lower_wick_share"]).shift(1).rolling(5, min_periods=5).mean()
        )
        g["pre5_abs_imbalance_mean"] = g["abs_imbalance"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_abs_imbalance_max"] = g["abs_imbalance"].shift(1).rolling(5, min_periods=5).max()

        g["pre5_vol_sum"] = g["opt_flow"].shift(1).rolling(5, min_periods=5).sum()
        g["pre5_vol_mean"] = g["opt_flow"].shift(1).rolling(5, min_periods=5).mean()
        g["pre5_vol_sd"] = g["opt_flow"].shift(1).rolling(5, min_periods=5).std()
        g["pre5_vol_cv"] = g["pre5_vol_sd"] / (g["pre5_vol_mean"] + 1.0)

        g["prev4_vol_mean"] = g["opt_flow"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_vol_vs_prev4"] = g["last1_vol"] / (g["prev4_vol_mean"] + 1.0)
        g["last2_vol_sum"] = g["opt_flow"].shift(1).rolling(2, min_periods=2).sum()
        g["prev3_vol_sum"] = g["opt_flow"].shift(3).rolling(3, min_periods=3).sum()
        g["pre5_vol_accel"] = g["last2_vol_sum"] / (g["prev3_vol_sum"] + 1.0)

        g["prev4_range_mean"] = g["range_pct"].shift(2).rolling(4, min_periods=4).mean()
        g["last1_range_vs_prev4"] = g["last1_range_pct"] / (g["prev4_range_mean"] + 1e-9)

        # Relative context vs trailing 30 min
        g["vol_ma30"] = g["opt_flow"].rolling(30, min_periods=15).mean()
        g["vol_sd30"] = g["opt_flow"].rolling(30, min_periods=15).std()
        g["pre5_vol_z30"] = (g["pre5_vol_mean"] - g["vol_ma30"].shift(1)) / (g["vol_sd30"].shift(1) + 1e-9)
        g["range_ma30"] = g["range_pct"].rolling(30, min_periods=15).mean()
        g["pre5_range_vs_30"] = g["pre5_range_mean"] / (g["range_ma30"].shift(1) + 1e-9)

        # Directional consistency in pre5
        up = (g["ret_1m_pct"] > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        dn = (g["ret_1m_pct"] < 0).astype(float).shift(1).rolling(5, min_periods=5).sum()
        g["pre5_dir_dominance"] = np.maximum(up, dn) / 5.0

        # Volume monotonicity in pre5 (count of increases in t-5..t-1)
        g["vol_diff"] = g["opt_flow"].diff()
        g["pre5_vol_up_count"] = (g["vol_diff"] > 0).astype(float).shift(1).rolling(5, min_periods=5).sum()

        out.append(g)
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    x["bucket_30m"] = pd.to_datetime(x["minute_ts"]).dt.floor("30min").dt.strftime("%H:%M")
    return x


def _event_study(df: pd.DataFrame, q: float, label: str) -> Dict[str, Any]:
    cols_needed = [
        "future_5m_abs_move_pct",
        "pre5_vol_mean",
        "pre5_range_mean",
        "last1_vol_vs_prev4",
        "pre5_vol_accel",
        "pre5_abs_imbalance_mean",
        "pre5_dir_dominance",
        "pre5_vol_z30",
    ]
    x = df.dropna(subset=cols_needed).copy()
    if x.empty:
        return {"label": label, "sample_rows": 0}

    thr = float(x["future_5m_abs_move_pct"].quantile(q))
    x["big_event"] = x["future_5m_abs_move_pct"] >= thr
    base = float(x["big_event"].mean())
    e = x[x["big_event"]]
    n = x[~x["big_event"]]

    # Predefined pattern rules focused on last-5-min structure
    rules = {
        "last1_vol_burst_gt_1p8": x["last1_vol_vs_prev4"] > 1.8,
        "pre5_vol_accel_gt_1p35": x["pre5_vol_accel"] > 1.35,
        "pre5_vol_z30_gt_1p5": x["pre5_vol_z30"] > 1.5,
        "pre5_abs_imbalance_mean_gt_0p20": x["pre5_abs_imbalance_mean"] > 0.20,
        "vol_burst_plus_range_expand": (x["last1_vol_vs_prev4"] > 1.6) & (x["last1_range_vs_prev4"] > 1.4),
        "quiet_then_spike": (x["pre5_range_vs_30"] < 0.85)
        & (x["last1_vol_vs_prev4"] > 1.8)
        & (x["last1_range_vs_prev4"] > 1.5),
        "pressure_candle_with_vol": (x["last1_body_to_range"] > 0.60)
        & ((x["last1_close_loc"] > 0.72) | (x["last1_close_loc"] < 0.28))
        & (x["last1_vol_vs_prev4"] > 1.4),
        "wick_trap_with_vol": ((x["last1_upper_wick_share"] > 0.55) | (x["last1_lower_wick_share"] > 0.55))
        & (x["last1_vol_vs_prev4"] > 1.4),
        "directional_build_pre5": (x["pre5_dir_dominance"] >= 0.80) & (x["pre5_vol_accel"] > 1.2),
        "volume_up_count_ge_4": x["pre5_vol_up_count"] >= 4,
    }

    rule_stats = {k: _lift_stats(x, "big_event", "future_5m_abs_move_pct", v) for k, v in rules.items()}

    compare_cols = [
        "pre5_ret_sum",
        "pre5_abs_ret_sum",
        "pre5_rv",
        "pre5_range_mean",
        "pre5_body_mean",
        "pre5_wick_dom_mean",
        "pre5_vol_mean",
        "pre5_vol_cv",
        "last1_vol_vs_prev4",
        "pre5_vol_accel",
        "pre5_abs_imbalance_mean",
        "pre5_dir_dominance",
    ]
    diffs: Dict[str, Any] = {}
    for c in compare_cols:
        em = float(e[c].mean()) if len(e) else np.nan
        nm = float(n[c].mean()) if len(n) else np.nan
        ratio = em / nm if nm not in (0, np.nan) else np.nan
        diffs[c] = {
            "event_mean": _round(em),
            "non_event_mean": _round(nm),
            "event_vs_non_ratio": _round(ratio) if not np.isnan(ratio) else None,
            "cohens_d": _round(_effect_size(e[c], n[c])),
            "corr_with_future_abs_move": _round(_safe_corr(x[c], x["future_5m_abs_move_pct"])),
        }

    # Volume feature quantile sweeps to detect non-obvious tails
    sweep_features = [
        "last1_vol_vs_prev4",
        "pre5_vol_accel",
        "pre5_vol_z30",
        "pre5_vol_mean",
        "pre5_vol_cv",
        "pre5_abs_imbalance_mean",
        "pre5_vol_up_count",
    ]
    high_qs = [0.60, 0.70, 0.80, 0.90, 0.95]
    low_qs = [0.40, 0.30, 0.20, 0.10, 0.05]
    volume_quantile_sweep: Dict[str, Any] = {}
    for f in sweep_features:
        s = pd.to_numeric(x[f], errors="coerce")
        rows: List[Dict[str, Any]] = []
        for qq in high_qs:
            t = float(s.quantile(qq))
            m = s >= t
            n_sig = int(m.sum())
            if n_sig == 0:
                continue
            hit = float(x.loc[m, "big_event"].mean())
            rows.append(
                {
                    "tail": "high",
                    "quantile": _round(qq, 2),
                    "threshold": _round(t),
                    "signals": n_sig,
                    "event_rate": _round(hit),
                    "lift": _round(hit / base) if base > 0 else None,
                }
            )
        for qq in low_qs:
            t = float(s.quantile(qq))
            m = s <= t
            n_sig = int(m.sum())
            if n_sig == 0:
                continue
            hit = float(x.loc[m, "big_event"].mean())
            rows.append(
                {
                    "tail": "low",
                    "quantile": _round(qq, 2),
                    "threshold": _round(t),
                    "signals": n_sig,
                    "event_rate": _round(hit),
                    "lift": _round(hit / base) if base > 0 else None,
                }
            )
        rows = sorted(rows, key=lambda r: (r.get("lift") or 0.0), reverse=True)
        robust_rows = [r for r in rows if int(r["signals"]) >= 500]
        volume_quantile_sweep[f] = {
            "best_overall": rows[0] if rows else None,
            "best_robust": robust_rows[0] if robust_rows else None,
            "all_rows": rows,
        }

    # Time-of-day concentration
    bucket = (
        x.groupby("bucket_30m")["big_event"]
        .agg(rows="count", event_rows="sum", event_rate="mean")
        .reset_index()
    )
    bucket = bucket[bucket["rows"] >= 40].sort_values(["event_rate", "event_rows"], ascending=[False, False]).head(10)
    top_buckets = [
        {
            "bucket_30m": str(r.bucket_30m),
            "rows": int(r.rows),
            "event_rows": int(r.event_rows),
            "event_rate": _round(r.event_rate),
        }
        for r in bucket.itertuples(index=False)
    ]

    return {
        "label": label,
        "sample_rows": int(len(x)),
        "sample_days": int(x["trade_date"].nunique()),
        "period_start": str(x["trade_date"].min()),
        "period_end": str(x["trade_date"].max()),
        "event_threshold_future_5m_abs_pct": _round(thr),
        "baseline_event_rate": _round(base),
        "rule_stats": rule_stats,
        "feature_differences": diffs,
        "volume_quantile_sweep": volume_quantile_sweep,
        "top_time_buckets": top_buckets,
    }


def _render_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 1m Last-5-Min Pre-Big-Move Signature Research")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at']}`")
    lines.append(f"- Source: `{report['source_glob']}`")
    lines.append(f"- 1m sample rows: `{report['sample_rows_1m']}` across `{report['sample_days']}` days")
    lines.append("")

    for key in ["p90", "p95", "p97"]:
        s = report["event_studies"][key]
        lines.append(f"## Event Study {key.upper()}")
        lines.append(f"- Threshold (future 5m abs): `{s.get('event_threshold_future_5m_abs_pct')}`%")
        lines.append(f"- Baseline event rate: `{s.get('baseline_event_rate')}`")
        lines.append("- Top pattern lifts:")
        for r in [
            "last1_vol_burst_gt_1p8",
            "pre5_vol_accel_gt_1p35",
            "pre5_vol_z30_gt_1p5",
            "pre5_abs_imbalance_mean_gt_0p20",
            "vol_burst_plus_range_expand",
            "quiet_then_spike",
            "pressure_candle_with_vol",
            "wick_trap_with_vol",
            "directional_build_pre5",
            "volume_up_count_ge_4",
        ]:
            rs = s.get("rule_stats", {}).get(r, {})
            if int(rs.get("signals", 0)) == 0:
                lines.append(f"- `{r}`: no signals")
            else:
                lines.append(
                    f"- `{r}`: signals={rs.get('signals')} | event_rate={rs.get('event_rate_when_signal')} | "
                    f"lift={rs.get('lift_vs_baseline')} | avg_future_abs_move={rs.get('avg_future_abs_move_when_signal')}%"
                )
        lines.append("- Top time buckets:")
        for b in s.get("top_time_buckets", []):
            lines.append(
                f"- `{b['bucket_30m']}` rows={b['rows']} event_rows={b['event_rows']} event_rate={b['event_rate']}"
            )
        lines.append("- Best robust volume-threshold findings:")
        for f in [
            "pre5_vol_mean",
            "pre5_vol_cv",
            "pre5_abs_imbalance_mean",
            "last1_vol_vs_prev4",
            "pre5_vol_accel",
            "pre5_vol_up_count",
        ]:
            x = s.get("volume_quantile_sweep", {}).get(f, {}).get("best_robust")
            if not x:
                lines.append(f"- `{f}`: no robust threshold")
                continue
            lines.append(
                f"- `{f}`: tail={x['tail']} q={x['quantile']} thr={x['threshold']} "
                f"signals={x['signals']} lift={x['lift']}"
            )
        lines.append("")

    lines.append("## Interpretation")
    lines.append("- Focus should be on abrupt volume burst + candle pressure in the last completed 1m candle.")
    lines.append("- Pre-5-minute volume acceleration and imbalance persistence are secondary confirmations.")
    lines.append("- Time-of-day clustering should be treated as context, not standalone signal.")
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
    feats = _build_features(merged)
    valid = feats.dropna(subset=["future_5m_abs_move_pct"]).copy()

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "source_glob": OHLC_GLOB,
        "sample_rows_1m": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()) if len(valid) else 0,
        "event_studies": {
            "p90": _event_study(feats, 0.90, "p90"),
            "p95": _event_study(feats, 0.95, "p95"),
            "p97": _event_study(feats, 0.97, "p97"),
        },
        "note": [
            "This study uses all available 1m rows from NIFTY 50 EQ + NIFTY CE/PE/FUT volume.",
            "Option volume is converted to minute flow via intraday delta before pre-5 feature extraction.",
            "Features are strictly pre-event (t-5 to t-1) to avoid lookahead leakage.",
        ],
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_1m_last5_premove_signature_{ts}.json"
    out_md = LOG_DIR / f"sandbox_1m_last5_premove_signature_{ts}.md"
    latest_json = LOG_DIR / "sandbox_1m_last5_premove_signature_latest.json"
    latest_md = LOG_DIR / "sandbox_1m_last5_premove_signature_latest.md"

    out_json.write_text(json.dumps(report, indent=2))
    out_md.write_text(_render_md(report))
    latest_json.write_text(out_json.read_text())
    latest_md.write_text(out_md.read_text())

    print(f"REPORT_JSON={out_json}")
    print(f"REPORT_MD={out_md}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"SAMPLE_ROWS={report['sample_rows_1m']}")
    print(f"SAMPLE_DAYS={report['sample_days']}")


if __name__ == "__main__":
    main()
