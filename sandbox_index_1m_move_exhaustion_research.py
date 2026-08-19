#!/usr/bin/env python3
"""
Deep research: 1m index move-exhaustion signatures (post big-move).

Question answered:
- Big move ke baad kaunse 1m signals dikhte hain jo bataye ki move exhaust/finish ho gaya.

Data:
- Spot: NIFTY 50 EQ 15s->1m aggregate from OhlcData parquet.
- Option flow: NIFTY CE/PE/FUT from OhlcData parquet.

Outputs:
- logs/sandbox_index_1m_move_exhaustion_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_index_1m_move_exhaustion_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_index_1m_move_exhaustion_research_latest.json
- logs/sandbox_index_1m_move_exhaustion_research_latest.md
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")
MAX_H = 10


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
    if int(m.sum()) < 40:
        return None
    xs = x[m]
    ys = y[m]
    if float(xs.std(ddof=0)) == 0.0 or float(ys.std(ddof=0)) == 0.0:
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
            CAST(Close AS DOUBLE) AS c,
            CAST(Volume AS DOUBLE) AS v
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
        arg_max(c, ts) AS close,
        SUM(COALESCE(v, 0)) AS spot_volume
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
            CAST(Volume AS DOUBLE) AS vol,
            CAST(OI AS DOUBLE) AS oi
        FROM read_parquet('{OHLC_GLOB}')
        WHERE Name = 'NIFTY'
          AND Type IN ('CE', 'PE', 'FUT')
    )
    SELECT
        trade_date,
        date_trunc('minute', ts) AS minute_ts,
        SUM(CASE WHEN Type='CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type='PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type='FUT' THEN COALESCE(vol, 0) ELSE 0 END) AS fut_vol,
        SUM(CASE WHEN Type='CE' THEN COALESCE(oi, 0) ELSE 0 END) AS ce_oi,
        SUM(CASE WHEN Type='PE' THEN COALESCE(oi, 0) ELSE 0 END) AS pe_oi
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
        g["move_mag"] = g["ret_1m_pct"].abs()
        g["dir"] = np.sign(g["ret_1m_pct"]).astype(float)

        g["range_pct"] = (g["high"] - g["low"]) / g["open"].replace(0, np.nan) * 100.0
        g["body_pct"] = (g["close"] - g["open"]).abs() / g["open"].replace(0, np.nan) * 100.0
        g["body_to_range"] = g["body_pct"] / (g["range_pct"] + 1e-9)
        g["close_loc"] = (g["close"] - g["low"]) / ((g["high"] - g["low"]) + 1e-9)
        g["upper_wick_share"] = (g["high"] - np.maximum(g["open"], g["close"])) / ((g["high"] - g["low"]) + 1e-9)
        g["lower_wick_share"] = (np.minimum(g["open"], g["close"]) - g["low"]) / ((g["high"] - g["low"]) + 1e-9)

        g["directional_close_strength"] = np.where(g["dir"] >= 0, g["close_loc"], 1.0 - g["close_loc"])
        g["rejection_wick_share"] = np.where(g["dir"] >= 0, g["upper_wick_share"], g["lower_wick_share"])
        g["trend_wick_share"] = np.where(g["dir"] >= 0, g["lower_wick_share"], g["upper_wick_share"])

        # Option volume is treated as cumulative-like; convert to positive flow deltas.
        g["ce_flow"] = (g["ce_vol"] - g["ce_vol"].shift(1)).clip(lower=0)
        g["pe_flow"] = (g["pe_vol"] - g["pe_vol"].shift(1)).clip(lower=0)
        g["fut_flow"] = (g["fut_vol"] - g["fut_vol"].shift(1)).clip(lower=0)
        g["opt_flow"] = g["ce_flow"] + g["pe_flow"] + g["fut_flow"]

        g["flow_imbalance"] = (g["ce_flow"] - g["pe_flow"]) / (g["ce_flow"] + g["pe_flow"] + 1.0)
        g["abs_flow_imbalance"] = g["flow_imbalance"].abs()
        g["flow_alignment"] = g["flow_imbalance"] * g["dir"]

        g["spot_vol_ma20"] = g["spot_volume"].rolling(20, min_periods=10).mean()
        g["spot_vol_sd20"] = g["spot_volume"].rolling(20, min_periods=10).std()
        g["spot_vol_z20"] = (g["spot_volume"] - g["spot_vol_ma20"]) / (g["spot_vol_sd20"] + 1e-9)
        g["spot_vol_jump_5"] = g["spot_volume"] / (g["spot_volume"].rolling(5, min_periods=3).mean() + 1e-9)

        g["opt_flow_ma20"] = g["opt_flow"].rolling(20, min_periods=10).mean()
        g["opt_flow_sd20"] = g["opt_flow"].rolling(20, min_periods=10).std()
        g["opt_flow_z20"] = (g["opt_flow"] - g["opt_flow_ma20"]) / (g["opt_flow_sd20"] + 1e-9)
        g["opt_flow_jump_5"] = g["opt_flow"] / (g["opt_flow"].rolling(5, min_periods=3).mean() + 1e-9)

        g["oi_total"] = g["ce_oi"] + g["pe_oi"]
        g["oi_delta"] = g["oi_total"].diff()
        g["oi_delta_ma20"] = g["oi_delta"].rolling(20, min_periods=10).mean()
        g["oi_delta_sd20"] = g["oi_delta"].rolling(20, min_periods=10).std()
        g["oi_delta_z20"] = (g["oi_delta"] - g["oi_delta_ma20"]) / (g["oi_delta_sd20"] + 1e-9)

        g["rv3"] = g["ret_1m_pct"].rolling(3, min_periods=3).std()
        g["rv5"] = g["ret_1m_pct"].rolling(5, min_periods=5).std()
        g["rv20"] = g["ret_1m_pct"].rolling(20, min_periods=10).std()
        g["move_z20"] = g["move_mag"] / (g["rv20"] + 1e-9)
        g["pre5_abs_ret_sum"] = g["ret_1m_pct"].abs().shift(1).rolling(5, min_periods=5).sum()

        g["flow_decay_1"] = g["opt_flow"].shift(-1) / (g["opt_flow"] + 1.0)
        g["rv3_drop_1"] = g["rv3"].shift(-1) / (g["rv3"] + 1e-9)

        for k in range(1, MAX_H + 1):
            g[f"future_signed_{k}"] = g["dir"] * ((g["close"].shift(-k) / g["close"]) - 1.0) * 100.0

        g["bucket_30m"] = pd.to_datetime(g["minute_ts"]).dt.floor("30min").dt.strftime("%H:%M")
        out.append(g)

    if not out:
        return pd.DataFrame()
    x = pd.concat(out, ignore_index=True)
    x = x.replace([np.inf, -np.inf], np.nan)
    return x


def _lift(df: pd.DataFrame, mask: pd.Series, event_col: str, move_col: str) -> Dict[str, Any]:
    m = mask.fillna(False)
    n = int(m.sum())
    if n == 0:
        return {"signals": 0}
    base = float(df[event_col].mean())
    hit = float(df.loc[m, event_col].mean())
    return {
        "signals": n,
        "event_rate": _round(hit),
        "baseline_event_rate": _round(base),
        "lift": _round(hit / base) if base > 0 else None,
        "avg_move_mag": _round(df.loc[m, "move_mag"].mean()),
        "avg_future_signed_h": _round(df.loc[m, move_col].mean()),
    }


def _top_time_buckets(df: pd.DataFrame, event_col: str) -> List[Dict[str, Any]]:
    if df.empty:
        return []
    g = (
        df.groupby("bucket_30m")[event_col]
        .agg(total_rows="count", event_rows="sum", event_rate="mean")
        .reset_index()
    )
    g = g[g["total_rows"] >= 40].sort_values(["event_rate", "event_rows"], ascending=[False, False]).head(10)
    return [
        {
            "bucket_30m": str(r.bucket_30m),
            "rows": int(r.total_rows),
            "event_rows": int(r.event_rows),
            "event_rate": _round(r.event_rate),
        }
        for r in g.itertuples(index=False)
    ]


def _threshold_sweep(
    df: pd.DataFrame,
    feature: str,
    event_col: str,
    move_col: str,
    min_signals: int,
    min_days: int,
) -> Dict[str, Any]:
    s = pd.to_numeric(df[feature], errors="coerce")
    rows: List[Dict[str, Any]] = []

    for q in [0.60, 0.70, 0.80, 0.90, 0.95]:
        thr = float(s.quantile(q))
        m = s >= thr
        st = _lift(df, m, event_col, move_col)
        st["days_hit"] = int(df.loc[m.fillna(False), "trade_date"].nunique())
        st.update({"tail": "high", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)
    for q in [0.40, 0.30, 0.20, 0.10, 0.05]:
        thr = float(s.quantile(q))
        m = s <= thr
        st = _lift(df, m, event_col, move_col)
        st["days_hit"] = int(df.loc[m.fillna(False), "trade_date"].nunique())
        st.update({"tail": "low", "quantile": _round(q, 2), "threshold": _round(thr)})
        rows.append(st)

    ranked = sorted(rows, key=lambda r: float(r.get("lift") or 0.0), reverse=True)
    robust = [
        r
        for r in ranked
        if int(r.get("signals", 0)) >= min_signals
        and int(r.get("days_hit", 0)) >= min_days
        and (r.get("lift") is not None)
    ]
    return {
        "best_overall": ranked[0] if ranked else None,
        "best_robust": robust[0] if robust else None,
        "top_candidates": ranked[:8],
    }


def _temporal_consistency(
    df: pd.DataFrame,
    event_col: str,
    move_col: str,
    rules: Dict[str, pd.Series],
) -> Dict[str, Any]:
    days = sorted(df["trade_date"].dropna().unique().tolist())
    cut = max(1, int(len(days) * 0.70))
    first = set(days[:cut])
    last = set(days[cut:])
    first_df = df[df["trade_date"].isin(first)]
    last_df = df[df["trade_date"].isin(last)]
    out: Dict[str, Any] = {}
    for name, mask in rules.items():
        out[name] = {
            "first_70pct_days": _lift(first_df, mask.loc[first_df.index], event_col, move_col),
            "last_30pct_days": _lift(last_df, mask.loc[last_df.index], event_col, move_col),
        }
    return out


def _study(df: pd.DataFrame, q: float, h: int, label: str) -> Dict[str, Any]:
    use_cols = [
        "ret_1m_pct",
        "move_mag",
        "dir",
        "rejection_wick_share",
        "directional_close_strength",
        "trend_wick_share",
        "body_to_range",
        "range_pct",
        "opt_flow_z20",
        "opt_flow_jump_5",
        "spot_vol_z20",
        "spot_vol_jump_5",
        "flow_alignment",
        "abs_flow_imbalance",
        "oi_delta_z20",
        "move_z20",
        "pre5_abs_ret_sum",
        "flow_decay_1",
        "rv3_drop_1",
        f"future_signed_{h}",
    ] + [f"future_signed_{k}" for k in range(1, h + 1)]

    x = df.dropna(subset=use_cols).copy()
    x = x[(x["minute_ts"].dt.strftime("%H:%M") >= "09:20") & (x["minute_ts"].dt.strftime("%H:%M") <= "15:20")]
    if x.empty:
        return {"label": label, "sample_rows": 0}

    move_thr = float(x["move_mag"].quantile(q))
    ev = x[(x["move_mag"] >= move_thr) & (x["dir"] != 0)].copy()
    if ev.empty:
        return {"label": label, "sample_rows": 0}

    fut_cols = [f"future_signed_{k}" for k in range(1, h + 1)]
    ev["future_worst_h"] = ev[fut_cols].min(axis=1)
    ev["future_best_h"] = ev[fut_cols].max(axis=1)
    ev["future_net_h"] = ev[f"future_signed_{h}"]

    rev = ev["future_worst_h"] <= (-0.35 * ev["move_mag"])
    stall = ev["future_net_h"] <= (0.15 * ev["move_mag"])
    no_follow = ev["future_best_h"] <= (0.25 * ev["move_mag"])
    ev["exhaust_any"] = rev | (stall & no_follow)

    base = float(ev["exhaust_any"].mean())

    # Parameter-wise sweeps.
    feat_cols = [
        "rejection_wick_share",
        "directional_close_strength",
        "trend_wick_share",
        "body_to_range",
        "range_pct",
        "opt_flow_z20",
        "opt_flow_jump_5",
        "spot_vol_z20",
        "spot_vol_jump_5",
        "flow_alignment",
        "abs_flow_imbalance",
        "oi_delta_z20",
        "move_z20",
        "pre5_abs_ret_sum",
        "flow_decay_1",
        "rv3_drop_1",
    ]
    min_signals = max(40, int(len(ev) * 0.05))
    min_days = max(10, int(ev["trade_date"].nunique() * 0.25))
    sweeps = {
        c: _threshold_sweep(ev, c, event_col="exhaust_any", move_col="future_net_h", min_signals=min_signals, min_days=min_days)
        for c in feat_cols
    }

    top_robust: List[Dict[str, Any]] = []
    robust_rules: Dict[str, pd.Series] = {}
    for c, sw in sweeps.items():
        br = sw.get("best_robust")
        if not isinstance(br, dict):
            continue
        row = {"feature": c}
        row.update(br)
        top_robust.append(row)

        thr = float(br.get("threshold"))
        tail = str(br.get("tail"))
        if tail == "high":
            robust_rules[f"{c}_best_robust"] = pd.to_numeric(ev[c], errors="coerce") >= thr
        else:
            robust_rules[f"{c}_best_robust"] = pd.to_numeric(ev[c], errors="coerce") <= thr

    top_robust = sorted(top_robust, key=lambda r: float(r.get("lift") or 0.0), reverse=True)[:12]

    # Hand-crafted combo rules for exhaustion confirmation.
    q_rej90 = float(ev["rejection_wick_share"].quantile(0.90))
    q_close30 = float(ev["directional_close_strength"].quantile(0.30))
    q_align30 = float(ev["flow_alignment"].quantile(0.30))
    q_flowz90 = float(ev["opt_flow_z20"].quantile(0.90))
    q_movez90 = float(ev["move_z20"].quantile(0.90))

    combo_rules = {
        "wick_reject_hi_and_flow_align_lo": (ev["rejection_wick_share"] >= q_rej90) & (ev["flow_alignment"] <= q_align30),
        "extreme_movez_and_weak_close": (ev["move_z20"] >= q_movez90) & (ev["directional_close_strength"] <= q_close30),
        "flow_spike_and_divergence": (ev["opt_flow_z20"] >= q_flowz90) & (ev["flow_alignment"] <= q_align30),
        "post1_confirm_fail_follow": (ev["future_signed_1"] <= 0.0) & (ev["flow_decay_1"] <= 0.60) & (ev["rv3_drop_1"] <= 0.85),
        "wick_reject_and_immediate_fail": (ev["rejection_wick_share"] >= q_rej90) & (ev["future_signed_1"] <= 0.0),
    }
    combo_stats = {k: _lift(ev, m, "exhaust_any", "future_net_h") for k, m in combo_rules.items()}

    # Temporal consistency on selected rules.
    temporal = _temporal_consistency(ev, event_col="exhaust_any", move_col="future_net_h", rules=combo_rules)

    # Per-parameter correlation with exhaustion.
    corr = {c: _round(_safe_corr(ev[c], ev["exhaust_any"].astype(float))) for c in feat_cols}

    return {
        "label": label,
        "horizon_bars": int(h),
        "move_quantile": _round(q, 3),
        "sample_rows_all": int(len(x)),
        "big_move_rows": int(len(ev)),
        "sample_days": int(ev["trade_date"].nunique()),
        "period_start": str(ev["trade_date"].min()),
        "period_end": str(ev["trade_date"].max()),
        "big_move_threshold_pct": _round(move_thr),
        "baseline_exhaust_rate": _round(base),
        "exhaust_definition": {
            "reversal": "future_worst_h <= -0.35 * move_mag",
            "stall": "future_net_h <= 0.15 * move_mag AND future_best_h <= 0.25 * move_mag",
        },
        "feature_exhaust_correlation": corr,
        "parameter_sweeps": sweeps,
        "top_robust_parameters": top_robust,
        "combo_rule_stats": combo_stats,
        "combo_temporal_consistency": temporal,
        "top_time_buckets": _top_time_buckets(ev, "exhaust_any"),
    }


def _to_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index 1m Move Exhaustion Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Sample rows: `{report.get('sample_rows')}` | days: `{report.get('sample_days')}`")
    lines.append(f"- Period: `{report.get('period_start')}` -> `{report.get('period_end')}`")
    lines.append("")

    studies = report.get("event_studies", {})
    if isinstance(studies, dict):
        for key in sorted(studies.keys()):
            st = studies.get(key)
            if not isinstance(st, dict):
                continue
            lines.append(f"## {key}")
            lines.append(f"- Big-move rows: `{st.get('big_move_rows')}`")
            lines.append(f"- Big-move threshold %: `{st.get('big_move_threshold_pct')}`")
            lines.append(f"- Baseline exhaustion rate: `{st.get('baseline_exhaust_rate')}`")
            top = st.get("top_robust_parameters") or []
            if isinstance(top, list) and top:
                lines.append("- Top robust parameters:")
                for r in top[:6]:
                    lines.append(
                        f"  - `{r.get('feature')}` {r.get('tail')} q{r.get('quantile')}: "
                        f"lift `{r.get('lift')}`, signals `{r.get('signals')}`, days `{r.get('days_hit')}`"
                    )
            cs = st.get("combo_rule_stats") or {}
            if isinstance(cs, dict):
                for nm in [
                    "wick_reject_hi_and_flow_align_lo",
                    "extreme_movez_and_weak_close",
                    "flow_spike_and_divergence",
                    "post1_confirm_fail_follow",
                ]:
                    rr = cs.get(nm)
                    if isinstance(rr, dict):
                        lines.append(f"- Combo `{nm}`: lift `{rr.get('lift')}`, signals `{rr.get('signals')}`")
            tc = st.get("combo_temporal_consistency") or {}
            if isinstance(tc, dict):
                for nm in ["wick_reject_hi_and_flow_align_lo", "post1_confirm_fail_follow"]:
                    rr = tc.get(nm)
                    if not isinstance(rr, dict):
                        continue
                    f70 = rr.get("first_70pct_days") if isinstance(rr.get("first_70pct_days"), dict) else {}
                    l30 = rr.get("last_30pct_days") if isinstance(rr.get("last_30pct_days"), dict) else {}
                    lines.append(
                        f"- Temporal `{nm}`: first70 lift `{f70.get('lift')}` vs last30 lift `{l30.get('lift')}`"
                    )
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    with duckdb.connect() as con:
        spot = _load_spot_1m(con)
        opt = _load_opt_1m(con)

    if spot.empty or opt.empty:
        report = {
            "generated_at": datetime.now().isoformat(),
            "sample_rows": 0,
            "sample_days": 0,
            "period_start": None,
            "period_end": None,
            "note": "No index 1m spot/option data available in OhlcData.",
            "event_studies": {},
        }
    else:
        merged = spot.merge(opt, on=["trade_date", "minute_ts"], how="inner")
        feats = _build_features(merged)

        event_studies = {
            "q90_h5": _study(feats, q=0.90, h=5, label="q90_h5"),
            "q95_h5": _study(feats, q=0.95, h=5, label="q95_h5"),
            "q95_h10": _study(feats, q=0.95, h=10, label="q95_h10"),
        }

        report = {
            "generated_at": datetime.now().isoformat(),
            "sample_rows": int(len(feats)),
            "sample_days": int(feats["trade_date"].nunique()) if not feats.empty else 0,
            "period_start": str(feats["trade_date"].min()) if not feats.empty else None,
            "period_end": str(feats["trade_date"].max()) if not feats.empty else None,
            "data_source": {
                "ohlc_glob": OHLC_GLOB,
                "spot_name": "NIFTY 50 EQ",
                "option_name": "NIFTY CE/PE/FUT",
            },
            "event_studies": event_studies,
            "notes": [
                "Exhaustion means big move fails to continue: reversal or stall in next horizon.",
                "Use as additive confidence/de-risk signal; avoid hard single-rule block.",
            ],
        }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_index_1m_move_exhaustion_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_index_1m_move_exhaustion_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_index_1m_move_exhaustion_research_latest.json"
    latest_md = LOG_DIR / "sandbox_index_1m_move_exhaustion_research_latest.md"

    blob = json.dumps(report, indent=2, default=str)
    out_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "sample_rows": report.get("sample_rows", 0),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
