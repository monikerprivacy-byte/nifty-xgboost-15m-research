#!/usr/bin/env python3
"""
Deep research pack:
1) 15m open volatility (09:15-09:30) vs 14:00 / full-day momentum.
2) 1m pre-move anomaly study (volume / OI / imbalance before large move).
3) 15:00-15:30 late-session features vs next-day behavior.

Data source:
- OhlcData/*/*/ohlc_*.parquet (NIFTY 50 EQ for index price, NIFTY option chain for flow).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OHLC_GLOB = str(ROOT / "OhlcData" / "*" / "*" / "ohlc_*.parquet")
LOG_DIR = ROOT / "logs"


def _safe_corr(a: pd.Series, b: pd.Series) -> Optional[float]:
    x = pd.to_numeric(a, errors="coerce")
    y = pd.to_numeric(b, errors="coerce")
    mask = x.notna() & y.notna()
    if int(mask.sum()) < 8:
        return None
    return float(x[mask].corr(y[mask]))


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return None
        return round(float(v), d)
    return v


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
    df["hhmm"] = df["minute_ts"].dt.strftime("%H:%M")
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
        SUM(CASE WHEN Type = 'CE' THEN vol ELSE 0 END) AS ce_vol,
        SUM(CASE WHEN Type = 'PE' THEN vol ELSE 0 END) AS pe_vol,
        SUM(CASE WHEN Type = 'FUT' THEN vol ELSE 0 END) AS fut_vol,
        SUM(CASE WHEN Type = 'CE' THEN oi ELSE 0 END) AS ce_oi,
        SUM(CASE WHEN Type = 'PE' THEN oi ELSE 0 END) AS pe_oi,
        COUNT(*) AS chain_rows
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


def _day_at(group: pd.DataFrame, hhmm: str, col: str) -> Optional[float]:
    row = group.loc[group["hhmm"] == hhmm, col]
    if row.empty:
        return None
    return float(row.iloc[-1])


def _study_open_vs_day(spot: pd.DataFrame) -> Dict[str, Any]:
    rows: List[Dict[str, float]] = []
    for trade_date, g in spot.groupby("trade_date", sort=True):
        g = g.sort_values("minute_ts")
        open_915 = _day_at(g, "09:15", "open")
        close_929 = _day_at(g, "09:29", "close")
        close_1400 = _day_at(g, "14:00", "close")
        close_1529 = _day_at(g, "15:29", "close")
        if None in (open_915, close_929, close_1400, close_1529):
            continue
        w = g[(g["hhmm"] >= "09:15") & (g["hhmm"] <= "09:29")]
        if w.empty:
            continue
        first_high = float(w["high"].max())
        first_low = float(w["low"].min())
        first_vol = ((first_high - first_low) / open_915) * 100.0 if open_915 > 0 else np.nan
        first_ret = ((close_929 - open_915) / open_915) * 100.0 if open_915 > 0 else np.nan
        ret_to_2pm = ((close_1400 - close_929) / close_929) * 100.0 if close_929 > 0 else np.nan
        ret_day = ((close_1529 - open_915) / open_915) * 100.0 if open_915 > 0 else np.nan
        ret_2pm_to_close = ((close_1529 - close_1400) / close_1400) * 100.0 if close_1400 > 0 else np.nan
        rows.append(
            {
                "trade_date": trade_date,
                "first15_range_pct": first_vol,
                "first15_ret_pct": first_ret,
                "ret_0930_to_1400_pct": ret_to_2pm,
                "ret_1400_to_close_pct": ret_2pm_to_close,
                "ret_full_day_pct": ret_day,
                "abs_ret_0930_to_1400_pct": abs(ret_to_2pm),
                "abs_ret_full_day_pct": abs(ret_day),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return {"sample_days": 0}

    q25 = float(df["first15_range_pct"].quantile(0.25))
    q75 = float(df["first15_range_pct"].quantile(0.75))
    low = df[df["first15_range_pct"] <= q25]
    high = df[df["first15_range_pct"] >= q75]

    return {
        "sample_days": int(len(df)),
        "period_start": str(df["trade_date"].min()),
        "period_end": str(df["trade_date"].max()),
        "correlation": {
            "first15_range_vs_abs_0930_1400": _round(_safe_corr(df["first15_range_pct"], df["abs_ret_0930_to_1400_pct"])),
            "first15_range_vs_abs_full_day": _round(_safe_corr(df["first15_range_pct"], df["abs_ret_full_day_pct"])),
            "first15_ret_vs_full_day_ret": _round(_safe_corr(df["first15_ret_pct"], df["ret_full_day_pct"])),
        },
        "bucket_compare_q25_q75": {
            "low_vol_q25_cutoff_pct": _round(q25),
            "high_vol_q75_cutoff_pct": _round(q75),
            "low_bucket_days": int(len(low)),
            "high_bucket_days": int(len(high)),
            "low_bucket_abs_0930_1400_mean_pct": _round(low["abs_ret_0930_to_1400_pct"].mean()),
            "high_bucket_abs_0930_1400_mean_pct": _round(high["abs_ret_0930_to_1400_pct"].mean()),
            "low_bucket_abs_full_day_mean_pct": _round(low["abs_ret_full_day_pct"].mean()),
            "high_bucket_abs_full_day_mean_pct": _round(high["abs_ret_full_day_pct"].mean()),
        },
        "raw_daily_metrics": df.to_dict(orient="records"),
    }


def _study_pre_move_anomaly(spot: pd.DataFrame, opt: pd.DataFrame) -> Dict[str, Any]:
    if spot.empty or opt.empty:
        return {"sample_rows": 0}

    df = spot.merge(opt, on=["trade_date", "minute_ts"], how="inner")
    if df.empty:
        return {"sample_rows": 0}
    df = df.sort_values(["trade_date", "minute_ts"]).reset_index(drop=True)

    out_frames: List[pd.DataFrame] = []
    for trade_date, g in df.groupby("trade_date", sort=True):
        g = g.sort_values("minute_ts").copy()
        g["ret_1m_pct"] = (g["close"] / g["close"].shift(1) - 1.0) * 100.0
        g["future_5m_abs_move_pct"] = ((g["close"].shift(-5) / g["close"]) - 1.0).abs() * 100.0

        g["vol_total"] = g["ce_vol"] + g["pe_vol"] + g["fut_vol"]
        g["oi_total"] = g["ce_oi"] + g["pe_oi"]
        g["vol_ma30"] = g["vol_total"].rolling(30, min_periods=15).mean()
        g["vol_sd30"] = g["vol_total"].rolling(30, min_periods=15).std()
        g["vol_z30"] = (g["vol_total"] - g["vol_ma30"]) / g["vol_sd30"].replace(0, np.nan)
        g["vol_jump_ratio_5"] = g["vol_total"] / g["vol_total"].rolling(5, min_periods=3).mean()

        g["oi_delta"] = g["oi_total"].diff()
        g["oi_delta_ma30"] = g["oi_delta"].rolling(30, min_periods=15).mean()
        g["oi_delta_sd30"] = g["oi_delta"].rolling(30, min_periods=15).std()
        g["oi_delta_z30"] = (g["oi_delta"] - g["oi_delta_ma30"]) / g["oi_delta_sd30"].replace(0, np.nan)

        g["ce_pe_vol_imbalance"] = (g["ce_vol"] - g["pe_vol"]) / (g["ce_vol"] + g["pe_vol"] + 1.0)
        g["imbalance_abs"] = g["ce_pe_vol_imbalance"].abs()

        g["rv_5"] = g["ret_1m_pct"].rolling(5, min_periods=5).std()
        g["rv_5_ma20"] = g["rv_5"].rolling(20, min_periods=10).mean()
        g["rv_jump_ratio"] = g["rv_5"] / g["rv_5_ma20"].replace(0, np.nan)
        out_frames.append(g)

    df = pd.concat(out_frames, ignore_index=True)
    df = df.replace([np.inf, -np.inf], np.nan)
    valid = df.dropna(subset=["future_5m_abs_move_pct"]).copy()
    if valid.empty:
        return {"sample_rows": 0}

    move_thr = float(valid["future_5m_abs_move_pct"].quantile(0.90))
    valid["event_large_move"] = valid["future_5m_abs_move_pct"] >= move_thr
    base_event_rate = float(valid["event_large_move"].mean())

    rules = {
        "vol_z30_gt_1p5": valid["vol_z30"] > 1.5,
        "vol_jump_ratio_5_gt_1p6": valid["vol_jump_ratio_5"] > 1.6,
        "oi_delta_z30_gt_1p5": valid["oi_delta_z30"] > 1.5,
        "imbalance_abs_gt_0p20": valid["imbalance_abs"] > 0.20,
        "imbalance_abs_gt_0p35": valid["imbalance_abs"] > 0.35,
        "rv_jump_ratio_gt_1p4": valid["rv_jump_ratio"] > 1.4,
        "combo_vol_oi_imbalance": (valid["vol_z30"] > 1.0)
        & (valid["oi_delta_z30"] > 1.0)
        & (valid["imbalance_abs"] > 0.25),
    }
    rule_stats: Dict[str, Any] = {}
    for name, mask in rules.items():
        mask = mask.fillna(False)
        hit_n = int(mask.sum())
        if hit_n == 0:
            rule_stats[name] = {"signals": 0}
            continue
        event_rate = float(valid.loc[mask, "event_large_move"].mean())
        lift = event_rate / base_event_rate if base_event_rate > 0 else np.nan
        rule_stats[name] = {
            "signals": hit_n,
            "event_rate_when_signal": _round(event_rate),
            "baseline_event_rate": _round(base_event_rate),
            "lift_vs_baseline": _round(lift),
            "avg_future_5m_abs_move_pct_when_signal": _round(valid.loc[mask, "future_5m_abs_move_pct"].mean()),
        }

    quantile_sweep: Dict[str, Any] = {}
    sweep_rules = {
        "vol_z30_gt_1p5": rules["vol_z30_gt_1p5"].fillna(False),
        "vol_jump_ratio_5_gt_1p6": rules["vol_jump_ratio_5_gt_1p6"].fillna(False),
        "imbalance_abs_gt_0p20": rules["imbalance_abs_gt_0p20"].fillna(False),
    }
    for q in (0.90, 0.95, 0.97, 0.99):
        thr = float(valid["future_5m_abs_move_pct"].quantile(q))
        ev = valid["future_5m_abs_move_pct"] >= thr
        base = float(ev.mean())
        block: Dict[str, Any] = {
            "threshold_abs_move_pct": _round(thr),
            "baseline_event_rate": _round(base),
            "rules": {},
        }
        for name, mask in sweep_rules.items():
            sig = int(mask.sum())
            if sig <= 0:
                block["rules"][name] = {"signals": 0}
                continue
            er = float(ev[mask].mean())
            lift = er / base if base > 0 else np.nan
            block["rules"][name] = {
                "signals": sig,
                "event_rate_when_signal": _round(er),
                "lift_vs_baseline": _round(lift),
            }
        quantile_sweep[f"p{int(q * 100)}"] = block

    return {
        "sample_rows": int(len(valid)),
        "sample_days": int(valid["trade_date"].nunique()),
        "period_start": str(valid["trade_date"].min()),
        "period_end": str(valid["trade_date"].max()),
        "large_move_threshold_future_5m_abs_pct_p90": _round(move_thr),
        "baseline_large_move_rate": _round(base_event_rate),
        "feature_event_correlation": {
            "vol_z30": _round(_safe_corr(valid["vol_z30"], valid["future_5m_abs_move_pct"])),
            "oi_delta_z30": _round(_safe_corr(valid["oi_delta_z30"], valid["future_5m_abs_move_pct"])),
            "imbalance_abs": _round(_safe_corr(valid["imbalance_abs"], valid["future_5m_abs_move_pct"])),
            "rv_jump_ratio": _round(_safe_corr(valid["rv_jump_ratio"], valid["future_5m_abs_move_pct"])),
        },
        "rule_stats": rule_stats,
        "quantile_sweep": quantile_sweep,
    }


def _study_late_session_predictive(spot: pd.DataFrame) -> Dict[str, Any]:
    if spot.empty:
        return {"sample_days": 0}

    daily_rows: List[Dict[str, Any]] = []
    for trade_date, g in spot.groupby("trade_date", sort=True):
        g = g.sort_values("minute_ts")
        o915 = _day_at(g, "09:15", "open")
        c1030 = _day_at(g, "10:30", "close")
        c1529 = _day_at(g, "15:29", "close")
        o1500 = _day_at(g, "15:00", "open")
        if None in (o915, c1030, c1529, o1500):
            continue
        late = g[(g["hhmm"] >= "15:00") & (g["hhmm"] <= "15:29")]
        if late.empty:
            continue
        late_hi = float(late["high"].max())
        late_lo = float(late["low"].min())
        late_range_pct = ((late_hi - late_lo) / o1500) * 100.0 if o1500 > 0 else np.nan
        late_ret_pct = ((c1529 - o1500) / o1500) * 100.0 if o1500 > 0 else np.nan
        late_close_loc = (c1529 - late_lo) / max(1e-9, (late_hi - late_lo))
        first_hour_ret = ((c1030 - o915) / o915) * 100.0 if o915 > 0 else np.nan

        daily_rows.append(
            {
                "trade_date": trade_date,
                "open_0915": o915,
                "close_1030": c1030,
                "close_1529": c1529,
                "late_ret_1500_1530_pct": late_ret_pct,
                "late_range_1500_1530_pct": late_range_pct,
                "late_close_location": late_close_loc,
                "first_hour_ret_pct": first_hour_ret,
            }
        )
    daily = pd.DataFrame(daily_rows).sort_values("trade_date").reset_index(drop=True)
    if len(daily) < 20:
        return {"sample_days": int(len(daily))}

    # Next-day targets
    daily["next_open_0915"] = daily["open_0915"].shift(-1)
    daily["next_close_1030"] = daily["close_1030"].shift(-1)
    daily["next_close_1529"] = daily["close_1529"].shift(-1)
    daily["next_gap_pct"] = ((daily["next_open_0915"] / daily["close_1529"]) - 1.0) * 100.0
    daily["next_first_hour_ret_pct"] = (
        (daily["next_close_1030"] / daily["next_open_0915"]) - 1.0
    ) * 100.0
    daily["next_full_day_ret_pct"] = (
        (daily["next_close_1529"] / daily["next_open_0915"]) - 1.0
    ) * 100.0

    valid = daily.dropna(
        subset=[
            "next_gap_pct",
            "next_first_hour_ret_pct",
            "next_full_day_ret_pct",
            "late_ret_1500_1530_pct",
            "late_range_1500_1530_pct",
            "late_close_location",
        ]
    ).copy()
    if valid.empty:
        return {"sample_days": int(len(daily))}

    q75 = float(valid["late_ret_1500_1530_pct"].quantile(0.75))
    q25 = float(valid["late_ret_1500_1530_pct"].quantile(0.25))
    bull = (
        (valid["late_ret_1500_1530_pct"] >= q75)
        & (valid["late_close_location"] >= 0.65)
        & (valid["late_range_1500_1530_pct"] >= 0.20)
    )
    bear = (
        (valid["late_ret_1500_1530_pct"] <= q25)
        & (valid["late_close_location"] <= 0.35)
        & (valid["late_range_1500_1530_pct"] >= 0.20)
    )

    def _signal_block(mask: pd.Series, direction: str) -> Dict[str, Any]:
        m = mask.fillna(False)
        n = int(m.sum())
        if n == 0:
            return {"signals": 0}
        d = valid.loc[m]
        if direction == "bull":
            hit = float((d["next_first_hour_ret_pct"] > 0).mean())
        else:
            hit = float((d["next_first_hour_ret_pct"] < 0).mean())
        return {
            "signals": n,
            "next_gap_mean_pct": _round(d["next_gap_pct"].mean()),
            "next_first_hour_mean_pct": _round(d["next_first_hour_ret_pct"].mean()),
            "next_full_day_mean_pct": _round(d["next_full_day_ret_pct"].mean()),
            "next_first_hour_directional_hit_rate": _round(hit),
        }

    return {
        "sample_days": int(len(valid)),
        "period_start": str(valid["trade_date"].min()),
        "period_end": str(valid["trade_date"].max()),
        "correlation": {
            "late_ret_vs_next_gap": _round(_safe_corr(valid["late_ret_1500_1530_pct"], valid["next_gap_pct"])),
            "late_ret_vs_next_first_hour": _round(
                _safe_corr(valid["late_ret_1500_1530_pct"], valid["next_first_hour_ret_pct"])
            ),
            "late_ret_vs_next_full_day": _round(
                _safe_corr(valid["late_ret_1500_1530_pct"], valid["next_full_day_ret_pct"])
            ),
            "late_range_vs_abs_next_first_hour": _round(
                _safe_corr(valid["late_range_1500_1530_pct"], valid["next_first_hour_ret_pct"].abs())
            ),
        },
        "signal_thresholds": {
            "late_ret_q75_pct": _round(q75),
            "late_ret_q25_pct": _round(q25),
            "late_close_loc_bull_min": 0.65,
            "late_close_loc_bear_max": 0.35,
        },
        "bull_signal_stats": _signal_block(bull, "bull"),
        "bear_signal_stats": _signal_block(bear, "bear"),
    }


def _build_markdown(report: Dict[str, Any]) -> str:
    s1 = report["study_1_open_vol_vs_day"]
    s2 = report["study_2_premove_anomaly_1m"]
    s3 = report["study_3_late_session_next_day"]

    lines = [
        "# Open-Micro-Close Deep Research",
        "",
        f"- Generated at: `{report['generated_at']}`",
        f"- OHLC source: `{report['source_glob']}`",
        "",
        "## Study 1: 09:15-09:30 Volatility vs Later Momentum (15m lens)",
        f"- Sample days: `{s1.get('sample_days', 0)}`",
        f"- Corr(first15 range, abs 09:30->14:00): `{s1.get('correlation', {}).get('first15_range_vs_abs_0930_1400')}`",
        f"- Corr(first15 range, abs full-day): `{s1.get('correlation', {}).get('first15_range_vs_abs_full_day')}`",
        f"- Corr(first15 return, full-day return): `{s1.get('correlation', {}).get('first15_ret_vs_full_day_ret')}`",
        "",
        "## Study 2: 1m Pre-Move Anomaly (before large move)",
        f"- Sample rows: `{s2.get('sample_rows', 0)}` across `{s2.get('sample_days', 0)}` days",
        f"- Large move threshold (future 5m abs, p90): `{s2.get('large_move_threshold_future_5m_abs_pct_p90')}`%",
        f"- Baseline large-move rate: `{s2.get('baseline_large_move_rate')}`",
        "",
        "Rule lift summary:",
    ]
    rule_stats = s2.get("rule_stats", {}) or {}
    for k, v in rule_stats.items():
        if int(v.get("signals", 0)) <= 0:
            lines.append(f"- `{k}`: no signals")
            continue
        lines.append(
            f"- `{k}`: signals={v.get('signals')} | event_rate={v.get('event_rate_when_signal')} | "
            f"lift={v.get('lift_vs_baseline')} | avg_future_move={v.get('avg_future_5m_abs_move_pct_when_signal')}%"
        )

    lines.extend(
        [
            "",
            "## Study 3: 15:00-15:30 -> Next Day",
            f"- Sample days: `{s3.get('sample_days', 0)}`",
            f"- Corr(late return, next gap): `{s3.get('correlation', {}).get('late_ret_vs_next_gap')}`",
            f"- Corr(late return, next first-hour): `{s3.get('correlation', {}).get('late_ret_vs_next_first_hour')}`",
            f"- Corr(late return, next full-day): `{s3.get('correlation', {}).get('late_ret_vs_next_full_day')}`",
            "",
            f"- Bull signal stats: `{s3.get('bull_signal_stats')}`",
            f"- Bear signal stats: `{s3.get('bear_signal_stats')}`",
            "",
            "## Note",
            "- This study uses NIFTY 50 EQ + NIFTY option-chain flow from local OhlcData parquet files.",
            "- BANKNIFTY was not present in this OhlcData subset for the analyzed period.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")

    con = duckdb.connect()
    spot = _load_spot_1m(con)
    opt = _load_opt_1m(con)
    con.close()

    report = {
        "generated_at": now.isoformat(),
        "source_glob": OHLC_GLOB,
        "spot_rows_1m": int(len(spot)),
        "spot_days": int(spot["trade_date"].nunique()) if not spot.empty else 0,
        "opt_rows_1m": int(len(opt)),
        "opt_days": int(opt["trade_date"].nunique()) if not opt.empty else 0,
        "study_1_open_vol_vs_day": _study_open_vs_day(spot),
        "study_2_premove_anomaly_1m": _study_pre_move_anomaly(spot, opt),
        "study_3_late_session_next_day": _study_late_session_predictive(spot),
    }

    json_path = LOG_DIR / f"sandbox_open_micro_close_research_{stamp}.json"
    md_path = LOG_DIR / f"sandbox_open_micro_close_research_{stamp}.md"
    latest_json = LOG_DIR / "sandbox_open_micro_close_research_latest.json"
    latest_md = LOG_DIR / "sandbox_open_micro_close_research_latest.md"

    json_text = json.dumps(report, ensure_ascii=True, indent=2, default=str)
    md_text = _build_markdown(report)

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(f"REPORT_JSON={json_path}")
    print(f"REPORT_MD={md_path}")
    print(f"REPORT_JSON_LATEST={latest_json}")
    print(f"REPORT_MD_LATEST={latest_md}")
    print(f"SAMPLE_DAYS={report.get('spot_days', 0)}")


if __name__ == "__main__":
    main()
