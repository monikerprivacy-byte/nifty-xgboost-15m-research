#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "data" / "nifty_options_master.duckdb"
OUTPUT_DIR = PROJECT_ROOT / "research_output"
DEFAULT_SYMBOLS = ["NIFTY", "BANKNIFTY", "FINNIFTY", "HDFCBANK", "RELIANCE"]
BASE_FEATURES = [
    "sma_9", "ema_9", "ema_21", "trend_strength_20",
    "momentum_3", "momentum_5", "sma_20", "momentum_10",
    "rsi_14", "macd_hist", "iv_change_1d",
    "atr_5", "atr_normalized", "rolling_std_5", "high_low_range",
    "close_vs_range", "volatility_regime", "intraday_volatility",
    "obv_5", "obv_slope_3", "force_index", "ease_of_movement",
    "volume_price_trend",
    "iv_rank_ce", "iv_rank_pe", "iv_percentile_ce", "iv_percentile_pe",
    "iv_skew", "pcr_volume", "pcr_oi",
    "ce_atm_corr_5", "pe_atm_corr_5", "ce_otm_divergence", "pe_otm_divergence",
    "volume_ma_ratio_3", "oi_ma_ratio_3", "volume_spike", "oi_spike",
    "volume_oi_correlation_5", "oi_change_momentum",
    "underlying_return_1d", "underlying_volatility_5", "underlying_trend_5",
    "option_underlying_beta_5", "moneyness", "time_to_expiry_norm",
    "strike_underlying_ratio", "implied_leverage", "delta_proxy",
    "late_day_momentum_4", "intraday_volatility_15m", "close_vwap_gap_15m",
    "trend_alignment_15m_daily",
    "obi_dhan", "obi_proxy",
    "hour_sin", "hour_cos",
]
EVIDENCE_SOURCES = {
    "market_impact": "https://people.duke.edu/~qc2/BA532/1985%20EMA%20Kyle.pdf",
    "flow_toxicity": "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1695596",
    "nse_data_levels": "https://www.nseindia.com/static/market-data/real-time-data-subscription",
    "duckdb_resource_limits": "https://duckdb.org/docs/current/configuration/overview.html",
    "xgboost_api": "https://xgboost.readthedocs.io/en/latest/python/python_api.html",
}


def _feat_name(feature_id: str) -> str:
    if not feature_id.startswith("f"):
        return feature_id
    try:
        idx = int(feature_id[1:])
    except Exception:
        return feature_id
    n_feat = len(BASE_FEATURES)
    lag = idx // n_feat
    feature = BASE_FEATURES[idx % n_feat]
    return f"lag{lag:02d}_{feature}"


def _configure_duckdb(con: duckdb.DuckDBPyConnection) -> None:
    threads_raw = os.environ.get("SHAKTI_DUCKDB_THREADS", "1")
    try:
        threads = max(1, min(4, int(threads_raw)))
    except Exception:
        threads = 1
    memory_limit = os.environ.get("SHAKTI_DUCKDB_MEMORY_LIMIT", "3GB").strip()
    if not re.match(r"^\d+(\.\d+)?\s*(KB|MB|GB|TB|KiB|MiB|GiB|TiB)$", memory_limit, re.IGNORECASE):
        memory_limit = "3GB"
    try:
        con.execute(f"SET threads TO {threads}")
        con.execute(f"SET memory_limit = '{memory_limit}'")
    except Exception:
        pass


def _load_system_dna() -> Dict[str, Any]:
    try:
        return json.loads((PROJECT_ROOT / "system_dna.json").read_text())
    except Exception:
        return {}


def _tree_audit(model_path: Path, label: str, sample_size: int = 120) -> Dict[str, Any]:
    if not model_path.exists():
        return {"model": label, "error": "missing_model_file"}

    bst = xgb.Booster()
    bst.load_model(str(model_path))
    dump = bst.get_dump(with_stats=True, dump_format="json")
    total_trees = len(dump)
    if total_trees == 0:
        return {"model": label, "error": "empty_model_dump"}

    idxs = np.linspace(0, total_trees - 1, min(sample_size, total_trees), dtype=int)
    depths: List[int] = []
    leaf_vals: List[float] = []
    first_splits: Counter[str] = Counter()
    all_splits: Counter[str] = Counter()
    max_depth_seen = 0

    for i in idxs:
        tree = json.loads(dump[int(i)])
        stack = [tree]
        while stack:
            node = stack.pop()
            if "leaf" in node:
                try:
                    leaf_vals.append(float(node["leaf"]))
                except Exception:
                    pass
                continue
            depth = int(node.get("depth", 0) or 0)
            feat = str(node.get("split", "?") or "?")
            depths.append(depth)
            max_depth_seen = max(max_depth_seen, depth)
            all_splits[feat] += 1
            if depth == 0:
                first_splits[feat] += 1
            stack.extend(node.get("children", []) or [])

    avg_depth = float(np.mean(depths)) if depths else 0.0
    leaf_mu = float(np.mean(leaf_vals)) if leaf_vals else 0.0
    leaf_sd = float(np.std(leaf_vals)) if leaf_vals else 0.0
    top_first = first_splits.most_common(5)
    top_all = all_splits.most_common(5)
    first_concentration = round((top_first[0][1] / max(1, sum(first_splits.values()))), 4) if top_first else 0.0
    all_concentration = round((top_all[0][1] / max(1, sum(all_splits.values()))), 4) if top_all else 0.0

    recommendations: List[str] = []
    if avg_depth > 5.0 or max_depth_seen > 8:
        recommendations.append("tree_depth_high: tighten depth or child-weight to reduce noise memorization")
    if abs(leaf_mu) < 0.02 and leaf_sd > 0.25:
        recommendations.append("leaf_conviction_low: predictions may be noisy around neutral leaves")
    if first_concentration > 0.45:
        recommendations.append("split_fragility_high: model depends too much on one root feature")
    if not recommendations:
        recommendations.append("tree_health_ok: no obvious structural overfit signal from sampled trees")

    return {
        "model": label,
        "sampled_trees": int(len(idxs)),
        "total_trees": int(total_trees),
        "avg_depth": round(avg_depth, 4),
        "max_depth": int(max_depth_seen),
        "leaf_mean": round(leaf_mu, 6),
        "leaf_std": round(leaf_sd, 6),
        "first_split_concentration": first_concentration,
        "all_split_concentration": all_concentration,
        "top_first_splits": [
            {"feature": feat, "mapped_feature": _feat_name(feat), "count": int(count)}
            for feat, count in top_first
        ],
        "top_all_splits": [
            {"feature": feat, "mapped_feature": _feat_name(feat), "count": int(count)}
            for feat, count in top_all
        ],
        "recommendations": recommendations,
    }


def audit_model_trees() -> Dict[str, Any]:
    audits = {}
    for label in ("direction", "spike", "gain", "stop", "ttm_2"):
        audits[label] = _tree_audit(PROJECT_ROOT / "models" / f"{label}_model.json", label)
    return {
        "generated_at": datetime.now().isoformat(),
        "audits": audits,
    }


def mine_sequence_patterns(
    seq_len: int,
    forward_window: int,
    lookback_days: int = 5,
    min_rows: int = 25,
    symbols: List[str] | None = None,
) -> Dict[str, Any]:
    symbols = symbols or list(DEFAULT_SYMBOLS)
    placeholders = ", ".join("?" for _ in symbols)
    seq_bars = max(5, int(seq_len))
    fwd_bars = max(1, int(forward_window))
    query = f"""
    WITH base AS (
        SELECT
            date,
            ts,
            symbol,
            strike,
            option_type,
            expiry_date,
            close,
            vol,
            oi,
            underlying_price,
            lag(close, {seq_bars - 1}) OVER part AS close_seq_ago,
            avg(vol) OVER win AS vol_avg,
            avg(oi) OVER win AS oi_avg,
            lead(close, {fwd_bars}) OVER part AS close_fwd,
            lead(underlying_price, {fwd_bars}) OVER part AS underlying_fwd,
            count(*) OVER win AS bars_ready
        FROM intraday_options_data
        WHERE date >= (
            SELECT max(date) - INTERVAL '{max(1, lookback_days - 1)} day'
            FROM intraday_options_data
        )
          AND symbol IN ({placeholders})
        WINDOW
            part AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
            ),
            win AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
                ROWS BETWEEN {seq_bars - 1} PRECEDING AND CURRENT ROW
            )
    ),
    features AS (
        SELECT
            date,
            ts,
            symbol,
            option_type,
            CASE
                WHEN close_seq_ago IS NULL OR close_seq_ago <= 0 OR close <= 0 OR close_fwd IS NULL OR close_fwd <= 0 THEN NULL
                ELSE (close / close_seq_ago) - 1.0
            END AS seq_ret,
            CASE
                WHEN close IS NULL OR close <= 0 OR close_fwd IS NULL OR close_fwd <= 0 THEN NULL
                ELSE (close_fwd / close) - 1.0
            END AS fwd_ret,
            CASE
                WHEN underlying_price IS NULL OR underlying_price <= 0 OR underlying_fwd IS NULL OR underlying_fwd <= 0 THEN NULL
                ELSE (underlying_fwd / underlying_price) - 1.0
            END AS underlying_fwd_ret,
            CASE WHEN vol_avg IS NULL OR vol_avg <= 0 THEN NULL ELSE vol / vol_avg END AS vol_ratio,
            CASE WHEN oi_avg IS NULL OR oi_avg <= 0 THEN NULL ELSE oi / oi_avg END AS oi_ratio,
            bars_ready,
            strftime(ts, '%H') AS hour_bucket
        FROM base
    ),
    bucketed AS (
        SELECT
            symbol,
            option_type,
            hour_bucket,
            CASE
                WHEN seq_ret >= 0.030 THEN 'SEQ_UP_STRONG'
                WHEN seq_ret >= 0.010 THEN 'SEQ_UP'
                WHEN seq_ret <= -0.030 THEN 'SEQ_DOWN_STRONG'
                WHEN seq_ret <= -0.010 THEN 'SEQ_DOWN'
                ELSE 'SEQ_FLAT'
            END AS seq_bucket,
            CASE
                WHEN vol_ratio >= 1.50 THEN 'VOL_HIGH'
                WHEN vol_ratio >= 1.00 THEN 'VOL_OK'
                ELSE 'VOL_LOW'
            END AS vol_bucket,
            CASE
                WHEN oi_ratio >= 1.05 THEN 'OI_BUILD'
                WHEN oi_ratio <= 0.95 THEN 'OI_DROP'
                ELSE 'OI_FLAT'
            END AS oi_bucket,
            fwd_ret,
            underlying_fwd_ret
        FROM features
        WHERE bars_ready >= {seq_bars}
          AND seq_ret IS NOT NULL
          AND fwd_ret IS NOT NULL
    )
    SELECT
        symbol,
        option_type,
        hour_bucket,
        seq_bucket,
        vol_bucket,
        oi_bucket,
        count(*) AS rows,
        avg(CASE WHEN fwd_ret >= 0.015 THEN 1.0 ELSE 0.0 END) AS hit_rate_1p5x,
        avg(CASE WHEN fwd_ret >= 0.030 THEN 1.0 ELSE 0.0 END) AS hit_rate_3p0x,
        avg(fwd_ret) AS avg_fwd_ret,
        avg(underlying_fwd_ret) AS avg_underlying_ret
    FROM bucketed
    GROUP BY 1,2,3,4,5,6
    HAVING count(*) >= {max(5, min_rows)}
    ORDER BY hit_rate_1p5x DESC, avg_fwd_ret DESC, rows DESC
    LIMIT 16
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    _configure_duckdb(con)
    try:
        rows = con.execute(query, symbols).fetchdf().to_dict(orient="records")
    finally:
        con.close()

    top_patterns = []
    recommendations: List[str] = []
    for row in rows[:8]:
        top_patterns.append({
            "symbol": str(row.get("symbol", "")),
            "side": str(row.get("option_type", "")),
            "hour": str(row.get("hour_bucket", "")),
            "seq_bucket": str(row.get("seq_bucket", "")),
            "vol_bucket": str(row.get("vol_bucket", "")),
            "oi_bucket": str(row.get("oi_bucket", "")),
            "rows": int(row.get("rows", 0) or 0),
            "hit_rate_1p5x": round(float(row.get("hit_rate_1p5x", 0.0) or 0.0), 4),
            "hit_rate_3p0x": round(float(row.get("hit_rate_3p0x", 0.0) or 0.0), 4),
            "avg_fwd_ret": round(float(row.get("avg_fwd_ret", 0.0) or 0.0), 6),
        })
    if top_patterns:
        best = top_patterns[0]
        recommendations.append(
            "pattern_focus: prioritize "
            f"{best['symbol']} {best['side']} when {best['seq_bucket']} + {best['vol_bucket']} + {best['oi_bucket']} "
            f"around hour {best['hour']} (hit_rate_1p5x={best['hit_rate_1p5x']:.2%})"
        )
    else:
        recommendations.append("pattern_data_thin: not enough recent samples for confident seq-length pattern mining")

    return {
        "generated_at": datetime.now().isoformat(),
        "seq_len": int(seq_bars),
        "forward_window": int(fwd_bars),
        "lookback_days": int(lookback_days),
        "symbols": list(symbols),
        "patterns": top_patterns,
        "recommendations": recommendations,
    }


def mine_effort_result_patterns(
    seq_len: int,
    forward_window: int,
    lookback_days: int = 5,
    min_rows: int = 25,
    symbols: List[str] | None = None,
) -> Dict[str, Any]:
    symbols = symbols or list(DEFAULT_SYMBOLS)
    placeholders = ", ".join("?" for _ in symbols)
    seq_bars = max(5, int(seq_len))
    fwd_bars = max(1, int(forward_window))
    query = f"""
    WITH base AS (
        SELECT
            date,
            ts,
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
            lag(close, {seq_bars - 1}) OVER part AS close_seq_ago,
            avg(vol) OVER win AS vol_avg,
            avg(oi) OVER win AS oi_avg,
            lead(close, {fwd_bars}) OVER part AS close_fwd,
            lead(underlying_price, {fwd_bars}) OVER part AS underlying_fwd,
            count(*) OVER win AS bars_ready
        FROM intraday_options_data
        WHERE date >= (
            SELECT max(date) - INTERVAL '{max(1, lookback_days - 1)} day'
            FROM intraday_options_data
        )
          AND symbol IN ({placeholders})
        WINDOW
            part AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
            ),
            win AS (
                PARTITION BY date, symbol, strike, option_type, expiry_date
                ORDER BY ts
                ROWS BETWEEN {seq_bars - 1} PRECEDING AND CURRENT ROW
            )
    ),
    features AS (
        SELECT
            symbol,
            option_type,
            strftime(ts, '%H') AS hour_bucket,
            CASE
                WHEN close_seq_ago IS NULL OR close_seq_ago <= 0 OR close <= 0 THEN NULL
                ELSE (close / close_seq_ago) - 1.0
            END AS seq_ret,
            CASE
                WHEN close IS NULL OR close <= 0 OR close_fwd IS NULL OR close_fwd <= 0 THEN NULL
                ELSE (close_fwd / close) - 1.0
            END AS fwd_ret,
            CASE
                WHEN underlying_price IS NULL OR underlying_price <= 0 OR underlying_fwd IS NULL OR underlying_fwd <= 0 THEN NULL
                ELSE (underlying_fwd / underlying_price) - 1.0
            END AS underlying_fwd_ret,
            CASE WHEN vol_avg IS NULL OR vol_avg <= 0 THEN NULL ELSE vol / vol_avg END AS vol_ratio,
            CASE WHEN oi_avg IS NULL OR oi_avg <= 0 THEN NULL ELSE oi / oi_avg END AS oi_ratio,
            CASE WHEN open IS NULL OR open <= 0 OR high IS NULL OR low IS NULL THEN NULL ELSE (high - low) / open END AS bar_range,
            bars_ready
        FROM base
    ),
    bucketed AS (
        SELECT
            symbol,
            option_type,
            hour_bucket,
            CASE
                WHEN vol_ratio >= 1.50 THEN 'HIGH_EFFORT'
                WHEN vol_ratio <= 0.75 THEN 'LOW_EFFORT'
                ELSE 'NORMAL_EFFORT'
            END AS effort_bucket,
            CASE
                WHEN abs(seq_ret) >= 0.030 THEN 'HIGH_RESULT'
                WHEN abs(seq_ret) >= 0.010 THEN 'NORMAL_RESULT'
                ELSE 'LOW_RESULT'
            END AS result_bucket,
            CASE
                WHEN oi_ratio >= 1.05 THEN 'OI_BUILD'
                WHEN oi_ratio <= 0.95 THEN 'OI_DROP'
                ELSE 'OI_FLAT'
            END AS oi_bucket,
            CASE
                WHEN seq_ret > 0.010 THEN 'UP'
                WHEN seq_ret < -0.010 THEN 'DOWN'
                ELSE 'FLAT'
            END AS direction_bucket,
            CASE
                WHEN vol_ratio >= 1.50 AND abs(seq_ret) < 0.010 THEN 'ABSORPTION_PROXY'
                WHEN vol_ratio >= 1.50 AND abs(seq_ret) >= 0.030 THEN 'CONFIRMED_MOVE'
                WHEN vol_ratio <= 0.75 AND abs(seq_ret) >= 0.030 THEN 'THIN_MOVE_PROXY'
                ELSE 'NO_EDGE'
            END AS effort_result_label,
            seq_ret,
            fwd_ret,
            underlying_fwd_ret,
            vol_ratio,
            oi_ratio,
            bar_range
        FROM features
        WHERE bars_ready >= {seq_bars}
          AND seq_ret IS NOT NULL
          AND fwd_ret IS NOT NULL
          AND vol_ratio IS NOT NULL
    )
    SELECT
        symbol,
        option_type,
        hour_bucket,
        effort_result_label,
        effort_bucket,
        result_bucket,
        oi_bucket,
        direction_bucket,
        count(*) AS rows,
        avg(vol_ratio) AS avg_vol_ratio,
        avg(oi_ratio) AS avg_oi_ratio,
        avg(abs(seq_ret)) AS avg_abs_seq_ret,
        avg(fwd_ret) AS avg_fwd_ret,
        avg(CASE
            WHEN direction_bucket = 'UP' AND fwd_ret >= 0.015 THEN 1.0
            WHEN direction_bucket = 'DOWN' AND fwd_ret <= -0.015 THEN 1.0
            ELSE 0.0
        END) AS continuation_rate_1p5,
        avg(CASE
            WHEN direction_bucket = 'UP' AND fwd_ret <= -0.015 THEN 1.0
            WHEN direction_bucket = 'DOWN' AND fwd_ret >= 0.015 THEN 1.0
            ELSE 0.0
        END) AS reversal_rate_1p5
    FROM bucketed
    GROUP BY 1,2,3,4,5,6,7,8
    HAVING count(*) >= {max(5, min_rows)}
    ORDER BY
        CASE effort_result_label
            WHEN 'CONFIRMED_MOVE' THEN 1
            WHEN 'ABSORPTION_PROXY' THEN 2
            WHEN 'THIN_MOVE_PROXY' THEN 3
            ELSE 4
        END,
        continuation_rate_1p5 DESC,
        rows DESC
    LIMIT 20
    """
    con = duckdb.connect(str(DB_PATH), read_only=True)
    _configure_duckdb(con)
    try:
        rows = con.execute(query, symbols).fetchdf().to_dict(orient="records")
    finally:
        con.close()

    patterns: List[Dict[str, Any]] = []
    for row in rows[:12]:
        patterns.append({
            "symbol": str(row.get("symbol", "")),
            "side": str(row.get("option_type", "")),
            "hour": str(row.get("hour_bucket", "")),
            "label": str(row.get("effort_result_label", "")),
            "effort": str(row.get("effort_bucket", "")),
            "result": str(row.get("result_bucket", "")),
            "oi": str(row.get("oi_bucket", "")),
            "direction": str(row.get("direction_bucket", "")),
            "rows": int(row.get("rows", 0) or 0),
            "avg_vol_ratio": round(float(row.get("avg_vol_ratio", 0.0) or 0.0), 4),
            "avg_oi_ratio": round(float(row.get("avg_oi_ratio", 0.0) or 0.0), 4),
            "avg_abs_seq_ret": round(float(row.get("avg_abs_seq_ret", 0.0) or 0.0), 6),
            "avg_fwd_ret": round(float(row.get("avg_fwd_ret", 0.0) or 0.0), 6),
            "continuation_rate_1p5": round(float(row.get("continuation_rate_1p5", 0.0) or 0.0), 4),
            "reversal_rate_1p5": round(float(row.get("reversal_rate_1p5", 0.0) or 0.0), 4),
        })

    recommendations: List[str] = []
    strong = [
        p for p in patterns
        if p["label"] != "NO_EDGE" and p["rows"] >= min_rows and p["continuation_rate_1p5"] >= 0.55
    ]
    if strong:
        best = strong[0]
        recommendations.append(
            "effort_result_focus: test "
            f"{best['label']} on {best['symbol']} {best['side']} hour={best['hour']} "
            f"direction={best['direction']} rows={best['rows']} continuation={best['continuation_rate_1p5']:.2%}"
        )
    else:
        recommendations.append("effort_result_guard: no high-confidence effort-result proxy met validation threshold")

    return {
        "generated_at": datetime.now().isoformat(),
        "seq_len": int(seq_bars),
        "forward_window": int(fwd_bars),
        "lookback_days": int(lookback_days),
        "symbols": list(symbols),
        "patterns": patterns,
        "recommendations": recommendations,
        "note": "OHLCV/OI effort-result labels are proxies, not true order-flow or hidden-liquidity proof.",
    }


def build_smart_research(
    lookback_days: int = 5,
    min_rows: int = 25,
    symbols: List[str] | None = None,
) -> Dict[str, Any]:
    dna = _load_system_dna()
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    seq_len = int(mh.get("seq_len", 20) or 20)
    forward_window = int(mh.get("forward_window", 3) or 3)
    pattern_report = mine_sequence_patterns(
        seq_len=seq_len,
        forward_window=forward_window,
        lookback_days=lookback_days,
        min_rows=min_rows,
        symbols=symbols,
    )
    effort_result_report = mine_effort_result_patterns(
        seq_len=seq_len,
        forward_window=forward_window,
        lookback_days=lookback_days,
        min_rows=min_rows,
        symbols=symbols,
    )
    tree_report = audit_model_trees()
    payload = {
        "generated_at": datetime.now().isoformat(),
        "pattern_report": pattern_report,
        "effort_result_report": effort_result_report,
        "tree_report": tree_report,
        "evidence_sources": EVIDENCE_SOURCES,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "auto_pattern_report_latest.json").write_text(json.dumps(pattern_report, indent=2) + "\n")
    (OUTPUT_DIR / "effort_result_report_latest.json").write_text(json.dumps(effort_result_report, indent=2) + "\n")
    (OUTPUT_DIR / "model_tree_audit_latest.json").write_text(json.dumps(tree_report, indent=2) + "\n")
    (OUTPUT_DIR / "smart_research_latest.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    print(json.dumps(build_smart_research(), indent=2))
