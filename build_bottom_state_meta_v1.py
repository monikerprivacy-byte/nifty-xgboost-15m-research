#!/usr/bin/env python3
"""
Build bottom-state meta v1 training rows from exact-contract 1m data.

Goal:
- convert the current research doctrine into a repeatable training table
- keep buyer-first exact-contract outcomes available alongside the state label
- avoid claiming literal-bottom truth; build a usable state machine surface:
  - FLUSH
  - RECLAIM
  - CONTINUATION
  - NONE

This is an offline research builder. It does not change live runtime behavior.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "backfill_stage" / "nifty_options_master.research_1m.duckdb"
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
LOGS_DIR = ROOT / "logs"

INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "SENSEX", "FINNIFTY", "MIDCPNIFTY", "BANKEX"}
BOTTOM_STATE_LABEL_TO_ID = {"NONE": 0, "FLUSH": 1, "RECLAIM": 2, "CONTINUATION": 3}
STATE_RULES: Dict[str, Dict[str, float]] = {
    "INDEX": {
        "flush_drawdown_pct_min": 18.0,
        "reclaim_from_low_pct_min": 3.0,
        "reclaim_ret_1m_pct_min": 1.0,
        "continuation_floor_mult": 1.5,
        "continuation_early_mae_floor_pct": -14.0,
    },
    "STOCK": {
        "flush_drawdown_pct_min": 20.0,
        "reclaim_from_low_pct_min": 4.0,
        "reclaim_ret_1m_pct_min": 1.25,
        "continuation_floor_mult": 1.3,
        "continuation_early_mae_floor_pct": -16.0,
    },
}
HIT_MULTIPLIERS: Tuple[float, ...] = (1.2, 1.3, 1.5, 2.0)
FUTURE_WINDOWS: Tuple[Tuple[int, str], ...] = ((5, "5m"), (15, "15m"), (30, "30m"))
BOTTOM_STATE_META_V1_COLUMNS: Tuple[str, ...] = (
    "ts",
    "trade_date",
    "symbol",
    "segment",
    "option_type",
    "strike",
    "expiry_date",
    "source",
    "close",
    "high",
    "low",
    "vol",
    "oi",
    "underlying_price",
    "days_to_expiry",
    "same_day_expiry_flag",
    "expiry_bucket",
    "expiry_bucket_ord",
    "time_from_open_min",
    "time_to_close_min",
    "dte_x_time_to_close",
    "strike_distance_pct",
    "strike_distance_x_dte",
    "premium_bucket",
    "contract_ret_1m_pct",
    "contract_ret_3m_pct",
    "contract_ret_5m_pct",
    "underlying_ret_1m_pct",
    "underlying_ret_3m_pct",
    "underlying_ret_5m_pct",
    "range_pct",
    "vol_ratio_5",
    "oi_ratio_5",
    "oi_delta_1m",
    "close_vs_ema3_pct",
    "close_vs_ema8_pct",
    "flush_drawdown_10m_pct",
    "reclaim_from_low_5m_pct",
    "reclaim_from_low_10m_pct",
    "future_max_mult_5m",
    "future_max_mult_15m",
    "future_max_mult_30m",
    "future_max_mult_session",
    "future_min_return_15m_pct",
    "future_min_return_30m_pct",
    "future_min_return_session_pct",
    "hit_1p2x_15m",
    "hit_1p2x_session",
    "hit_1p3x_session",
    "hit_1p5x_session",
    "hit_2p0x_session",
    "flush_seed_v1",
    "reclaim_seed_v1",
    "continuation_seed_v1",
    "continuation_floor_mult_v1",
    "continuation_early_mae_floor_pct_v1",
    "bottom_state_label_v1",
    "bottom_state_label_id_v1",
)


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return float(out)


def _round_or_none(value: Any, digits: int = 4) -> Optional[float]:
    out = _safe_float(value)
    if out is None:
        return None
    return round(out, digits)


def _pct(numer: float, denom: float) -> Optional[float]:
    if denom <= 0:
        return None
    return float(numer) * 100.0 / float(denom)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    raise TypeError(f"Unsupported type: {type(value)}")


def _premium_bucket(value: pd.Series) -> pd.Series:
    arr = pd.to_numeric(value, errors="coerce")
    return pd.Series(
        np.select(
            [
                arr < 20.0,
                arr < 50.0,
                arr < 100.0,
            ],
            [
                "LT20",
                "20_TO_50",
                "50_TO_100",
            ],
            default="100_PLUS",
        ),
        index=value.index,
        dtype=object,
    )


def _expiry_bucket_from_days(days: pd.Series) -> pd.Series:
    arr = pd.to_numeric(days, errors="coerce")
    return pd.Series(
        np.select(
            [
                arr <= 0.0,
                arr == 1.0,
                arr <= 3.0,
            ],
            [
                "0DTE",
                "1DTE",
                "2_3DTE",
            ],
            default="4D_PLUS",
        ),
        index=days.index,
        dtype=object,
    )


def _normalize_symbols(raw: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for chunk in str(raw or "").split(","):
        txt = chunk.strip().upper()
        if not txt or txt in seen:
            continue
        seen.add(txt)
        out.append(txt)
    return out


def _source_rank_sql() -> str:
    return """
    CASE
        WHEN lower(coalesce(source, '')) = 'dhan_api_1m_360d' THEN 1
        WHEN lower(coalesce(source, '')) = 'dhan_api_1m_180d' THEN 2
        WHEN lower(coalesce(source, '')) = 'upstox_api_1m' THEN 3
        WHEN lower(coalesce(source, '')) LIKE 'upstox_api_1m_backfill%' THEN 4
        WHEN lower(coalesce(source, '')) LIKE '%hybrid_upstox_1m%' THEN 5
        WHEN lower(coalesce(source, '')) LIKE '%hybrid_mstock_1m%' THEN 6
        WHEN lower(coalesce(source, '')) LIKE '%shadow_autobackfill_1m%' THEN 7
        ELSE 99
    END
    """


def _load_contract_frame(
    con: duckdb.DuckDBPyConnection,
    src_table: str,
    symbols: Sequence[str],
) -> pd.DataFrame:
    params: List[Any] = []
    symbol_filter = ""
    if symbols:
        slots = ",".join(["?"] * len(symbols))
        symbol_filter = f" AND upper(symbol) IN ({slots}) "
        params.extend(list(symbols))
    sql = f"""
    WITH ranked AS (
        SELECT
            CAST(ts AS TIMESTAMP) AS ts,
            CAST(date AS DATE) AS trade_date,
            UPPER(symbol) AS symbol,
            CAST(strike AS DOUBLE) AS strike,
            UPPER(option_type) AS option_type,
            CAST(expiry_date AS DATE) AS expiry_date,
            CAST(open AS DOUBLE) AS open,
            CAST(high AS DOUBLE) AS high,
            CAST(low AS DOUBLE) AS low,
            CAST(close AS DOUBLE) AS close,
            CAST(vol AS DOUBLE) AS vol,
            CAST(oi AS DOUBLE) AS oi,
            CAST(underlying_price AS DOUBLE) AS underlying_price,
            CAST(source AS VARCHAR) AS source,
            ROW_NUMBER() OVER (
                PARTITION BY CAST(ts AS TIMESTAMP), UPPER(symbol), CAST(strike AS DOUBLE), UPPER(option_type), CAST(expiry_date AS DATE)
                ORDER BY {_source_rank_sql()} ASC, CAST(source AS VARCHAR) ASC
            ) AS rn
        FROM {src_table}
        WHERE option_type IN ('CE', 'PE')
          AND close IS NOT NULL
          AND close > 0
          AND high IS NOT NULL
          AND low IS NOT NULL
          AND underlying_price IS NOT NULL
          AND underlying_price > 0
          AND (
                UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1M%'
                OR UPPER(COALESCE(CAST(source AS VARCHAR), '')) LIKE '%1MIN%'
          )
          AND CAST(ts AS TIME) >= TIME '09:15:00'
          AND CAST(ts AS TIME) <= TIME '15:29:00'
          {symbol_filter}
    )
    SELECT
        ts,
        trade_date,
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
    FROM ranked
    WHERE rn = 1
    ORDER BY symbol, trade_date, option_type, expiry_date, strike, ts
    """
    frame = con.execute(sql, params).fetchdf()
    if frame.empty:
        return frame
    frame["ts"] = pd.to_datetime(frame["ts"])
    frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.date
    frame["expiry_date"] = pd.to_datetime(frame["expiry_date"]).dt.date
    frame["segment"] = np.where(frame["symbol"].isin(INDEX_SYMBOLS), "INDEX", "STOCK")
    frame["contract_key"] = (
        frame["symbol"].astype(str)
        + "|"
        + frame["option_type"].astype(str)
        + "|"
        + frame["expiry_date"].astype(str)
        + "|"
        + frame["strike"].astype(float).round(4).astype(str)
        + "|"
        + frame["trade_date"].astype(str)
    )
    return frame


def _add_future_window_metrics(group: pd.DataFrame) -> pd.DataFrame:
    out = group.copy()
    rev_high = out["high"].iloc[::-1]
    rev_low = out["low"].iloc[::-1]
    out["future_max_high_session"] = rev_high.cummax().iloc[::-1].to_numpy(dtype=float)
    out["future_min_low_session"] = rev_low.cummin().iloc[::-1].to_numpy(dtype=float)
    for bars, tag in FUTURE_WINDOWS:
        out[f"future_max_high_{tag}"] = (
            rev_high.rolling(window=bars, min_periods=1).max().iloc[::-1].to_numpy(dtype=float)
        )
        out[f"future_min_low_{tag}"] = (
            rev_low.rolling(window=bars, min_periods=1).min().iloc[::-1].to_numpy(dtype=float)
        )
    return out


def _continuation_hit_column(mult: float) -> str:
    return f"hit_{str(mult).replace('.', 'p')}x_session"


def _assign_bottom_state_labels(group: pd.DataFrame) -> pd.DataFrame:
    out = group.copy()
    segment = str(out["segment"].iloc[0] or "STOCK").upper()
    rules = STATE_RULES.get(segment, STATE_RULES["STOCK"])

    flush_seed = (
        pd.to_numeric(out["flush_drawdown_10m_pct"], errors="coerce").fillna(0.0)
        >= float(rules["flush_drawdown_pct_min"])
    ) & (
        pd.to_numeric(out["reclaim_from_low_5m_pct"], errors="coerce").fillna(0.0)
        < float(rules["reclaim_from_low_pct_min"])
    )

    reclaim_seed = (
        pd.to_numeric(out["flush_drawdown_10m_pct"], errors="coerce").fillna(0.0)
        >= float(rules["flush_drawdown_pct_min"])
    ) & (
        pd.to_numeric(out["reclaim_from_low_5m_pct"], errors="coerce").fillna(0.0)
        >= float(rules["reclaim_from_low_pct_min"])
    ) & (
        pd.to_numeric(out["contract_ret_1m_pct"], errors="coerce").fillna(0.0)
        >= float(rules["reclaim_ret_1m_pct_min"])
    )

    continuation_floor_mult = float(rules["continuation_floor_mult"])
    continuation_hit = (
        pd.to_numeric(out["future_max_mult_session"], errors="coerce").fillna(0.0) >= continuation_floor_mult
    )
    continuation_early_mae_ok = (
        pd.to_numeric(out["future_min_return_15m_pct"], errors="coerce").fillna(-100.0)
        >= float(rules["continuation_early_mae_floor_pct"])
    )
    continuation_seed = reclaim_seed & continuation_hit & continuation_early_mae_ok

    out["flush_seed_v1"] = flush_seed.astype(bool)
    out["reclaim_seed_v1"] = reclaim_seed.astype(bool)
    out["continuation_seed_v1"] = continuation_seed.astype(bool)
    out["continuation_floor_mult_v1"] = float(continuation_floor_mult)
    out["continuation_early_mae_floor_pct_v1"] = float(rules["continuation_early_mae_floor_pct"])
    out["bottom_state_label_v1"] = np.select(
        [continuation_seed, reclaim_seed, flush_seed],
        ["CONTINUATION", "RECLAIM", "FLUSH"],
        default="NONE",
    )
    out["bottom_state_label_id_v1"] = (
        pd.Series(out["bottom_state_label_v1"], index=out.index).map(BOTTOM_STATE_LABEL_TO_ID).fillna(0).astype(int)
    )
    return out


def _enrich_contract_group(group: pd.DataFrame) -> pd.DataFrame:
    out = group.sort_values("ts").reset_index(drop=True).copy()
    close_prev_1 = out["close"].shift(1)
    close_prev_3 = out["close"].shift(3)
    close_prev_5 = out["close"].shift(5)
    und_prev_1 = out["underlying_price"].shift(1)
    und_prev_3 = out["underlying_price"].shift(3)
    und_prev_5 = out["underlying_price"].shift(5)
    vol_mean_5 = out["vol"].shift(1).rolling(5, min_periods=2).mean()
    oi_mean_5 = out["oi"].shift(1).rolling(5, min_periods=2).mean()
    prev_high_10 = out["high"].shift(1).rolling(10, min_periods=2).max()
    prev_low_5 = out["low"].shift(1).rolling(5, min_periods=2).min()
    prev_low_10 = out["low"].shift(1).rolling(10, min_periods=2).min()
    ema_3 = out["close"].ewm(span=3, adjust=False, min_periods=3).mean()
    ema_8 = out["close"].ewm(span=8, adjust=False, min_periods=5).mean()

    out["contract_ret_1m_pct"] = ((out["close"] / close_prev_1) - 1.0) * 100.0
    out["contract_ret_3m_pct"] = ((out["close"] / close_prev_3) - 1.0) * 100.0
    out["contract_ret_5m_pct"] = ((out["close"] / close_prev_5) - 1.0) * 100.0
    out["underlying_ret_1m_pct"] = ((out["underlying_price"] / und_prev_1) - 1.0) * 100.0
    out["underlying_ret_3m_pct"] = ((out["underlying_price"] / und_prev_3) - 1.0) * 100.0
    out["underlying_ret_5m_pct"] = ((out["underlying_price"] / und_prev_5) - 1.0) * 100.0
    out["range_pct"] = ((out["high"] - out["low"]) / out["close"].replace(0.0, np.nan)) * 100.0
    out["vol_ratio_5"] = out["vol"] / vol_mean_5.replace(0.0, np.nan)
    out["oi_ratio_5"] = out["oi"] / oi_mean_5.replace(0.0, np.nan)
    out["oi_delta_1m"] = out["oi"].diff()
    out["close_vs_ema3_pct"] = ((out["close"] / ema_3) - 1.0) * 100.0
    out["close_vs_ema8_pct"] = ((out["close"] / ema_8) - 1.0) * 100.0
    out["flush_drawdown_10m_pct"] = ((prev_high_10 - out["low"]) / prev_high_10.replace(0.0, np.nan)) * 100.0
    out["reclaim_from_low_5m_pct"] = ((out["close"] / prev_low_5.replace(0.0, np.nan)) - 1.0) * 100.0
    out["reclaim_from_low_10m_pct"] = ((out["close"] / prev_low_10.replace(0.0, np.nan)) - 1.0) * 100.0
    out["strike_distance_pct"] = (
        (out["strike"] - out["underlying_price"]).abs() / out["underlying_price"].replace(0.0, np.nan)
    ) * 100.0
    out["premium_bucket"] = _premium_bucket(out["close"])
    out["days_to_expiry"] = (
        pd.to_datetime(out["expiry_date"]).dt.normalize() - pd.to_datetime(out["trade_date"]).dt.normalize()
    ).dt.days.astype(float)
    out["same_day_expiry_flag"] = pd.to_numeric(out["days_to_expiry"], errors="coerce").fillna(999.0).eq(0.0)
    out["expiry_bucket"] = _expiry_bucket_from_days(out["days_to_expiry"])
    out["expiry_bucket_ord"] = (
        pd.Series(out["expiry_bucket"], index=out.index)
        .map({"0DTE": 0, "1DTE": 1, "2_3DTE": 2, "4D_PLUS": 3})
        .fillna(99)
        .astype(int)
    )
    minute_of_day = out["ts"].dt.hour * 60 + out["ts"].dt.minute
    out["time_from_open_min"] = minute_of_day - (9 * 60 + 15)
    out["time_to_close_min"] = (15 * 60 + 29) - minute_of_day
    out["dte_x_time_to_close"] = pd.to_numeric(out["days_to_expiry"], errors="coerce") * pd.to_numeric(
        out["time_to_close_min"], errors="coerce"
    )
    out["strike_distance_x_dte"] = pd.to_numeric(out["strike_distance_pct"], errors="coerce") * (
        pd.to_numeric(out["days_to_expiry"], errors="coerce").fillna(0.0) + 1.0
    )

    out = _add_future_window_metrics(out)
    for bars, tag in FUTURE_WINDOWS:
        out[f"future_max_mult_{tag}"] = out[f"future_max_high_{tag}"] / out["close"].replace(0.0, np.nan)
        out[f"future_min_return_{tag}_pct"] = (
            (out[f"future_min_low_{tag}"] / out["close"].replace(0.0, np.nan)) - 1.0
        ) * 100.0
    out["future_max_mult_session"] = out["future_max_high_session"] / out["close"].replace(0.0, np.nan)
    out["future_min_return_session_pct"] = (
        (out["future_min_low_session"] / out["close"].replace(0.0, np.nan)) - 1.0
    ) * 100.0

    for mult in HIT_MULTIPLIERS:
        tag = str(mult).replace(".", "p")
        out[f"hit_{tag}x_session"] = (out["future_max_mult_session"] >= float(mult)).astype(bool)
        out[f"hit_{tag}x_15m"] = (out["future_max_mult_15m"] >= float(mult)).astype(bool)
        out[f"hit_{tag}x_30m"] = (out["future_max_mult_30m"] >= float(mult)).astype(bool)

    out = _assign_bottom_state_labels(out)
    return out


def build_bottom_state_meta_v1_frame(base: pd.DataFrame) -> pd.DataFrame:
    if base.empty:
        return base.copy()
    buckets: List[pd.DataFrame] = []
    for _, group in base.groupby("contract_key", sort=False):
        buckets.append(_enrich_contract_group(group))
    final = pd.concat(buckets, ignore_index=True)
    keep = [col for col in BOTTOM_STATE_META_V1_COLUMNS if col in final.columns]
    return final[keep].copy()


def _label_counts(frame: pd.DataFrame) -> Dict[str, int]:
    if frame.empty or "bottom_state_label_v1" not in frame.columns:
        return {}
    counts = frame["bottom_state_label_v1"].astype(str).value_counts(dropna=False).to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def _segment_rollup(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if frame.empty:
        return out
    for segment, group in frame.groupby("segment", sort=False):
        continuation = group.loc[group["bottom_state_label_v1"] == "CONTINUATION"].copy()
        out.append(
            {
                "segment": str(segment),
                "rows": int(len(group)),
                "label_counts": _label_counts(group),
                "continuation_floor_mult_v1": _round_or_none(
                    pd.to_numeric(group["continuation_floor_mult_v1"], errors="coerce").dropna().median()
                ),
                "continuation_hit_1p2x_session_pct": _round_or_none(
                    _pct(float(pd.to_numeric(continuation["hit_1p2x_session"], errors="coerce").fillna(0.0).sum()), len(continuation)),
                    2,
                )
                if len(continuation)
                else None,
                "continuation_hit_1p5x_session_pct": _round_or_none(
                    _pct(float(pd.to_numeric(continuation["hit_1p5x_session"], errors="coerce").fillna(0.0).sum()), len(continuation)),
                    2,
                )
                if len(continuation)
                else None,
                "continuation_hit_2p0x_session_pct": _round_or_none(
                    _pct(float(pd.to_numeric(continuation["hit_2p0x_session"], errors="coerce").fillna(0.0).sum()), len(continuation)),
                    2,
                )
                if len(continuation)
                else None,
            }
        )
    return out


def _top_symbols(frame: pd.DataFrame, limit: int = 8) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if frame.empty:
        return out
    for symbol, group in frame.groupby("symbol", sort=False):
        cont = group.loc[group["bottom_state_label_v1"] == "CONTINUATION"]
        out.append(
            {
                "symbol": str(symbol),
                "rows": int(len(group)),
                "label_counts": _label_counts(group),
                "continuation_rate_pct": _round_or_none(_pct(len(cont), len(group)), 2),
                "hit_1p5x_session_pct": _round_or_none(
                    _pct(float(pd.to_numeric(group["hit_1p5x_session"], errors="coerce").fillna(0.0).sum()), len(group)),
                    2,
                ),
                "hit_2p0x_session_pct": _round_or_none(
                    _pct(float(pd.to_numeric(group["hit_2p0x_session"], errors="coerce").fillna(0.0).sum()), len(group)),
                    2,
                ),
            }
        )
    out.sort(
        key=lambda row: (
            float(row.get("continuation_rate_pct") or 0.0),
            float(row.get("hit_1p5x_session_pct") or 0.0),
            int(row.get("rows") or 0),
        ),
        reverse=True,
    )
    return out[:limit]


def build_bottom_state_meta_v1(
    *,
    db_path: Path,
    src_table: str = "intraday_options_data",
    out_table: str = "bottom_state_meta_v1",
    symbols: Sequence[str] = (),
    apply: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    con = duckdb.connect(str(db_path), read_only=False)
    try:
        base = _load_contract_frame(con, src_table=src_table, symbols=symbols)
        final = build_bottom_state_meta_v1_frame(base)
        if apply and not final.empty:
            con.register("bottom_state_meta_v1_tmp", final)
            con.execute(f"CREATE OR REPLACE TABLE {out_table} AS SELECT * FROM bottom_state_meta_v1_tmp")
        report: Dict[str, Any] = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "db_path": str(Path(db_path).resolve()),
            "src_table": str(src_table),
            "out_table": str(out_table),
            "apply": bool(apply),
            "symbols_filter": [str(s) for s in symbols],
            "rows": int(len(final)),
            "base_rows": int(len(base)),
            "date_min": str(final["trade_date"].min()) if not final.empty else None,
            "date_max": str(final["trade_date"].max()) if not final.empty else None,
            "label_counts": _label_counts(final),
            "by_segment": _segment_rollup(final),
            "top_symbols": _top_symbols(final),
        }
        return final, report
    finally:
        con.close()


def _write_outputs(frame: pd.DataFrame, report: Dict[str, Any], *, out_parquet: Path) -> Dict[str, str]:
    tag = _now_tag()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    versioned_parquet = out_parquet.with_name(f"{out_parquet.stem}_{tag}{out_parquet.suffix}")
    report_json = LOGS_DIR / f"bottom_state_meta_v1_build_{tag}.json"
    latest_json = LOGS_DIR / "bottom_state_meta_v1_build_latest.json"
    report_md = LOGS_DIR / f"bottom_state_meta_v1_build_{tag}.md"
    latest_md = LOGS_DIR / "bottom_state_meta_v1_build_latest.md"

    tmp = duckdb.connect()
    try:
        tmp.register("bottom_state_meta_v1_export", frame)
        escaped_latest = str(out_parquet.resolve()).replace("'", "''")
        escaped_versioned = str(versioned_parquet.resolve()).replace("'", "''")
        tmp.execute(f"COPY bottom_state_meta_v1_export TO '{escaped_latest}' (FORMAT PARQUET)")
        tmp.execute(f"COPY bottom_state_meta_v1_export TO '{escaped_versioned}' (FORMAT PARQUET)")
    finally:
        tmp.close()

    blob = json.dumps(report, indent=2, ensure_ascii=True, default=_json_default)
    report_json.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Bottom State Meta V1 Build")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Apply mode: `{report.get('apply')}`")
    lines.append(f"- Base rows: `{report.get('base_rows')}`")
    lines.append(f"- Final rows: `{report.get('rows')}`")
    lines.append(f"- Dates: `{report.get('date_min')}` -> `{report.get('date_max')}`")
    lines.append("")
    lines.append("## Label Counts")
    for key, value in (report.get("label_counts") or {}).items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    lines.append("## By Segment")
    for row in report.get("by_segment") or []:
        lines.append(
            f"- `{row.get('segment')}` rows=`{row.get('rows')}` labels=`{row.get('label_counts')}` "
            f"cont_floor=`{row.get('continuation_floor_mult_v1')}` "
            f"cont_1.5=`{row.get('continuation_hit_1p5x_session_pct')}` "
            f"cont_2.0=`{row.get('continuation_hit_2p0x_session_pct')}`"
        )
    lines.append("")
    lines.append("## Top Symbols")
    for row in report.get("top_symbols") or []:
        lines.append(
            f"- `{row.get('symbol')}` rows=`{row.get('rows')}` continuation_rate=`{row.get('continuation_rate_pct')}` "
            f"hit_1.5=`{row.get('hit_1p5x_session_pct')}` hit_2.0=`{row.get('hit_2p0x_session_pct')}`"
        )
    md_text = "\n".join(lines)
    report_md.write_text(md_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")
    return {
        "parquet_latest": str(out_parquet.resolve()),
        "parquet_versioned": str(versioned_parquet.resolve()),
        "report_json": str(report_json.resolve()),
        "report_md": str(report_md.resolve()),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build bottom_state_meta_v1 exact-contract training rows.")
    ap.add_argument("--db-path", default=str(DEFAULT_DB), help="DuckDB path")
    ap.add_argument("--src-table", default="intraday_options_data", help="Source table")
    ap.add_argument("--out-table", default="bottom_state_meta_v1", help="Output table name")
    ap.add_argument("--symbols", default="", help="Optional comma-separated symbol filter")
    ap.add_argument("--out-parquet", default=str(ARTIFACTS_DIR / "bottom_state_meta_v1_latest.parquet"), help="Parquet output path")
    ap.add_argument("--apply", action="store_true", help="Create/replace the output DuckDB table")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    db_path = Path(str(args.db_path)).expanduser().resolve()
    out_parquet = Path(str(args.out_parquet)).expanduser().resolve()
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    symbols = _normalize_symbols(str(args.symbols or ""))
    frame, report = build_bottom_state_meta_v1(
        db_path=db_path,
        src_table=str(args.src_table),
        out_table=str(args.out_table),
        symbols=symbols,
        apply=bool(args.apply),
    )
    outputs = _write_outputs(frame, report, out_parquet=out_parquet)
    print(json.dumps(outputs, ensure_ascii=True))


if __name__ == "__main__":
    main()
