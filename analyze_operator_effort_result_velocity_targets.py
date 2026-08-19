#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd

import sandbox_futures_ma_regime_research as futreg


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
LOGS_DIR = ROOT / "logs"

SOURCE_PRIORITY = {
    "dhan_api_1m_360d": 1,
    "dhan_api_1m_180d": 2,
    "upstox_api_1m_backfill_20260308_v2": 3,
    "upstox_api_1m": 4,
    "shadow_autobackfill_1m_start": 5,
    "HYBRID_UPSTOX_1M": 6,
    "HYBRID_MSTOCK_1M": 10,
    "LIVE_GATEWAY": 20,
}

TARGET_MULTS = (1.3, 1.5, 2.0)
FAST_HORIZON_MIN = 30

ER_WEIGHTS = {
    "er_4h": 0.35,
    "er_1h": 0.30,
    "er_15m": 0.25,
    "er_eod": 0.10,
}
VEL_WEIGHTS = {
    "vel_4h": 0.35,
    "vel_1h": 0.30,
    "vel_15m": 0.25,
    "vel_eod": 0.10,
}


@dataclass(frozen=True)
class Bounds:
    start_date: date
    end_date: date


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            return None
        return v
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def _safe_mean(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def _safe_median(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.median(np.asarray(arr, dtype=np.float64)))


def _parse_date(raw: Optional[str]) -> Optional[date]:
    if raw is None or str(raw).strip() == "":
        return None
    return date.fromisoformat(str(raw))


def _resolve_bounds(
    con: duckdb.DuckDBPyConnection,
    start_date: Optional[str],
    end_date: Optional[str],
) -> Bounds:
    row = con.execute(
        """
        SELECT
            MIN(CAST(session_date AS DATE)) AS min_d,
            MAX(CAST(session_date AS DATE)) AS max_d
        FROM operator_structure_daily
        """
    ).fetchone()
    if row is None or row[0] is None or row[1] is None:
        raise RuntimeError("operator_structure_daily has no date coverage.")
    min_d = row[0]
    max_d = row[1]
    start = _parse_date(start_date) or min_d
    end = _parse_date(end_date) or max_d
    if start > end:
        start, end = end, start
    start = max(start, min_d)
    end = min(end, max_d)
    return Bounds(start_date=start, end_date=end)


def _symbol_filter(symbols: Sequence[str], *, symbol_expr: str) -> tuple[str, list[Any]]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        x = str(s or "").upper().strip()
        if not x or x in seen:
            continue
        seen.add(x)
        cleaned.append(x)
    if not cleaned:
        return "", []
    placeholders = ",".join(["?"] * len(cleaned))
    return f" AND {symbol_expr} IN ({placeholders})", cleaned


def load_base_events(
    *,
    db_path: Path,
    bounds: Bounds,
    symbols: Sequence[str],
) -> pd.DataFrame:
    symbol_sql, symbol_params = _symbol_filter(symbols, symbol_expr="UPPER(u.symbol)")
    query = f"""
    WITH base_15m AS (
      SELECT
        CAST(u.ts AS TIMESTAMP) AS event_ts,
        CAST(u.date AS DATE) AS session_date,
        UPPER(u.symbol) AS symbol,
        CAST(u.close AS DOUBLE) AS underlying_close
      FROM underlying_intraday_data_15m u
      WHERE CAST(u.date AS DATE) BETWEEN ? AND ?
        AND u.close IS NOT NULL
        {symbol_sql}
    )
    SELECT
      b.event_ts,
      b.session_date,
      b.symbol,
      b.underlying_close,
      s.active_side,
      s.alignment_score,
      s.active_side_gap,
      s.source_truth_state,
      s.pair_truth_state,
      s.setup_label,
      a.anchor_15m_effort_result_state_code AS er_15m_raw,
      a.anchor_15m_velocity_state_code AS vel_15m_raw,
      h.sponsor_1h_effort_result_state_code AS er_1h_raw,
      h.sponsor_1h_velocity_state_code AS vel_1h_raw,
      r.regime_4h_effort_result_state_code AS er_4h_raw,
      r.regime_4h_velocity_state_code AS vel_4h_raw,
      d.daily_effort_result_state_code AS er_eod_raw,
      d.daily_velocity_state_code AS vel_eod_raw
    FROM base_15m b
    LEFT JOIN LATERAL (
      SELECT *
      FROM operator_side_score_snapshot s
      WHERE UPPER(s.symbol) = b.symbol
        AND CAST(s.event_ts AS TIMESTAMP) <= b.event_ts
        AND UPPER(COALESCE(s.active_side, '')) IN ('CE','PE')
        AND UPPER(COALESCE(s.source_truth_state, '')) = 'CLEAN'
        AND UPPER(COALESCE(s.pair_truth_state, '')) = 'PAIRED'
      ORDER BY CAST(s.event_ts AS TIMESTAMP) DESC
      LIMIT 1
    ) s ON TRUE
    LEFT JOIN LATERAL (
      SELECT *
      FROM operator_underlying_15m a
      WHERE UPPER(a.symbol) = b.symbol
        AND CAST(a.event_ts AS TIMESTAMP) <= b.event_ts
      ORDER BY CAST(a.event_ts AS TIMESTAMP) DESC
      LIMIT 1
    ) a ON TRUE
    LEFT JOIN LATERAL (
      SELECT *
      FROM operator_underlying_60m h
      WHERE UPPER(h.symbol) = b.symbol
        AND CAST(h.event_ts AS TIMESTAMP) <= b.event_ts
      ORDER BY CAST(h.event_ts AS TIMESTAMP) DESC
      LIMIT 1
    ) h ON TRUE
    LEFT JOIN LATERAL (
      SELECT *
      FROM operator_regime_4h r
      WHERE UPPER(r.symbol) = b.symbol
        AND CAST(r.event_ts AS TIMESTAMP) <= b.event_ts
      ORDER BY CAST(r.event_ts AS TIMESTAMP) DESC
      LIMIT 1
    ) r ON TRUE
    LEFT JOIN operator_structure_daily d
      ON UPPER(d.symbol) = b.symbol
     AND CAST(d.session_date AS DATE) = b.session_date
    WHERE s.event_ts IS NOT NULL
    ORDER BY b.symbol, b.event_ts
    """
    params: list[Any] = [bounds.start_date, bounds.end_date, *symbol_params]
    with duckdb.connect(str(db_path), read_only=True) as con:
        frame = con.execute(query, params).fetchdf()
    if frame.empty:
        return frame
    frame["event_ts"] = pd.to_datetime(frame["event_ts"])
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    frame["active_side"] = frame["active_side"].astype(str).str.upper()
    for c in [
        "er_15m_raw",
        "vel_15m_raw",
        "er_1h_raw",
        "vel_1h_raw",
        "er_4h_raw",
        "vel_4h_raw",
        "er_eod_raw",
        "vel_eod_raw",
    ]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce").fillna(0.0)
    return frame


def load_options_1m(
    *,
    db_path: Path,
    bounds: Bounds,
    symbols: Sequence[str],
) -> pd.DataFrame:
    symbol_sql, symbol_params = _symbol_filter(symbols, symbol_expr="UPPER(symbol)")
    rank_expr = futreg._source_rank_expr("source")
    query = f"""
    WITH ranked AS (
      SELECT
        CAST(ts AS TIMESTAMP) AS ts,
        CAST(date AS DATE) AS date,
        UPPER(symbol) AS symbol,
        UPPER(option_type) AS option_type,
        CAST(strike AS DOUBLE) AS strike,
        CAST(expiry_date AS DATE) AS expiry_date,
        CAST(open AS DOUBLE) AS open,
        CAST(high AS DOUBLE) AS high,
        CAST(low AS DOUBLE) AS low,
        CAST(close AS DOUBLE) AS close,
        CAST(vol AS DOUBLE) AS vol,
        CAST(oi AS DOUBLE) AS oi,
        CAST(underlying_price AS DOUBLE) AS underlying_price,
        source,
        {rank_expr} AS src_rank
      FROM intraday_options_data
      WHERE CAST(date AS DATE) BETWEEN ? AND ?
        AND option_type IN ('CE','PE')
        AND strike IS NOT NULL
        AND expiry_date IS NOT NULL
        AND close IS NOT NULL
        AND close > 0
        AND high IS NOT NULL
        AND low IS NOT NULL
        AND underlying_price IS NOT NULL
        AND underlying_price > 0
        {symbol_sql}
    ),
    dedup AS (
      SELECT *
      FROM (
        SELECT *,
               ROW_NUMBER() OVER (
                 PARTITION BY ts, symbol, option_type, expiry_date, strike
                 ORDER BY src_rank ASC, source ASC
               ) AS rn
        FROM ranked
      )
      WHERE rn = 1
    )
    SELECT *
    FROM dedup
    ORDER BY symbol, ts, option_type, expiry_date, strike
    """
    params: list[Any] = [bounds.start_date, bounds.end_date, *symbol_params]
    with duckdb.connect(str(db_path), read_only=True) as con:
        df = con.execute(query, params).fetchdf()
    if df.empty:
        return df
    df["ts"] = pd.to_datetime(df["ts"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    df["expiry_date"] = pd.to_datetime(df["expiry_date"]).dt.date
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df = df.loc[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 29)].copy().reset_index(drop=True)
    return df


def _first_touch_horizon(
    path: pd.DataFrame,
    *,
    entry_ts: pd.Timestamp,
    entry_px: float,
    mult: float,
    horizon_min: Optional[int],
) -> tuple[bool, Optional[float], Optional[pd.Timestamp]]:
    if path.empty or entry_px <= 0:
        return False, None, None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if horizon_min is not None:
        end_ts = entry_ts + timedelta(minutes=int(horizon_min))
        p = p.loc[p["ts"] <= end_ts].copy()
    if p.empty:
        return False, None, None
    hit = p.loc[p["high"] >= float(entry_px) * float(mult)]
    if hit.empty:
        return False, None, None
    t = pd.Timestamp(hit.iloc[0]["ts"])
    mins = float((t - entry_ts).total_seconds() / 60.0)
    return True, mins, t


def _mae_before_horizon(
    path: pd.DataFrame,
    *,
    entry_ts: pd.Timestamp,
    entry_px: float,
    until_ts: Optional[pd.Timestamp],
    horizon_min: Optional[int],
) -> Optional[float]:
    if path.empty or entry_px <= 0:
        return None
    p = path.loc[path["ts"] >= entry_ts].sort_values("ts").copy()
    if horizon_min is not None:
        end_ts = entry_ts + timedelta(minutes=int(horizon_min))
        p = p.loc[p["ts"] <= end_ts].copy()
    if until_ts is not None:
        p = p.loc[p["ts"] <= until_ts].copy()
    if p.empty:
        return None
    min_low = float(pd.to_numeric(p["low"], errors="coerce").min())
    if not np.isfinite(min_low):
        return None
    return ((min_low / float(entry_px)) - 1.0) * 100.0


def build_outcomes(events: pd.DataFrame, options: pd.DataFrame) -> pd.DataFrame:
    if events.empty or options.empty:
        return pd.DataFrame()

    side_day_groups: Dict[Tuple[str, date, str], pd.DataFrame] = {}
    contract_paths: Dict[Tuple[str, date, str, date, float], pd.DataFrame] = {}
    for (sym, d, side), grp in options.groupby(["symbol", "date", "option_type"], sort=False):
        side_day_groups[(str(sym), d, str(side))] = grp.sort_values("ts").reset_index(drop=True)
    for (sym, d, side, exp, strike), grp in options.groupby(
        ["symbol", "date", "option_type", "expiry_date", "strike"], sort=False
    ):
        contract_paths[(str(sym), d, str(side), exp, float(strike))] = grp.sort_values("ts").reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    for _, r in events.iterrows():
        sym = str(r["symbol"])
        d = r["session_date"]
        side = str(r["active_side"]).upper()
        event_ts = pd.Timestamp(r["event_ts"])
        ul_px = float(r["underlying_close"])
        side_pool = side_day_groups.get((sym, d, side))
        if side_pool is None or side_pool.empty:
            continue

        valid = side_pool.loc[side_pool["expiry_date"] >= d].copy()
        if valid.empty:
            continue
        front_expiry = sorted(valid["expiry_date"].dropna().unique().tolist())[0]
        front = valid.loc[valid["expiry_date"] == front_expiry].copy()
        if front.empty:
            continue

        filtered = front.loc[
            (front["ts"] >= event_ts - timedelta(minutes=2))
            & (front["ts"] <= event_ts + timedelta(minutes=2))
            & (pd.to_numeric(front["close"], errors="coerce").between(3.0, 250.0))
            & (pd.to_numeric(front["vol"], errors="coerce").fillna(0.0) >= 30.0)
        ].copy()
        if filtered.empty:
            filtered = front
        opt_row = futreg._nearest_atm_row(
            filtered,
            event_ts=event_ts,
            fut_px=ul_px,
            event_day=d,
            max_gap_min=3,
        )
        if opt_row is None:
            continue

        strike = float(opt_row["strike"])
        contract_key = (sym, d, side, opt_row["expiry_date"], strike)
        path = contract_paths.get(contract_key)
        if path is None or path.empty:
            continue

        entry_px = float(opt_row["close"]) if float(opt_row["close"]) > 0 else float(opt_row["open"])
        if entry_px <= 0:
            continue

        row = r.to_dict()
        row["entry_ts"] = pd.Timestamp(opt_row["ts"])
        row["entry_px"] = entry_px
        row["entry_strike"] = strike
        row["entry_expiry"] = opt_row["expiry_date"]
        row["entry_source"] = str(opt_row.get("source") or "")

        for horizon_name, horizon_min in (("fast", FAST_HORIZON_MIN), ("hold", None)):
            for mult in TARGET_MULTS:
                tag = str(mult).replace(".", "p")
                hit, mins, hit_ts = _first_touch_horizon(
                    path,
                    entry_ts=row["entry_ts"],
                    entry_px=entry_px,
                    mult=mult,
                    horizon_min=horizon_min,
                )
                row[f"hit_{tag}x_{horizon_name}"] = int(hit)
                row[f"minutes_to_{tag}x_{horizon_name}"] = mins
                if mult == 1.5:
                    row[f"mae_before_1p5x_pct_{horizon_name}"] = _mae_before_horizon(
                        path,
                        entry_ts=row["entry_ts"],
                        entry_px=entry_px,
                        until_ts=hit_ts,
                        horizon_min=horizon_min,
                    )

        rows.append(row)

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["event_ts"] = pd.to_datetime(out["event_ts"])
    out["entry_ts"] = pd.to_datetime(out["entry_ts"])
    out["session_date"] = pd.to_datetime(out["session_date"]).dt.date
    return out.sort_values(["symbol", "event_ts"]).reset_index(drop=True)


def enrich_stack_scores(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    side_sign = np.where(out["active_side"].astype(str).str.upper() == "CE", 1.0, -1.0)
    out["side_sign"] = side_sign

    out["er_15m"] = side_sign * pd.to_numeric(out["er_15m_raw"], errors="coerce").fillna(0.0)
    out["er_1h"] = side_sign * pd.to_numeric(out["er_1h_raw"], errors="coerce").fillna(0.0)
    out["er_4h"] = side_sign * pd.to_numeric(out["er_4h_raw"], errors="coerce").fillna(0.0)
    out["er_eod"] = side_sign * pd.to_numeric(out["er_eod_raw"], errors="coerce").fillna(0.0)

    out["vel_15m"] = side_sign * pd.to_numeric(out["vel_15m_raw"], errors="coerce").fillna(0.0)
    out["vel_1h"] = side_sign * pd.to_numeric(out["vel_1h_raw"], errors="coerce").fillna(0.0)
    out["vel_4h"] = side_sign * pd.to_numeric(out["vel_4h_raw"], errors="coerce").fillna(0.0)
    out["vel_eod"] = side_sign * pd.to_numeric(out["vel_eod_raw"], errors="coerce").fillna(0.0)

    out["er_stack"] = (
        ER_WEIGHTS["er_4h"] * out["er_4h"]
        + ER_WEIGHTS["er_1h"] * out["er_1h"]
        + ER_WEIGHTS["er_15m"] * out["er_15m"]
        + ER_WEIGHTS["er_eod"] * out["er_eod"]
    )
    out["vel_stack"] = (
        VEL_WEIGHTS["vel_4h"] * out["vel_4h"]
        + VEL_WEIGHTS["vel_1h"] * out["vel_1h"]
        + VEL_WEIGHTS["vel_15m"] * out["vel_15m"]
        + VEL_WEIGHTS["vel_eod"] * out["vel_eod"]
    )
    out["er_positive_count"] = (out[["er_15m", "er_1h", "er_4h", "er_eod"]] > 0).sum(axis=1)
    out["vel_positive_count"] = (out[["vel_15m", "vel_1h", "vel_4h", "vel_eod"]] > 0).sum(axis=1)
    out["tf_alignment_count"] = np.minimum(out["er_positive_count"], out["vel_positive_count"])

    out["er_bucket"] = pd.cut(
        out["er_stack"],
        bins=[-10, -0.75, -0.25, 0.25, 0.75, 10],
        labels=["strong_neg", "mild_neg", "neutral", "mild_pos", "strong_pos"],
        include_lowest=True,
    ).astype(str)
    out["vel_bucket"] = pd.cut(
        out["vel_stack"],
        bins=[-10, -0.75, -0.25, 0.25, 0.75, 10],
        labels=["strong_neg", "mild_neg", "neutral", "mild_pos", "strong_pos"],
        include_lowest=True,
    ).astype(str)
    return out


def _summary_for_subset(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"samples": 0}
    out: Dict[str, Any] = {"samples": int(len(df))}
    for horizon in ("fast", "hold"):
        block: Dict[str, Any] = {}
        for mult in TARGET_MULTS:
            tag = str(mult).replace(".", "p")
            block[f"hit_rate_{tag}x"] = _safe_mean(pd.to_numeric(df[f"hit_{tag}x_{horizon}"], errors="coerce"))
        block["median_minutes_to_1p5x"] = _safe_median(
            pd.to_numeric(
                df.loc[pd.to_numeric(df[f"hit_1p5x_{horizon}"], errors="coerce") == 1, f"minutes_to_1p5x_{horizon}"],
                errors="coerce",
            )
        )
        block["mae_before_1p5x_median_pct"] = _safe_median(
            pd.to_numeric(df[f"mae_before_1p5x_pct_{horizon}"], errors="coerce")
        )
        out[horizon] = _jsonify(block)
    return _jsonify(out)


def _top_combos(df: pd.DataFrame, *, min_samples: int = 20) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if df.empty:
        return rows
    grouped = df.groupby(["er_bucket", "vel_bucket", "tf_alignment_count"], sort=False)
    for (er_b, vel_b, align), g in grouped:
        if len(g) < min_samples:
            continue
        hold_15 = _safe_mean(pd.to_numeric(g["hit_1p5x_hold"], errors="coerce")) or 0.0
        hold_20 = _safe_mean(pd.to_numeric(g["hit_2p0x_hold"], errors="coerce")) or 0.0
        fast_15 = _safe_mean(pd.to_numeric(g["hit_1p5x_fast"], errors="coerce")) or 0.0
        med_min = _safe_median(
            pd.to_numeric(
                g.loc[pd.to_numeric(g["hit_1p5x_hold"], errors="coerce") == 1, "minutes_to_1p5x_hold"],
                errors="coerce",
            )
        )
        rows.append(
            {
                "er_bucket": str(er_b),
                "vel_bucket": str(vel_b),
                "alignment_count": int(align),
                "samples": int(len(g)),
                "hold_hit_1p5x": hold_15,
                "hold_hit_2p0x": hold_20,
                "fast_hit_1p5x": fast_15,
                "median_minutes_to_1p5x_hold": med_min,
            }
        )
    rows = sorted(
        rows,
        key=lambda r: (
            float(r.get("hold_hit_1p5x") or 0.0),
            float(r.get("hold_hit_2p0x") or 0.0),
            -float(r.get("median_minutes_to_1p5x_hold") or 10**9),
            int(r.get("samples") or 0),
        ),
        reverse=True,
    )
    return _jsonify(rows[:12])


def _target_timing_policy(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {"error": "empty"}
    strong = df.loc[
        (df["er_stack"] >= 0.75)
        & (df["vel_stack"] >= 0.50)
        & (df["tf_alignment_count"] >= 3)
    ].copy()
    medium = df.loc[
        (df["er_stack"] >= 0.25)
        & (df["vel_stack"] >= 0.10)
        & (df["tf_alignment_count"] >= 2)
        & ~df.index.isin(strong.index)
    ].copy()
    weak = df.loc[~df.index.isin(strong.index) & ~df.index.isin(medium.index)].copy()

    out = {
        "strong_trend_bucket": _summary_for_subset(strong),
        "medium_trend_bucket": _summary_for_subset(medium),
        "weak_or_mixed_bucket": _summary_for_subset(weak),
    }

    rec: Dict[str, str] = {}
    strong_hold_20 = (((out["strong_trend_bucket"].get("hold") or {}).get("hit_rate_2p0x")) or 0.0)
    strong_fast_15 = (((out["strong_trend_bucket"].get("fast") or {}).get("hit_rate_1p5x")) or 0.0)
    if strong_hold_20 >= 0.18:
        rec["strong_trend_bucket"] = "T1=1.5 partial, hold runner for T2=2.0 with trail."
    elif strong_fast_15 >= 0.55:
        rec["strong_trend_bucket"] = "Take T1=1.5 fast, keep small runner only if 1h/4h still aligned."
    else:
        rec["strong_trend_bucket"] = "Default T1=1.5 full or near-full; T2 only with fresh continuation."

    medium_fast_15 = (((out["medium_trend_bucket"].get("fast") or {}).get("hit_rate_1p5x")) or 0.0)
    if medium_fast_15 >= 0.45:
        rec["medium_trend_bucket"] = "Primary target T1=1.5; avoid stubborn hold for 2.0."
    else:
        rec["medium_trend_bucket"] = "Selective entries only; quick management and tighter invalidation."

    rec["weak_or_mixed_bucket"] = "No-chase / no-trade unless liquidity + trigger improve sharply."
    out["target_timing_recommendation"] = rec
    return _jsonify(out)


def run_research(
    *,
    db_path: Path,
    start_date: Optional[str],
    end_date: Optional[str],
    symbols: Sequence[str],
) -> Dict[str, Any]:
    with duckdb.connect(str(db_path), read_only=True) as con:
        bounds = _resolve_bounds(con, start_date, end_date)
    events = load_base_events(db_path=db_path, bounds=bounds, symbols=symbols)
    options = load_options_1m(db_path=db_path, bounds=bounds, symbols=symbols)
    outcomes = build_outcomes(events, options)
    enriched = enrich_stack_scores(outcomes)

    result: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "bounds": {"start_date": str(bounds.start_date), "end_date": str(bounds.end_date)},
        "coverage": {
            "events_from_operator_stack": int(len(events)),
            "events_with_option_outcomes": int(len(enriched)),
            "symbols": sorted(set(str(s) for s in enriched["symbol"].tolist())) if not enriched.empty else [],
            "side_mix": {str(k): int(v) for k, v in enriched["active_side"].value_counts().to_dict().items()} if not enriched.empty else {},
        },
        "overall": _summary_for_subset(enriched),
        "by_side": {
            side: _summary_for_subset(enriched.loc[enriched["active_side"] == side].copy())
            for side in ("CE", "PE")
        } if not enriched.empty else {},
        "top_effort_velocity_combos": _top_combos(enriched, min_samples=20),
        "target_timing_policy": _target_timing_policy(enriched),
    }
    return _jsonify(result)


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Operator Effort-Result Velocity Target Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Bounds: `{(report.get('bounds') or {}).get('start_date')} -> {(report.get('bounds') or {}).get('end_date')}`")
    lines.append(
        f"- Coverage: operator_events=`{((report.get('coverage') or {}).get('events_from_operator_stack'))}`, "
        f"outcome_events=`{((report.get('coverage') or {}).get('events_with_option_outcomes'))}`"
    )
    lines.append("")

    overall = report.get("overall") or {}
    lines.append("## Overall")
    lines.append(f"- Samples: `{overall.get('samples')}`")
    for horizon in ("fast", "hold"):
        h = overall.get(horizon) or {}
        lines.append(
            f"- `{horizon}`: 1.3x=`{h.get('hit_rate_1p3x')}` 1.5x=`{h.get('hit_rate_1p5x')}` "
            f"2.0x=`{h.get('hit_rate_2p0x')}` med_min_1.5=`{h.get('median_minutes_to_1p5x')}` "
            f"mae_1.5=`{h.get('mae_before_1p5x_median_pct')}`"
        )
    lines.append("")

    lines.append("## Side Split")
    by_side = report.get("by_side") or {}
    for side in ("CE", "PE"):
        blk = by_side.get(side) or {}
        lines.append(f"- `{side}` samples=`{blk.get('samples')}`")
        for horizon in ("fast", "hold"):
            h = blk.get(horizon) or {}
            lines.append(
                f"  - `{horizon}` 1.5x=`{h.get('hit_rate_1p5x')}` 2.0x=`{h.get('hit_rate_2p0x')}` "
                f"med_min_1.5=`{h.get('median_minutes_to_1p5x')}`"
            )
    lines.append("")

    lines.append("## Top Effort-Velocity Combos")
    combos = report.get("top_effort_velocity_combos") or []
    if not combos:
        lines.append("- No combo crossed sample threshold.")
    else:
        for r in combos:
            lines.append(
                f"- er=`{r.get('er_bucket')}` vel=`{r.get('vel_bucket')}` align=`{r.get('alignment_count')}` "
                f"n=`{r.get('samples')}` hold_1.5=`{r.get('hold_hit_1p5x')}` hold_2.0=`{r.get('hold_hit_2p0x')}` "
                f"fast_1.5=`{r.get('fast_hit_1p5x')}` med_min_hold_1.5=`{r.get('median_minutes_to_1p5x_hold')}`"
            )
    lines.append("")

    lines.append("## Target Timing Policy")
    policy = report.get("target_timing_policy") or {}
    rec = policy.get("target_timing_recommendation") or {}
    for bucket in ("strong_trend_bucket", "medium_trend_bucket", "weak_or_mixed_bucket"):
        b = policy.get(bucket) or {}
        lines.append(f"- `{bucket}` samples=`{b.get('samples')}`")
        for horizon in ("fast", "hold"):
            h = b.get(horizon) or {}
            lines.append(
                f"  - `{horizon}` 1.5x=`{h.get('hit_rate_1p5x')}` 2.0x=`{h.get('hit_rate_2p0x')}` "
                f"med_min_1.5=`{h.get('median_minutes_to_1p5x')}`"
            )
        lines.append(f"  - Recommendation: `{rec.get(bucket)}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Research effort-result/velocity stack vs target timing on operator frames.")
    ap.add_argument("--db-path", default=str(DB_PATH))
    ap.add_argument("--start-date", default=None, help="YYYY-MM-DD")
    ap.add_argument("--end-date", default=None, help="YYYY-MM-DD")
    ap.add_argument("--symbols", default="", help="Comma separated symbols; default=all")
    args = ap.parse_args()

    db_path = Path(str(args.db_path)).expanduser().resolve()
    symbols = [s.strip().upper() for s in str(args.symbols or "").split(",") if s.strip()]
    report = run_research(
        db_path=db_path,
        start_date=args.start_date,
        end_date=args.end_date,
        symbols=symbols,
    )

    ts = _now_ts()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = LOGS_DIR / f"operator_effort_result_velocity_target_research_{ts}.json"
    md_path = LOGS_DIR / f"operator_effort_result_velocity_target_research_{ts}.md"
    latest_json = LOGS_DIR / "operator_effort_result_velocity_target_research_latest.json"
    latest_md = LOGS_DIR / "operator_effort_result_velocity_target_research_latest.md"

    json_text = json.dumps(report, ensure_ascii=False, indent=2)
    md_text = to_markdown(report)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    latest_json.write_text(json_text, encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(json_text)
    print(f"[saved] {json_path}")
    print(f"[saved] {md_path}")
    print(f"[saved] {latest_json}")
    print(f"[saved] {latest_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
