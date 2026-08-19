from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Sequence

import duckdb
import numpy as np
import pandas as pd


MTF_RVOL_FEATURE_COLUMNS: list[str] = [
    "mtf_confirmed_share",
    "mtf_developing_share",
    "same_time_rvol_15m_norm",
    "volume_clock_15m_norm",
    "effort_15m_signed",
    "result_15m_norm",
    "dir_er_15m_signed",
    "trap_15m_norm",
    "power_15m_signed",
    "same_time_rvol_1h_norm",
    "volume_clock_1h_norm",
    "effort_1h_signed",
    "result_1h_norm",
    "dir_er_1h_signed",
    "trap_1h_norm",
    "power_1h_signed",
    "same_time_rvol_4h_norm",
    "effort_4h_signed",
    "result_4h_norm",
    "dir_er_4h_signed",
    "trap_4h_norm",
    "power_4h_signed",
    "net_power_mtf_signed",
    "net_over_trap_mtf_signed",
    "power_alignment_mtf_norm",
    "power_conflict_flag",
    "high_power_high_trap_flag",
]


def _normalize_symbols(symbols: Sequence[str] | str | None) -> list[str]:
    if symbols is None:
        return []
    raw = symbols.split(",") if isinstance(symbols, str) else list(symbols)
    out: list[str] = []
    seen: set[str] = set()
    for value in raw:
        txt = str(value or "").upper().strip()
        if not txt or txt in seen:
            continue
        seen.add(txt)
        out.append(txt)
    return out


def _safe_clip(value: pd.Series | np.ndarray | float, low: float, high: float) -> pd.Series:
    return pd.Series(np.clip(np.asarray(value, dtype=float), low, high))


def _rolling_prev_median(series: pd.Series, *, window: int = 20, min_periods: int = 3) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=min_periods).median()


def _past_percentile(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    out: list[float] = []
    history: list[float] = []
    for value in vals:
        if pd.isna(value):
            out.append(0.5 if not history else out[-1])
            continue
        if not history:
            out.append(0.5)
        else:
            hist = np.asarray(history, dtype=float)
            out.append(float(np.mean(hist <= float(value))))
        history.append(float(value))
    return pd.Series(out, index=series.index, dtype=float)


def _load_underlying_bars(
    *,
    db_path: str | Path,
    table_name: str,
    start_date: date,
    end_date: date,
    symbols: Sequence[str] | str | None,
) -> pd.DataFrame:
    db = Path(str(db_path)).expanduser().resolve()
    symbol_list = _normalize_symbols(symbols)
    params: list[object] = [start_date, end_date]
    symbol_sql = ""
    if symbol_list:
        placeholders = ",".join(["?"] * len(symbol_list))
        symbol_sql = f" AND UPPER(symbol) IN ({placeholders})"
        params.extend(symbol_list)
    query = f"""
        SELECT
            CAST(ts AS TIMESTAMP) AS ts,
            CAST(date AS DATE) AS date,
            UPPER(symbol) AS symbol,
            CAST(open AS DOUBLE) AS open,
            CAST(high AS DOUBLE) AS high,
            CAST(low AS DOUBLE) AS low,
            CAST(close AS DOUBLE) AS close,
            CAST(COALESCE(vol, 0.0) AS DOUBLE) AS vol
        FROM {table_name}
        WHERE CAST(date AS DATE) BETWEEN ? AND ?
          {symbol_sql}
        ORDER BY symbol, ts
    """
    with duckdb.connect(str(db), read_only=True) as conn:
        return conn.execute(query, params).fetchdf()


def _build_4h_from_15m(df_15m: pd.DataFrame) -> pd.DataFrame:
    if df_15m.empty:
        return pd.DataFrame(columns=["ts", "date", "symbol", "open", "high", "low", "close", "vol"])
    work = df_15m.copy()
    work["ts"] = pd.to_datetime(work["ts"], errors="coerce")
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.date
    session_open = pd.to_datetime(work["date"].astype(str) + " 09:15:00", errors="coerce")
    mins_from_open = ((work["ts"] - session_open).dt.total_seconds() / 60.0).clip(lower=0.0)
    bucket_idx = (mins_from_open // 240.0).astype(int)
    work["bucket_ts"] = session_open + pd.to_timedelta(bucket_idx * 240, unit="m")
    out = (
        work.sort_values(["symbol", "ts"])
        .groupby(["symbol", "date", "bucket_ts"], as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            vol=("vol", "sum"),
        )
        .rename(columns={"bucket_ts": "ts"})
    )
    return out[["ts", "date", "symbol", "open", "high", "low", "close", "vol"]]


def _compute_timeframe_mechanics(bars: pd.DataFrame, *, prefix: str, include_volume_clock: bool) -> pd.DataFrame:
    out_cols = ["symbol", "event_ts"]
    if bars.empty:
        extra = [
            f"same_time_rvol_{prefix}_norm",
            f"effort_{prefix}_signed",
            f"result_{prefix}_norm",
            f"dir_er_{prefix}_signed",
            f"trap_{prefix}_norm",
            f"power_{prefix}_signed",
        ]
        if include_volume_clock:
            extra.insert(1, f"volume_clock_{prefix}_norm")
        return pd.DataFrame(columns=out_cols + extra)

    work = bars.copy()
    work["event_ts"] = pd.to_datetime(work["ts"], errors="coerce")
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.date
    work["symbol"] = work["symbol"].astype(str).str.upper().str.strip()
    work = work.sort_values(["symbol", "event_ts"]).reset_index(drop=True)

    prev_close = work.groupby("symbol")["close"].shift(1)
    true_range = pd.concat(
        [
            (work["high"] - work["low"]).abs(),
            (work["high"] - prev_close).abs(),
            (work["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = (
        true_range.groupby(work["symbol"])
        .transform(lambda s: s.shift(1).rolling(window=14, min_periods=3).mean())
        .fillna((work["high"] - work["low"]).abs().rolling(window=5, min_periods=1).mean())
        .replace(0.0, np.nan)
        .fillna(1e-6)
    )

    minute_key = work["event_ts"].dt.strftime("%H:%M")
    same_time_med = (
        work.groupby(["symbol", minute_key])["vol"]
        .transform(lambda s: _rolling_prev_median(s, window=20, min_periods=3))
    )
    symbol_med = work.groupby("symbol")["vol"].transform(lambda s: _rolling_prev_median(s, window=20, min_periods=3))
    ref_vol = same_time_med.fillna(symbol_med).replace(0.0, np.nan)
    if ref_vol.isna().all():
        fallback = float(pd.to_numeric(work["vol"], errors="coerce").median() or 1.0)
        ref_vol = ref_vol.fillna(fallback)
    else:
        ref_vol = ref_vol.fillna(ref_vol.dropna().median())
    raw_rvol = (pd.to_numeric(work["vol"], errors="coerce").fillna(0.0) / ref_vol).replace([np.inf, -np.inf], np.nan).fillna(1.0)

    work["session_bucket_idx"] = work.groupby(["symbol", "date"]).cumcount() + 1
    work["session_cum_vol"] = work.groupby(["symbol", "date"])["vol"].cumsum()
    volume_clock_norm = None
    if include_volume_clock:
        volume_clock_norm = (
            work.sort_values(["symbol", "session_bucket_idx", "date", "event_ts"])
            .groupby(["symbol", "session_bucket_idx"])["session_cum_vol"]
            .transform(_past_percentile)
        ).fillna(0.5)

    rng = (work["high"] - work["low"]).abs().clip(lower=1e-6)
    body = work["close"] - work["open"]
    raw_effort = raw_rvol * (body / rng)
    raw_result = (body.abs() / atr).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    effort_signed = np.clip(raw_effort / 3.0, -1.0, 1.0)
    result_norm = np.clip(raw_result / 1.2, 0.0, 1.0)
    dir_er_raw = np.sign(raw_effort) * (raw_result / np.maximum(np.abs(raw_effort), 0.05))
    dir_er_signed = np.clip(dir_er_raw / 2.0, -1.0, 1.0)

    close_loc = ((work["close"] - work["low"]) / rng).fillna(0.5)
    accept_hi = work.groupby("symbol")["high"].transform(lambda s: s.shift(1).rolling(window=5, min_periods=2).max())
    accept_lo = work.groupby("symbol")["low"].transform(lambda s: s.shift(1).rolling(window=5, min_periods=2).min())
    accept_up = ((work["close"] > accept_hi) & accept_hi.notna()).astype(float)
    accept_dn = ((work["close"] < accept_lo) & accept_lo.notna()).astype(float)
    accept_up_mem = accept_up.groupby(work["symbol"]).transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    accept_dn_mem = accept_dn.groupby(work["symbol"]).transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    failed_up = ((work["high"] > accept_hi) & (work["close"] <= accept_hi) & accept_hi.notna()).astype(float)
    failed_dn = ((work["low"] < accept_lo) & (work["close"] >= accept_lo) & accept_lo.notna()).astype(float)

    range_high = work.groupby("symbol")["high"].transform(lambda s: s.rolling(window=20, min_periods=3).max())
    range_low = work.groupby("symbol")["low"].transform(lambda s: s.rolling(window=20, min_periods=3).min())
    retest_tol = atr * 0.15
    retest_sup = (
        (work["low"] <= (range_low + retest_tol))
        & (work["close"] > range_low)
        & (raw_effort > 0.0)
        & (close_loc >= 0.55)
        & range_low.notna()
    ).astype(float)
    retest_res = (
        (work["high"] >= (range_high - retest_tol))
        & (work["close"] < range_high)
        & (raw_effort < 0.0)
        & (close_loc <= 0.45)
        & range_high.notna()
    ).astype(float)

    absorb_up_qty = np.where(
        (np.abs(raw_effort) > 0.12) & (raw_result < 0.20) & (close_loc > 0.60),
        np.abs(raw_effort) * np.maximum(raw_rvol, 0.0) * np.clip(1.0 - (raw_result / 0.20), 0.0, 1.0),
        0.0,
    )
    absorb_dn_qty = np.where(
        (np.abs(raw_effort) > 0.12) & (raw_result < 0.20) & (close_loc < 0.40),
        np.abs(raw_effort) * np.maximum(raw_rvol, 0.0) * np.clip(1.0 - (raw_result / 0.20), 0.0, 1.0),
        0.0,
    )

    bull_score = (
        0.28 * np.maximum(effort_signed, 0.0)
        + 0.24 * np.maximum(dir_er_signed, 0.0)
        + 0.14 * close_loc
        + 0.10 * np.clip(raw_rvol / 3.0, 0.0, 1.0)
        + 0.10 * accept_up_mem
        + 0.06 * retest_sup
        + 0.08 * np.clip(absorb_up_qty / 2.5, 0.0, 1.0)
        - 0.12 * failed_up
    )
    bear_score = (
        0.28 * np.maximum(-effort_signed, 0.0)
        + 0.24 * np.maximum(-dir_er_signed, 0.0)
        + 0.14 * (1.0 - close_loc)
        + 0.10 * np.clip(raw_rvol / 3.0, 0.0, 1.0)
        + 0.10 * accept_dn_mem
        + 0.06 * retest_res
        + 0.08 * np.clip(absorb_dn_qty / 2.5, 0.0, 1.0)
        - 0.12 * failed_dn
    )
    power_signed = np.clip(bull_score - bear_score, -1.0, 1.0)
    trap_norm = np.clip(
        0.38 * np.maximum(failed_up, failed_dn)
        + 0.16 * (1.0 - np.maximum(accept_up_mem, accept_dn_mem))
        + 0.10 * np.clip(np.maximum(absorb_up_qty, absorb_dn_qty) / 2.5, 0.0, 1.0)
        + 0.08 * np.clip(raw_rvol / 3.0, 0.0, 1.0)
        + 0.12 * (raw_result < 0.20).astype(float)
        + 0.06 * ((raw_result >= 0.20) & (raw_result < 0.35)).astype(float),
        0.0,
        1.0,
    )

    out = pd.DataFrame(
        {
            "symbol": work["symbol"],
            "event_ts": work["event_ts"],
            f"same_time_rvol_{prefix}_norm": np.clip(raw_rvol / 3.0, 0.0, 1.0),
            f"effort_{prefix}_signed": effort_signed,
            f"result_{prefix}_norm": result_norm,
            f"dir_er_{prefix}_signed": dir_er_signed,
            f"trap_{prefix}_norm": trap_norm,
            f"power_{prefix}_signed": power_signed,
        }
    )
    if include_volume_clock:
        out.insert(3, f"volume_clock_{prefix}_norm", np.asarray(volume_clock_norm, dtype=float))
    return out


def _merge_timeframe_features(base: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    if base.empty:
        return base
    if features.empty:
        return base
    left = base.copy()
    right = features.copy()
    left["event_ts"] = pd.to_datetime(left["event_ts"], errors="coerce").astype("datetime64[ns]")
    right["event_ts"] = pd.to_datetime(right["event_ts"], errors="coerce").astype("datetime64[ns]")
    merged_parts: list[pd.DataFrame] = []
    right_only_cols = [col for col in right.columns if col not in {"symbol", "event_ts"}]
    for symbol, left_group in left.groupby("symbol", sort=False):
        left_sorted = left_group.sort_values("event_ts").reset_index(drop=True)
        right_group = right.loc[right["symbol"] == symbol]
        if right_group.empty:
            for col in right_only_cols:
                if col not in left_sorted.columns:
                    left_sorted[col] = np.nan
            merged_parts.append(left_sorted)
            continue
        right_sorted = right_group.sort_values("event_ts").reset_index(drop=True)
        merged = pd.merge_asof(
            left_sorted,
            right_sorted,
            on="event_ts",
            direction="backward",
            allow_exact_matches=True,
            suffixes=("", "_tf"),
        )
        if "symbol_tf" in merged.columns:
            merged = merged.drop(columns=["symbol_tf"])
        merged_parts.append(merged)
    return pd.concat(merged_parts, ignore_index=True)


def _with_default_mtf_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    defaults = {
        "mtf_confirmed_share": 1.0,
        "mtf_developing_share": 0.0,
        "power_conflict_flag": 0.0,
        "high_power_high_trap_flag": 0.0,
    }
    for col in MTF_RVOL_FEATURE_COLUMNS:
        if col in out.columns:
            continue
        default = defaults.get(col, 0.5 if col.endswith("_norm") else 0.0)
        out[col] = float(default)
    return out


def attach_mtf_rvol_mechanics(
    frame: pd.DataFrame,
    *,
    db_path: str | Path,
    symbols: Sequence[str] | str | None = None,
    lookback_days: int = 45,
) -> pd.DataFrame:
    if frame.empty or "event_ts" not in frame.columns or "symbol" not in frame.columns:
        return _with_default_mtf_columns(frame)

    out = frame.copy()
    out["event_ts"] = pd.to_datetime(out["event_ts"], errors="coerce")
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    event_dates = pd.to_datetime(out["session_date"], errors="coerce").dt.date if "session_date" in out.columns else out["event_ts"].dt.date
    valid_dates = [d for d in event_dates.dropna().tolist()]
    if not valid_dates:
        return _with_default_mtf_columns(out)

    start_date = min(valid_dates) - timedelta(days=max(1, int(lookback_days)))
    end_date = max(valid_dates)
    symbol_list = sorted(set(_normalize_symbols(symbols)) | set(out["symbol"].dropna().unique().tolist()))

    try:
        bars_15m = _load_underlying_bars(
            db_path=db_path,
            table_name="underlying_intraday_data_15m",
            start_date=start_date,
            end_date=end_date,
            symbols=symbol_list,
        )
        bars_1h = _load_underlying_bars(
            db_path=db_path,
            table_name="underlying_intraday_data_60m",
            start_date=start_date,
            end_date=end_date,
            symbols=symbol_list,
        )
    except Exception:
        return _with_default_mtf_columns(out)

    bars_4h = _build_4h_from_15m(bars_15m)
    feat_15m = _compute_timeframe_mechanics(bars_15m, prefix="15m", include_volume_clock=True)
    feat_1h = _compute_timeframe_mechanics(bars_1h, prefix="1h", include_volume_clock=True)
    feat_4h = _compute_timeframe_mechanics(bars_4h, prefix="4h", include_volume_clock=False)

    work = out.sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    work = _merge_timeframe_features(work, feat_15m)
    work = _merge_timeframe_features(work, feat_1h)
    work = _merge_timeframe_features(work, feat_4h)

    partial_cols = [
        "regime_4h_is_partial",
        "sponsor_1h_is_partial",
        "anchor_15m_is_partial",
        "trigger_1m_is_partial",
    ]
    available_partial = [col for col in partial_cols if col in work.columns]
    if available_partial:
        partial_frame = work[available_partial].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(0.0, 1.0)
        work["mtf_developing_share"] = partial_frame.mean(axis=1)
        work["mtf_confirmed_share"] = 1.0 - work["mtf_developing_share"]
    else:
        work["mtf_confirmed_share"] = 1.0
        work["mtf_developing_share"] = 0.0

    power_cols = ["power_15m_signed", "power_1h_signed", "power_4h_signed"]
    trap_cols = ["trap_15m_norm", "trap_1h_norm", "trap_4h_norm"]
    for col in power_cols:
        if col not in work.columns:
            work[col] = 0.0
    for col in trap_cols:
        if col not in work.columns:
            work[col] = 0.5

    work["net_power_mtf_signed"] = np.clip(
        0.50 * pd.to_numeric(work["power_15m_signed"], errors="coerce").fillna(0.0)
        + 0.30 * pd.to_numeric(work["power_1h_signed"], errors="coerce").fillna(0.0)
        + 0.20 * pd.to_numeric(work["power_4h_signed"], errors="coerce").fillna(0.0),
        -1.0,
        1.0,
    )
    trap_stack = pd.concat([pd.to_numeric(work[col], errors="coerce").fillna(0.5) for col in trap_cols], axis=1)
    trap_combo = trap_stack.max(axis=1).clip(lower=0.15)
    work["net_over_trap_mtf_signed"] = np.clip(work["net_power_mtf_signed"] / trap_combo, -1.0, 1.0)

    signs = np.sign(pd.concat([pd.to_numeric(work[col], errors="coerce").fillna(0.0) for col in power_cols], axis=1))
    sign_mag = signs.abs().sum(axis=1).replace(0.0, np.nan)
    dominant = signs.sum(axis=1).abs()
    work["power_alignment_mtf_norm"] = ((dominant / sign_mag).fillna(0.5)).clip(0.0, 1.0)
    work["power_conflict_flag"] = (
        (
            (pd.to_numeric(work["power_15m_signed"], errors="coerce").fillna(0.0) * pd.to_numeric(work["power_1h_signed"], errors="coerce").fillna(0.0))
            < -0.05
        )
        | (
            (pd.to_numeric(work["power_15m_signed"], errors="coerce").fillna(0.0) * pd.to_numeric(work["power_4h_signed"], errors="coerce").fillna(0.0))
            < -0.05
        )
    ).astype(float)
    work["high_power_high_trap_flag"] = (
        (work["net_power_mtf_signed"].abs() >= 0.55) & (trap_combo >= 0.55)
    ).astype(float)

    return _with_default_mtf_columns(work)
