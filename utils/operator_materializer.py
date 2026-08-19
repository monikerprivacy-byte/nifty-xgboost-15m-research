from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Sequence

import duckdb
import numpy as np
import pandas as pd

from settings import DB_PATH, INDEX_SYMBOLS
from utils.operator_contract import (
    DEFAULT_SIDE_SCORE_WEIGHTS,
    GATE_ALLOW,
    GATE_BLOCK,
    clamp,
    choose_active_side,
    score_band,
    state_code_to_side_score,
    state_strength_score,
)


SCHEMA_VERSION = "operator_v1"
TABLE_DDLS: dict[str, str] = {
    "operator_structure_daily": """
        CREATE TABLE IF NOT EXISTS operator_structure_daily (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            daily_structure_state_code INTEGER,
            daily_accept_reject_state_code INTEGER,
            daily_liquidity_state_code INTEGER,
            daily_effort_result_state_code INTEGER,
            daily_velocity_state_code INTEGER,
            daily_volatility_norm_state_code INTEGER,
            major_accept_low DOUBLE,
            major_accept_high DOUBLE,
            major_liquidity_above DOUBLE,
            major_liquidity_below DOUBLE,
            daily_bias_score_ce DOUBLE,
            daily_bias_score_pe DOUBLE,
            PRIMARY KEY (symbol, session_date)
        )
    """,
    "operator_regime_4h": """
        CREATE TABLE IF NOT EXISTS operator_regime_4h (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            regime_4h_structure_state_code INTEGER,
            regime_4h_accept_reject_state_code INTEGER,
            regime_4h_liquidity_state_code INTEGER,
            regime_4h_effort_result_state_code INTEGER,
            regime_4h_velocity_state_code INTEGER,
            regime_4h_volatility_norm_state_code INTEGER,
            regime_4h_bias_score_ce DOUBLE,
            regime_4h_bias_score_pe DOUBLE,
            regime_4h_strength_score DOUBLE,
            regime_4h_freshness_class VARCHAR,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
    "operator_underlying_60m": """
        CREATE TABLE IF NOT EXISTS operator_underlying_60m (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            sponsor_1h_structure_state_code INTEGER,
            sponsor_1h_accept_reject_state_code INTEGER,
            sponsor_1h_liquidity_state_code INTEGER,
            sponsor_1h_effort_result_state_code INTEGER,
            sponsor_1h_velocity_state_code INTEGER,
            sponsor_1h_volatility_norm_state_code INTEGER,
            sponsor_1h_score_ce DOUBLE,
            sponsor_1h_score_pe DOUBLE,
            sponsor_1h_strength_score DOUBLE,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
    "operator_underlying_15m": """
        CREATE TABLE IF NOT EXISTS operator_underlying_15m (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            anchor_15m_structure_state_code INTEGER,
            anchor_15m_accept_reject_state_code INTEGER,
            anchor_15m_liquidity_state_code INTEGER,
            anchor_15m_effort_result_state_code INTEGER,
            anchor_15m_velocity_state_code INTEGER,
            anchor_15m_volatility_norm_state_code INTEGER,
            anchor_15m_score_ce DOUBLE,
            anchor_15m_score_pe DOUBLE,
            anchor_15m_setup_label VARCHAR,
            accept_zone_low DOUBLE,
            accept_zone_high DOUBLE,
            break_level DOUBLE,
            pullback_ref DOUBLE,
            nearest_liquidity_above DOUBLE,
            nearest_liquidity_below DOUBLE,
            next_liquidity_above DOUBLE,
            next_liquidity_below DOUBLE,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
    "operator_trigger_1m": """
        CREATE TABLE IF NOT EXISTS operator_trigger_1m (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            trigger_1m_flow_state_code INTEGER,
            trigger_1m_velocity_state_code INTEGER,
            trigger_1m_absorption_state_code INTEGER,
            trigger_1m_vacuum_state_code INTEGER,
            trigger_1m_effort_result_state_code INTEGER,
            trigger_1m_score_ce DOUBLE,
            trigger_1m_score_pe DOUBLE,
            trigger_1m_setup_ok BOOLEAN,
            trigger_1m_trigger_label VARCHAR,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
    "operator_liquidity_snapshot": """
        CREATE TABLE IF NOT EXISTS operator_liquidity_snapshot (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            tick_signed_volume_score DOUBLE,
            bvc_signed_flow_score DOUBLE,
            delta_weighted_option_flow_score DOUBLE,
            depth_pressure_score DOUBLE,
            absorption_score DOUBLE,
            vacuum_score DOUBLE,
            effort_result_score DOUBLE,
            flow_now_score DOUBLE,
            flow_accel_score DOUBLE,
            flow_persistence_score DOUBLE,
            flow_exhaustion_score DOUBLE,
            flow_toxicity_score DOUBLE,
            liquidity_score_ce DOUBLE,
            liquidity_score_pe DOUBLE,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
    "operator_contract_quality": """
        CREATE TABLE IF NOT EXISTS operator_contract_quality (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            contract_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            side VARCHAR NOT NULL,
            contract_symbol VARCHAR,
            strike DOUBLE,
            expiry DATE,
            dte_days DOUBLE,
            moneyness_bucket VARCHAR,
            mid_price DOUBLE,
            spread_pct DOUBLE,
            bid_size DOUBLE,
            ask_size DOUBLE,
            volume DOUBLE,
            oi DOUBLE,
            iv_state VARCHAR,
            slippage_budget_pct DOUBLE,
            contract_quality_score DOUBLE,
            contract_quality_band VARCHAR,
            PRIMARY KEY (symbol, side, contract_ts)
        )
    """,
    "operator_side_score_snapshot": """
        CREATE TABLE IF NOT EXISTS operator_side_score_snapshot (
            schema_version VARCHAR NOT NULL,
            session_date DATE NOT NULL,
            symbol VARCHAR NOT NULL,
            event_ts TIMESTAMP NOT NULL,
            publish_ts TIMESTAMP NOT NULL,
            timeframe VARCHAR NOT NULL,
            source_truth_state VARCHAR NOT NULL,
            pair_truth_state VARCHAR NOT NULL,
            freshness_sec DOUBLE,
            freshness_class VARCHAR NOT NULL,
            data_completeness_pct DOUBLE,
            is_partial BOOLEAN,
            notes VARCHAR,
            alignment_score DOUBLE,
            active_side VARCHAR,
            active_side_gap DOUBLE,
            ce_trade_score_raw DOUBLE,
            pe_trade_score_raw DOUBLE,
            ce_trade_score_final DOUBLE,
            pe_trade_score_final DOUBLE,
            ce_gate_state VARCHAR,
            pe_gate_state VARCHAR,
            ce_gate_reason VARCHAR,
            pe_gate_reason VARCHAR,
            ce_contract_quality_score DOUBLE,
            pe_contract_quality_score DOUBLE,
            entry_ready_side VARCHAR,
            no_trade_reason VARCHAR,
            setup_label VARCHAR,
            PRIMARY KEY (symbol, event_ts)
        )
    """,
}

TABLE_COLUMNS: dict[str, list[str]] = {
    name: [line.strip().split()[0] for line in ddl.splitlines() if line.strip() and not line.strip().startswith(("CREATE", "PRIMARY", ")"))]
    for name, ddl in TABLE_DDLS.items()
}


def _normalize_symbols(symbols: str | Sequence[str] | None) -> list[str]:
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


def _parse_date(raw: str | date | None) -> date | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, date):
        return raw
    return date.fromisoformat(str(raw))


def _table_exists(conn: duckdb.DuckDBPyConnection, table_name: str) -> bool:
    row = conn.execute(
        """
        SELECT 1
        FROM information_schema.tables
        WHERE table_name = ?
        LIMIT 1
        """,
        [table_name],
    ).fetchone()
    return bool(row)


def _score_from_signal(signal: pd.Series) -> pd.Series:
    arr = pd.to_numeric(signal, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return pd.Series(np.clip(50.0 + (arr * 25.0), 0.0, 100.0), index=signal.index, dtype=float)


def _series_state_codes(signal: pd.Series, lean: float = 0.25, strong: float = 0.75) -> pd.Series:
    arr = pd.to_numeric(signal, errors="coerce").fillna(0.0).to_numpy(dtype=float)
    out = np.select(
        [arr <= -strong, arr <= -lean, arr < lean, arr < strong],
        [-2, -1, 0, 1],
        default=2,
    )
    return pd.Series(out.astype(int), index=signal.index)


def _state_score_series(codes: pd.Series, side: str) -> pd.Series:
    return pd.Series([state_code_to_side_score(int(v), side) for v in codes.fillna(0).tolist()], index=codes.index, dtype=float)


def _strength_series(codes: pd.Series) -> pd.Series:
    return pd.Series([state_strength_score(int(v)) for v in codes.fillna(0).tolist()], index=codes.index, dtype=float)


def ensure_operator_tables(conn: duckdb.DuckDBPyConnection) -> None:
    for ddl in TABLE_DDLS.values():
        conn.execute(ddl)


def _resolve_bounds(conn: duckdb.DuckDBPyConnection, start_date: str | date | None, end_date: str | date | None) -> tuple[date, date]:
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if end is None:
        max_row = conn.execute(
            """
            SELECT COALESCE(MAX(date), CURRENT_DATE)
            FROM intraday_options_data
            """
        ).fetchone()
        end = max_row[0] if max_row and max_row[0] is not None else date.today()
    if start is None:
        start = end - timedelta(days=30)
    if start > end:
        start, end = end, start
    return start, end


def _query_df(conn: duckdb.DuckDBPyConnection, sql: str, params: Sequence[Any]) -> pd.DataFrame:
    return conn.execute(sql, list(params)).fetchdf()


def _option_agg_sql(table_name: str, *, event_expr: str, source_count_expr: str) -> str:
    return f"""
        SELECT
            {event_expr} AS event_ts,
            CAST(date AS DATE) AS session_date,
            UPPER(symbol) AS symbol,
            median(underlying_price) AS underlying_close,
            SUM(CASE WHEN UPPER(option_type) = 'CE' THEN COALESCE(vol, 0) ELSE 0 END) AS ce_vol,
            SUM(CASE WHEN UPPER(option_type) = 'PE' THEN COALESCE(vol, 0) ELSE 0 END) AS pe_vol,
            SUM(CASE WHEN UPPER(option_type) = 'CE' THEN COALESCE(oi, 0) ELSE 0 END) AS ce_oi,
            SUM(CASE WHEN UPPER(option_type) = 'PE' THEN COALESCE(oi, 0) ELSE 0 END) AS pe_oi,
            AVG(CASE WHEN UPPER(option_type) = 'CE' THEN close END) AS ce_mid,
            AVG(CASE WHEN UPPER(option_type) = 'PE' THEN close END) AS pe_mid,
            SUM(COALESCE(vol, 0)) AS total_vol,
            SUM(COALESCE(oi, 0)) AS total_oi,
            COUNT(*) AS row_count,
            SUM(CASE WHEN UPPER(option_type) = 'CE' THEN 1 ELSE 0 END) AS ce_rows,
            SUM(CASE WHEN UPPER(option_type) = 'PE' THEN 1 ELSE 0 END) AS pe_rows,
            {source_count_expr} AS source_count
        FROM {table_name}
        WHERE CAST(date AS DATE) BETWEEN ? AND ?
          AND underlying_price IS NOT NULL
          {{symbol_filter}}
        GROUP BY 1, 2, 3
        ORDER BY symbol, event_ts
    """


def _load_option_agg(
    conn: duckdb.DuckDBPyConnection,
    *,
    table_name: str,
    start: date,
    end: date,
    symbols: Sequence[str],
    event_expr: str,
) -> pd.DataFrame:
    if not _table_exists(conn, table_name):
        return pd.DataFrame()
    params: list[Any] = [start, end]
    symbol_filter = ""
    if symbols:
        symbol_filter = " AND UPPER(symbol) IN (" + ",".join(["?"] * len(symbols)) + ")"
        params.extend(list(symbols))
    source_count_expr = "1" if table_name == "options_data" else "COUNT(DISTINCT COALESCE(source, ''))"
    sql = _option_agg_sql(table_name, event_expr=event_expr, source_count_expr=source_count_expr).replace("{symbol_filter}", symbol_filter)
    frame = _query_df(conn, sql, params)
    if frame.empty:
        return frame
    frame["event_ts"] = pd.to_datetime(frame["event_ts"])
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    return frame


def _load_trigger_1m(
    conn: duckdb.DuckDBPyConnection,
    *,
    start: date,
    end: date,
    symbols: Sequence[str],
) -> pd.DataFrame:
    if not _table_exists(conn, "intraday_option_rolling_data"):
        return pd.DataFrame()
    params: list[Any] = [start, end]
    symbol_filter = ""
    if symbols:
        symbol_filter = " AND UPPER(symbol) IN (" + ",".join(["?"] * len(symbols)) + ")"
        params.extend(list(symbols))
    sql = f"""
        SELECT
            CAST(ts AS TIMESTAMP) AS event_ts,
            CAST(date AS DATE) AS session_date,
            UPPER(symbol) AS symbol,
            AVG(COALESCE(spot, 0)) AS spot,
            AVG(iv) AS iv_avg,
            COUNT(*) AS row_count,
            SUM(CASE WHEN UPPER(option_type) = 'CE' THEN 1 ELSE 0 END) AS ce_rows,
            SUM(CASE WHEN UPPER(option_type) = 'PE' THEN 1 ELSE 0 END) AS pe_rows,
            COUNT(DISTINCT COALESCE(source, '')) AS source_count
        FROM intraday_option_rolling_data
        WHERE interval_min = 1
          AND CAST(date AS DATE) BETWEEN ? AND ?
          {symbol_filter}
        GROUP BY 1, 2, 3
        ORDER BY symbol, event_ts
    """
    frame = _query_df(conn, sql, params)
    if frame.empty:
        return frame
    frame["event_ts"] = pd.to_datetime(frame["event_ts"])
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    return frame


def _load_contract_quality_source(
    conn: duckdb.DuckDBPyConnection,
    *,
    start: date,
    end: date,
    symbols: Sequence[str],
) -> pd.DataFrame:
    if not _table_exists(conn, "intraday_options_data"):
        return pd.DataFrame()
    params: list[Any] = [start, end]
    symbol_filter = ""
    if symbols:
        symbol_filter = " AND UPPER(i.symbol) IN (" + ",".join(["?"] * len(symbols)) + ")"
        params.extend(list(symbols))
    sql = f"""
        WITH ranked AS (
            SELECT
                CAST(i.ts AS TIMESTAMP) AS contract_ts,
                CAST(i.date AS DATE) AS session_date,
                UPPER(i.symbol) AS symbol,
                UPPER(i.option_type) AS side,
                CAST(i.strike AS DOUBLE) AS strike,
                CAST(i.expiry_date AS DATE) AS expiry,
                CAST(i.close AS DOUBLE) AS mid_price,
                CAST(i.vol AS DOUBLE) AS volume,
                CAST(i.oi AS DOUBLE) AS oi,
                CAST(i.underlying_price AS DOUBLE) AS underlying_price,
                CAST(r.iv AS DOUBLE) AS iv,
                ABS(CAST(i.strike AS DOUBLE) - CAST(i.underlying_price AS DOUBLE)) / NULLIF(CAST(i.underlying_price AS DOUBLE), 0) AS moneyness_distance,
                DATE_DIFF('day', CAST(i.date AS DATE), CAST(i.expiry_date AS DATE)) AS dte_days,
                ROW_NUMBER() OVER (
                    PARTITION BY CAST(i.ts AS TIMESTAMP), CAST(i.date AS DATE), UPPER(i.symbol), UPPER(i.option_type)
                    ORDER BY ABS(CAST(i.strike AS DOUBLE) - CAST(i.underlying_price AS DOUBLE)) ASC,
                             CAST(i.expiry_date AS DATE) ASC,
                             COALESCE(i.vol, 0) DESC,
                             COALESCE(i.oi, 0) DESC
                ) AS rn
            FROM intraday_options_data i
            LEFT JOIN intraday_option_rolling_data r
              ON CAST(r.ts AS TIMESTAMP) = CAST(i.ts AS TIMESTAMP)
             AND CAST(r.date AS DATE) = CAST(i.date AS DATE)
             AND UPPER(r.symbol) = UPPER(i.symbol)
             AND UPPER(r.option_type) = UPPER(i.option_type)
             AND r.interval_min = 15
             AND ((r.strike IS NULL AND i.strike IS NULL) OR CAST(r.strike AS DOUBLE) = CAST(i.strike AS DOUBLE))
            WHERE CAST(i.date AS DATE) BETWEEN ? AND ?
              AND i.close IS NOT NULL
              {symbol_filter}
        )
        SELECT *
        FROM ranked
        WHERE rn = 1
        ORDER BY symbol, contract_ts, side
    """
    frame = _query_df(conn, sql, params)
    if frame.empty:
        return frame
    frame["contract_ts"] = pd.to_datetime(frame["contract_ts"])
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    return frame


def _decorate_common(frame: pd.DataFrame, *, publish_ts: datetime, timeframe: str, notes: str) -> pd.DataFrame:
    out = frame.copy()
    out["schema_version"] = SCHEMA_VERSION
    out["publish_ts"] = pd.Timestamp(publish_ts)
    out["timeframe"] = timeframe
    out["source_truth_state"] = np.where(out["source_count"].fillna(0).astype(int) <= 1, "CLEAN", "MIXED")
    out["pair_truth_state"] = np.where(
        (out["ce_rows"].fillna(0).astype(int) > 0) & (out["pe_rows"].fillna(0).astype(int) > 0),
        "PAIRED",
        np.where(
            (out["ce_rows"].fillna(0).astype(int) > 0) | (out["pe_rows"].fillna(0).astype(int) > 0),
            "PAIR_ONE_SIDED",
            "PAIR_MISSING",
        ),
    )
    out["data_completeness_pct"] = np.where(out["pair_truth_state"] == "PAIRED", 100.0, np.where(out["pair_truth_state"] == "PAIR_ONE_SIDED", 60.0, 0.0))
    out["freshness_sec"] = 0.0
    out["freshness_class"] = np.where(out["data_completeness_pct"] >= 100.0, "FRESH", np.where(out["data_completeness_pct"] >= 60.0, "WARM", "AGING"))
    out["is_partial"] = out["data_completeness_pct"] < 100.0
    out["notes"] = notes
    return out


def _derive_state_pack(
    frame: pd.DataFrame,
    *,
    structure_name: str,
    accept_name: str,
    liquidity_name: str,
    effort_name: str,
    velocity_name: str,
    volnorm_name: str,
    ce_score_name: str,
    pe_score_name: str,
    strength_name: str,
    fast_span: int,
    slow_span: int,
    roll_window: int,
) -> pd.DataFrame:
    out = frame.copy().sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    total_vol = pd.to_numeric(out["total_vol"], errors="coerce").fillna(0.0)
    total_oi = pd.to_numeric(out["total_oi"], errors="coerce").fillna(0.0)
    out["underlying_close"] = pd.to_numeric(out["underlying_close"], errors="coerce").ffill()
    grouped = out.groupby("symbol", sort=False)
    out["ret_1"] = grouped["underlying_close"].pct_change().fillna(0.0)
    out["ema_fast"] = grouped["underlying_close"].transform(lambda s: s.ewm(span=fast_span, adjust=False).mean())
    out["ema_slow"] = grouped["underlying_close"].transform(lambda s: s.ewm(span=slow_span, adjust=False).mean())
    out["rolling_mean"] = grouped["underlying_close"].transform(lambda s: s.rolling(roll_window, min_periods=2).mean())
    out["ret_std"] = grouped["ret_1"].transform(lambda s: s.rolling(roll_window, min_periods=3).std()).fillna(0.001)
    out["ret_std_long"] = grouped["ret_1"].transform(lambda s: s.rolling(max(roll_window * 2, 6), min_periods=4).std()).fillna(out["ret_std"])
    out["vol_ma"] = out.groupby("symbol", sort=False)["total_vol"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).rolling(roll_window, min_periods=2).mean()
    )
    out["vol_ma"] = out["vol_ma"].replace(0.0, np.nan).fillna(total_vol.replace(0.0, np.nan).median() or 1.0)
    out["oi_delta"] = out.groupby("symbol", sort=False)["total_oi"].transform(
        lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).diff()
    ).fillna(0.0)

    ce_share = pd.to_numeric(out["ce_vol"], errors="coerce").fillna(0.0) / total_vol.replace(0.0, np.nan)
    pe_share = pd.to_numeric(out["pe_vol"], errors="coerce").fillna(0.0) / total_vol.replace(0.0, np.nan)
    ce_share = ce_share.fillna(0.5)
    pe_share = pe_share.fillna(0.5)
    pressure = (ce_share - pe_share).clip(-1.0, 1.0)
    volume_ratio = (total_vol / out["vol_ma"]).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 3.0)

    trend_signal = (((out["ema_fast"] / out["ema_slow"].replace(0.0, np.nan)) - 1.0) / out["ret_std"].replace(0.0, 0.001)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    accept_signal = ((out["underlying_close"] - out["rolling_mean"]) / np.maximum(out["underlying_close"] * np.maximum(out["ret_std"], 0.001) * 2.0, out["underlying_close"] * 0.002)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    liquidity_signal = ((pressure * 2.0) + (np.sign(out["ret_1"]) * np.clip(volume_ratio - 1.0, -1.0, 1.0))).clip(-2.0, 2.0)
    effort_signal = (np.sign(out["ret_1"]) * np.minimum(np.abs(out["ret_1"]) / np.maximum(out["ret_std"], 0.001), 2.0) * np.minimum(volume_ratio, 2.0) / 2.0).clip(-2.0, 2.0)
    velocity_signal = (out["ret_1"] / np.maximum(out["ret_std"], 0.001)).clip(-2.0, 2.0)
    volnorm_signal = (np.sign(out["ret_1"]) * ((out["ret_std"] / np.maximum(out["ret_std_long"], 0.001)) - 1.0)).clip(-2.0, 2.0)

    out[structure_name] = _series_state_codes(trend_signal)
    out[accept_name] = _series_state_codes(accept_signal)
    out[liquidity_name] = _series_state_codes(liquidity_signal)
    out[effort_name] = _series_state_codes(effort_signal)
    out[velocity_name] = _series_state_codes(velocity_signal)
    out[volnorm_name] = _series_state_codes(volnorm_signal)

    code_cols = [structure_name, accept_name, liquidity_name, effort_name, velocity_name, volnorm_name]
    out[ce_score_name] = pd.concat([_state_score_series(out[col], "CE") for col in code_cols], axis=1).mean(axis=1)
    out[pe_score_name] = pd.concat([_state_score_series(out[col], "PE") for col in code_cols], axis=1).mean(axis=1)
    out[strength_name] = pd.concat([_strength_series(out[col]) for col in code_cols], axis=1).mean(axis=1)
    out["atr_proxy"] = grouped["underlying_close"].transform(lambda s: s.diff().abs().rolling(max(roll_window, 4), min_periods=2).mean()).fillna(out["underlying_close"] * 0.0025)
    return out


def _build_daily(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    out = _decorate_common(frame, publish_ts=publish_ts, timeframe="daily", notes="derived_from_options_data")
    out = _derive_state_pack(
        out,
        structure_name="daily_structure_state_code",
        accept_name="daily_accept_reject_state_code",
        liquidity_name="daily_liquidity_state_code",
        effort_name="daily_effort_result_state_code",
        velocity_name="daily_velocity_state_code",
        volnorm_name="daily_volatility_norm_state_code",
        ce_score_name="daily_bias_score_ce",
        pe_score_name="daily_bias_score_pe",
        strength_name="daily_strength_score",
        fast_span=3,
        slow_span=8,
        roll_window=5,
    )
    grouped = out.groupby("symbol", sort=False)
    out["major_accept_low"] = grouped["underlying_close"].transform(lambda s: s.rolling(5, min_periods=2).min())
    out["major_accept_high"] = grouped["underlying_close"].transform(lambda s: s.rolling(5, min_periods=2).max())
    out["major_liquidity_above"] = grouped["underlying_close"].transform(lambda s: s.rolling(10, min_periods=2).max().shift(1)).fillna(out["underlying_close"] + out["atr_proxy"])
    out["major_liquidity_below"] = grouped["underlying_close"].transform(lambda s: s.rolling(10, min_periods=2).min().shift(1)).fillna(out["underlying_close"] - out["atr_proxy"])
    return out[TABLE_COLUMNS["operator_structure_daily"]]


def _build_regime_4h(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    out = _decorate_common(frame, publish_ts=publish_ts, timeframe="4h", notes="derived_from_15m_rolling_16x")
    out = _derive_state_pack(
        out,
        structure_name="regime_4h_structure_state_code",
        accept_name="regime_4h_accept_reject_state_code",
        liquidity_name="regime_4h_liquidity_state_code",
        effort_name="regime_4h_effort_result_state_code",
        velocity_name="regime_4h_velocity_state_code",
        volnorm_name="regime_4h_volatility_norm_state_code",
        ce_score_name="regime_4h_bias_score_ce",
        pe_score_name="regime_4h_bias_score_pe",
        strength_name="regime_4h_strength_score",
        fast_span=8,
        slow_span=21,
        roll_window=16,
    )
    out["regime_4h_freshness_class"] = out["freshness_class"]
    return out[TABLE_COLUMNS["operator_regime_4h"]]


def _build_60m(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    out = _decorate_common(frame, publish_ts=publish_ts, timeframe="60m", notes="derived_from_intraday_options_data_60m")
    out = _derive_state_pack(
        out,
        structure_name="sponsor_1h_structure_state_code",
        accept_name="sponsor_1h_accept_reject_state_code",
        liquidity_name="sponsor_1h_liquidity_state_code",
        effort_name="sponsor_1h_effort_result_state_code",
        velocity_name="sponsor_1h_velocity_state_code",
        volnorm_name="sponsor_1h_volatility_norm_state_code",
        ce_score_name="sponsor_1h_score_ce",
        pe_score_name="sponsor_1h_score_pe",
        strength_name="sponsor_1h_strength_score",
        fast_span=3,
        slow_span=6,
        roll_window=4,
    )
    return out[TABLE_COLUMNS["operator_underlying_60m"]]


def _build_15m(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    out = _decorate_common(frame, publish_ts=publish_ts, timeframe="15m", notes="derived_from_intraday_options_data")
    out = _derive_state_pack(
        out,
        structure_name="anchor_15m_structure_state_code",
        accept_name="anchor_15m_accept_reject_state_code",
        liquidity_name="anchor_15m_liquidity_state_code",
        effort_name="anchor_15m_effort_result_state_code",
        velocity_name="anchor_15m_velocity_state_code",
        volnorm_name="anchor_15m_volatility_norm_state_code",
        ce_score_name="anchor_15m_score_ce",
        pe_score_name="anchor_15m_score_pe",
        strength_name="anchor_15m_strength_score",
        fast_span=5,
        slow_span=13,
        roll_window=8,
    )
    grouped = out.groupby("symbol", sort=False)
    out["accept_zone_low"] = grouped["underlying_close"].transform(lambda s: s.rolling(4, min_periods=2).min())
    out["accept_zone_high"] = grouped["underlying_close"].transform(lambda s: s.rolling(4, min_periods=2).max())
    prior_max = grouped["underlying_close"].transform(lambda s: s.rolling(8, min_periods=2).max().shift(1))
    prior_min = grouped["underlying_close"].transform(lambda s: s.rolling(8, min_periods=2).min().shift(1))
    out["break_level"] = np.where(out["anchor_15m_structure_state_code"] >= 0, prior_max, prior_min)
    out["break_level"] = pd.to_numeric(out["break_level"], errors="coerce").fillna(out["underlying_close"])
    out["pullback_ref"] = grouped["underlying_close"].transform(lambda s: s.ewm(span=5, adjust=False).mean())
    out["nearest_liquidity_above"] = prior_max.where(prior_max > out["underlying_close"], out["underlying_close"] + out["atr_proxy"])
    out["nearest_liquidity_below"] = prior_min.where(prior_min < out["underlying_close"], out["underlying_close"] - out["atr_proxy"])
    out["next_liquidity_above"] = out["nearest_liquidity_above"] + out["atr_proxy"]
    out["next_liquidity_below"] = out["nearest_liquidity_below"] - out["atr_proxy"]

    setup = np.full(len(out), "NEUTRAL", dtype=object)
    reclaim_mask = (out["anchor_15m_structure_state_code"] >= 1) & (out["anchor_15m_accept_reject_state_code"] >= 1)
    cont_mask = reclaim_mask & (pd.to_numeric(out["ret_1"], errors="coerce").fillna(0.0) > 0)
    break_mask = (out["anchor_15m_velocity_state_code"] >= 1) & (out["anchor_15m_liquidity_state_code"] >= 1)
    failed_mask = (out["anchor_15m_structure_state_code"] <= -1) & (out["anchor_15m_accept_reject_state_code"] >= 1)
    setup[reclaim_mask] = "RECLAIM"
    setup[cont_mask] = "CONTINUATION_BASE"
    setup[break_mask] = "BREAK_ACCEPT"
    setup[failed_mask] = "FAILED_AUCTION"
    out["anchor_15m_setup_label"] = setup
    return out[TABLE_COLUMNS["operator_underlying_15m"]]


def _build_trigger_1m(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS["operator_trigger_1m"])
    out = frame.copy().sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    out["schema_version"] = SCHEMA_VERSION
    out["publish_ts"] = pd.Timestamp(publish_ts)
    out["timeframe"] = "1m"
    out["source_truth_state"] = np.where(out["source_count"].fillna(0).astype(int) <= 1, "CLEAN", "MIXED")
    out["pair_truth_state"] = np.where(
        (out["ce_rows"].fillna(0).astype(int) > 0) & (out["pe_rows"].fillna(0).astype(int) > 0),
        "PAIRED",
        np.where((out["ce_rows"].fillna(0).astype(int) > 0) | (out["pe_rows"].fillna(0).astype(int) > 0), "PAIR_ONE_SIDED", "PAIR_MISSING"),
    )
    out["data_completeness_pct"] = np.where(out["pair_truth_state"] == "PAIRED", 100.0, 60.0)
    out["freshness_sec"] = 0.0
    out["freshness_class"] = "FRESH"
    out["is_partial"] = out["data_completeness_pct"] < 100.0
    out["notes"] = "derived_from_intraday_option_rolling_data_1m"
    grouped = out.groupby("symbol", sort=False)
    out["spot_ret"] = grouped["spot"].pct_change().fillna(0.0)
    out["spot_ret_std"] = grouped["spot_ret"].transform(lambda s: s.rolling(12, min_periods=3).std()).fillna(0.001)
    out["row_ma"] = grouped["row_count"].transform(lambda s: s.rolling(12, min_periods=2).mean()).replace(0.0, np.nan).fillna(out["row_count"])
    out["flow_signal"] = (out["spot_ret"] / np.maximum(out["spot_ret_std"], 0.001)).clip(-2.0, 2.0)
    out["velocity_signal"] = out["flow_signal"]
    out["absorption_signal"] = (
        np.sign(out["spot_ret"]) * np.maximum((out["row_count"] / out["row_ma"]) - 1.0, 0.0) * np.maximum(0.35 - np.abs(out["flow_signal"]), 0.0) * 4.0
    ).clip(-2.0, 2.0)
    out["vacuum_signal"] = (
        np.sign(out["spot_ret"]) * np.maximum(np.abs(out["flow_signal"]) - 1.0, 0.0) * (1.0 - np.clip(out["row_count"] / out["row_ma"], 0.0, 2.0))
    ).clip(-2.0, 2.0)
    out["effort_signal"] = (out["flow_signal"] - 0.25 * np.sign(pd.to_numeric(out["iv_avg"], errors="coerce").ffill().diff().fillna(0.0))).clip(-2.0, 2.0)
    out["trigger_1m_flow_state_code"] = _series_state_codes(out["flow_signal"])
    out["trigger_1m_velocity_state_code"] = _series_state_codes(out["velocity_signal"])
    out["trigger_1m_absorption_state_code"] = _series_state_codes(out["absorption_signal"])
    out["trigger_1m_vacuum_state_code"] = _series_state_codes(out["vacuum_signal"])
    out["trigger_1m_effort_result_state_code"] = _series_state_codes(out["effort_signal"])
    code_cols = [
        "trigger_1m_flow_state_code",
        "trigger_1m_velocity_state_code",
        "trigger_1m_absorption_state_code",
        "trigger_1m_vacuum_state_code",
        "trigger_1m_effort_result_state_code",
    ]
    out["trigger_1m_score_ce"] = pd.concat([_state_score_series(out[col], "CE") for col in code_cols], axis=1).mean(axis=1)
    out["trigger_1m_score_pe"] = pd.concat([_state_score_series(out[col], "PE") for col in code_cols], axis=1).mean(axis=1)
    out["trigger_1m_setup_ok"] = (out[["trigger_1m_score_ce", "trigger_1m_score_pe"]].max(axis=1) >= 60.0)
    out["trigger_1m_trigger_label"] = np.where(np.abs(out["flow_signal"]) >= 1.25, "BURST", np.where(out["trigger_1m_setup_ok"], "TRIGGER_OK", "NO_TRIGGER"))
    return out[TABLE_COLUMNS["operator_trigger_1m"]]


def _build_liquidity(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    out = _decorate_common(frame, publish_ts=publish_ts, timeframe="15m", notes="synthetic_liquidity_proxy_from_intraday_options_data")
    out = out.sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    grouped = out.groupby("symbol", sort=False)
    total_vol = pd.to_numeric(out["total_vol"], errors="coerce").fillna(0.0)
    total_oi = pd.to_numeric(out["total_oi"], errors="coerce").fillna(0.0)
    underlying_close = pd.to_numeric(out["underlying_close"], errors="coerce").ffill()
    ret_1 = grouped["underlying_close"].pct_change().fillna(0.0)
    ret_std = grouped["underlying_close"].pct_change().transform(lambda s: s.rolling(8, min_periods=3).std()).fillna(0.001)
    vol_ma = grouped["total_vol"].transform(lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).rolling(8, min_periods=2).mean()).replace(0.0, np.nan).fillna(1.0)
    oi_ma = grouped["total_oi"].transform(lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).rolling(8, min_periods=2).mean()).replace(0.0, np.nan).fillna(1.0)
    ce_share = pd.to_numeric(out["ce_vol"], errors="coerce").fillna(0.0) / total_vol.replace(0.0, np.nan)
    pe_share = pd.to_numeric(out["pe_vol"], errors="coerce").fillna(0.0) / total_vol.replace(0.0, np.nan)
    ce_share = ce_share.fillna(0.5)
    pe_share = pe_share.fillna(0.5)
    flow_balance = (ce_share - pe_share).clip(-1.0, 1.0)
    vol_ratio = (total_vol / vol_ma).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.0, 3.0)
    oi_delta = grouped["total_oi"].diff().fillna(0.0)
    oi_pressure = (oi_delta / oi_ma).replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-2.0, 2.0)
    move_signal = (ret_1 / np.maximum(ret_std, 0.001)).clip(-2.0, 2.0)

    tick_signal = (np.sign(ret_1) * np.clip(vol_ratio - 1.0, -1.0, 1.0)).clip(-2.0, 2.0)
    bvc_signal = (flow_balance * 2.0).clip(-2.0, 2.0)
    delta_signal = (0.60 * flow_balance + 0.40 * np.sign(ret_1)).clip(-2.0, 2.0)
    depth_signal = (0.50 * oi_pressure + 0.50 * flow_balance).clip(-2.0, 2.0)
    absorption_signal = (-np.sign(ret_1) * np.maximum(vol_ratio - 1.0, 0.0) * np.maximum(0.40 - np.abs(move_signal), 0.0) * 4.0).clip(-2.0, 2.0)
    vacuum_signal = (np.sign(ret_1) * np.maximum(np.abs(move_signal) - 1.0, 0.0) * (1.0 - np.clip(vol_ratio, 0.0, 2.0))).clip(-2.0, 2.0)
    effort_signal = (np.sign(ret_1) * np.minimum(np.abs(move_signal), 2.0) * np.minimum(vol_ratio, 2.0) / 2.0).clip(-2.0, 2.0)
    flow_now = (0.50 * tick_signal + 0.50 * bvc_signal).clip(-2.0, 2.0)
    flow_now_series = pd.Series(flow_now, index=out.index, dtype=float)
    flow_accel = flow_now_series.groupby(out["symbol"], sort=False).diff().fillna(0.0).clip(-2.0, 2.0)
    flow_persistence = flow_now_series.groupby(out["symbol"], sort=False).transform(
        lambda s: s.rolling(4, min_periods=1).mean()
    ).clip(-2.0, 2.0)
    flow_exhaustion = (-np.sign(flow_now) * np.maximum(np.abs(flow_accel) - 0.4, 0.0)).clip(-2.0, 2.0)
    flow_toxicity = (-0.60 * absorption_signal + 0.40 * flow_exhaustion).clip(-2.0, 2.0)

    score_map = {
        "tick_signed_volume_score": tick_signal,
        "bvc_signed_flow_score": bvc_signal,
        "delta_weighted_option_flow_score": delta_signal,
        "depth_pressure_score": depth_signal,
        "absorption_score": absorption_signal,
        "vacuum_score": vacuum_signal,
        "effort_result_score": effort_signal,
        "flow_now_score": flow_now,
        "flow_accel_score": flow_accel,
        "flow_persistence_score": flow_persistence,
        "flow_exhaustion_score": flow_exhaustion,
        "flow_toxicity_score": flow_toxicity,
    }
    for col, sig in score_map.items():
        out[col] = _score_from_signal(pd.Series(sig, index=out.index))
    component_cols = list(score_map.keys())
    out["liquidity_score_ce"] = out[component_cols].mean(axis=1)
    out["liquidity_score_pe"] = 100.0 - out["liquidity_score_ce"]
    return out[TABLE_COLUMNS["operator_liquidity_snapshot"]]


def _build_contract_quality(frame: pd.DataFrame, publish_ts: datetime) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS["operator_contract_quality"])
    out = frame.copy().sort_values(["symbol", "contract_ts", "side"]).reset_index(drop=True)
    out["schema_version"] = SCHEMA_VERSION
    out["publish_ts"] = pd.Timestamp(publish_ts)
    out["contract_symbol"] = out.apply(lambda row: f"{row['symbol']}|{row['side']}|{int(round(float(row['strike'])))}|{row['expiry']}", axis=1)
    out["moneyness_distance"] = pd.to_numeric(out["moneyness_distance"], errors="coerce").fillna(0.0)
    out["mid_price"] = pd.to_numeric(out["mid_price"], errors="coerce").fillna(0.0)
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce").fillna(0.0)
    out["oi"] = pd.to_numeric(out["oi"], errors="coerce").fillna(0.0)
    grouped = out.groupby(["symbol", "side"], sort=False)
    out["vol_rank"] = grouped["volume"].rank(method="average", pct=True).fillna(0.0) * 100.0
    out["oi_rank"] = grouped["oi"].rank(method="average", pct=True).fillna(0.0) * 100.0
    dist_pct = out["moneyness_distance"] * 100.0
    out["moneyness_bucket"] = np.select(
        [dist_pct <= 1.0, dist_pct <= 3.0],
        ["ATM", "NEAR_ATM"],
        default="OTM",
    )
    mny_score = np.select(
        [dist_pct <= 0.5, dist_pct <= 1.0, dist_pct <= 2.0, dist_pct <= 4.0],
        [100.0, 90.0, 75.0, 55.0],
        default=35.0,
    )
    dte_days = pd.to_numeric(out["dte_days"], errors="coerce").fillna(30.0)
    dte_score = np.select(
        [dte_days <= 0.0, dte_days <= 1.0, dte_days <= 3.0, dte_days <= 7.0, dte_days <= 14.0, dte_days <= 30.0],
        [45.0, 65.0, 90.0, 100.0, 75.0, 55.0],
        default=35.0,
    )
    price_score = np.select(
        [
            out["mid_price"] >= 50.0,
            out["mid_price"] >= 20.0,
            out["mid_price"] >= 10.0,
            out["mid_price"] >= 8.0,
            out["mid_price"] >= 5.0,
        ],
        [100.0, 90.0, 70.0, 55.0, 35.0],
        default=20.0,
    )
    segment_type = np.where(out["symbol"].astype(str).str.upper().isin(set(INDEX_SYMBOLS)), "INDEX", "STOCK")
    out["contract_quality_score"] = (
        0.25 * out["vol_rank"]
        + 0.20 * out["oi_rank"]
        + 0.25 * mny_score
        + 0.15 * dte_score
        + 0.15 * price_score
    ).clip(0.0, 100.0)
    stock_low_premium = (segment_type == "STOCK") & (out["mid_price"] < 8.0)
    stock_cheap_premium = (segment_type == "STOCK") & (out["mid_price"] < 20.0)
    index_short_dte_lottery = (segment_type == "INDEX") & (dte_days <= 1.0) & (out["mid_price"] < 20.0)
    out.loc[stock_low_premium, "contract_quality_score"] = np.minimum(
        out.loc[stock_low_premium, "contract_quality_score"], 44.0
    )
    out.loc[stock_cheap_premium & ~stock_low_premium, "contract_quality_score"] = np.minimum(
        out.loc[stock_cheap_premium & ~stock_low_premium, "contract_quality_score"], 58.0
    )
    out.loc[index_short_dte_lottery, "contract_quality_score"] = np.minimum(
        out.loc[index_short_dte_lottery, "contract_quality_score"], 64.0
    )
    out["spread_pct"] = (((100.0 - out["contract_quality_score"]) / 100.0) / 25.0).clip(0.0025, 0.04)
    out["bid_size"] = np.nan
    out["ask_size"] = np.nan
    out["slippage_budget_pct"] = (out["spread_pct"] * 0.50).clip(0.0010, 0.02)
    iv_med = grouped["iv"].transform("median")
    iv_ratio = (pd.to_numeric(out["iv"], errors="coerce") / iv_med.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    out["iv_state"] = np.select(
        [iv_ratio.isna(), iv_ratio >= 1.15, iv_ratio >= 1.05, iv_ratio <= 0.85, iv_ratio <= 0.95],
        ["UNKNOWN", "RICH", "SLIGHTLY_RICH", "CHEAP", "SLIGHTLY_CHEAP"],
        default="FAIR",
    )
    out["contract_quality_band"] = out["contract_quality_score"].apply(score_band)
    out["expiry"] = pd.to_datetime(out["expiry"]).dt.date
    return out[TABLE_COLUMNS["operator_contract_quality"]]


def _build_side_snapshot(
    frame_15m: pd.DataFrame,
    frame_60m: pd.DataFrame,
    frame_4h: pd.DataFrame,
    frame_liq: pd.DataFrame,
    frame_quality: pd.DataFrame,
    frame_trigger: pd.DataFrame,
    publish_ts: datetime,
) -> pd.DataFrame:
    if frame_15m.empty:
        return pd.DataFrame(columns=TABLE_COLUMNS["operator_side_score_snapshot"])
    def _asof_ready(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame(columns=["symbol", "event_ts"])
        out = frame[cols].copy()
        out["event_ts"] = pd.to_datetime(out["event_ts"], errors="coerce")
        out = out.dropna(subset=["event_ts"])
        # merge_asof requires globally sorted "on" key.
        return out.sort_values(["event_ts", "symbol"]).reset_index(drop=True)

    base = _asof_ready(frame_15m, list(frame_15m.columns))
    right_60 = _asof_ready(
        frame_60m,
        [
            "symbol",
            "event_ts",
            "sponsor_1h_score_ce",
            "sponsor_1h_score_pe",
            "sponsor_1h_strength_score",
            "sponsor_1h_structure_state_code",
            "sponsor_1h_accept_reject_state_code",
        ],
    )
    right_4h = _asof_ready(
        frame_4h,
        [
            "symbol",
            "event_ts",
            "regime_4h_bias_score_ce",
            "regime_4h_bias_score_pe",
            "regime_4h_strength_score",
            "regime_4h_structure_state_code",
            "regime_4h_accept_reject_state_code",
        ],
    )
    right_liq = _asof_ready(
        frame_liq,
        ["symbol", "event_ts", "liquidity_score_ce", "liquidity_score_pe", "flow_persistence_score", "vacuum_score"],
    )
    right_trigger = _asof_ready(frame_trigger, ["symbol", "event_ts", "trigger_1m_score_ce", "trigger_1m_score_pe"])

    if not right_60.empty:
        base = pd.merge_asof(base, right_60, by="symbol", on="event_ts", direction="backward")
    if not right_4h.empty:
        base = pd.merge_asof(base, right_4h, by="symbol", on="event_ts", direction="backward")
    if not right_liq.empty:
        base = pd.merge_asof(base, right_liq, by="symbol", on="event_ts", direction="backward")
    if not right_trigger.empty:
        base = pd.merge_asof(base, right_trigger, by="symbol", on="event_ts", direction="backward")

    for col in [
        "regime_4h_bias_score_ce",
        "regime_4h_bias_score_pe",
        "sponsor_1h_score_ce",
        "sponsor_1h_score_pe",
        "trigger_1m_score_ce",
        "trigger_1m_score_pe",
        "liquidity_score_ce",
        "liquidity_score_pe",
    ]:
        if col not in base.columns:
            base[col] = 50.0
        base[col] = pd.to_numeric(base[col], errors="coerce").fillna(50.0)

    if not frame_quality.empty:
        ce_q = frame_quality[frame_quality["side"] == "CE"][["symbol", "contract_ts", "contract_quality_score"]].rename(columns={"contract_ts": "event_ts", "contract_quality_score": "ce_contract_quality_score"})
        pe_q = frame_quality[frame_quality["side"] == "PE"][["symbol", "contract_ts", "contract_quality_score"]].rename(columns={"contract_ts": "event_ts", "contract_quality_score": "pe_contract_quality_score"})
        base = base.merge(ce_q, on=["symbol", "event_ts"], how="left")
        base = base.merge(pe_q, on=["symbol", "event_ts"], how="left")
    if "ce_contract_quality_score" not in base.columns:
        base["ce_contract_quality_score"] = 50.0
    if "pe_contract_quality_score" not in base.columns:
        base["pe_contract_quality_score"] = 50.0
    base["ce_contract_quality_score"] = pd.to_numeric(base["ce_contract_quality_score"], errors="coerce").fillna(50.0)
    base["pe_contract_quality_score"] = pd.to_numeric(base["pe_contract_quality_score"], errors="coerce").fillna(50.0)

    w = DEFAULT_SIDE_SCORE_WEIGHTS
    base["ce_trade_score_raw"] = (
        (w.regime_4h * base["regime_4h_bias_score_ce"])
        + (w.sponsor_1h * base["sponsor_1h_score_ce"])
        + (w.anchor_15m * base["anchor_15m_score_ce"])
        + (w.trigger_1m * base["trigger_1m_score_ce"])
        + (w.liquidity * base["liquidity_score_ce"])
        + (w.contract_quality * base["ce_contract_quality_score"])
    ) / 100.0
    base["pe_trade_score_raw"] = (
        (w.regime_4h * base["regime_4h_bias_score_pe"])
        + (w.sponsor_1h * base["sponsor_1h_score_pe"])
        + (w.anchor_15m * base["anchor_15m_score_pe"])
        + (w.trigger_1m * base["trigger_1m_score_pe"])
        + (w.liquidity * base["liquidity_score_pe"])
        + (w.contract_quality * base["pe_contract_quality_score"])
    ) / 100.0

    if "regime_4h_strength_score" in base.columns:
        regime_val = pd.to_numeric(base["regime_4h_strength_score"], errors="coerce").fillna(50.0)
    else:
        regime_val = 50.0
    if "sponsor_1h_strength_score" in base.columns:
        sponsor_val = pd.to_numeric(base["sponsor_1h_strength_score"], errors="coerce").fillna(50.0)
    else:
        sponsor_val = 50.0
    base["alignment_score"] = (
        0.35 * regime_val
        + 0.25 * sponsor_val
        + 0.25 * _strength_series(base["anchor_15m_accept_reject_state_code"])
        + 0.15 * base[["trigger_1m_score_ce", "trigger_1m_score_pe"]].max(axis=1)
    ).clip(0.0, 100.0)

    def _side_gate(row: pd.Series, side: str) -> tuple[str, str]:
        side_txt = str(side).upper()
        quality = float(row[f"{side_txt.lower()}_contract_quality_score"])
        if str(row.get("source_truth_state") or "") != "CLEAN":
            return GATE_BLOCK, "truth_broken"
        if str(row.get("pair_truth_state") or "") != "PAIRED":
            return GATE_BLOCK, "pair_one_sided_or_mixed"
        if quality < 45.0:
            return GATE_BLOCK, "contract_quality_bad"
        if side_txt == "CE":
            if float(row.get("regime_4h_bias_score_ce", 50.0)) < 40.0 and float(row.get("anchor_15m_score_ce", 50.0)) >= 60.0:
                return GATE_BLOCK, "structure_conflict"
        else:
            if float(row.get("regime_4h_bias_score_pe", 50.0)) < 40.0 and float(row.get("anchor_15m_score_pe", 50.0)) >= 60.0:
                return GATE_BLOCK, "structure_conflict"
        return GATE_ALLOW, ""

    ce_gate: list[str] = []
    pe_gate: list[str] = []
    ce_reason: list[str] = []
    pe_reason: list[str] = []
    ce_final: list[float] = []
    pe_final: list[float] = []
    active_side: list[str] = []
    active_gap: list[float] = []
    no_trade_reason: list[str] = []
    for _, row in base.iterrows():
        cg, cr = _side_gate(row, "CE")
        pg, pr = _side_gate(row, "PE")
        ce_gate.append(cg)
        pe_gate.append(pg)
        ce_reason.append(cr)
        pe_reason.append(pr)
        ce_raw = float(row["ce_trade_score_raw"])
        pe_raw = float(row["pe_trade_score_raw"])
        ce_final_val = min(ce_raw, 25.0) if cg != GATE_ALLOW else ce_raw
        pe_final_val = min(pe_raw, 25.0) if pg != GATE_ALLOW else pe_raw
        ce_final.append(round(ce_final_val, 4))
        pe_final.append(round(pe_final_val, 4))
        active = choose_active_side(
            ce_score=ce_final_val,
            pe_score=pe_final_val,
            ce_gate_state=cg,
            pe_gate_state=pg,
        )
        active_side.append(str(active["active_side"]))
        active_gap.append(float(active["active_side_gap"]))
        reason = str(active["no_trade_reason"])
        if not reason:
            no_trade_reason.append("")
        elif reason == "both_sides_blocked":
            joined = ",".join(x for x in [cr, pr] if x)
            no_trade_reason.append(joined or reason)
        else:
            no_trade_reason.append(reason)

    base["ce_gate_state"] = ce_gate
    base["pe_gate_state"] = pe_gate
    base["ce_gate_reason"] = ce_reason
    base["pe_gate_reason"] = pe_reason
    base["ce_trade_score_final"] = ce_final
    base["pe_trade_score_final"] = pe_final
    base["active_side"] = active_side
    base["active_side_gap"] = active_gap
    base["entry_ready_side"] = np.where(base["active_side"].isin(["CE", "PE"]), base["active_side"], "NONE")
    base["no_trade_reason"] = no_trade_reason
    base["schema_version"] = SCHEMA_VERSION
    base["publish_ts"] = pd.Timestamp(publish_ts)
    base["timeframe"] = "15m"
    base["setup_label"] = base["anchor_15m_setup_label"]
    return base[TABLE_COLUMNS["operator_side_score_snapshot"]]


def _upsert_frame(conn: duckdb.DuckDBPyConnection, table_name: str, frame: pd.DataFrame) -> int:
    ensure_operator_tables(conn)
    if frame.empty:
        return 0
    ordered = frame.copy()[TABLE_COLUMNS[table_name]]
    conn.register("_operator_upsert_df", ordered)
    try:
        conn.execute(f"INSERT OR REPLACE INTO {table_name} SELECT * FROM _operator_upsert_df")
    finally:
        conn.unregister("_operator_upsert_df")
    return int(len(ordered))


def materialize_operator_state_tables(
    *,
    db_path: str | Path | None = None,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    symbols: str | Sequence[str] | None = None,
) -> Dict[str, Any]:
    db = Path(str(db_path or DB_PATH)).expanduser()
    db.parent.mkdir(parents=True, exist_ok=True)
    symbol_list = _normalize_symbols(symbols)
    summary: Dict[str, Any] = {
        "ok": False,
        "db_path": str(db),
        "symbols": symbol_list,
        "tables": {},
    }
    with duckdb.connect(str(db)) as conn:
        ensure_operator_tables(conn)
        start, end = _resolve_bounds(conn, start_date, end_date)
        summary["start_date"] = str(start)
        summary["end_date"] = str(end)
        publish_ts = datetime.now()

        daily_src = _load_option_agg(
            conn,
            table_name="options_data",
            start=start,
            end=end,
            symbols=symbol_list,
            event_expr="CAST(date AS TIMESTAMP) + INTERVAL 15 HOUR + INTERVAL 30 MINUTE",
        )
        frame_15m_src = _load_option_agg(
            conn,
            table_name="intraday_options_data",
            start=start,
            end=end,
            symbols=symbol_list,
            event_expr="CAST(ts AS TIMESTAMP)",
        )
        frame_60m_src = _load_option_agg(
            conn,
            table_name="intraday_options_data_60m",
            start=start,
            end=end,
            symbols=symbol_list,
            event_expr="CAST(ts AS TIMESTAMP)",
        )
        trigger_src = _load_trigger_1m(conn, start=start, end=end, symbols=symbol_list)
        quality_src = _load_contract_quality_source(conn, start=start, end=end, symbols=symbol_list)

        frame_daily = _build_daily(daily_src, publish_ts) if not daily_src.empty else pd.DataFrame(columns=TABLE_COLUMNS["operator_structure_daily"])
        frame_15m = _build_15m(frame_15m_src, publish_ts) if not frame_15m_src.empty else pd.DataFrame(columns=TABLE_COLUMNS["operator_underlying_15m"])
        frame_4h = _build_regime_4h(frame_15m_src, publish_ts) if not frame_15m_src.empty else pd.DataFrame(columns=TABLE_COLUMNS["operator_regime_4h"])
        frame_60m = _build_60m(frame_60m_src, publish_ts) if not frame_60m_src.empty else pd.DataFrame(columns=TABLE_COLUMNS["operator_underlying_60m"])
        frame_trigger = _build_trigger_1m(trigger_src, publish_ts)
        frame_liq = _build_liquidity(frame_15m_src, publish_ts) if not frame_15m_src.empty else pd.DataFrame(columns=TABLE_COLUMNS["operator_liquidity_snapshot"])
        frame_quality = _build_contract_quality(quality_src, publish_ts)
        frame_snapshot = _build_side_snapshot(frame_15m, frame_60m, frame_4h, frame_liq, frame_quality, frame_trigger, publish_ts)

        built_frames = {
            "operator_structure_daily": frame_daily,
            "operator_regime_4h": frame_4h,
            "operator_underlying_60m": frame_60m,
            "operator_underlying_15m": frame_15m,
            "operator_trigger_1m": frame_trigger,
            "operator_liquidity_snapshot": frame_liq,
            "operator_contract_quality": frame_quality,
            "operator_side_score_snapshot": frame_snapshot,
        }
        for table_name, frame in built_frames.items():
            rows = _upsert_frame(conn, table_name, frame)
            summary["tables"][table_name] = {"rows_upserted": rows}
    summary["ok"] = True
    return summary
