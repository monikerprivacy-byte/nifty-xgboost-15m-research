from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import duckdb
import pandas as pd

from operator_clean.mtf_rvol_mechanics import attach_mtf_rvol_mechanics
from operator_clean.sample_weights import add_mechanics_sample_weights
from operator_clean.target_ladder import ensure_ladder_outcome_columns


@dataclass(frozen=True)
class DatasetBounds:
    start_date: date
    end_date: date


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


def _parse_date(value: str | date | None) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def resolve_bounds(
    conn: duckdb.DuckDBPyConnection,
    start_date: str | date | None,
    end_date: str | date | None,
) -> DatasetBounds:
    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if end is None:
        row = conn.execute(
            """
            SELECT COALESCE(MAX(CAST(date AS DATE)), CURRENT_DATE)
            FROM intraday_options_data
            """
        ).fetchone()
        end = row[0] if row and row[0] is not None else date.today()
    if start is None:
        start = end - timedelta(days=90)
    if start > end:
        start, end = end, start
    return DatasetBounds(start_date=start, end_date=end)


def _symbol_filter(column_ref: str, symbols: Sequence[str]) -> tuple[str, list[Any]]:
    if not symbols:
        return "", []
    placeholders = ",".join(["?"] * len(symbols))
    return f" AND UPPER({column_ref}) IN ({placeholders})", list(symbols)


def discover_available_session_dates(
    *,
    db_path: str | Path,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    symbols: str | Sequence[str] | None = None,
) -> list[date]:
    db = Path(str(db_path)).expanduser().resolve()
    symbol_list = _normalize_symbols(symbols)

    with duckdb.connect(str(db), read_only=True) as conn:
        bounds = resolve_bounds(conn, start_date, end_date)
        side_filter_sql, side_filter_params = _symbol_filter("s.symbol", symbol_list)
        rows = conn.execute(
            f"""
            SELECT DISTINCT CAST(s.session_date AS DATE) AS session_date
            FROM operator_side_score_snapshot s
            WHERE CAST(s.session_date AS DATE) BETWEEN ? AND ?
              {side_filter_sql}
            ORDER BY 1
            """,
            [bounds.start_date, bounds.end_date, *side_filter_params],
        ).fetchall()
    return [row[0] for row in rows if row and row[0] is not None]


def _base_snapshot_sql(symbol_filter_side: str) -> str:
    return f"""
        WITH raw_side AS (
            SELECT
                CAST(s.session_date AS DATE) AS session_date,
                UPPER(s.symbol) AS symbol,
                CAST(s.event_ts AS TIMESTAMP) AS event_ts,
                s.setup_label,
                s.alignment_score,
                s.active_side_gap,
                s.ce_trade_score_raw,
                s.pe_trade_score_raw,
                s.ce_trade_score_final,
                s.pe_trade_score_final,
                s.source_truth_state,
                s.pair_truth_state,
                COALESCE(s.freshness_class, 'FRESH') AS freshness_class,
                COALESCE(s.data_completeness_pct, 100.0) AS data_completeness_pct,
                COALESCE(s.is_partial, FALSE) AS is_partial
            FROM operator_side_score_snapshot s
            WHERE CAST(s.session_date AS DATE) BETWEEN ? AND ?
              {symbol_filter_side}
        ),
        side_bucketed AS (
            SELECT
                r.*,
                time_bucket(INTERVAL '15 minutes', r.event_ts) AS event_ts_15m,
                ROW_NUMBER() OVER (
                    PARTITION BY r.session_date, r.symbol, time_bucket(INTERVAL '15 minutes', r.event_ts)
                    ORDER BY r.event_ts DESC
                ) AS rn
            FROM raw_side r
        ),
        side_base AS (
            SELECT
                session_date,
                symbol,
                event_ts_15m AS event_ts,
                setup_label,
                alignment_score,
                active_side_gap,
                ce_trade_score_raw,
                pe_trade_score_raw,
                ce_trade_score_final,
                pe_trade_score_final,
                source_truth_state,
                pair_truth_state,
                freshness_class,
                data_completeness_pct,
                is_partial
            FROM side_bucketed
            WHERE rn = 1
        )
        SELECT
            b.*,
            COALESCE(r.regime_4h_bias_score_ce, 50.0) AS regime_4h_bias_score_ce,
            COALESCE(r.regime_4h_bias_score_pe, 50.0) AS regime_4h_bias_score_pe,
            COALESCE(r.regime_4h_structure_state_code, 0) AS regime_4h_structure_state_code,
            COALESCE(r.regime_4h_accept_reject_state_code, 0) AS regime_4h_accept_reject_state_code,
            COALESCE(r.regime_4h_effort_result_state_code, 0) AS regime_4h_effort_result_state_code,
            COALESCE(r.regime_4h_velocity_state_code, 0) AS regime_4h_velocity_state_code,
            COALESCE(r.regime_4h_volatility_norm_state_code, 0) AS regime_4h_volatility_norm_state_code,
            COALESCE(r.regime_4h_strength_score, 50.0) AS regime_4h_strength_score,
            COALESCE(r.is_partial, FALSE) AS regime_4h_is_partial,
            COALESCE(h.sponsor_1h_score_ce, 50.0) AS sponsor_1h_score_ce,
            COALESCE(h.sponsor_1h_score_pe, 50.0) AS sponsor_1h_score_pe,
            COALESCE(h.sponsor_1h_structure_state_code, 0) AS sponsor_1h_structure_state_code,
            COALESCE(h.sponsor_1h_accept_reject_state_code, 0) AS sponsor_1h_accept_reject_state_code,
            COALESCE(h.sponsor_1h_effort_result_state_code, 0) AS sponsor_1h_effort_result_state_code,
            COALESCE(h.sponsor_1h_velocity_state_code, 0) AS sponsor_1h_velocity_state_code,
            COALESCE(h.sponsor_1h_volatility_norm_state_code, 0) AS sponsor_1h_volatility_norm_state_code,
            COALESCE(h.sponsor_1h_strength_score, 50.0) AS sponsor_1h_strength_score,
            COALESCE(h.is_partial, FALSE) AS sponsor_1h_is_partial,
            COALESCE(a.anchor_15m_score_ce, 50.0) AS anchor_15m_score_ce,
            COALESCE(a.anchor_15m_score_pe, 50.0) AS anchor_15m_score_pe,
            COALESCE(a.anchor_15m_structure_state_code, 0) AS anchor_15m_structure_state_code,
            COALESCE(a.anchor_15m_accept_reject_state_code, 0) AS anchor_15m_accept_reject_state_code,
            COALESCE(a.anchor_15m_effort_result_state_code, 0) AS anchor_15m_effort_result_state_code,
            COALESCE(a.anchor_15m_velocity_state_code, 0) AS anchor_15m_velocity_state_code,
            COALESCE(a.anchor_15m_volatility_norm_state_code, 0) AS anchor_15m_volatility_norm_state_code,
            COALESCE(a.accept_zone_low, NULL) AS accept_zone_low,
            COALESCE(a.accept_zone_high, NULL) AS accept_zone_high,
            COALESCE(a.break_level, NULL) AS break_level,
            COALESCE(a.pullback_ref, NULL) AS pullback_ref,
            COALESCE(a.nearest_liquidity_above, NULL) AS nearest_liquidity_above,
            COALESCE(a.nearest_liquidity_below, NULL) AS nearest_liquidity_below,
            COALESCE(a.next_liquidity_above, NULL) AS next_liquidity_above,
            COALESCE(a.next_liquidity_below, NULL) AS next_liquidity_below,
            COALESCE(a.anchor_15m_setup_label, 'CONTINUATION_BASE') AS anchor_15m_setup_label,
            COALESCE(a.is_partial, FALSE) AS anchor_15m_is_partial,
            COALESCE(t.trigger_1m_score_ce, 50.0) AS trigger_1m_score_ce,
            COALESCE(t.trigger_1m_score_pe, 50.0) AS trigger_1m_score_pe,
            COALESCE(t.trigger_1m_flow_state_code, 0) AS trigger_1m_flow_state_code,
            COALESCE(t.trigger_1m_velocity_state_code, 0) AS trigger_1m_velocity_state_code,
            COALESCE(t.trigger_1m_effort_result_state_code, 0) AS trigger_1m_effort_result_state_code,
            COALESCE(t.trigger_1m_absorption_state_code, 0) AS trigger_1m_absorption_state_code,
            COALESCE(t.trigger_1m_vacuum_state_code, 0) AS trigger_1m_vacuum_state_code,
            COALESCE(t.is_partial, FALSE) AS trigger_1m_is_partial,
            COALESCE(l.liquidity_score_ce, 50.0) AS liquidity_score_ce,
            COALESCE(l.liquidity_score_pe, 50.0) AS liquidity_score_pe,
            COALESCE(l.tick_signed_volume_score, 50.0) AS tick_signed_volume_score,
            COALESCE(l.bvc_signed_flow_score, 50.0) AS bvc_signed_flow_score,
            COALESCE(l.delta_weighted_option_flow_score, 50.0) AS delta_weighted_option_flow_score,
            COALESCE(l.depth_pressure_score, 50.0) AS depth_pressure_score,
            COALESCE(l.absorption_score, 50.0) AS absorption_score,
            COALESCE(l.effort_result_score, 50.0) AS effort_result_score,
            COALESCE(l.flow_now_score, 50.0) AS flow_now_score,
            COALESCE(l.flow_accel_score, 50.0) AS flow_accel_score,
            COALESCE(l.flow_persistence_score, 50.0) AS flow_persistence_score,
            COALESCE(l.flow_exhaustion_score, 50.0) AS flow_exhaustion_score,
            COALESCE(l.vacuum_score, 50.0) AS vacuum_score,
            COALESCE(l.flow_toxicity_score, 50.0) AS flow_toxicity_score,
            COALESCE(qce.contract_quality_score, 50.0) AS ce_contract_quality_score,
            COALESCE(qce.dte_days, 7.0) AS ce_dte_days,
            COALESCE(qce.moneyness_bucket, 'ATM') AS ce_moneyness_bucket,
            COALESCE(qce.spread_pct, 0.02) AS ce_spread_pct,
            COALESCE(qce.slippage_budget_pct, 0.01) AS ce_slippage_budget_pct,
            COALESCE(qpe.contract_quality_score, 50.0) AS pe_contract_quality_score,
            COALESCE(qpe.dte_days, 7.0) AS pe_dte_days,
            COALESCE(qpe.moneyness_bucket, 'ATM') AS pe_moneyness_bucket,
            COALESCE(qpe.spread_pct, 0.02) AS pe_spread_pct,
            COALESCE(qpe.slippage_budget_pct, 0.01) AS pe_slippage_budget_pct
        FROM side_base b
        LEFT JOIN LATERAL (
            SELECT *
            FROM operator_regime_4h r
            WHERE UPPER(r.symbol) = b.symbol
              AND CAST(r.event_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(r.event_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) r ON TRUE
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
            FROM operator_underlying_15m a
            WHERE UPPER(a.symbol) = b.symbol
              AND CAST(a.event_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(a.event_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) a ON TRUE
        LEFT JOIN LATERAL (
            SELECT *
            FROM operator_trigger_1m t
            WHERE UPPER(t.symbol) = b.symbol
              AND CAST(t.event_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(t.event_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) t ON TRUE
        LEFT JOIN LATERAL (
            SELECT *
            FROM operator_liquidity_snapshot l
            WHERE UPPER(l.symbol) = b.symbol
              AND CAST(l.event_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(l.event_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) l ON TRUE
        LEFT JOIN LATERAL (
            SELECT contract_quality_score, dte_days, moneyness_bucket, spread_pct, slippage_budget_pct
            FROM operator_contract_quality q
            WHERE UPPER(q.symbol) = b.symbol
              AND UPPER(q.side) = 'CE'
              AND CAST(q.contract_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(q.contract_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) qce ON TRUE
        LEFT JOIN LATERAL (
            SELECT contract_quality_score, dte_days, moneyness_bucket, spread_pct, slippage_budget_pct
            FROM operator_contract_quality q
            WHERE UPPER(q.symbol) = b.symbol
              AND UPPER(q.side) = 'PE'
              AND CAST(q.contract_ts AS TIMESTAMP) <= b.event_ts
            ORDER BY CAST(q.contract_ts AS TIMESTAMP) DESC
            LIMIT 1
        ) qpe ON TRUE
    """


def build_operator_clean_training_frame(
    *,
    db_path: str | Path,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    symbols: str | Sequence[str] | None = None,
    horizon_bars: int = 4,
    target_multiple_1p2x: float = 1.2,
    target_multiple_1p3x: float = 1.3,
    target_multiple_1p5x: float = 1.5,
    target_multiple_1p7x: float = 1.7,
    target_multiple_2p0x: float = 2.0,
) -> pd.DataFrame:
    db = Path(str(db_path)).expanduser().resolve()
    symbol_list = _normalize_symbols(symbols)
    horizon = max(1, int(horizon_bars))
    horizon_minutes = int(horizon * 15)

    with duckdb.connect(str(db), read_only=True) as conn:
        bounds = resolve_bounds(conn, start_date, end_date)
        side_filter_sql, side_filter_params = _symbol_filter("s.symbol", symbol_list)

        base_sql = _base_snapshot_sql(side_filter_sql)
        query = f"""
            WITH base AS (
                {base_sql}
            ),
            base_ts AS (
                SELECT DISTINCT
                    session_date,
                    symbol,
                    event_ts
                FROM base
            ),
            atm_ranked AS (
                SELECT
                    b.event_ts AS event_ts,
                    b.session_date AS session_date,
                    b.symbol AS symbol,
                    UPPER(i.option_type) AS side,
                    CAST(i.ts AS TIMESTAMP) AS option_ts,
                    CAST(i.expiry_date AS DATE) AS expiry_date,
                    CAST(i.strike AS DOUBLE) AS strike,
                    CAST(i.open AS DOUBLE) AS option_open,
                    CAST(i.high AS DOUBLE) AS option_high,
                    CAST(i.low AS DOUBLE) AS option_low,
                    CAST(i.close AS DOUBLE) AS option_close,
                    CAST(i.vol AS DOUBLE) AS option_volume,
                    CAST(i.oi AS DOUBLE) AS option_oi,
                    CAST(i.underlying_price AS DOUBLE) AS underlying_price,
                    ROW_NUMBER() OVER (
                        PARTITION BY b.event_ts, b.session_date, b.symbol, UPPER(i.option_type)
                        ORDER BY
                            ABS(CAST(i.strike AS DOUBLE) - CAST(i.underlying_price AS DOUBLE)) ASC,
                            CAST(i.expiry_date AS DATE) ASC,
                            ABS(DATE_DIFF('second', CAST(i.ts AS TIMESTAMP), b.event_ts)) ASC,
                            COALESCE(i.vol, 0) DESC,
                            COALESCE(i.oi, 0) DESC
                    ) AS rn
                FROM base_ts b
                JOIN intraday_options_data i
                  ON UPPER(i.symbol) = b.symbol
                 AND CAST(i.date AS DATE) = b.session_date
                 AND time_bucket(INTERVAL '15 minutes', CAST(i.ts AS TIMESTAMP)) = b.event_ts
                WHERE 1 = 1
                  AND i.close IS NOT NULL
                  AND i.underlying_price IS NOT NULL
            ),
            atm AS (
                SELECT
                    event_ts,
                    session_date,
                    symbol,
                    side,
                    option_ts,
                    expiry_date,
                    strike,
                    option_open,
                    option_high,
                    option_low,
                    option_close,
                    option_volume,
                    option_oi,
                    underlying_price
                FROM atm_ranked
                WHERE rn = 1
            ),
            future_path AS (
                SELECT
                    a.symbol,
                    a.event_ts,
                    a.session_date,
                    a.side,
                    a.expiry_date,
                    a.strike,
                    a.option_close AS entry_option_close,
                    a.underlying_price,
                    CAST(f.ts AS TIMESTAMP) AS future_ts,
                    CAST(f.high AS DOUBLE) AS future_high,
                    CAST(f.low AS DOUBLE) AS future_low,
                    CAST(f.close AS DOUBLE) AS future_close
                FROM atm a
                JOIN intraday_options_data f
                  ON UPPER(f.symbol) = a.symbol
                 AND UPPER(f.option_type) = a.side
                 AND CAST(f.expiry_date AS DATE) = a.expiry_date
                 AND CAST(f.strike AS DOUBLE) = a.strike
                 AND CAST(f.date AS DATE) = a.session_date
                 AND CAST(f.ts AS TIMESTAMP) > a.option_ts
                 AND CAST(f.ts AS TIMESTAMP) <= a.event_ts + INTERVAL '{horizon_minutes} minutes'
                WHERE f.high IS NOT NULL
                  AND f.low IS NOT NULL
                  AND f.close IS NOT NULL
                  AND CAST(f.high AS DOUBLE) > 0
                  AND CAST(f.low AS DOUBLE) > 0
            ),
            future_agg AS (
                SELECT
                    symbol,
                    event_ts,
                    session_date,
                    side,
                    expiry_date,
                    strike,
                    MAX(future_high) AS option_max_next_n,
                    MIN(future_low) AS option_low_min_next_n,
                    MIN(CASE WHEN future_high >= entry_option_close * ? THEN future_ts END) AS first_touch_1p2_ts,
                    MIN(CASE WHEN future_high >= entry_option_close * ? THEN future_ts END) AS first_touch_1p3_ts,
                    MIN(CASE WHEN future_high >= entry_option_close * ? THEN future_ts END) AS first_touch_1p5_ts,
                    MIN(CASE WHEN future_high >= entry_option_close * ? THEN future_ts END) AS first_touch_1p7_ts,
                    MIN(CASE WHEN future_high >= entry_option_close * ? THEN future_ts END) AS first_touch_2p0_ts
                FROM future_path
                GROUP BY 1, 2, 3, 4, 5, 6
            ),
            future_labeled AS (
                SELECT
                    p.symbol,
                    p.event_ts,
                    p.session_date,
                    p.side,
                    p.expiry_date,
                    p.strike,
                    MIN(
                        CASE
                            WHEN a.first_touch_1p2_ts IS NULL OR p.future_ts <= a.first_touch_1p2_ts
                            THEN p.future_low
                        END
                    ) AS min_low_before_1p2,
                    MIN(
                        CASE
                            WHEN a.first_touch_1p3_ts IS NULL OR p.future_ts <= a.first_touch_1p3_ts
                            THEN p.future_low
                        END
                    ) AS min_low_before_1p3,
                    MIN(
                        CASE
                            WHEN a.first_touch_1p5_ts IS NULL OR p.future_ts <= a.first_touch_1p5_ts
                            THEN p.future_low
                        END
                    ) AS min_low_before_1p5,
                    MIN(
                        CASE
                            WHEN a.first_touch_1p7_ts IS NULL OR p.future_ts <= a.first_touch_1p7_ts
                            THEN p.future_low
                        END
                    ) AS min_low_before_1p7,
                    MIN(
                        CASE
                            WHEN a.first_touch_2p0_ts IS NULL OR p.future_ts <= a.first_touch_2p0_ts
                            THEN p.future_low
                        END
                    ) AS min_low_before_2p0
                FROM future_path p
                JOIN future_agg a
                  ON a.symbol = p.symbol
                 AND a.event_ts = p.event_ts
                 AND a.side = p.side
                 AND a.expiry_date = p.expiry_date
                 AND a.strike = p.strike
                GROUP BY 1, 2, 3, 4, 5, 6
            ),
            side_labels AS (
                SELECT
                    a.symbol,
                    a.event_ts,
                    a.session_date,
                    a.side,
                    a.option_ts,
                    a.expiry_date,
                    a.strike,
                    a.option_close,
                    a.option_volume,
                    a.option_oi,
                    a.underlying_price,
                    fa.option_max_next_n,
                    fa.option_low_min_next_n,
                    fa.first_touch_1p2_ts,
                    fa.first_touch_1p3_ts,
                    fa.first_touch_1p5_ts,
                    fa.first_touch_1p7_ts,
                    fa.first_touch_2p0_ts,
                    CASE
                        WHEN a.option_close > 0 AND fa.first_touch_1p2_ts IS NOT NULL
                        THEN DATE_DIFF('second', a.option_ts, fa.first_touch_1p2_ts) / 60.0
                        ELSE NULL
                    END AS minutes_to_1p2x,
                    CASE
                        WHEN a.option_close > 0 AND fa.first_touch_1p3_ts IS NOT NULL
                        THEN DATE_DIFF('second', a.option_ts, fa.first_touch_1p3_ts) / 60.0
                        ELSE NULL
                    END AS minutes_to_1p3x,
                    CASE
                        WHEN a.option_close > 0 AND fa.first_touch_1p5_ts IS NOT NULL
                        THEN DATE_DIFF('second', a.option_ts, fa.first_touch_1p5_ts) / 60.0
                        ELSE NULL
                    END AS minutes_to_1p5x,
                    CASE
                        WHEN a.option_close > 0 AND fa.first_touch_1p7_ts IS NOT NULL
                        THEN DATE_DIFF('second', a.option_ts, fa.first_touch_1p7_ts) / 60.0
                        ELSE NULL
                    END AS minutes_to_1p7x,
                    CASE
                        WHEN a.option_close > 0 AND fa.first_touch_2p0_ts IS NOT NULL
                        THEN DATE_DIFF('second', a.option_ts, fa.first_touch_2p0_ts) / 60.0
                        ELSE NULL
                    END AS minutes_to_2p0x,
                    CASE
                        WHEN a.option_close > 0 AND fl.min_low_before_1p2 IS NOT NULL
                        THEN ((fl.min_low_before_1p2 / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mae_before_1p2x_pct,
                    CASE
                        WHEN a.option_close > 0 AND fl.min_low_before_1p3 IS NOT NULL
                        THEN ((fl.min_low_before_1p3 / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mae_before_1p3x_pct,
                    CASE
                        WHEN a.option_close > 0 AND fl.min_low_before_1p5 IS NOT NULL
                        THEN ((fl.min_low_before_1p5 / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mae_before_1p5x_pct,
                    CASE
                        WHEN a.option_close > 0 AND fl.min_low_before_1p7 IS NOT NULL
                        THEN ((fl.min_low_before_1p7 / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mae_before_1p7x_pct,
                    CASE
                        WHEN a.option_close > 0 AND fl.min_low_before_2p0 IS NOT NULL
                        THEN ((fl.min_low_before_2p0 / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mae_before_2p0x_pct,
                    CASE
                        WHEN a.option_close > 0 AND fa.option_max_next_n IS NOT NULL
                        THEN ((fa.option_max_next_n / a.option_close) - 1.0) * 100.0
                        ELSE NULL
                    END AS mfe_next_n_pct
                FROM atm a
                LEFT JOIN future_agg fa
                  ON fa.symbol = a.symbol
                 AND fa.event_ts = a.event_ts
                 AND fa.side = a.side
                 AND fa.expiry_date = a.expiry_date
                 AND fa.strike = a.strike
                LEFT JOIN future_labeled fl
                  ON fl.symbol = a.symbol
                 AND fl.event_ts = a.event_ts
                 AND fl.side = a.side
                 AND fl.expiry_date = a.expiry_date
                 AND fl.strike = a.strike
            ),
            option_wide AS (
                SELECT
                    symbol,
                    event_ts,
                    MAX(CASE WHEN side = 'CE' THEN option_ts END) AS ce_option_ts,
                    MAX(CASE WHEN side = 'PE' THEN option_ts END) AS pe_option_ts,
                    MAX(CASE WHEN side = 'CE' THEN expiry_date END) AS ce_expiry_date,
                    MAX(CASE WHEN side = 'PE' THEN expiry_date END) AS pe_expiry_date,
                    MAX(CASE WHEN side = 'CE' THEN strike END) AS ce_strike,
                    MAX(CASE WHEN side = 'PE' THEN strike END) AS pe_strike,
                    MAX(CASE WHEN side = 'CE' THEN option_close END) AS ce_option_close,
                    MAX(CASE WHEN side = 'PE' THEN option_close END) AS pe_option_close,
                    MAX(CASE WHEN side = 'CE' THEN option_volume END) AS ce_option_volume,
                    MAX(CASE WHEN side = 'PE' THEN option_volume END) AS pe_option_volume,
                    MAX(CASE WHEN side = 'CE' THEN option_oi END) AS ce_option_oi,
                    MAX(CASE WHEN side = 'PE' THEN option_oi END) AS pe_option_oi,
                    MAX(CASE WHEN side = 'CE' THEN option_max_next_n END) AS ce_option_max_next_n,
                    MAX(CASE WHEN side = 'PE' THEN option_max_next_n END) AS pe_option_max_next_n,
                    MAX(CASE WHEN side = 'CE' THEN option_low_min_next_n END) AS ce_option_low_min_next_n,
                    MAX(CASE WHEN side = 'PE' THEN option_low_min_next_n END) AS pe_option_low_min_next_n,
                    MAX(CASE WHEN side = 'CE' THEN first_touch_1p2_ts END) AS ce_first_touch_1p2_ts,
                    MAX(CASE WHEN side = 'PE' THEN first_touch_1p2_ts END) AS pe_first_touch_1p2_ts,
                    MAX(CASE WHEN side = 'CE' THEN first_touch_1p3_ts END) AS ce_first_touch_1p3_ts,
                    MAX(CASE WHEN side = 'PE' THEN first_touch_1p3_ts END) AS pe_first_touch_1p3_ts,
                    MAX(CASE WHEN side = 'CE' THEN first_touch_1p5_ts END) AS ce_first_touch_1p5_ts,
                    MAX(CASE WHEN side = 'PE' THEN first_touch_1p5_ts END) AS pe_first_touch_1p5_ts,
                    MAX(CASE WHEN side = 'CE' THEN first_touch_1p7_ts END) AS ce_first_touch_1p7_ts,
                    MAX(CASE WHEN side = 'PE' THEN first_touch_1p7_ts END) AS pe_first_touch_1p7_ts,
                    MAX(CASE WHEN side = 'CE' THEN first_touch_2p0_ts END) AS ce_first_touch_2p0_ts,
                    MAX(CASE WHEN side = 'PE' THEN first_touch_2p0_ts END) AS pe_first_touch_2p0_ts,
                    MAX(CASE WHEN side = 'CE' THEN minutes_to_1p2x END) AS ce_minutes_to_1p2x,
                    MAX(CASE WHEN side = 'PE' THEN minutes_to_1p2x END) AS pe_minutes_to_1p2x,
                    MAX(CASE WHEN side = 'CE' THEN minutes_to_1p3x END) AS ce_minutes_to_1p3x,
                    MAX(CASE WHEN side = 'PE' THEN minutes_to_1p3x END) AS pe_minutes_to_1p3x,
                    MAX(CASE WHEN side = 'CE' THEN minutes_to_1p5x END) AS ce_minutes_to_1p5x,
                    MAX(CASE WHEN side = 'PE' THEN minutes_to_1p5x END) AS pe_minutes_to_1p5x,
                    MAX(CASE WHEN side = 'CE' THEN minutes_to_1p7x END) AS ce_minutes_to_1p7x,
                    MAX(CASE WHEN side = 'PE' THEN minutes_to_1p7x END) AS pe_minutes_to_1p7x,
                    MAX(CASE WHEN side = 'CE' THEN minutes_to_2p0x END) AS ce_minutes_to_2p0x,
                    MAX(CASE WHEN side = 'PE' THEN minutes_to_2p0x END) AS pe_minutes_to_2p0x,
                    MAX(CASE WHEN side = 'CE' THEN mae_before_1p2x_pct END) AS ce_mae_before_1p2x_pct,
                    MAX(CASE WHEN side = 'PE' THEN mae_before_1p2x_pct END) AS pe_mae_before_1p2x_pct,
                    MAX(CASE WHEN side = 'CE' THEN mae_before_1p3x_pct END) AS ce_mae_before_1p3x_pct,
                    MAX(CASE WHEN side = 'PE' THEN mae_before_1p3x_pct END) AS pe_mae_before_1p3x_pct,
                    MAX(CASE WHEN side = 'CE' THEN mae_before_1p5x_pct END) AS ce_mae_before_1p5x_pct,
                    MAX(CASE WHEN side = 'PE' THEN mae_before_1p5x_pct END) AS pe_mae_before_1p5x_pct,
                    MAX(CASE WHEN side = 'CE' THEN mae_before_1p7x_pct END) AS ce_mae_before_1p7x_pct,
                    MAX(CASE WHEN side = 'PE' THEN mae_before_1p7x_pct END) AS pe_mae_before_1p7x_pct,
                    MAX(CASE WHEN side = 'CE' THEN mae_before_2p0x_pct END) AS ce_mae_before_2p0x_pct,
                    MAX(CASE WHEN side = 'PE' THEN mae_before_2p0x_pct END) AS pe_mae_before_2p0x_pct,
                    MAX(CASE WHEN side = 'CE' THEN mfe_next_n_pct END) AS ce_mfe_next_n_pct,
                    MAX(CASE WHEN side = 'PE' THEN mfe_next_n_pct END) AS pe_mfe_next_n_pct,
                    MAX(underlying_price) AS underlying_close
                FROM side_labels
                GROUP BY 1, 2
            ),
            underlying_future_agg AS (
                SELECT
                    o.symbol,
                    o.event_ts,
                    o.underlying_close AS entry_underlying_price,
                    MAX(CAST(u.high AS DOUBLE)) AS underlying_future_high,
                    MIN(CAST(u.low AS DOUBLE)) AS underlying_future_low,
                    MAX(CAST(u.close AS DOUBLE)) AS underlying_future_max_close
                FROM option_wide o
                JOIN underlying_intraday_data_15m u
                  ON UPPER(u.symbol) = o.symbol
                 AND CAST(u.date AS DATE) = CAST(o.event_ts AS DATE)
                 AND CAST(u.ts AS TIMESTAMP) > o.event_ts
                 AND CAST(u.ts AS TIMESTAMP) <= o.event_ts + INTERVAL '{horizon_minutes} minutes'
                WHERE u.high IS NOT NULL
                  AND u.low IS NOT NULL
                  AND u.close IS NOT NULL
                GROUP BY 1, 2, 3
            ),
            underlying_future AS (
                SELECT
                    symbol,
                    event_ts,
                    underlying_close,
                    LEAD(underlying_close, 2) OVER (PARTITION BY symbol ORDER BY event_ts) AS underlying_close_fwd_2
                FROM option_wide
            )
            SELECT
                b.*,
                o.ce_option_ts,
                o.pe_option_ts,
                o.ce_expiry_date,
                o.pe_expiry_date,
                o.ce_strike,
                o.pe_strike,
                o.ce_option_close,
                o.pe_option_close,
                o.ce_option_volume,
                o.pe_option_volume,
                o.ce_option_oi,
                o.pe_option_oi,
                o.ce_option_max_next_n,
                o.pe_option_max_next_n,
                o.ce_option_low_min_next_n,
                o.pe_option_low_min_next_n,
                o.ce_first_touch_1p2_ts,
                o.pe_first_touch_1p2_ts,
                o.ce_first_touch_1p3_ts,
                o.pe_first_touch_1p3_ts,
                o.ce_first_touch_1p5_ts,
                o.pe_first_touch_1p5_ts,
                o.ce_first_touch_1p7_ts,
                o.pe_first_touch_1p7_ts,
                o.ce_first_touch_2p0_ts,
                o.pe_first_touch_2p0_ts,
                o.ce_minutes_to_1p2x,
                o.pe_minutes_to_1p2x,
                o.ce_minutes_to_1p3x,
                o.pe_minutes_to_1p3x,
                o.ce_minutes_to_1p5x,
                o.pe_minutes_to_1p5x,
                o.ce_minutes_to_1p7x,
                o.pe_minutes_to_1p7x,
                o.ce_minutes_to_2p0x,
                o.pe_minutes_to_2p0x,
                o.ce_mae_before_1p2x_pct,
                o.pe_mae_before_1p2x_pct,
                o.ce_mae_before_1p3x_pct,
                o.pe_mae_before_1p3x_pct,
                o.ce_mae_before_1p5x_pct,
                o.pe_mae_before_1p5x_pct,
                o.ce_mae_before_1p7x_pct,
                o.pe_mae_before_1p7x_pct,
                o.ce_mae_before_2p0x_pct,
                o.pe_mae_before_2p0x_pct,
                o.ce_mfe_next_n_pct,
                o.pe_mfe_next_n_pct,
                uf.underlying_close,
                uf.underlying_close_fwd_2,
                CASE
                    WHEN o.ce_option_close > 0 AND o.ce_first_touch_1p2_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_ce_1p2x,
                CASE
                    WHEN o.pe_option_close > 0 AND o.pe_first_touch_1p2_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_pe_1p2x,
                CASE
                    WHEN o.ce_option_close > 0 AND o.ce_first_touch_1p3_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_ce_1p3x,
                CASE
                    WHEN o.pe_option_close > 0 AND o.pe_first_touch_1p3_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_pe_1p3x,
                CASE
                    WHEN o.ce_option_close > 0 AND o.ce_first_touch_1p5_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_ce_1p5x,
                CASE
                    WHEN o.pe_option_close > 0 AND o.pe_first_touch_1p5_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_pe_1p5x,
                CASE
                    WHEN o.ce_option_close > 0 AND o.ce_first_touch_1p7_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_ce_1p7x,
                CASE
                    WHEN o.pe_option_close > 0 AND o.pe_first_touch_1p7_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_pe_1p7x,
                CASE
                    WHEN o.ce_option_close > 0 AND o.ce_first_touch_2p0_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_ce_2p0x,
                CASE
                    WHEN o.pe_option_close > 0 AND o.pe_first_touch_2p0_ts IS NOT NULL THEN 1
                    ELSE 0
                END AS y_pe_2p0x,
                CASE
                    WHEN uf.underlying_close > 0
                         AND (uf.underlying_close_fwd_2 / uf.underlying_close - 1.0) >= 0.0015
                    THEN 1 ELSE 0
                END AS y_underlying_up_2bar,
                CASE
                    WHEN uf.underlying_close > 0
                         AND (uf.underlying_close_fwd_2 / uf.underlying_close - 1.0) <= -0.0015
                    THEN 1 ELSE 0
                END AS y_underlying_down_2bar,
                CASE
                    WHEN ufa.entry_underlying_price > 0 AND ufa.underlying_future_high IS NOT NULL
                         AND ufa.underlying_future_low IS NOT NULL
                    THEN (ufa.underlying_future_high - ufa.underlying_future_low) / ufa.entry_underlying_price * 100.0
                    ELSE NULL
                END AS y_underlying_range_pct_4bar,
                CASE
                    WHEN ufa.entry_underlying_price > 0 AND ufa.underlying_future_max_close IS NOT NULL
                    THEN (ufa.underlying_future_max_close / ufa.entry_underlying_price - 1.0) * 100.0
                    ELSE NULL
                END AS y_underlying_mfe_pct_4bar,
                CASE
                    WHEN ufa.entry_underlying_price > 0 AND ufa.underlying_future_high IS NOT NULL
                         AND ufa.underlying_future_high >= ufa.entry_underlying_price * 1.003
                    THEN 1 ELSE 0
                END AS y_underlying_up_touch_30bp,
                CASE
                    WHEN ufa.entry_underlying_price > 0 AND ufa.underlying_future_low IS NOT NULL
                         AND ufa.underlying_future_low <= ufa.entry_underlying_price * 0.997
                    THEN 1 ELSE 0
                END AS y_underlying_down_touch_30bp
            FROM base b
            LEFT JOIN option_wide o
              ON o.symbol = b.symbol
             AND o.event_ts = b.event_ts
            LEFT JOIN underlying_future uf
              ON uf.symbol = b.symbol
             AND uf.event_ts = b.event_ts
            LEFT JOIN underlying_future_agg ufa
              ON ufa.symbol = b.symbol
             AND ufa.event_ts = b.event_ts
            WHERE o.ce_option_close IS NOT NULL
               OR o.pe_option_close IS NOT NULL
            ORDER BY b.symbol, b.event_ts
        """

        params: list[Any] = [
            bounds.start_date,
            bounds.end_date,
            *side_filter_params,
            float(target_multiple_1p2x),
            float(target_multiple_1p3x),
            float(target_multiple_1p5x),
            float(target_multiple_1p7x),
            float(target_multiple_2p0x),
        ]
        frame = conn.execute(query, params).fetchdf()

    if frame.empty:
        return frame
    frame["event_ts"] = pd.to_datetime(frame["event_ts"])
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    for col in (
        "ce_option_ts",
        "pe_option_ts",
        "ce_first_touch_1p2_ts",
        "pe_first_touch_1p2_ts",
        "ce_first_touch_1p3_ts",
        "pe_first_touch_1p3_ts",
        "ce_first_touch_1p5_ts",
        "pe_first_touch_1p5_ts",
        "ce_first_touch_1p7_ts",
        "pe_first_touch_1p7_ts",
        "ce_first_touch_2p0_ts",
        "pe_first_touch_2p0_ts",
    ):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], errors="coerce")
    frame = ensure_ladder_outcome_columns(frame)
    frame = attach_mtf_rvol_mechanics(
        frame,
        db_path=db,
        symbols=symbol_list,
    )
    try:
        frame = _attach_underlying_ohlcv_features(frame, db, lookback_bars=14)
    except Exception as exc:
        import logging
        logging.getLogger("training_dataset").warning(
            "_attach_underlying_ohlcv_features failed: %s. OHLCV features will be zeros.", exc
        )
    return add_mechanics_sample_weights(frame, horizon_bars=horizon)


def load_latest_operator_snapshot(
    *,
    db_path: str | Path,
    lookback_days: int = 7,
    symbols: str | Sequence[str] | None = None,
) -> pd.DataFrame:
    db = Path(str(db_path)).expanduser().resolve()
    symbol_list = _normalize_symbols(symbols)
    lookback = max(1, int(lookback_days))

    with duckdb.connect(str(db), read_only=True) as conn:
        end_date = date.today()
        start_date = end_date - timedelta(days=lookback)
        side_filter_sql, side_filter_params = _symbol_filter("s.symbol", symbol_list)
        base_sql = _base_snapshot_sql(side_filter_sql)
        query = f"""
            WITH base AS (
                {base_sql}
            ),
            ranked AS (
                SELECT
                    base.*,
                    ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY event_ts DESC) AS rn
                FROM base
            )
            SELECT *
            FROM ranked
            WHERE rn = 1
            ORDER BY symbol
        """
        params: list[Any] = [start_date, end_date, *side_filter_params]
        frame = conn.execute(query, params).fetchdf()

        if frame.empty:
            return frame
        frame["event_ts"] = pd.to_datetime(frame["event_ts"])
        frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
        try:
            frame = _attach_underlying_ohlcv_features(frame, db, lookback_bars=14)
        except Exception:
            pass
        return frame


def _attach_underlying_ohlcv_features(
    frame: pd.DataFrame,
    db_path: str | Path,
    *,
    lookback_bars: int = 14,
) -> pd.DataFrame:
    min_date = frame["session_date"].min() - timedelta(days=5)
    max_date = frame["session_date"].max()
    symbols = list(frame["symbol"].unique())
    sym_filter = ", ".join(f"'{s}'" for s in symbols)

    with duckdb.connect(str(db_path), read_only=True) as uconn:
        raw = uconn.execute(
            f"""
            SELECT symbol, ts, open, high, low, close, vol
            FROM underlying_intraday_data_15m
            WHERE symbol IN ({sym_filter})
              AND date BETWEEN '{min_date}' AND '{max_date}'
            ORDER BY symbol, ts
            """
        ).fetchdf()
    if raw.empty:
        return frame

    raw = raw.sort_values(["symbol", "ts"]).reset_index(drop=True)
    ohlcv: dict[str, list[float]] = {col: [] for col in [
        "return_1b", "return_2b", "return_4b",
        "atr_ratio_5b", "atr_ratio_10b",
        "vwap_distance_pct", "rsi_14", "bb_pct_b", "volume_surge_flag",
    ]}

    for _, row in frame.iterrows():
        sym = row["symbol"]
        ets = row["event_ts"]
        sub = raw[(raw["symbol"] == sym) & (raw["ts"] < ets)].tail(lookback_bars)
        if len(sub) < 4:
            for col in ohlcv:
                ohlcv[col].append(0.0)
            continue

        c0 = float(sub["close"].iloc[-1]) if len(sub) >= 1 else 0.0
        c1 = float(sub["close"].iloc[-2]) if len(sub) >= 2 else c0
        c2 = float(sub["close"].iloc[-3]) if len(sub) >= 3 else c1
        c4 = float(sub["close"].iloc[-5]) if len(sub) >= 5 else c2

        r1 = max(-1.0, min(1.0, (c0 / c1 - 1.0) / 1.0)) if c1 > 0 else 0.0
        r2 = max(-1.0, min(1.0, (c0 / c2 - 1.0) / 1.5)) if c2 > 0 else 0.0
        r4 = max(-1.0, min(1.0, (c0 / c4 - 1.0) / 2.5)) if c4 > 0 else 0.0

        recent = sub.tail(5)
        atr_5 = (recent["high"].astype(float) - recent["low"].astype(float)).abs().mean() if len(recent) >= 5 else 0.0
        recent10 = sub.tail(10)
        atr_10 = (recent10["high"].astype(float) - recent10["low"].astype(float)).abs().mean() if len(recent10) >= 10 else 0.0
        atr5_norm = min(1.0, atr_5 / 3.0) if c0 > 0 else 0.0
        atr10_norm = min(1.0, atr_10 / 3.0) if c0 > 0 else 0.0

        vwap = (sub["close"].astype(float) * sub["vol"].astype(float)).sum() / max(sub["vol"].astype(float).sum(), 1.0)
        vwap_dist = max(-2.0, min(2.0, (c0 / vwap - 1.0) / 2.0)) if vwap > 0 else 0.0

        gains = sub["close"].diff().clip(lower=0).dropna()
        losses = -sub["close"].diff().clip(upper=0).dropna()
        avg_gain = gains.tail(14).mean() if len(gains) >= 14 else gains.mean() if len(gains) > 0 else 0.0
        avg_loss = losses.tail(14).mean() if len(losses) >= 14 else losses.mean() if len(losses) > 0 else 1e-6
        rs = avg_gain / max(avg_loss, 1e-6)
        rsi_raw = 100.0 - 100.0 / (1.0 + rs)
        rsi_norm = max(0.0, min(1.0, rsi_raw / 100.0 if rsi_raw > 1.0 else rsi_raw))

        sma20 = sub["close"].astype(float).tail(20).mean() if len(sub) >= 20 else c0
        std20 = sub["close"].astype(float).tail(20).std() if len(sub) >= 20 else 0.0
        bb_pct = max(0.0, min(1.0, (c0 - (sma20 - 2.0 * std20)) / max(4.0 * std20, 1e-6))) if std20 > 0 else 0.5

        vol_series = sub["vol"].astype(float)
        current_vol = float(sub["vol"].iloc[-1]) if len(sub) >= 1 else 0.0
        median_vol = vol_series.median() if len(vol_series) > 0 else 0.0
        surge = 1.0 if median_vol > 0 and current_vol > 2.0 * median_vol else 0.0

        ohlcv["return_1b"].append(r1)
        ohlcv["return_2b"].append(r2)
        ohlcv["return_4b"].append(r4)
        ohlcv["atr_ratio_5b"].append(atr5_norm)
        ohlcv["atr_ratio_10b"].append(atr10_norm)
        ohlcv["vwap_distance_pct"].append(vwap_dist)
        ohlcv["rsi_14"].append(rsi_norm)
        ohlcv["bb_pct_b"].append(bb_pct)
        ohlcv["volume_surge_flag"].append(surge)

    for col, values in ohlcv.items():
        frame[col] = values
    return frame


def split_symbol_stratified(
    frame: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo_bars: int = 0,
) -> dict[str, pd.DataFrame]:
    """
    Chronological split per symbol, then concatenated.
    Each symbol's rows are split chronologically into train/val/test.
    Symbols with <3 rows go entirely to train (too few for 3-way split).
    """
    if frame.empty or "symbol" not in frame.columns:
        return split_chronological(frame, train_frac=train_frac, val_frac=val_frac, embargo_bars=embargo_bars)

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    for sym, grp in frame.groupby("symbol"):
        grp = grp.sort_values("event_ts").reset_index(drop=True)
        n = len(grp)
        if n < 3:
            train_parts.append(grp)
            continue
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac))
        train_parts.append(grp.iloc[:n_train])
        val_parts.append(grp.iloc[n_train : n_train + n_val])
        test_parts.append(grp.iloc[n_train + n_val :])

    out = {
        "train": pd.concat(train_parts, ignore_index=True).sort_values(["event_ts", "symbol"]).reset_index(drop=True),
        "val": pd.concat(val_parts, ignore_index=True).sort_values(["event_ts", "symbol"]).reset_index(drop=True),
        "test": pd.concat(test_parts, ignore_index=True).sort_values(["event_ts", "symbol"]).reset_index(drop=True),
    }
    return _apply_embargo(out, embargo_bars=embargo_bars)


def split_chronological(
    frame: pd.DataFrame,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo_bars: int = 0,
) -> dict[str, pd.DataFrame]:
    if frame.empty:
        empty = frame.copy()
        return {"train": empty, "val": empty, "test": empty}

    date_values = sorted(pd.to_datetime(frame["session_date"]).dt.date.unique().tolist())
    if len(date_values) < 3:
        # Fallback split by rows when date cardinality is too low.
        ordered = frame.sort_values(["event_ts", "symbol"]).reset_index(drop=True)
        n = len(ordered)
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac))
        n_test_start = min(n, n_train + n_val)
        out = {
            "train": ordered.iloc[:n_train].reset_index(drop=True),
            "val": ordered.iloc[n_train:n_test_start].reset_index(drop=True),
            "test": ordered.iloc[n_test_start:].reset_index(drop=True),
        }
        return _apply_embargo(out, embargo_bars=embargo_bars)

    n_dates = len(date_values)
    n_train_dates = max(1, int(n_dates * train_frac))
    n_val_dates = max(1, int(n_dates * val_frac))
    n_test_dates = max(1, n_dates - n_train_dates - n_val_dates)

    # Ensure all three splits have at least one date.
    if n_train_dates + n_val_dates + n_test_dates > n_dates:
        n_train_dates = max(1, n_dates - 2)
        n_val_dates = 1
        n_test_dates = 1

    train_dates = set(date_values[:n_train_dates])
    val_dates = set(date_values[n_train_dates : n_train_dates + n_val_dates])
    test_dates = set(date_values[n_train_dates + n_val_dates :])

    out = {
        "train": frame[pd.to_datetime(frame["session_date"]).dt.date.isin(train_dates)].copy(),
        "val": frame[pd.to_datetime(frame["session_date"]).dt.date.isin(val_dates)].copy(),
        "test": frame[pd.to_datetime(frame["session_date"]).dt.date.isin(test_dates)].copy(),
    }
    for key in out:
        out[key] = out[key].sort_values(["event_ts", "symbol"]).reset_index(drop=True)
    return _apply_embargo(out, embargo_bars=embargo_bars)


def _apply_embargo(split: dict[str, pd.DataFrame], *, embargo_bars: int) -> dict[str, pd.DataFrame]:
    bars = max(0, int(embargo_bars))
    if bars <= 0:
        return split
    if "event_ts" not in split["train"].columns:
        return split

    original = {key: val.copy() for key, val in split.items()}
    embargo_delta = pd.Timedelta(minutes=15 * bars)
    out = {key: val.copy() for key, val in split.items()}

    if not out["val"].empty and not out["train"].empty:
        val_min = pd.to_datetime(out["val"]["event_ts"], errors="coerce").min()
        if pd.notna(val_min):
            out["train"] = out["train"].loc[pd.to_datetime(out["train"]["event_ts"], errors="coerce") < (val_min - embargo_delta)].copy()
    if not out["test"].empty and not out["val"].empty:
        test_min = pd.to_datetime(out["test"]["event_ts"], errors="coerce").min()
        if pd.notna(test_min):
            out["val"] = out["val"].loc[pd.to_datetime(out["val"]["event_ts"], errors="coerce") < (test_min - embargo_delta)].copy()

    # Small ad-hoc research frames can be too short for a purge gap. Preserve
    # coverage rather than silently returning an empty train/validation split.
    if out["train"].empty or out["val"].empty:
        return original
    for key in out:
        out[key] = out[key].sort_values(["event_ts", "symbol"]).reset_index(drop=True)
    return out
