from __future__ import annotations

from datetime import date as date_type
from datetime import datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pytest

import predictor as predictor_module
import sequence_builder
from predictor import PredictionEngine
from settings import DB_TABLE_NAME, INTRADAY_TABLE_NAME


def _create_intraday_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"""
        CREATE TABLE {INTRADAY_TABLE_NAME} (
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            option_type VARCHAR,
            expiry_date DATE,
            strike DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            underlying_price DOUBLE,
            source VARCHAR
        )
        """
    )


def _create_options_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"""
        CREATE TABLE {DB_TABLE_NAME} (
            date DATE,
            symbol VARCHAR,
            option_type VARCHAR,
            expiry_date DATE,
            final_expiry DATE,
            strike DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            underlying_price DOUBLE
        )
        """
    )


def _create_guard_seed_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE live_intraday_guard_seed (
            ts_epoch DOUBLE,
            ts TIMESTAMP,
            date DATE,
            symbol VARCHAR,
            option_type VARCHAR,
            expiry_date DATE,
            strike DOUBLE,
            close DOUBLE,
            vol DOUBLE,
            oi DOUBLE,
            underlying_price DOUBLE,
            source VARCHAR,
            quote_source VARCHAR,
            seed_kind VARCHAR,
            signal_seq INTEGER
        )
        """
        )


def test_resolve_auto_entry_config_applies_segment_specific_overrides() -> None:
    engine = PredictionEngine()

    stock_cfg = engine._resolve_auto_entry_config("RELIANCE")
    index_cfg = engine._resolve_auto_entry_config("NIFTY")
    disabled_cfg = engine._resolve_auto_entry_config("RELIANCE", use_optimized_settings=False)

    assert stock_cfg["segment_type"] == "STOCK"
    assert stock_cfg["max_moneyness_dist"] == pytest.approx(0.02)
    assert stock_cfg["entry_price_min"] == pytest.approx(8.0)
    assert stock_cfg["entry_price_max"] == pytest.approx(300.0)
    assert index_cfg["segment_type"] == "INDEX"
    assert index_cfg["max_moneyness_dist"] == pytest.approx(0.03)
    assert index_cfg["entry_price_min"] == pytest.approx(5.0)
    assert index_cfg["entry_price_max"] == pytest.approx(450.0)
    assert disabled_cfg["enabled"] is False


def test_latest_intraday_contract_overlay_prefers_fresh_exact_contract_quote(tmp_path: Path) -> None:
    db_path = tmp_path / "overlay.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_intraday_table(con)
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES
                ('2026-03-16 15:29:55.287', '2026-03-16', 'NIFTY', 'CE', '2026-03-17', 23150, 273.7, 100.0, 90.0, 23355.5, 'LIVE_GATEWAY'),
                ('2026-03-17 09:01:51.439', '2026-03-17', 'NIFTY', 'CE', '2026-03-17', 23150, 270.9, 206041160.0, 1435460.0, 23506.35, 'LIVE_GATEWAY')
            """
        )

        overlay = PredictionEngine._latest_intraday_contract_overlay(
            con,
            symbol="NIFTY",
            option_type="CE",
            resolved_expiry="2026-03-17",
            adjusted_strike=23150.0,
        )
    finally:
        con.close()

    assert overlay["current_price"] == pytest.approx(270.9)
    assert overlay["contract_volume"] == pytest.approx(206041160.0)
    assert overlay["contract_oi"] == pytest.approx(1435460.0)
    assert overlay["underlying_price"] == pytest.approx(23506.35)
    assert overlay["contract_updated_at"].startswith("2026-03-17T09:01:51.439")
    assert overlay["underlying_updated_at"].startswith("2026-03-17T09:01:51.439")
    assert overlay["contract_quote_source_used"] == "LIVE_GATEWAY"
    assert overlay["contract_quote_match_type"] == "exact_intraday"


def test_latest_intraday_contract_overlay_requires_exact_contract_match(tmp_path: Path) -> None:
    db_path = tmp_path / "overlay_empty.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_intraday_table(con)
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES
                ('2026-03-17 15:29:52.426', '2026-03-17', 'BANKNIFTY', 'CE', '2026-03-30', 54700, 1018.2, 973710.0, 78390.0, 54846.8, 'LIVE_GATEWAY')
            """
        )

        overlay = PredictionEngine._latest_intraday_contract_overlay(
            con,
            symbol="BANKNIFTY",
            option_type="CE",
            resolved_expiry="2026-03-30",
            adjusted_strike=54800.0,
        )
    finally:
        con.close()

    assert overlay == {}


def test_predict_auto_prefers_same_day_intraday_contract_when_ladder_is_sparse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "predict_auto_sparse.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_options_table(con)
        _create_intraday_table(con)
        con.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME}
            VALUES
                ('2026-03-17', 'NIFTY', 'CE', '2026-03-24', '2026-03-24', 23800, 150.0, 1200.0, 950.0, 23558.8)
            """
        )
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'CE', '2026-03-24', 23600, 256.4, 1000.0, 800.0, 23643.85, 'LIVE_GATEWAY'),
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'CE', '2026-03-24', 23650, 229.15, 1300.0, 910.0, 23643.85, 'LIVE_GATEWAY')
            """
        )
    finally:
        con.close()

    monkeypatch.setattr(predictor_module, "DB_PATH", str(db_path))

    engine = PredictionEngine()
    engine.is_loaded = True
    monkeypatch.setattr(engine, "_quick_unique_days", lambda symbol, lookback_days: 100)
    monkeypatch.setattr(engine, "_strike_step_for_symbol", lambda symbol: 50.0)
    monkeypatch.setattr(
        engine,
        "_effective_thresholds",
        lambda: {
            "direction": 0.6,
            "spike": 0.55,
            "score": 0.34,
            "min_gain": 2.5,
            "rr_ratio": 1.05,
            "max_stop_pct": 5.0,
        },
    )
    monkeypatch.setattr(engine, "_segment_threshold_overrides", lambda option_preds: {})
    monkeypatch.setattr(
        engine,
        "_compute_atm_cepe_corr_snapshot",
        lambda **kwargs: {"price_corr": 0.0, "obv_corr": 0.0, "ema_corr": 0.0, "observations": 0},
    )
    monkeypatch.setattr(
        engine,
        "predict",
        lambda **kwargs: {
            "meta": {"data_source": "INTRADAY"},
            "predictions": {
                "CE": {
                    3: {
                        "gain": 0.8,
                        "stop": -0.6,
                        "direction": 0.71,
                        "spike": 0.66,
                        "spike_score": 0.72,
                        "rr_ratio": 1.33,
                        "segment_key": "INTRADAY_INDEX_15M",
                        "days_used": 45,
                    }
                }
            },
        },
    )

    out = engine.predict_auto(
        symbol="NIFTY",
        option_type="CE",
        target_expiry="2026-03-24",
        use_optimized_settings=False,
        atm_corr_profile="off",
    )

    assert out["latest_trade_date"] == "2026-03-18"
    assert out["contract_trade_date_used"] == "2026-03-18"
    assert out["trade_date_fallback_reason"] == "intraday_distinct_strikes_lt_4"
    assert out["intraday_distinct_strikes_used"] == 2
    assert out["same_day_intraday_contract_rows"] == 2
    assert out["requested_strike"] == pytest.approx(23700.0)
    assert out["adjusted_strike"] == pytest.approx(23650.0)
    assert out["resolved_strike_steps"] == pytest.approx(1.0)
    assert out["current_price"] == pytest.approx(229.15)
    assert out["underlying_price"] == pytest.approx(23643.85)
    assert out["contract_updated_at"].startswith("2026-03-18T10:13:10.012")
    assert out["contract_quote_source_used"] == "LIVE_GATEWAY"
    assert out["contract_quote_match_type"] == "nearest_intraday_reanchor"
    assert out["auto_entry_segment_profile"] == "INDEX"


def test_predict_auto_last_intraday_fallback_keeps_nearest_non_expired_expiry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    today = date_type.today()
    fresh_expiry = today + timedelta(days=7)
    old_expiry = today - timedelta(days=35)
    now_dt = datetime.now().replace(microsecond=0)
    db_path = tmp_path / "predict_auto_intraday_fallback_expiry.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_options_table(con)
        _create_intraday_table(con)
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES
                (?, ?, 'SENSEX', 'CE', ?, 78500, 210.0, 1200.0, 950.0, 78420.0, 'LIVE_GATEWAY'),
                (?, ?, 'SENSEX', 'CE', ?, 78600, 196.0, 1100.0, 910.0, 78420.0, 'LIVE_GATEWAY'),
                (?, ?, 'SENSEX', 'CE', ?, 78500, 88.0, 800.0, 700.0, 77110.0, 'LIVE_GATEWAY')
            """,
            [
                now_dt,
                today,
                fresh_expiry,
                now_dt,
                today,
                fresh_expiry,
                now_dt - timedelta(days=30),
                today - timedelta(days=30),
                old_expiry,
            ],
        )
    finally:
        con.close()

    monkeypatch.setattr(predictor_module, "DB_PATH", str(db_path))

    engine = PredictionEngine()
    engine.is_loaded = True
    monkeypatch.setattr(engine, "_quick_unique_days", lambda symbol, lookback_days: 100)
    monkeypatch.setattr(engine, "_strike_step_for_symbol", lambda symbol: 100.0)
    monkeypatch.setattr(
        engine,
        "_effective_thresholds",
        lambda: {
            "direction": 0.6,
            "spike": 0.55,
            "score": 0.34,
            "min_gain": 2.5,
            "rr_ratio": 1.05,
            "max_stop_pct": 5.0,
        },
    )
    monkeypatch.setattr(engine, "_segment_threshold_overrides", lambda option_preds: {})
    monkeypatch.setattr(
        engine,
        "_compute_atm_cepe_corr_snapshot",
        lambda **kwargs: {"price_corr": 0.0, "obv_corr": 0.0, "ema_corr": 0.0, "observations": 0},
    )
    monkeypatch.setattr(
        engine,
        "predict",
        lambda **kwargs: {
            "meta": {"data_source": "INTRADAY"},
            "predictions": {
                "CE": {
                    1: {
                        "gain": 0.8,
                        "stop": -0.6,
                        "direction": 0.71,
                        "spike": 0.66,
                        "spike_score": 0.72,
                        "rr_ratio": 1.33,
                        "segment_key": "INTRADAY_INDEX_15M",
                        "days_used": 45,
                    }
                }
            },
        },
    )

    out = engine.predict_auto(
        symbol="SENSEX",
        option_type="CE",
        use_optimized_settings=False,
        atm_corr_profile="off",
        intraday_snapshot_min_distinct_strikes=4,
    )

    assert out["latest_trade_date"] == str(today)
    assert out["trade_date_fallback_reason"] == "intraday_distinct_strikes_lt_4"
    assert out["selected_expiry"] == str(fresh_expiry)


def test_predict_auto_uses_intraday_15m_compatible_pairing_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "predict_auto_pairing.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_options_table(con)
        _create_intraday_table(con)
        con.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME}
            VALUES
                ('2026-03-17', 'NIFTY', 'CE', '2026-03-24', '2026-03-24', 23650, 210.0, 1200.0, 950.0, 23558.8)
            """
        )
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'CE', '2026-03-24', 23600, 256.4, 1000.0, 800.0, 23643.85, 'LIVE_GATEWAY'),
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'PE', '2026-03-24', 23600, 181.4, 900.0, 700.0, 23643.85, 'LIVE_GATEWAY'),
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'CE', '2026-03-24', 23650, 229.15, 1300.0, 910.0, 23643.85, 'LIVE_GATEWAY'),
                ('2026-03-18 10:13:10.012', '2026-03-18', 'NIFTY', 'PE', '2026-03-24', 23650, 205.15, 1100.0, 860.0, 23643.85, 'LIVE_GATEWAY')
            """
        )
    finally:
        con.close()

    monkeypatch.setattr(predictor_module, "DB_PATH", str(db_path))

    engine = PredictionEngine()
    engine.is_loaded = True
    monkeypatch.setattr(engine, "_quick_unique_days", lambda symbol, lookback_days: 100)
    monkeypatch.setattr(engine, "_strike_step_for_symbol", lambda symbol: 50.0)
    monkeypatch.setattr(
        engine,
        "_effective_thresholds",
        lambda: {
            "direction": 0.6,
            "spike": 0.55,
            "score": 0.34,
            "min_gain": 2.5,
            "rr_ratio": 1.05,
            "max_stop_pct": 5.0,
        },
    )
    monkeypatch.setattr(engine, "_segment_threshold_overrides", lambda option_preds: {})
    monkeypatch.setattr(
        engine,
        "_compute_atm_cepe_corr_snapshot",
        lambda **kwargs: {"price_corr": 0.0, "obv_corr": 0.0, "ema_corr": 0.0, "observations": 0},
    )
    monkeypatch.setattr(
        engine,
        "predict",
        lambda **kwargs: {
            "meta": {"data_source": "INTRADAY"},
            "predictions": {
                "CE": {
                    3: {
                        "gain": 0.8,
                        "stop": -0.6,
                        "direction": 0.71,
                        "spike": 0.66,
                        "spike_score": 0.72,
                        "rr_ratio": 1.33,
                        "segment_key": "INTRADAY_INDEX_15M",
                        "days_used": 45,
                    }
                }
            },
        },
    )

    out = engine.predict_auto(
        symbol="NIFTY",
        option_type="CE",
        target_expiry="2026-03-24",
        use_optimized_settings=False,
        atm_corr_profile="off",
        intraday_snapshot_min_distinct_strikes=2,
    )

    assert out["latest_trade_date"] == "2026-03-18"
    assert out["ce_pe_pairing_source"] == predictor_module.INTRADAY_PAIRING_SOURCE_LABEL
    assert out["ce_pe_pairing_ratio"] == pytest.approx(1.0)
    assert out["ce_strike_count"] == 2
    assert out["pe_strike_count"] == 2
    assert out["paired_strike_count"] == 2


def test_predict_auto_uses_recent_guard_seed_sidecar_for_same_day_contract_lookup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    today = date_type.today()
    expiry = today + timedelta(days=5)
    now_dt = datetime.now().replace(microsecond=0)
    db_path = tmp_path / "predict_auto_guard_seed.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_options_table(con)
        _create_intraday_table(con)
        _create_guard_seed_table(con)
        con.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME}
            VALUES (?, 'NIFTY', 'CE', ?, ?, 23650, 150.0, 1200.0, 950.0, 23103.85)
            """,
            [today - timedelta(days=1), expiry, expiry],
        )
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES (?, ?, 'NIFTY', 'CE', ?, 23650, 229.15, 1300.0, 910.0, 23103.85, 'LIVE_GATEWAY')
            """,
            [now_dt, today, expiry],
        )
        seed_rows = [
            (now_dt.timestamp() - 5.0, now_dt - timedelta(seconds=5), today, "NIFTY", "CE", expiry, 23100.0, 240.0, 5000.0, 4000.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
            (now_dt.timestamp() - 5.0, now_dt - timedelta(seconds=5), today, "NIFTY", "CE", expiry, 23050.0, 252.0, 5500.0, 4200.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
            (now_dt.timestamp() - 5.0, now_dt - timedelta(seconds=5), today, "NIFTY", "CE", expiry, 23150.0, 210.0, 6000.0, 4300.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
        ]
        con.executemany(
            """
            INSERT INTO live_intraday_guard_seed
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )
    finally:
        con.close()

    monkeypatch.setattr(predictor_module, "DB_PATH", str(db_path))

    engine = PredictionEngine()
    engine.is_loaded = True
    monkeypatch.setattr(engine, "_quick_unique_days", lambda symbol, lookback_days: 100)
    monkeypatch.setattr(engine, "_strike_step_for_symbol", lambda symbol: 50.0)
    monkeypatch.setattr(
        engine,
        "_effective_thresholds",
        lambda: {
            "direction": 0.6,
            "spike": 0.55,
            "score": 0.34,
            "min_gain": 2.5,
            "rr_ratio": 1.05,
            "max_stop_pct": 5.0,
        },
    )
    monkeypatch.setattr(engine, "_segment_threshold_overrides", lambda option_preds: {})
    monkeypatch.setattr(
        engine,
        "_compute_atm_cepe_corr_snapshot",
        lambda **kwargs: {"price_corr": 0.0, "obv_corr": 0.0, "ema_corr": 0.0, "observations": 0},
    )
    monkeypatch.setattr(
        engine,
        "predict",
        lambda **kwargs: {
            "meta": {"data_source": "INTRADAY"},
            "predictions": {
                "CE": {
                    3: {
                        "gain": 0.8,
                        "stop": -0.6,
                        "direction": 0.71,
                        "spike": 0.66,
                        "spike_score": 0.72,
                        "rr_ratio": 1.33,
                        "segment_key": "INTRADAY_INDEX_15M",
                        "days_used": 45,
                    }
                }
            },
        },
    )

    out = engine.predict_auto(
        symbol="NIFTY",
        option_type="CE",
        target_expiry=str(expiry),
        use_optimized_settings=False,
        atm_corr_profile="off",
    )

    assert out["latest_trade_date"] == str(today)
    assert out["contract_trade_date_used"] == str(today)
    assert out["trade_date_fallback_reason"] == ""
    assert out["intraday_distinct_strikes_used"] == 4
    assert out["same_day_intraday_contract_rows"] == 4
    assert out["requested_strike"] == pytest.approx(23250.0)
    assert out["adjusted_strike"] == pytest.approx(23150.0)
    assert out["resolved_strike_steps"] == pytest.approx(2.0)
    assert out["current_price"] == pytest.approx(210.0)
    assert out["contract_quote_source_used"] == "DHAN_WS_LIVE"
    assert out["contract_quote_match_type"] == "nearest_intraday_reanchor"


def test_prepare_recent_feature_frame_reuses_short_ttl_engineered_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = PredictionEngine()
    raw_df = pl.DataFrame(
        {
            "symbol": ["NIFTY"],
            "option_type": ["CE"],
            "date": [date_type(2026, 3, 30)],
            "moneyness_bucket": [0],
        }
    )
    call_count = {"engineer": 0}

    class _FakeDataEngine:
        def engineer_all_features(self, df: pl.DataFrame, min_expiry_rows_override=None) -> pl.DataFrame:
            call_count["engineer"] += 1
            return df

    engine.data_engine = _FakeDataEngine()
    monkeypatch.setattr(
        engine,
        "_fetch_recent_data",
        lambda symbol, lookback_days: (
            setattr(engine, "_last_fetch_source", "INTRADAY_TEST") or raw_df
        ),
    )
    monkeypatch.setattr(engine, "_apply_intraday_rollup_if_enabled", lambda df: df)
    monkeypatch.setattr(engine, "_augment_ultra_runtime_context_features", lambda df, time_col: df)

    first_df, first_source, first_err = engine._prepare_recent_feature_frame(
        symbol="NIFTY",
        lookback_days=30,
    )
    second_df, second_source, second_err = engine._prepare_recent_feature_frame(
        symbol="NIFTY",
        lookback_days=30,
    )

    assert first_err == ""
    assert second_err == ""
    assert first_source == "INTRADAY_TEST"
    assert second_source == "INTRADAY_TEST"
    assert first_df.to_dicts() == raw_df.to_dicts()
    assert second_df.to_dicts() == raw_df.to_dicts()
    assert call_count["engineer"] == 1


def test_predict_auto_ignores_stale_guard_seed_sidecar_rows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    today = date_type.today()
    expiry = today + timedelta(days=5)
    now_dt = datetime.now().replace(microsecond=0)
    db_path = tmp_path / "predict_auto_guard_seed_stale.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        _create_options_table(con)
        _create_intraday_table(con)
        _create_guard_seed_table(con)
        con.execute(
            f"""
            INSERT INTO {DB_TABLE_NAME}
            VALUES (?, 'NIFTY', 'CE', ?, ?, 23800, 150.0, 1200.0, 950.0, 23103.85)
            """,
            [today - timedelta(days=1), expiry, expiry],
        )
        con.execute(
            f"""
            INSERT INTO {INTRADAY_TABLE_NAME}
            VALUES (?, ?, 'NIFTY', 'CE', ?, 23650, 229.15, 1300.0, 910.0, 23103.85, 'LIVE_GATEWAY')
            """,
            [now_dt, today, expiry],
        )
        stale_dt = now_dt - timedelta(minutes=10)
        seed_rows = [
            (stale_dt.timestamp(), stale_dt, today, "NIFTY", "CE", expiry, 23100.0, 240.0, 5000.0, 4000.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
            (stale_dt.timestamp(), stale_dt, today, "NIFTY", "CE", expiry, 23050.0, 252.0, 5500.0, 4200.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
            (stale_dt.timestamp(), stale_dt, today, "NIFTY", "CE", expiry, 23150.0, 210.0, 6000.0, 4300.0, 23103.85, "LIVE_GUARD_SEED", "DHAN_WS_LIVE", "ATM_NEAR_GUARD", 1),
        ]
        con.executemany(
            """
            INSERT INTO live_intraday_guard_seed
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )
    finally:
        con.close()

    monkeypatch.setattr(predictor_module, "DB_PATH", str(db_path))

    engine = PredictionEngine()
    engine.is_loaded = True
    monkeypatch.setattr(engine, "_quick_unique_days", lambda symbol, lookback_days: 100)
    monkeypatch.setattr(engine, "_strike_step_for_symbol", lambda symbol: 50.0)
    monkeypatch.setattr(
        engine,
        "_effective_thresholds",
        lambda: {
            "direction": 0.6,
            "spike": 0.55,
            "score": 0.34,
            "min_gain": 2.5,
            "rr_ratio": 1.05,
            "max_stop_pct": 5.0,
        },
    )
    monkeypatch.setattr(engine, "_segment_threshold_overrides", lambda option_preds: {})
    monkeypatch.setattr(
        engine,
        "_compute_atm_cepe_corr_snapshot",
        lambda **kwargs: {"price_corr": 0.0, "obv_corr": 0.0, "ema_corr": 0.0, "observations": 0},
    )
    monkeypatch.setattr(
        engine,
        "predict",
        lambda **kwargs: {
            "meta": {"data_source": "INTRADAY"},
            "predictions": {
                "CE": {
                    3: {
                        "gain": 0.8,
                        "stop": -0.6,
                        "direction": 0.71,
                        "spike": 0.66,
                        "spike_score": 0.72,
                        "rr_ratio": 1.33,
                        "segment_key": "INTRADAY_INDEX_15M",
                        "days_used": 45,
                    }
                }
            },
        },
    )

    out = engine.predict_auto(
        symbol="NIFTY",
        option_type="CE",
        target_expiry=str(expiry),
        use_optimized_settings=False,
        atm_corr_profile="off",
        intraday_guard_seed_max_age_sec=45.0,
    )

    assert out["trade_date_fallback_reason"] == "intraday_distinct_strikes_lt_4"
    assert out["intraday_distinct_strikes_used"] == 1
    assert out["same_day_intraday_contract_rows"] == 1
    assert out["adjusted_strike"] == pytest.approx(23650.0)
    assert out["contract_quote_source_used"] == "LIVE_GATEWAY"


def test_predict_prunes_bucket_loop_when_bucket_abs_cap_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = PredictionEngine()
    engine.is_loaded = True
    engine.seq_len = 1
    engine.min_days_required = 1
    engine.flat_dim = 1
    engine.n_features = 1
    engine.feature_columns = ["feature_a"]
    engine.data_engine = type(
        "FakeDataEngine",
        (),
        {"engineer_all_features": staticmethod(lambda raw_df, min_expiry_rows_override=None: raw_df)},
    )()

    raw_df = pl.DataFrame(
        {
            "date": [date_type(2026, 3, 30)] * 5,
            "symbol": ["NIFTY"] * 5,
            "option_type": ["CE"] * 5,
            "moneyness_bucket": [-2, -1, 0, 1, 2],
            "feature_a": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    monkeypatch.setattr(engine, "_ensure_data_engine", lambda: None)
    monkeypatch.setattr(engine, "_fetch_recent_data", lambda symbol, lookback_days: raw_df)
    monkeypatch.setattr(engine, "_apply_intraday_rollup_if_enabled", lambda df: df)
    monkeypatch.setattr(engine, "_sequence_time_col", lambda df: "date")
    monkeypatch.setattr(engine, "_augment_ultra_runtime_context_features", lambda df, time_col=None: df)
    monkeypatch.setattr(engine, "_resolve_ultra_segment", lambda symbol, source_used: None)
    monkeypatch.setattr(
        engine,
        "_predict_bucket",
        lambda flat_sequence: {
            "gain": 5.0,
            "stop": -2.0,
            "direction": 0.7,
            "spike": 0.6,
            "spike_score": 0.42,
            "rr_ratio": 2.5,
        },
    )

    seen_buckets: list[int] = []

    def _fake_build_flat_sequences(
        *,
        df,
        seq_len,
        feature_cols,
        return_metadata,
        partition_cols,
        time_col,
    ):
        seen_buckets.append(int(df["moneyness_bucket"][0]))
        return np.array([[1.0]]), None, [{"date": date_type(2026, 3, 30)}]

    monkeypatch.setattr(sequence_builder, "build_flat_sequences", _fake_build_flat_sequences)

    out = engine.predict(
        symbol="NIFTY",
        option_type="CE",
        lookback_days=30,
        allow_sparse=False,
        bucket_abs_cap=1,
    )

    assert seen_buckets == [-1, 0, 1]
    assert sorted(out["predictions"]["CE"].keys()) == [-1, 0, 1]
    assert out["meta"]["valid_buckets"] == 3
    assert out["meta"]["bucket_abs_cap"] == 1
