from __future__ import annotations

import json
from datetime import datetime, timedelta

import duckdb
import pytest

from regime_carry_trap_feature_pack import build_regime_carry_trap_feature_pack


def _write_rows(path, rows) -> None:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def _write_contract_truth(path, lot_size: float = 50.0) -> None:
    payload = {
        "as_of_date": "2026-03-29",
        "notes": ["test fixture"],
        "symbols": {
            "NIFTY": {"lot_size": lot_size},
            "BANKNIFTY": {"lot_size": 25},
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_iv_db(path, rows) -> None:
    con = duckdb.connect(str(path))
    try:
        con.execute(
            """
            CREATE TABLE intraday_option_rolling_data (
                ts TIMESTAMP,
                date DATE,
                symbol VARCHAR,
                option_type VARCHAR,
                interval_min INTEGER,
                expiry_flag VARCHAR,
                expiry_code INTEGER,
                strike DOUBLE,
                iv DOUBLE,
                spot DOUBLE,
                source VARCHAR
            )
            """
        )
        con.executemany(
            """
            INSERT INTO intraday_option_rolling_data (
                ts, date, symbol, option_type, interval_min, expiry_flag, expiry_code, strike, iv, spot, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    finally:
        con.close()


def test_build_regime_pack_derives_iv_term_skew_and_gap_features(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    contract_truth_path = tmp_path / "virtual_contract_truth.json"
    db_path = tmp_path / "test.duckdb"
    _write_contract_truth(contract_truth_path, lot_size=50.0)

    prev_close = datetime(2026, 3, 26, 15, 15)
    day_open = datetime(2026, 3, 27, 9, 15)
    event_ts = datetime(2026, 3, 27, 10, 0)
    rows = [
        {
            "ts_iso": prev_close.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-30|23000",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 40.0,
            "confidence_pct": 44.0,
            "underlying": 22000.0,
            "side_total_oi": 1000.0,
            "side_total_volume": 500.0,
        },
        {
            "ts_iso": day_open.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-30|23000",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 110.0,
            "selection_confidence_pct": 42.0,
            "confidence_pct": 45.0,
            "underlying": 22330.0,
            "side_total_oi": 1100.0,
            "side_total_volume": 520.0,
        },
        {
            "ts_iso": event_ts.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "NIFTY|PE|2026-03-30|23000",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 118.0,
            "selection_confidence_pct": 43.0,
            "confidence_pct": 47.0,
            "underlying": 22320.0,
            "side_total_oi": 1180.0,
            "side_total_volume": 560.0,
            "contract_volume": 250.0,
            "contract_oi": 1500.0,
            "contract_total_buy_qty": 300.0,
            "contract_total_sell_qty": 260.0,
            "contract_source": "DHAN_LIVE",
        },
        {
            "ts_iso": event_ts.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "CE",
            "selected_contract_key": "NIFTY|PE|2026-03-30|23000",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 50.0,
            "selection_confidence_pct": 43.0,
            "confidence_pct": 47.0,
            "underlying": 22320.0,
            "side_total_oi": 900.0,
            "side_total_volume": 430.0,
        },
    ]
    _write_rows(snap_path, rows)

    iv_rows = [
        (datetime(2026, 3, 27, 9, 45), datetime(2026, 3, 27).date(), "NIFTY", "CE", 15, "WEEK", 1, 23000.0, 18.0, 22310.0, "fixture"),
        (datetime(2026, 3, 27, 9, 45), datetime(2026, 3, 27).date(), "NIFTY", "PE", 15, "WEEK", 1, 23000.0, 24.0, 22310.0, "fixture"),
        (datetime(2026, 3, 27, 9, 45), datetime(2026, 3, 27).date(), "NIFTY", "CE", 15, "MONTH", 1, 23000.0, 16.0, 22310.0, "fixture"),
        (datetime(2026, 3, 27, 9, 45), datetime(2026, 3, 27).date(), "NIFTY", "PE", 15, "MONTH", 1, 23000.0, 20.0, 22310.0, "fixture"),
    ]
    _write_iv_db(db_path, iv_rows)

    features, summary, schema_rows = build_regime_carry_trap_feature_pack(
        [snap_path],
        db_path=db_path,
        contract_truth_path=contract_truth_path,
    )

    event = features.loc[features["ts_iso"] == event_ts.isoformat()].iloc[0].to_dict()
    assert event["selected_week_iv_15m"] == pytest.approx(24.0)
    assert event["selected_month_iv_15m"] == pytest.approx(20.0)
    assert event["selected_iv_term_spread_15m"] == pytest.approx(4.0)
    assert event["skew_week_iv_15m"] == pytest.approx(6.0)
    assert event["skew_month_iv_15m"] == pytest.approx(4.0)
    assert event["underlying_gap_pct"] == pytest.approx(1.5)
    assert event["gap_paid_already_flag"] is True
    assert any(row["field"] == "selected_week_iv_15m" and row["status"] == "PARTIAL" for row in schema_rows)
    assert summary["overall_rates"]["front_iv_available_pct"] is not None


def test_build_regime_pack_derives_multi_day_oi_persistence_and_carry_build(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    contract_truth_path = tmp_path / "virtual_contract_truth.json"
    db_path = tmp_path / "test.duckdb"
    _write_contract_truth(contract_truth_path, lot_size=50.0)

    base = datetime(2026, 3, 25, 10, 0)
    rows = []
    oi_values = [1000.0, 1300.0, 1600.0]
    vol_values = [400.0, 520.0, 680.0]
    underlyings = [22800.0, 22820.0, 22810.0]
    for idx in range(3):
        ts = base + timedelta(days=idx)
        rows.append(
            {
                "ts_iso": ts.isoformat(),
                "symbol": "NIFTY",
                "segment_type": "INTRADAY_INDEX_15M",
                "selected_side": "CE",
                "option_type": "CE",
                "selected_contract_key": "NIFTY|CE|2026-03-30|22900",
                "expiry_date": "2026-03-30",
                "strike": 22900,
                "contract_ltp": 100.0 + idx,
                "selection_confidence_pct": 41.0 + idx,
                "confidence_pct": 44.0 + idx,
                "underlying": underlyings[idx],
                "side_total_oi": oi_values[idx],
                "side_total_volume": vol_values[idx],
                "contract_volume": 220.0 + idx,
                "contract_oi": 1400.0 + (idx * 100.0),
                "contract_total_buy_qty": 240.0,
                "contract_total_sell_qty": 220.0,
                "contract_source": "UPSTOX_LIVE",
            }
        )
    _write_rows(snap_path, rows)

    iv_rows = []
    for idx in range(3):
        ts = base + timedelta(days=idx) - timedelta(minutes=15)
        dt = ts.date()
        iv_rows.extend(
            [
                (ts, dt, "NIFTY", "CE", 15, "WEEK", 1, 22900.0, 28.0 + idx, 22800.0, "fixture"),
                (ts, dt, "NIFTY", "PE", 15, "WEEK", 1, 22900.0, 24.0 + idx, 22800.0, "fixture"),
                (ts, dt, "NIFTY", "CE", 15, "MONTH", 1, 22900.0, 22.0 + idx, 22800.0, "fixture"),
                (ts, dt, "NIFTY", "PE", 15, "MONTH", 1, 22900.0, 20.0 + idx, 22800.0, "fixture"),
            ]
        )
    _write_iv_db(db_path, iv_rows)

    features, _summary, _schema_rows = build_regime_carry_trap_feature_pack(
        [snap_path],
        db_path=db_path,
        contract_truth_path=contract_truth_path,
    )

    event = features.loc[features["trade_date"] == "2026-03-27"].iloc[0].to_dict()
    assert event["selected_side_oi_day1_same_time_change_pct"] == pytest.approx((1600.0 - 1300.0) / 1300.0 * 100.0)
    assert event["selected_side_oi_day2_same_time_change_pct"] == pytest.approx((1600.0 - 1000.0) / 1000.0 * 100.0)
    assert event["carry_oi_persist_days"] == 2
    assert event["selected_iv_term_spread_15m"] == pytest.approx(6.0)
    assert event["regime_phase_proxy"] == "CARRY_BUILD"


def test_build_regime_pack_marks_post_gap_distribution_and_no_fresh_entry(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    contract_truth_path = tmp_path / "virtual_contract_truth.json"
    db_path = tmp_path / "test.duckdb"
    _write_contract_truth(contract_truth_path, lot_size=25.0)

    prev_close = datetime(2026, 3, 26, 15, 15)
    day_open = datetime(2026, 3, 27, 9, 15)
    event_ts = datetime(2026, 3, 27, 11, 0)
    rows = [
        {
            "ts_iso": prev_close.isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|52000",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 30.0,
            "confidence_pct": 35.0,
            "underlying": 50000.0,
            "side_total_oi": 1800.0,
            "side_total_volume": 600.0,
        },
        {
            "ts_iso": day_open.isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|52000",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 130.0,
            "selection_confidence_pct": 32.0,
            "confidence_pct": 36.0,
            "underlying": 51000.0,
            "side_total_oi": 1900.0,
            "side_total_volume": 700.0,
        },
        {
            "ts_iso": event_ts.isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "selected_contract_key": "BANKNIFTY|PE|2026-03-30|52000",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 135.0,
            "selection_confidence_pct": 33.0,
            "confidence_pct": 37.0,
            "signal_age_sec": 1200.0,
            "entry_block_reason": "opening_window_expired",
            "underlying": 51020.0,
            "side_total_oi": 1950.0,
            "side_total_volume": 720.0,
            "stock_pressure_dual_pressure_flag": True,
            "contract_source": "DB_FALLBACK",
            "contract_volume": None,
            "contract_oi": None,
        },
    ]
    _write_rows(snap_path, rows)

    iv_rows = [
        (datetime(2026, 3, 27, 10, 45), datetime(2026, 3, 27).date(), "BANKNIFTY", "CE", 15, "WEEK", 1, 52000.0, 22.0, 51000.0, "fixture"),
        (datetime(2026, 3, 27, 10, 45), datetime(2026, 3, 27).date(), "BANKNIFTY", "PE", 15, "WEEK", 1, 52000.0, 26.0, 51000.0, "fixture"),
        (datetime(2026, 3, 27, 10, 45), datetime(2026, 3, 27).date(), "BANKNIFTY", "CE", 15, "MONTH", 1, 52000.0, 21.0, 51000.0, "fixture"),
        (datetime(2026, 3, 27, 10, 45), datetime(2026, 3, 27).date(), "BANKNIFTY", "PE", 15, "MONTH", 1, 52000.0, 23.0, 51000.0, "fixture"),
    ]
    _write_iv_db(db_path, iv_rows)

    features, _summary, _schema_rows = build_regime_carry_trap_feature_pack(
        [snap_path],
        db_path=db_path,
        contract_truth_path=contract_truth_path,
    )

    event = features.loc[features["ts_iso"] == event_ts.isoformat()].iloc[0].to_dict()
    assert event["gap_paid_already_flag"] is True
    assert event["late_signal_flag"] is True
    assert event["dual_pressure_flag"] is True
    assert event["liquidity_stress_proxy_flag"] is True
    assert event["no_fresh_entry_flag"] is True
    assert event["regime_phase_proxy"] == "POST_GAP_DISTRIBUTION"
