from __future__ import annotations

import json
from datetime import datetime, timedelta

import polars as pl
import pytest

from low_conf_manipulated_move_label_pack import build_low_conf_label_pack


def _write_rows(path, rows) -> None:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def _write_contract_truth(path, symbols) -> None:
    payload = {
        "as_of_date": "2026-03-29",
        "notes": ["test fixture"],
        "symbols": symbols,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_build_low_conf_label_pack_marks_exact_low_conf_capture(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    base = datetime(2026, 3, 27, 9, 15, 0)
    rows = [
        {
            "ts_iso": base.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 32.0,
            "confidence_pct": 41.0,
            "signal_age_sec": 120.0,
            "signal_origin_age_sec": 120.0,
            "tick_volume_delta": 1000.0,
            "tick_oi_delta": 50.0,
            "stock_pressure_dual_pressure_flag": False,
            "entry_block_reason": "",
        },
        {
            "ts_iso": (base + timedelta(minutes=10)).isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 160.0,
            "selection_confidence_pct": 33.0,
            "confidence_pct": 42.0,
            "signal_age_sec": 120.0,
            "signal_origin_age_sec": 120.0,
            "stock_pressure_dual_pressure_flag": False,
        },
        {
            "ts_iso": (base + timedelta(minutes=20)).isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 205.0,
            "selection_confidence_pct": 34.0,
            "confidence_pct": 43.0,
            "signal_age_sec": 120.0,
            "signal_origin_age_sec": 120.0,
            "stock_pressure_dual_pressure_flag": False,
        },
    ]
    _write_rows(snap_path, rows)

    labeled, summary, schema_rows = build_low_conf_label_pack(
        snap_path,
        parquet_dir=tmp_path / "missing_parquet",
    )

    first = labeled.iloc[0].to_dict()
    assert first["low_conf_candidate"] is True
    assert first["exact_15m_hit_1p5x"] is True
    assert first["exact_30m_hit_2p0x"] is True
    assert first["low_conf_buyer_capture_1p5x"] is True
    assert first["low_conf_buyer_capture_2p0x"] is True
    assert summary["label_counts"]["low_conf_buyer_capture_1p5x"] >= 1
    assert any(row["field"] == "selection_confidence_pct" and row["status"] == "READY" for row in schema_rows)


def test_build_low_conf_label_pack_marks_dual_pressure_whipsaw_and_late_no_trade(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    base = datetime(2026, 3, 27, 10, 0, 0)
    rows = [
        {
            "ts_iso": base.isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 28.0,
            "confidence_pct": 39.0,
            "signal_age_sec": 1200.0,
            "signal_origin_age_sec": 1200.0,
            "stock_pressure_dual_pressure_flag": True,
            "entry_block_reason": "opening_window_expired",
        },
        {
            "ts_iso": (base + timedelta(minutes=5)).isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 110.0,
            "selection_confidence_pct": 28.0,
            "confidence_pct": 39.0,
            "signal_age_sec": 1200.0,
            "signal_origin_age_sec": 1200.0,
            "stock_pressure_dual_pressure_flag": True,
        },
        {
            "ts_iso": (base + timedelta(minutes=30)).isoformat(),
            "symbol": "BANKNIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "PE",
            "option_type": "PE",
            "expiry_date": "2026-03-30",
            "strike": 52000,
            "contract_ltp": 95.0,
            "selection_confidence_pct": 28.0,
            "confidence_pct": 39.0,
            "signal_age_sec": 1200.0,
            "signal_origin_age_sec": 1200.0,
            "stock_pressure_dual_pressure_flag": True,
        },
    ]
    _write_rows(snap_path, rows)

    labeled, summary, _schema_rows = build_low_conf_label_pack(
        snap_path,
        parquet_dir=tmp_path / "missing_parquet",
    )

    first = labeled.iloc[0].to_dict()
    assert first["low_conf_candidate"] is True
    assert first["exact_5m_max_return_pct"] == pytest.approx(10.0)
    assert first["exact_15m_hit_1p5x"] is False
    assert first["dual_pressure_whipsaw"] is True
    assert first["late_for_buyer_no_trade"] is True
    assert summary["label_counts"]["dual_pressure_whipsaw"] >= 1
    assert summary["label_counts"]["late_for_buyer_no_trade"] >= 1


def test_build_low_conf_label_pack_derives_oi_volume_and_depth_proxy_from_jsonl(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    contract_truth_path = tmp_path / "virtual_contract_truth.json"
    _write_contract_truth(
        contract_truth_path,
        {
            "NIFTY": {
                "lot_size": 50,
                "quantity_freeze": 1800,
            }
        },
    )
    base = datetime(2026, 3, 27, 9, 15, 0)
    rows = [
        {
            "ts_iso": base.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 32.0,
            "confidence_pct": 41.0,
            "signal_age_sec": 90.0,
            "signal_origin_age_sec": 90.0,
            "contract_volume": 1200,
            "contract_oi": 9000,
            "contract_total_buy_qty": 500.0,
            "contract_total_sell_qty": 350.0,
        },
        {
            "ts_iso": (base + timedelta(minutes=10)).isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 160.0,
            "selection_confidence_pct": 33.0,
            "confidence_pct": 42.0,
            "signal_age_sec": 100.0,
            "signal_origin_age_sec": 100.0,
            "contract_volume": 1400,
            "contract_oi": 9300,
            "contract_total_buy_qty": 600.0,
            "contract_total_sell_qty": 400.0,
        },
    ]
    _write_rows(snap_path, rows)

    labeled, _summary, schema_rows = build_low_conf_label_pack(
        snap_path,
        parquet_dir=tmp_path / "missing_parquet",
        contract_truth_path=contract_truth_path,
    )

    first = labeled.iloc[0].to_dict()
    assert first["contract_volume"] == pytest.approx(1200.0)
    assert first["contract_oi"] == pytest.approx(9000.0)
    assert first["oi"] == pytest.approx(9000.0)
    assert first["contract_depth_support_qty"] == pytest.approx(350.0)
    assert first["contract_depth_support_lots"] == pytest.approx(7.0)
    assert any(row["field"] == "contract_oi" and row["status"] == "READY" for row in schema_rows)
    assert any(row["field"] == "contract_total_buy_qty" and row["status"] == "READY" for row in schema_rows)


def test_build_low_conf_label_pack_adds_supplemental_parquet_dates_without_overlapping_jsonl_dates(tmp_path) -> None:
    snap_path = tmp_path / "live_intraday_snapshots.jsonl"
    contract_truth_path = tmp_path / "virtual_contract_truth.json"
    parquet_dir = tmp_path / "live_snapshot_parquet" / "1m"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    _write_contract_truth(
        contract_truth_path,
        {
            "NIFTY": {"lot_size": 50},
            "BANKNIFTY": {"lot_size": 25},
        },
    )
    jsonl_base = datetime(2026, 3, 27, 9, 15, 0)
    jsonl_rows = [
        {
            "ts_iso": jsonl_base.isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 100.0,
            "selection_confidence_pct": 32.0,
            "confidence_pct": 41.0,
        },
        {
            "ts_iso": (jsonl_base + timedelta(minutes=10)).isoformat(),
            "symbol": "NIFTY",
            "segment_type": "INTRADAY_INDEX_15M",
            "selected_side": "CE",
            "option_type": "CE",
            "expiry_date": "2026-03-30",
            "strike": 23000,
            "contract_ltp": 160.0,
            "selection_confidence_pct": 33.0,
            "confidence_pct": 42.0,
        },
    ]
    _write_rows(snap_path, jsonl_rows)
    parquet_rows = [
        {
            "bucket_ts": datetime(2026, 3, 11, 9, 15, 0),
            "bucket_date": "2026-03-11",
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "side_last": "PE",
            "strike": 52000.0,
            "expiry_date": "2026-03-30",
            "ts_last": datetime(2026, 3, 11, 9, 15, 0),
            "underlying_last": 52000.0,
            "contract_ltp_last": 100.0,
            "confidence_last": 34.0,
            "any_allowed": False,
            "underlying_source_last": "UPSTOX_WS_LIVE",
            "contract_source_last": "UPSTOX_WS_LIVE",
            "contract_volume": 1250.0,
            "contract_oi": 8800.0,
            "contract_spread_pct": 1.8,
            "contract_depth_support_qty": 500.0,
            "contract_depth_support_lots": 20.0,
            "contract_iv": 22.5,
            "contract_delta": -0.41,
            "contract_theta": -0.09,
            "contract_gamma": 0.004,
            "contract_vega": 0.15,
            "contract_reality_grade": "A",
            "contract_mark_mode": "EXACT_LIVE",
        },
        {
            "bucket_ts": datetime(2026, 3, 11, 9, 25, 0),
            "bucket_date": "2026-03-11",
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "side_last": "PE",
            "strike": 52000.0,
            "expiry_date": "2026-03-30",
            "ts_last": datetime(2026, 3, 11, 9, 25, 0),
            "underlying_last": 51900.0,
            "contract_ltp_last": 160.0,
            "confidence_last": 35.0,
            "any_allowed": False,
            "underlying_source_last": "UPSTOX_WS_LIVE",
            "contract_source_last": "UPSTOX_WS_LIVE",
            "contract_volume": 1600.0,
            "contract_oi": 9100.0,
            "contract_spread_pct": 1.5,
            "contract_depth_support_qty": 600.0,
            "contract_depth_support_lots": 24.0,
            "contract_iv": 23.0,
            "contract_delta": -0.44,
            "contract_theta": -0.08,
            "contract_gamma": 0.005,
            "contract_vega": 0.16,
            "contract_reality_grade": "A",
            "contract_mark_mode": "EXACT_LIVE",
        },
        {
            "bucket_ts": datetime(2026, 3, 27, 9, 16, 0),
            "bucket_date": "2026-03-27",
            "symbol": "BANKNIFTY",
            "option_type": "PE",
            "side_last": "PE",
            "strike": 52000.0,
            "expiry_date": "2026-03-30",
            "ts_last": datetime(2026, 3, 27, 9, 16, 0),
            "underlying_last": 51950.0,
            "contract_ltp_last": 120.0,
            "confidence_last": 31.0,
            "any_allowed": False,
            "underlying_source_last": "UPSTOX_WS_LIVE",
            "contract_source_last": "UPSTOX_WS_LIVE",
        },
    ]
    pl.DataFrame(parquet_rows).write_parquet(parquet_dir / "date=2026-03-11.parquet")
    pl.DataFrame([parquet_rows[2]]).write_parquet(parquet_dir / "date=2026-03-27.parquet")

    labeled, summary, _schema_rows = build_low_conf_label_pack(
        snap_path,
        parquet_dir=parquet_dir,
        contract_truth_path=contract_truth_path,
    )

    assert "2026-03-11" in summary["trade_dates"]
    assert "2026-03-27" in summary["trade_dates"]
    assert any("date=2026-03-11.parquet" in path for path in summary["snapshot_paths"])
    assert not any("date=2026-03-27.parquet" in path for path in summary["snapshot_paths"])
    assert set(labeled["trade_date"].unique()) == {"2026-03-11", "2026-03-27"}
    bank = labeled[labeled["trade_date"] == "2026-03-11"].iloc[0].to_dict()
    assert bank["contract_volume"] == pytest.approx(1250.0)
    assert bank["contract_oi"] == pytest.approx(8800.0)
    assert bank["contract_spread_pct"] == pytest.approx(1.8)
    assert bank["contract_depth_support_qty"] == pytest.approx(500.0)
    assert bank["contract_depth_support_lots"] == pytest.approx(20.0)
    assert bank["iv"] == pytest.approx(22.5)
    assert bank["delta"] == pytest.approx(-0.41)
    assert bank["theta"] == pytest.approx(-0.09)
    assert bank["gamma"] == pytest.approx(0.004)
    assert bank["vega"] == pytest.approx(0.15)
    assert bank["contract_reality_grade"] == "A"
    assert bank["contract_mark_mode"] == "EXACT_LIVE"
