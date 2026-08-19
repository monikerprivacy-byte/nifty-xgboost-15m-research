from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import duckdb

from utils.live_snapshot_rollup import run_once


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")


def test_run_once_multi_input_preserves_exact_contract_truth_and_dedupes(tmp_path) -> None:
    input_a = tmp_path / "snap_a.jsonl"
    input_b = tmp_path / "snap_b.jsonl"
    output_dir = tmp_path / "out"
    base = datetime(2026, 3, 13, 9, 15, 5)

    first_row = {
        "ts_iso": base.isoformat(),
        "symbol": "NIFTY",
        "selected_side": "CE",
        "option_type": "CE",
        "side": "CE",
        "expiry_date": "2026-03-30",
        "strike": 23000,
        "underlying": 22980.0,
        "underlying_source": "DHAN_WS_LIVE",
        "contract_source": "DHAN_WS_LIVE",
        "contract_ltp": 100.0,
        "confidence_pct": 34.0,
        "selection_confidence_pct": 31.0,
        "signal_age_sec": 70.0,
        "signal_origin_age_sec": 70.0,
        "tick_volume_delta": 50.0,
        "tick_oi_delta": 10.0,
        "contract_volume": 1200.0,
        "contract_oi": 9000.0,
        "contract_bid_price": 99.5,
        "contract_ask_price": 100.5,
        "contract_bid_qty": 250.0,
        "contract_ask_qty": 300.0,
        "contract_tbq": 1000.0,
        "contract_tsq": 1200.0,
        "contract_spread_pct": 1.0,
        "contract_depth_support_qty": 250.0,
        "contract_depth_support_lots": 5.0,
        "contract_iv": 18.5,
        "contract_delta": 0.42,
        "contract_theta": -0.08,
        "contract_gamma": 0.003,
        "contract_vega": 0.12,
        "contract_rho": 0.02,
        "contract_reality_grade": "B",
        "contract_mark_mode": "LIVE",
        "contract_buyer_cost_tone": "OK",
        "contract_buyer_cost_note": "spread ok",
        "contract_wide_spread": False,
        "contract_thin_depth": False,
        "stock_pressure_dual_pressure_flag": False,
        "trade": "BUY",
        "is_allowed": True,
    }
    later_row = {
        **first_row,
        "ts_iso": (base + timedelta(seconds=30)).isoformat(),
        "contract_ltp": 104.0,
        "confidence_pct": 35.0,
        "selection_confidence_pct": 33.0,
        "signal_age_sec": 90.0,
        "signal_origin_age_sec": 90.0,
        "tick_volume_delta": 70.0,
        "tick_oi_delta": 12.0,
        "contract_volume": 1400.0,
        "contract_oi": 9300.0,
        "contract_bid_price": 103.0,
        "contract_ask_price": 105.0,
        "contract_bid_qty": 270.0,
        "contract_ask_qty": 320.0,
        "contract_tbq": 1100.0,
        "contract_tsq": 1300.0,
        "contract_spread_pct": 1.92,
        "contract_depth_support_qty": 270.0,
        "contract_depth_support_lots": 5.4,
        "contract_iv": 19.2,
        "contract_delta": 0.44,
        "contract_theta": -0.07,
        "contract_gamma": 0.004,
        "contract_vega": 0.13,
        "contract_rho": 0.021,
        "contract_reality_grade": "A",
        "contract_mark_mode": "EXACT_LIVE",
        "contract_buyer_cost_tone": "GOOD",
        "contract_buyer_cost_note": "tight spread",
        "contract_wide_spread": True,
        "stock_pressure_dual_pressure_flag": True,
    }

    _write_jsonl(input_a, [first_row, later_row])
    _write_jsonl(input_b, [first_row])

    summary = run_once([input_a, input_b], output_dir=output_dir, intervals=["1m"], compression="zstd")

    out_file = output_dir / "1m" / "date=2026-03-13.parquet"
    assert out_file.exists()
    assert summary["rows_input"] == 3
    assert summary["rows_clean"] == 2
    assert summary["input_paths"] == [str(input_a), str(input_b)]

    con = duckdb.connect()
    try:
        row = con.execute(f"SELECT * FROM read_parquet('{out_file.as_posix()}')").fetchdf().iloc[0].to_dict()
    finally:
        con.close()

    assert row["samples"] == 2
    assert row["contract_volume"] == 1400.0
    assert row["contract_oi"] == 9300.0
    assert row["contract_bid_price"] == 103.0
    assert row["contract_ask_price"] == 105.0
    assert row["contract_spread_pct"] == 1.92
    assert row["contract_depth_support_qty"] == 270.0
    assert row["contract_depth_support_lots"] == 5.4
    assert row["contract_iv"] == 19.2
    assert row["contract_delta"] == 0.44
    assert row["contract_theta"] == -0.07
    assert row["contract_gamma"] == 0.004
    assert row["contract_vega"] == 0.13
    assert row["contract_rho"] == 0.021
    assert row["contract_reality_grade"] == "A"
    assert row["contract_mark_mode"] == "EXACT_LIVE"
    assert row["contract_buyer_cost_tone"] == "GOOD"
    assert row["contract_buyer_cost_note"] == "tight spread"
    assert row["contract_wide_spread"] in (True, 1)
    assert row["stock_pressure_dual_pressure_flag"] in (True, 1)
    assert row["tick_volume_delta"] == 120.0
    assert row["tick_oi_delta"] == 22.0
