from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from operator_clean.sample_weights import add_mechanics_sample_weights, sample_weight_column
from operator_clean.training_dataset import split_chronological, split_symbol_stratified


def _make_frame(days: int, rows_per_day: int = 2) -> pd.DataFrame:
    base = datetime(2026, 4, 1, 9, 15)
    rows: list[dict[str, object]] = []
    for d in range(days):
        session = date(2026, 4, 1) + timedelta(days=d)
        for i in range(rows_per_day):
            rows.append(
                {
                    "session_date": session,
                    "event_ts": base + timedelta(days=d, minutes=15 * i),
                    "symbol": "NIFTY" if i % 2 == 0 else "BANKNIFTY",
                    "y_ce_1p5x": int((d + i) % 3 == 0),
                    "y_pe_1p5x": int((d + i) % 4 == 0),
                }
            )
    return pd.DataFrame(rows)


def test_split_chronological_date_buckets_are_ordered() -> None:
    frame = _make_frame(days=10, rows_per_day=3)
    split = split_chronological(frame)

    assert len(split["train"]) > 0
    assert len(split["val"]) > 0
    assert len(split["test"]) > 0

    train_max = split["train"]["session_date"].max()
    val_min = split["val"]["session_date"].min()
    val_max = split["val"]["session_date"].max()
    test_min = split["test"]["session_date"].min()

    assert train_max <= val_min
    assert val_max <= test_min


def test_split_chronological_row_fallback_when_low_date_cardinality() -> None:
    frame = _make_frame(days=2, rows_per_day=4)
    split = split_chronological(frame)

    assert len(split["train"]) >= 1
    assert len(split["val"]) >= 1
    assert len(split["test"]) >= 0

    combined = len(split["train"]) + len(split["val"]) + len(split["test"])
    assert combined == len(frame)

    ordered = pd.concat([split["train"], split["val"], split["test"]], ignore_index=True)
    assert ordered["event_ts"].is_monotonic_increasing


def test_split_chronological_embargo_removes_boundary_overlap() -> None:
    frame = _make_frame(days=8, rows_per_day=1)
    plain = split_chronological(frame)
    purged = split_chronological(frame, embargo_bars=1)

    assert len(purged["train"]) <= len(plain["train"])
    assert len(purged["val"]) <= len(plain["val"])
    assert len(purged["train"]) > 0
    assert len(purged["val"]) > 0

    train_max = pd.to_datetime(purged["train"]["event_ts"]).max()
    val_min = pd.to_datetime(purged["val"]["event_ts"]).min()
    assert train_max < val_min - pd.Timedelta(minutes=15)


def test_split_symbol_stratified_each_symbol_in_all_splits() -> None:
    frame = _make_frame(days=10, rows_per_day=4)
    split = split_symbol_stratified(frame)
    for label in ("train", "val", "test"):
        df = split[label]
        assert len(df) > 0, f"{label} is empty"
        for sym in frame["symbol"].unique():
            assert sym in df["symbol"].values, f"{sym} missing from {label}"


def test_split_symbol_stratified_preserves_total_row_count() -> None:
    frame = _make_frame(days=10, rows_per_day=2)
    split = split_symbol_stratified(frame)
    total = sum(len(v) for v in split.values())
    assert total == len(frame), f"row count mismatch: {total} vs {len(frame)}"


def test_split_symbol_stratified_small_symbol_goes_to_train() -> None:
    frame = pd.DataFrame([
        {"session_date": date(2026, 4, 1), "event_ts": datetime(2026, 4, 1, 9, 15), "symbol": "TINY", "y_ce_1p5x": 0, "y_pe_1p5x": 0},
        {"session_date": date(2026, 4, 1), "event_ts": datetime(2026, 4, 1, 9, 30), "symbol": "TINY", "y_ce_1p5x": 0, "y_pe_1p5x": 0},
        {"session_date": date(2026, 4, 1), "event_ts": datetime(2026, 4, 1, 9, 45), "symbol": "BIG", "y_ce_1p5x": 0, "y_pe_1p5x": 0},
        {"session_date": date(2026, 4, 2), "event_ts": datetime(2026, 4, 2, 9, 15), "symbol": "BIG", "y_ce_1p5x": 0, "y_pe_1p5x": 0},
        {"session_date": date(2026, 4, 3), "event_ts": datetime(2026, 4, 3, 9, 15), "symbol": "BIG", "y_ce_1p5x": 0, "y_pe_1p5x": 0},
    ])
    split = split_symbol_stratified(frame)
    assert "TINY" in split["train"]["symbol"].values
    assert "TINY" not in split["val"]["symbol"].values if not split["val"].empty else True
    assert "TINY" not in split["test"]["symbol"].values if not split["test"].empty else True


def test_split_symbol_stratified_embargo_removes_boundary_overlap() -> None:
    frame = _make_frame(days=8, rows_per_day=1)
    plain = split_symbol_stratified(frame)
    purged = split_symbol_stratified(frame, embargo_bars=1)
    assert len(purged["train"]) <= len(plain["train"])
    assert len(purged["val"]) <= len(plain["val"])
    if not purged["train"].empty and not purged["val"].empty:
        train_max = pd.to_datetime(purged["train"]["event_ts"]).max()
        val_min = pd.to_datetime(purged["val"]["event_ts"]).min()
        assert train_max < val_min - pd.Timedelta(minutes=15)


def test_split_symbol_stratified_empty_frame() -> None:
    empty = pd.DataFrame()
    split = split_symbol_stratified(empty)
    assert split["train"].empty
    assert split["val"].empty
    assert split["test"].empty


def test_split_symbol_stratified_single_symbol() -> None:
    frame = _make_frame(days=10, rows_per_day=2)
    single = frame[frame["symbol"] == "NIFTY"].copy()
    split = split_symbol_stratified(single)
    assert len(split["train"]) > 0
    assert len(split["val"]) > 0 or len(split["test"]) > 0
    assert len(split["train"]) + len(split["val"]) + len(split["test"]) == len(single)


def test_mechanics_sample_weights_downrank_noisy_rows() -> None:
    rows = pd.DataFrame(
        [
            {
                "session_date": date(2026, 4, 1),
                "event_ts": datetime(2026, 4, 1, 9, 15),
                "symbol": "NIFTY",
                "source_truth_state": "CLEAN",
                "pair_truth_state": "PAIRED",
                "freshness_class": "FRESH",
                "data_completeness_pct": 100.0,
                "ce_contract_quality_score": 85.0,
                "pe_contract_quality_score": 80.0,
                "ce_spread_pct": 0.005,
                "pe_spread_pct": 0.006,
                "ce_slippage_budget_pct": 0.002,
                "pe_slippage_budget_pct": 0.003,
                "ce_option_close": 100.0,
                "pe_option_close": 90.0,
                "y_ce_1p5x": 1,
                "y_pe_1p5x": 0,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
            {
                "session_date": date(2026, 4, 1),
                "event_ts": datetime(2026, 4, 1, 9, 30),
                "symbol": "NIFTY",
                "source_truth_state": "MIXED",
                "pair_truth_state": "PAIR_ONE_SIDED",
                "freshness_class": "AGING",
                "data_completeness_pct": 50.0,
                "ce_contract_quality_score": 25.0,
                "pe_contract_quality_score": 20.0,
                "ce_spread_pct": 0.050,
                "pe_spread_pct": 0.060,
                "ce_slippage_budget_pct": 0.030,
                "pe_slippage_budget_pct": 0.030,
                "ce_option_close": 4.0,
                "pe_option_close": 3.0,
                "y_ce_1p5x": 0,
                "y_pe_1p5x": 0,
                "y_ce_2p0x": 0,
                "y_pe_2p0x": 0,
            },
        ]
    )

    weighted = add_mechanics_sample_weights(rows, horizon_bars=4)
    ce_col = sample_weight_column("CE", "1p5x")
    pe_col = sample_weight_column("PE", "1p5x")

    assert ce_col in weighted.columns
    assert pe_col in weighted.columns
    assert float(weighted.loc[0, ce_col]) > float(weighted.loc[1, ce_col])
    assert float(weighted.loc[0, pe_col]) > float(weighted.loc[1, pe_col])
