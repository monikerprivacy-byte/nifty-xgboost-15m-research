from __future__ import annotations

from dryrun_trading_pipeline_diagnostics import (
    contract_batch_to_intraday_rows,
    create_mock_contract_batch,
    schema_signature,
    summarize_ms,
)


def test_create_mock_contract_batch_exact_size() -> None:
    batch = create_mock_contract_batch(batch_size=50, seq=7)
    assert len(batch["contracts"]) == 50
    assert {c["symbol"] for c in batch["contracts"]} == {"NIFTY", "SENSEX"}


def test_contract_batch_to_intraday_rows_matches_batch_size() -> None:
    batch = create_mock_contract_batch(batch_size=18, seq=3)
    rows = contract_batch_to_intraday_rows(batch)
    assert len(rows) == 18
    assert rows[0][2] in {"NIFTY", "SENSEX"}
    assert rows[0][4] in {"CE", "PE"}


def test_schema_signature_detects_shape_changes() -> None:
    base = {"meta": {"source": "x"}, "contracts": [{"symbol": "NIFTY", "ltp": 1.0}]}
    same = {"meta": {"source": "y"}, "contracts": [{"symbol": "SENSEX", "ltp": 2.0}]}
    changed = {"meta": {"source": "x"}, "contracts": [{"symbol": "NIFTY", "ltp": 1.0, "oi": 5.0}]}
    assert schema_signature(base) == schema_signature(same)
    assert schema_signature(base) != schema_signature(changed)


def test_summarize_ms_handles_empty_and_values() -> None:
    empty = summarize_ms([])
    assert empty["count"] == 0
    stats = summarize_ms([1.0, 2.0, 3.0, 4.0])
    assert stats["count"] == 4
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 4.0
