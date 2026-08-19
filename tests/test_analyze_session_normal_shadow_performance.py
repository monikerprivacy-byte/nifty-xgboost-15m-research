from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import duckdb

import analyze_session_normal_shadow_performance as perf_module


def test_load_shadow_events_prefers_logged_strike(monkeypatch, tmp_path: Path) -> None:
    log_path = tmp_path / "shadow_intraday_index_15m_predictions_20260312_120000.jsonl"
    row = {
        "ts": "2026-03-12T10:15:00+05:30",
        "session_date": "2026-03-12",
        "symbol": "NIFTY",
        "option_type": "CE",
        "baseline": {
            "selected_expiry": "2026-03-30",
            "strike": 23600,
            "current_price": 145.25,
            "confidence_pct": 0.44,
            "is_trade_allowed": False,
        },
        "challenger": {
            "selected_expiry": "2026-03-30",
            "strike": 23600,
            "current_price": 145.25,
            "confidence_pct": 0.61,
            "is_trade_allowed": True,
        },
    }
    log_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    monkeypatch.setattr(perf_module, "_iter_shadow_prediction_files", lambda session_date: [log_path])

    per_model, stats = perf_module._load_shadow_events("2026-03-12", by_sem={})

    assert stats["logged_strike_used"] == 2
    assert stats["mapped_unique_strike"] == 0
    assert stats["ambiguous_or_missing_strike"] == 0
    challenger_events = list(per_model["challenger"].values())
    assert len(challenger_events) == 1
    assert challenger_events[0].strike == 23600.0
    assert challenger_events[0].entry_dt == datetime.fromisoformat("2026-03-12T10:15:00+05:30")


def test_load_contract_maps_with_fallback_uses_shadow_snapshot(monkeypatch, tmp_path: Path) -> None:
    primary = tmp_path / "primary.duckdb"
    shadow = tmp_path / "shadow.duckdb"
    shadow.touch()

    calls: list[Path] = []

    def fake_load(db_path: Path, session_date: str):
        calls.append(db_path)
        if db_path == primary:
            raise duckdb.IOException("IO Error: Could not set lock on file")
        return ({("NIFTY", "CE", "2026-03-30", 23600.0): []}, {("NIFTY", "CE", "2026-03-30"): []})

    monkeypatch.setattr(perf_module, "_load_contract_maps", fake_load)

    contract_map, by_sem, db_source = perf_module._load_contract_maps_with_fallback(
        primary,
        "2026-03-13",
        shadow,
    )

    assert calls == [primary, shadow]
    assert db_source == "shadow_snapshot_fallback"
    assert ("NIFTY", "CE", "2026-03-30", 23600.0) in contract_map
    assert ("NIFTY", "CE", "2026-03-30") in by_sem
