from __future__ import annotations

import json
from pathlib import Path

from analyze_live_signal_stickiness import analyze


def test_signal_stickiness_detects_sticky_symbol(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {
            "ts": 1000,
            "ts_iso": "2026-03-13T09:15:00",
            "symbol": "RELIANCE",
            "side": "CE",
            "option_type": "CE",
            "strike": 1420,
            "expiry_date": "2026-03-30",
            "underlying": 1400,
            "confidence_pct": 55.0,
            "signal_seq": 1,
        },
        {
            "ts": 1000,
            "ts_iso": "2026-03-13T09:15:00",
            "symbol": "RELIANCE",
            "side": "PE",
            "option_type": "PE",
            "strike": 1420,
            "expiry_date": "2026-03-30",
            "underlying": 1400,
            "confidence_pct": 40.0,
            "signal_seq": 1,
        },
        {
            "ts": 1120,
            "ts_iso": "2026-03-13T09:17:00",
            "symbol": "RELIANCE",
            "side": "CE",
            "option_type": "CE",
            "strike": 1420,
            "expiry_date": "2026-03-30",
            "underlying": 1388,
            "confidence_pct": 55.0,
            "signal_seq": 2,
        },
        {
            "ts": 1120,
            "ts_iso": "2026-03-13T09:17:00",
            "symbol": "RELIANCE",
            "side": "PE",
            "option_type": "PE",
            "strike": 1420,
            "expiry_date": "2026-03-30",
            "underlying": 1388,
            "confidence_pct": 40.0,
            "signal_seq": 2,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = analyze(path, "2026-03-13", sticky_move_threshold_pct=0.6)

    assert result["symbols"]["RELIANCE"]["sticky_runs_over_threshold"] >= 1
    assert "sticky_symbols=RELIANCE" in result["key_findings"]


def test_signal_stickiness_no_rows_message(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("")
    result = analyze(path, "2026-03-13", sticky_move_threshold_pct=0.6)
    assert result["symbols"] == {}
    assert result["key_findings"][0] == "no_sticky_symbols_over_threshold"
