from __future__ import annotations

import json
from pathlib import Path

from analyze_gate_starvation_session import analyze


def test_gate_starvation_histogram_counts_latest_seq_rows(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    rows = [
        {
            "ts_iso": "2026-03-13T09:15:00",
            "symbol": "NIFTY",
            "side": "CE",
            "option_type": "CE",
            "strike": 23300,
            "expiry_date": "2026-03-17",
            "signal_seq": 1,
            "is_allowed": False,
            "entry_block_reason": "signal_not_allowed",
            "auto_gate_reasons": ["late_session"],
            "atm_corr_gate_reasons": ["atm_weak"],
            "threshold_pass_breakdown": {"min_gain": False, "rr_ratio": False, "score": True},
        },
        {
            "ts_iso": "2026-03-13T09:15:05",
            "symbol": "NIFTY",
            "side": "CE",
            "option_type": "CE",
            "strike": 23300,
            "expiry_date": "2026-03-17",
            "signal_seq": 1,
            "is_allowed": False,
            "entry_block_reason": "signal_not_allowed",
            "auto_gate_reasons": ["late_session"],
            "atm_corr_gate_reasons": ["atm_weak"],
            "threshold_pass_breakdown": {"min_gain": False, "rr_ratio": False, "score": True},
        },
        {
            "ts_iso": "2026-03-13T09:15:06",
            "symbol": "NIFTY",
            "side": "PE",
            "option_type": "PE",
            "strike": 23300,
            "expiry_date": "2026-03-17",
            "signal_seq": 1,
            "is_allowed": True,
            "entry_block_reason": "",
            "auto_gate_reasons": [],
            "atm_corr_gate_reasons": [],
            "threshold_pass_breakdown": {"min_gain": True, "rr_ratio": True, "score": True},
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    result = analyze(path, "2026-03-13")

    assert result["rows"] == 2
    assert result["allowed_count"] == 1
    assert result["blocked_count"] == 1
    assert result["entry_block_reason_histogram"][0]["key"] == "signal_not_allowed"
    assert result["threshold_fail_histogram"][0]["key"] == "min_gain"


def test_gate_starvation_marks_zero_allowed(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    row = {
        "ts_iso": "2026-03-13T10:00:00",
        "symbol": "SBIN",
        "side": "CE",
        "option_type": "CE",
        "strike": 1060,
        "expiry_date": "2026-03-30",
        "signal_seq": 2,
        "is_allowed": False,
        "entry_block_reason": "prediction_timeout",
        "auto_gate_reasons": ["late_session"],
        "atm_corr_gate_reasons": [],
        "threshold_pass_breakdown": {"min_gain": False},
    }
    path.write_text(json.dumps(row) + "\n")

    result = analyze(path, "2026-03-13")

    assert "allowed_count_zero" in result["key_findings"]
    assert result["symbols"]["SBIN"]["entry_block_reason_histogram"][0]["key"] == "prediction_timeout"
