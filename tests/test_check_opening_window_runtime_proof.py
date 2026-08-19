from __future__ import annotations

from datetime import datetime

import pytest

import check_opening_window_runtime_proof as proof


def _base_state() -> dict:
    return {
        "panel_meta": {
            "market": {
                "opening_window_pair_truth": {
                    "scope": "opening_window_pair_truth_v1",
                    "session_date": "2026-04-08",
                    "window_label": "09:15-10:30",
                    "active_now": True,
                    "window_complete": False,
                    "samples": 3,
                    "latest_rows_total": 11,
                    "max_rows_total": 11,
                    "latest_one_sided_live_rows": 2,
                    "max_one_sided_live_rows": 2,
                    "latest_pair_truth_fail_rows": 1,
                    "max_pair_truth_fail_rows": 1,
                    "latest_source_mixed_rows": 1,
                    "max_source_mixed_rows": 1,
                    "top_one_sided_symbols": [{"symbol": "NIFTY", "samples": 2}],
                    "top_pair_truth_symbols": [{"symbol": "BANKNIFTY", "samples": 1}],
                    "top_source_mixed_symbols": [{"symbol": "SENSEX", "samples": 1}],
                }
            }
        },
        "market": {
            "SENSEX": {
                "symbol": "SENSEX",
                "selected_side": "PE",
                "underlying": 73120.55,
                "strike": 72400.0,
                "underlying_source": "UPSTOX_WS_LIVE",
                "contract_source": "DHAN_WS_LIVE",
                "source_alignment_truth_tier": "PAIR_FULL",
            }
        },
    }


def test_evaluate_snapshot_passes_with_warning_counters() -> None:
    result = proof.evaluate_snapshot(
        state=_base_state(),
        min_samples=1,
        require_sensex=True,
        now_dt=datetime.fromisoformat("2026-04-08T09:20:00+05:30"),
    )

    assert result["errors"] == []
    assert "opening_one_sided_live_rows_seen:2" in result["warnings"]
    assert "opening_pair_truth_fail_rows_seen:1" in result["warnings"]
    assert "opening_source_mixed_rows_seen:1" in result["warnings"]
    assert "sensex_underlying=73120.55" in result["info"]


def test_evaluate_snapshot_fails_when_samples_missing() -> None:
    state = _base_state()
    state["panel_meta"]["market"]["opening_window_pair_truth"]["samples"] = 0
    state["panel_meta"]["market"]["opening_window_pair_truth"]["max_rows_total"] = 0

    result = proof.evaluate_snapshot(
        state=state,
        min_samples=1,
        require_sensex=True,
        now_dt=datetime.fromisoformat("2026-04-08T09:20:00+05:30"),
    )

    assert "opening_samples_below_min:0/1" in result["errors"]
    assert "opening_rows_missing" in result["errors"]


def test_evaluate_snapshot_fails_on_bad_sensex_mapping() -> None:
    state = _base_state()
    state["market"]["SENSEX"]["underlying"] = 5269.35
    state["market"]["SENSEX"]["strike"] = 72400.0

    result = proof.evaluate_snapshot(
        state=state,
        min_samples=1,
        require_sensex=True,
        now_dt=datetime.fromisoformat("2026-04-08T09:20:00+05:30"),
    )

    assert any(item.startswith("sensex_underlying_too_low:") for item in result["errors"])
    assert any(item.startswith("sensex_underlying_strike_ratio_high:") for item in result["errors"])


def test_evaluate_waits_until_opening_summary_recovers(monkeypatch: pytest.MonkeyPatch) -> None:
    bad = _base_state()
    bad["panel_meta"]["market"]["opening_window_pair_truth"]["samples"] = 0
    good = _base_state()
    session_date = datetime.now().astimezone().date().isoformat()
    bad["panel_meta"]["market"]["opening_window_pair_truth"]["session_date"] = session_date
    good["panel_meta"]["market"]["opening_window_pair_truth"]["session_date"] = session_date
    states = iter([bad, good])
    clock = iter([100.0, 100.0, 111.0])

    monkeypatch.setattr(proof, "_fetch_state", lambda api_base: next(states))
    monkeypatch.setattr(proof.time, "sleep", lambda _: None)
    monkeypatch.setattr(proof.time, "time", lambda: next(clock))

    result = proof.evaluate(
        api_base="http://127.0.0.1:8900",
        min_samples=1,
        wait_sec=10,
        poll_sec=0.0,
        require_sensex=True,
    )

    assert result["status"] == "PASS_WITH_WARNINGS"
    assert "opening_check_attempts=2" in result["info"]
    assert "opening_window_proof_recovered_after_retry:2" in result["warnings"]
