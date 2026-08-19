from __future__ import annotations

import json
from pathlib import Path

from analyze_soft_risk_observer_audit import audit_soft_risk_rows, run_audit


def _rows() -> list[dict[str, object]]:
    return [
        {
            "symbol": "NIFTY",
            "selected_side": "CE",
            "soft_risk_tier": "A_PLUS",
            "soft_risk_score_pct": 24.0,
            "suggested_size_mult": 1.10,
            "target_confidence_1p5x_pct": 61.0,
            "prediction_contract_publish_score_pct": 84.0,
            "contract_spread_pct": 0.40,
            "signal_refresh_age_sec": 12.0,
            "contract_source": "DHAN_WS_LIVE",
            "current_price": 100.0,
            "entry_option_max_pay": 105.0,
            "y_ce_1p2x": 1,
            "y_ce_1p3x": 1,
            "y_ce_1p5x": 1,
            "y_ce_1p7x": 0,
            "y_ce_2p0x": 0,
        },
        {
            "symbol": "NIFTY",
            "selected_side": "PE",
            "soft_risk_tier": "CAUTION",
            "soft_risk_score": 68.0,
            "suggested_size_mult": 0.35,
            "target_confidence_1p5x_pct": 42.0,
            "prediction_contract_publish_score_pct": 63.0,
            "contract_spread_pct": 1.20,
            "signal_refresh_age_sec": 90.0,
            "contract_source": "DB_FALLBACK",
            "current_price": 120.0,
            "entry_option_max_pay": 115.0,
            "y_pe_1p2x": 1,
            "y_pe_1p3x": 0,
            "y_pe_1p5x": 0,
            "y_pe_1p7x": 0,
            "y_pe_2p0x": 0,
        },
        {
            "symbol": "BANKNIFTY",
            "selected_side": "CE",
            "soft_risk_tier": "NORMAL",
            "soft_risk_score_pct": 48.0,
            "suggested_size_mult": 0.65,
            "contract_source": "UPSTOX_LIVE",
            "current_price": 80.0,
            "entry_option_max_pay": 90.0,
            "chosen_hit_1p5x": 0,
        },
    ]


def test_audit_soft_risk_rows_splits_tier_side_and_outcomes() -> None:
    report = audit_soft_risk_rows(_rows())

    assert report["status"] == "OK"
    assert report["rows_with_soft_risk"] == 3
    assert report["tier_rows"]["A_PLUS"] == 1
    assert report["side_rows"]["CE"] == 2
    assert report["by_tier"]["A_PLUS"]["hit_rate_1p5x"] == 1.0
    assert report["by_tier"]["CAUTION"]["hit_rate_1p5x"] == 0.0
    assert report["by_side"]["CE"]["rows"] == 2
    assert report["by_side"]["PE"]["max_pay_ok_rate"] == 0.0
    assert report["by_tier_side"]["A_PLUS"]["CE"]["avg_suggested_size_mult"] == 1.10
    assert report["next_action"] == "collect_post_session_outcomes_and_compare_full_target_ladder"


def test_audit_soft_risk_rows_handles_missing_observer_rows() -> None:
    report = audit_soft_risk_rows([{"symbol": "NIFTY", "selected_side": "CE"}])

    assert report["status"] == "NO_SOFT_RISK_ROWS"
    assert report["rows_with_soft_risk"] == 0
    assert report["soft_risk_coverage_rate"] == 0.0
    assert report["next_action"] == "restart_or_wait_for_next_active_prediction_cycle_to_collect_soft_risk_rows"


def test_run_audit_writes_latest_artifacts(tmp_path: Path) -> None:
    input_path = tmp_path / "snapshots.jsonl"
    input_path.write_text("\n".join(json.dumps(row) for row in _rows()) + "\n", encoding="utf-8")

    report = run_audit(input_path, tmp_path / "logs", tag="unit")

    assert report["status"] == "OK"
    assert Path(report["output_json"]).exists()
    assert Path(report["output_md"]).exists()
    latest = json.loads((tmp_path / "logs" / "soft_risk_observer_audit_latest.json").read_text(encoding="utf-8"))
    assert latest["rows_with_soft_risk"] == 3
