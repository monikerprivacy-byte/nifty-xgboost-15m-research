from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import observe_index_guarded_hybrid_sessions as observer


def test_resolve_frozen_thresholds_prefers_shadow_compare_artifact(tmp_path, monkeypatch) -> None:
    shadow_artifact = tmp_path / "shadow.json"
    shadow_artifact.write_text(
        json.dumps(
            {
                "lanes": {
                    "ultra_index_reference": {"side_thresholds": {"CE": {"threshold_conf_pct": 55}, "PE": {"threshold_conf_pct": 35}}},
                    "shadow_index_challenger": {"side_thresholds": {"CE": {"threshold_conf_pct": 65}, "PE": {"threshold_conf_pct": 40}}},
                }
            }
        ),
        encoding="utf-8",
    )
    dump_artifact = tmp_path / "dump.json"
    dump_artifact.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(observer, "SHADOW_COMPARE_ARTIFACT", shadow_artifact)
    monkeypatch.setattr(observer, "DUMP_COMPARE_ARTIFACT", dump_artifact)

    out = observer._resolve_frozen_thresholds()

    assert out["ultra_index_reference"] == {"CE": 55.0, "PE": 35.0}
    assert out["shadow_index_challenger"] == {"CE": 65.0, "PE": 40.0}


def test_compare_groups_reports_single_guarded_rescue() -> None:
    groups = [
        {
            "symbol": "NIFTY",
            "bucket_ts": "2026-03-20T09:15:00+05:30",
            "CE": {"option_type": "CE", "router_confidence_pct": 56.6},
            "PE": {"option_type": "PE", "router_confidence_pct": 56.93},
        },
        {
            "symbol": "NIFTY",
            "bucket_ts": "2026-03-20T09:30:00+05:30",
            "CE": {"option_type": "CE", "router_confidence_pct": 40.0},
            "PE": {"option_type": "PE", "router_confidence_pct": 60.0},
        },
    ]

    out = observer._compare_groups(groups, ce_thr=55.0, pe_thr=35.0)

    assert out["route_diff_count"] == 1
    assert out["guarded"].rescue_count == 1
    assert out["route_diff_samples"][0]["guarded_side"] == "CE"
