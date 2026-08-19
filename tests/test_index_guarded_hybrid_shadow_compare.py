from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyze_session_normal_shadow_performance import ContractEvent
import sandbox_index_guarded_hybrid_shadow_compare as shadow_compare


def test_guarded_dual_pass_rescue_only_flips_dual_pass_rows() -> None:
    groups = [
        {
            "symbol": "NIFTY",
            "bucket_ts": "2026-03-20T09:15:00",
            "CE": {"option_type": "CE", "router_confidence_pct": 56.0},
            "PE": {"option_type": "PE", "router_confidence_pct": 59.0},
        },
        {
            "symbol": "NIFTY",
            "bucket_ts": "2026-03-20T09:30:00",
            "CE": {"option_type": "CE", "router_confidence_pct": 54.0},
            "PE": {"option_type": "PE", "router_confidence_pct": 70.0},
        },
    ]

    out = shadow_compare._guarded_dual_pass_rescue_with_meta(groups, ce_thr=55.0, pe_thr=50.0)

    assert out.route_map[("NIFTY", "2026-03-20T09:15:00")] == "CE"
    assert out.route_map[("NIFTY", "2026-03-20T09:30:00")] == "PE"
    assert out.rescue_count == 1


def test_evaluate_event_with_timing_computes_hit_times_and_mae() -> None:
    event = ContractEvent(
        symbol="NIFTY",
        option_type="CE",
        expiry_date="2026-03-27",
        strike=23000.0,
        entry_dt=datetime(2026, 3, 20, 9, 15),
        entry_price=100.0,
        confidence_pct=60.0,
        is_allowed=False,
    )
    contract_map = {
        ("NIFTY", "CE", "2026-03-27", 23000.0): [
            (datetime(2026, 3, 20, 9, 15), 105.0, 97.0, 101.0),
            (datetime(2026, 3, 20, 9, 30), 151.0, 96.0, 145.0),
            (datetime(2026, 3, 20, 9, 45), 205.0, 110.0, 190.0),
        ]
    }

    out = shadow_compare._evaluate_event_with_timing(contract_map, event)

    assert out is not None
    assert out["hit_1p5x"] is True
    assert out["hit_2p0x"] is True
    assert out["minutes_to_1p5x"] == 15.0
    assert out["minutes_to_2p0x"] == 30.0
    assert round(out["mae_pct"], 2) == -4.0
