from __future__ import annotations

import pytest

from utils.virtual_trade_runtime import (
    build_virtual_cost_cfg,
    manual_virtual_reliability_grade,
    virtual_fill_execution_sliced,
)


def test_build_virtual_cost_cfg_defaults_model_version() -> None:
    cfg = build_virtual_cost_cfg({})

    assert cfg["model_version"] == "india_option_cost_v1"
    assert cfg["brokerage_per_order"] == pytest.approx(20.0)
    assert cfg["depth_impact_cap_pct"] == pytest.approx(1.5)


def test_virtual_fill_execution_sliced_aligns_freeze_to_lot_size() -> None:
    fill = virtual_fill_execution_sliced(
        141.0,
        1950,
        "BUY",
        context={
            "contract_bid_price": 140.5,
            "contract_ask_price": 141.0,
            "contract_bid_qty": 2600,
            "contract_ask_qty": 2600,
            "lot_size": 65,
            "quantity_freeze": 1800,
        },
        cost_cfg=build_virtual_cost_cfg({}),
    )

    assert fill["sliced"] is True
    assert fill["slice_count"] == 2
    assert fill["slice_qty_limit"] == 1755
    assert fill["slice_sizes"] == [1755, 195]
    assert "FREEZE" in fill["slice_reasons"]


def test_manual_virtual_reliability_grade_mapping() -> None:
    assert manual_virtual_reliability_grade("ENTRY LIVE") == "A"
    assert manual_virtual_reliability_grade("LIVE MATCH") == "B"
    assert manual_virtual_reliability_grade("LIVE HOLD") == "C"
    assert manual_virtual_reliability_grade("STALE HOLD") == "D"
    assert manual_virtual_reliability_grade("ENTRY LIVE", review_only=True) == "X"
