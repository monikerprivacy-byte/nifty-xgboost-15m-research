from __future__ import annotations

from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.feature_registry import (
    build_operator_clean_underlying_v1_feature_registry,
    validate_feature_columns,
    validate_feature_specs,
)
from operator_clean.feature_contract_resolver import resolve_feature_contract
from operator_clean.underlying_feature_contract import (
    REMOVED_CE_PE_FEATURE_COLUMNS,
    UNDERLYING_OHLCV_FEATURE_COLUMNS,
    UNDERLYING_V1_FEATURE_COLUMNS,
    build_underlying_v1_feature_frame,
    operator_row_to_underlying_v1_feature_dict,
    resolve_underlying_v1_interaction_constraints,
    underlying_v1_monotone_constraints_tuple,
)


def test_underlying_v1_contract_removes_ce_pe_pair_features_and_keeps_old_contract_intact() -> None:
    assert set(REMOVED_CE_PE_FEATURE_COLUMNS).issubset(FEATURE_COLUMNS)
    assert not set(REMOVED_CE_PE_FEATURE_COLUMNS).intersection(UNDERLYING_V1_FEATURE_COLUMNS)
    assert set(UNDERLYING_OHLCV_FEATURE_COLUMNS).issubset(UNDERLYING_V1_FEATURE_COLUMNS)
    assert len(UNDERLYING_V1_FEATURE_COLUMNS) == len(FEATURE_COLUMNS) - len(REMOVED_CE_PE_FEATURE_COLUMNS) + len(
        UNDERLYING_OHLCV_FEATURE_COLUMNS
    )


def test_underlying_v1_row_builder_adds_bounded_ohlcv_features() -> None:
    features = operator_row_to_underlying_v1_feature_dict(
        {
            "alignment_score": 62.0,
            "return_1b": 0.50,
            "return_2b": -0.75,
            "return_4b": 1.25,
            "atr_ratio_5b": 1.5,
            "atr_ratio_10b": 2.0,
            "vwap_distance_pct": -0.80,
            "rsi_14": 64.0,
            "bb_pct_b": 0.72,
            "volume": 2500,
            "trailing_volume_median": 1000,
        }
    )

    assert list(features) == UNDERLYING_V1_FEATURE_COLUMNS
    for removed in REMOVED_CE_PE_FEATURE_COLUMNS:
        assert removed not in features
    assert features["return_1b"] == 0.5
    assert features["return_2b"] == -0.5
    assert features["return_4b"] == 0.5
    assert features["atr_ratio_5b"] == 0.5
    assert round(features["atr_ratio_10b"], 6) == round(2.0 / 3.0, 6)
    assert features["vwap_distance_pct"] == -0.4
    assert features["rsi_14"] == 0.64
    assert features["bb_pct_b"] == 0.72
    assert features["volume_surge_flag"] == 1.0


def test_underlying_v1_frame_constraints_and_registry_validate() -> None:
    frame = build_underlying_v1_feature_frame([{"alignment_score": 50.0}])
    assert list(frame.columns) == UNDERLYING_V1_FEATURE_COLUMNS
    assert frame.shape == (1, len(UNDERLYING_V1_FEATURE_COLUMNS))

    ce = underlying_v1_monotone_constraints_tuple(UNDERLYING_V1_FEATURE_COLUMNS, "CE")
    pe = underlying_v1_monotone_constraints_tuple(UNDERLYING_V1_FEATURE_COLUMNS, "PE")
    pos = {name: idx for idx, name in enumerate(UNDERLYING_V1_FEATURE_COLUMNS)}
    assert ce[pos["impact_flow_signed"]] == 1
    assert pe[pos["impact_flow_signed"]] == -1
    assert ce[pos["return_1b"]] == 0
    assert pe[pos["return_1b"]] == 0

    groups = resolve_underlying_v1_interaction_constraints(UNDERLYING_V1_FEATURE_COLUMNS)
    assert groups
    assert list(UNDERLYING_OHLCV_FEATURE_COLUMNS) in groups

    registry = build_operator_clean_underlying_v1_feature_registry()
    assert set(registry) == set(UNDERLYING_V1_FEATURE_COLUMNS)
    assert validate_feature_specs(registry).ok
    assert validate_feature_columns(UNDERLYING_V1_FEATURE_COLUMNS, registry=registry).ok
    for name in UNDERLYING_OHLCV_FEATURE_COLUMNS:
        assert registry[name].feature_group == "underlying_ohlcv_state"
        assert registry[name].source == "native_underlying_ohlcv"


def test_feature_contract_resolver_supports_legacy_and_underlying_v1() -> None:
    legacy = resolve_feature_contract("legacy")
    underlying = resolve_feature_contract("underlying_v1")

    assert legacy.name == "operator_clean_legacy"
    assert underlying.name == "underlying_v1"
    assert "htf_ce_core" in legacy.feature_columns
    assert "htf_ce_core" not in underlying.feature_columns
    assert "return_1b" in underlying.feature_columns
