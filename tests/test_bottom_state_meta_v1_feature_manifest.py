from __future__ import annotations

import pytest

from build_bottom_state_meta_v1 import BOTTOM_STATE_META_V1_COLUMNS
from build_bottom_state_meta_v1_feature_manifest import (
    FUTURE_LEAKAGE_COLUMNS,
    PROHIBITED_MONOTONIC_FEATURES,
    RULE_DERIVED_COLUMNS,
    build_bottom_state_feature_manifest,
    resolve_xgboost_interaction_constraint_indices,
    training_feature_columns,
)


def test_bottom_state_feature_manifest_is_schema_safe_and_leakage_free() -> None:
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS))

    validation = manifest["validation"]
    assert validation["ok"] is True
    assert validation["missing_required_schema_columns"] == []
    assert validation["training_vs_excluded_overlap"] == []
    assert validation["bad_group_refs"] == {}

    training_cols = set(manifest["training_feature_columns"])
    for col in FUTURE_LEAKAGE_COLUMNS + RULE_DERIVED_COLUMNS:
        assert col not in training_cols


def test_bottom_state_feature_manifest_builds_valid_interaction_constraint_indices() -> None:
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS))

    feature_cols = manifest["training_feature_columns"]
    indices = resolve_xgboost_interaction_constraint_indices(
        feature_cols,
        manifest["interaction_constraints_feature_names"],
    )
    assert set(indices) == set(manifest["interaction_constraints_feature_names"])

    flat_indices = {idx for group in indices.values() for idx in group}
    assert 0 in flat_indices
    assert max(flat_indices) < len(feature_cols)

    expiry_group = manifest["interaction_constraints_feature_names"]["expiry_clock_regime"]
    assert "days_to_expiry" in expiry_group
    assert "time_to_close_min" in expiry_group


def test_bottom_state_feature_manifest_rejects_missing_required_schema_columns() -> None:
    bad_schema = [col for col in BOTTOM_STATE_META_V1_COLUMNS if col != "expiry_bucket_ord"]
    with pytest.raises(ValueError, match="missing required columns"):
        build_bottom_state_feature_manifest(schema_columns=bad_schema)


def test_bottom_state_feature_manifest_locks_no_monotonic_dte_policy() -> None:
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS))

    assert manifest["monotonic_constraints"] == {}
    for col in PROHIBITED_MONOTONIC_FEATURES:
        assert col in manifest["prohibited_monotonic_features"]
        assert col in training_feature_columns() or col == "strike_distance_x_dte"
