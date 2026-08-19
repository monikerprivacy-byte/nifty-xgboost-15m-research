from __future__ import annotations

import json

import pytest

from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.feature_registry import (
    FeatureSpec,
    build_operator_clean_feature_registry,
    detect_forbidden_feature_name,
    ensure_feature_columns_safe,
    feature_registry_manifest,
    validate_feature_columns,
    validate_feature_specs,
    write_feature_registry_manifest,
)


def test_operator_clean_feature_registry_covers_current_contract() -> None:
    registry = build_operator_clean_feature_registry()
    assert set(registry) == set(FEATURE_COLUMNS)

    validation = validate_feature_specs(registry)
    assert validation.ok, validation.to_dict()

    for name, spec in registry.items():
        assert spec.feature_name == name
        assert spec.live_available_at_decision_time is True
        assert spec.lookahead_risk == "none"
        assert spec.train_live_parity_check == "required"
        assert spec.trainable is True
        assert spec.feature_group
        assert spec.source == "operator_clean.feature_contract"
        assert spec.interaction_group


def test_feature_registry_rejects_forbidden_leakage_names() -> None:
    forbidden = [
        "future_high_15m",
        "future_option_multiplier",
        "label_1p5x",
        "y_ce_1p5x",
        "first_touch_ts",
        "minutes_to_hit_target",
        "mae_before_1p5x",
        "mfe",
        "future_atm_strike",
        "post_close_oi_change",
        "panel_derived_confidence",
    ]
    for name in forbidden:
        assert detect_forbidden_feature_name(name), name

    validation = validate_feature_columns(FEATURE_COLUMNS + ["future_high_15m"])
    assert not validation.ok
    assert any(issue.feature_name == "future_high_15m" for issue in validation.issues)

    with pytest.raises(ValueError, match="future_high_15m"):
        ensure_feature_columns_safe(FEATURE_COLUMNS + ["future_high_15m"])


def test_feature_registry_rejects_trainable_non_live_or_high_lookahead() -> None:
    spec = FeatureSpec(
        feature_name="unsafe_same_day_eod_oi",
        feature_group="option_chain",
        source="post_close_dump",
        live_available_at_decision_time=False,
        lookahead_risk="high",
        missing_policy="neutral_fill",
        monotonic_direction=0,
        interaction_group="option_chain",
        sample_weight_role="none",
        expected_live_latency_sec=1.0,
        train_live_parity_check="offline_only",
        trainable=True,
    )
    validation = validate_feature_specs([spec])
    assert not validation.ok
    reasons = " ".join(issue.reason for issue in validation.issues)
    assert "live-available" in reasons
    assert "high lookahead" in reasons
    assert "offline-only" in reasons


def test_feature_registry_manifest_is_json_serializable(tmp_path) -> None:
    manifest = feature_registry_manifest()
    assert manifest["schema_version"] == "mechanics_feature_registry_v1"
    assert manifest["feature_count"] == len(FEATURE_COLUMNS)
    assert manifest["validation"]["ok"] is True

    out = write_feature_registry_manifest(tmp_path / "registry.json")
    loaded = json.loads(out.read_text())
    assert loaded["feature_count"] == len(FEATURE_COLUMNS)
    assert loaded["validation"]["ok"] is True
