from __future__ import annotations

from typing import Any

from tune_operator_clean_hybrid_optuna import buyer_validation_utility, suggest_xgb_params


class _FakeTrial:
    def __init__(self, values: dict[str, Any]) -> None:
        self.values = dict(values)

    def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
        return self.values.get(name, choices[0])

    def suggest_int(self, name: str, low: int, high: int, step: int = 1) -> int:
        return int(self.values.get(name, low))

    def suggest_float(
        self,
        name: str,
        low: float,
        high: float,
        step: float | None = None,
        log: bool = False,
    ) -> float:
        return float(self.values.get(name, low))


def test_suggest_xgb_params_keeps_gbtree_when_dart_not_allowed() -> None:
    params = suggest_xgb_params(_FakeTrial({"booster": "dart"}), allow_dart=False, n_jobs=4)

    assert params["booster"] == "gbtree"
    assert params["n_jobs"] == 4
    assert "rate_drop" not in params


def test_suggest_xgb_params_adds_dart_fields_when_enabled() -> None:
    params = suggest_xgb_params(
        _FakeTrial(
            {
                "booster": "dart",
                "dart_rate_drop": 0.18,
                "dart_skip_drop": 0.55,
                "dart_sample_type": "weighted",
                "dart_normalize_type": "forest",
                "dart_one_drop": True,
            }
        ),
        allow_dart=True,
        n_jobs=6,
    )

    assert params["booster"] == "dart"
    assert params["rate_drop"] == 0.18
    assert params["skip_drop"] == 0.55
    assert params["sample_type"] == "weighted"
    assert params["normalize_type"] == "forest"
    assert params["one_drop"] is True


def test_suggest_xgb_params_pilot_profile_uses_smaller_tree_budget() -> None:
    params = suggest_xgb_params(_FakeTrial({}), allow_dart=False, n_jobs=2, profile="pilot")

    assert 150 <= params["n_estimators"] <= 450
    assert 256 <= params["max_bin"] <= 512
    assert 2 <= params["max_depth"] <= 3


def test_buyer_validation_utility_prefers_better_buyer_metrics() -> None:
    weak = buyer_validation_utility(
        {
            "chosen_hit_rate_1p5x": 0.12,
            "chosen_hit_rate_2p0x": 0.03,
            "decisive_accuracy": 0.48,
            "balanced_accuracy_side": 0.50,
            "wrong_pe_when_actual_ce": 0.32,
            "wrong_ce_when_actual_pe": 0.28,
            "median_minutes_to_1p5x_hit": 55.0,
            "median_minutes_to_2p0x_hit": 80.0,
            "median_mae_before_1p5x_hit": -4.5,
            "median_mae_before_2p0x_hit": -6.0,
        },
        {"val_logloss": 0.61},
        {"val_logloss": 0.58},
        profile="buyer_1p5x_primary",
    )
    strong = buyer_validation_utility(
        {
            "chosen_hit_rate_1p5x": 0.24,
            "chosen_hit_rate_2p0x": 0.08,
            "decisive_accuracy": 0.63,
            "balanced_accuracy_side": 0.61,
            "wrong_pe_when_actual_ce": 0.18,
            "wrong_ce_when_actual_pe": 0.15,
            "median_minutes_to_1p5x_hit": 22.0,
            "median_minutes_to_2p0x_hit": 44.0,
            "median_mae_before_1p5x_hit": -2.0,
            "median_mae_before_2p0x_hit": -3.0,
        },
        {"val_logloss": 0.49},
        {"val_logloss": 0.46},
        profile="buyer_1p5x_primary",
    )

    assert strong > weak
