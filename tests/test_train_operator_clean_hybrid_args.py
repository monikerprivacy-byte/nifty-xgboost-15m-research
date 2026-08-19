from __future__ import annotations

import argparse

from train_operator_clean_hybrid import build_xgb_model_params_from_args


def _args(**overrides: object) -> argparse.Namespace:
    base: dict[str, object] = {
        "learning_rate": 0.025,
        "n_estimators": 1200,
        "max_depth": 3,
        "min_child_weight": 12.0,
        "gamma": 0.35,
        "subsample": 0.75,
        "colsample_bytree": 0.70,
        "colsample_bylevel": 0.90,
        "colsample_bynode": 0.85,
        "reg_alpha": 0.60,
        "reg_lambda": 10.0,
        "max_bin": 1024,
        "max_delta_step": 1.0,
        "n_jobs": 8,
        "booster": "gbtree",
        "dart_rate_drop": 0.10,
        "dart_skip_drop": 0.50,
        "dart_sample_type": "uniform",
        "dart_normalize_type": "tree",
        "dart_one_drop": False,
    }
    base.update(overrides)
    return argparse.Namespace(**base)


def test_build_xgb_model_params_defaults_to_gbtree() -> None:
    params = build_xgb_model_params_from_args(_args())

    assert params["booster"] == "gbtree"
    assert params["objective"] == "binary:logistic"
    assert params["eval_metric"] == "logloss"
    assert "rate_drop" not in params


def test_build_xgb_model_params_includes_dart_only_when_requested() -> None:
    params = build_xgb_model_params_from_args(
        _args(
            booster="dart",
            dart_rate_drop=0.22,
            dart_skip_drop=0.61,
            dart_sample_type="weighted",
            dart_normalize_type="forest",
            dart_one_drop=True,
        )
    )

    assert params["booster"] == "dart"
    assert params["rate_drop"] == 0.22
    assert params["skip_drop"] == 0.61
    assert params["sample_type"] == "weighted"
    assert params["normalize_type"] == "forest"
    assert params["one_drop"] is True
