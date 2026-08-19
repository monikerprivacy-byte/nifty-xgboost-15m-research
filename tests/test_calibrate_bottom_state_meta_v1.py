from __future__ import annotations

import json
from pathlib import Path

from build_bottom_state_meta_v1 import BOTTOM_STATE_META_V1_COLUMNS
from build_bottom_state_meta_v1_feature_manifest import build_bottom_state_feature_manifest
from calibrate_bottom_state_meta_v1 import build_bottom_state_continuation_calibration
from train_bottom_state_meta_v1 import train_bottom_state_meta_v1

from tests.test_train_bottom_state_meta_v1 import _synthetic_bottom_state_frame


def test_build_bottom_state_continuation_calibration_smoke(tmp_path: Path) -> None:
    frame = _synthetic_bottom_state_frame(days=36)
    parquet_path = tmp_path / "bottom_state_meta_v1_latest.parquet"
    manifest_path = tmp_path / "bottom_state_meta_v1_feature_manifest_latest.json"
    model_root = tmp_path / "models"
    train_report_path = tmp_path / "bottom_state_meta_v1_train_latest.json"

    frame.to_parquet(parquet_path, index=False)
    manifest = build_bottom_state_feature_manifest(schema_columns=list(BOTTOM_STATE_META_V1_COLUMNS), parquet_path=parquet_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    train_out = train_bottom_state_meta_v1(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        model_root=model_root,
        log_dir=tmp_path / "logs",
        artifact_dir=tmp_path / "artifacts",
        params_override={"n_estimators": 24, "early_stopping_rounds": 5, "max_depth": 3},
    )
    train_report_path.write_text(json.dumps(train_out["report"], indent=2), encoding="utf-8")

    out = build_bottom_state_continuation_calibration(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        train_report_path=train_report_path,
    )

    report = out["report"]
    observer_payload = out["observer_payload"]

    assert report["task"] == "Bottom-state pooled continuation calibration."
    assert report["ranked_methods"]
    assert report["ranked_methods"][0]["method"] in {
        "raw_identity",
        "temperature_continuation",
        "beta_continuation",
    }
    assert observer_payload["mode"] == "observer_only"
    assert observer_payload["recommended_method"] == report["ranked_methods"][0]["method"]
    assert observer_payload["score_name"] == "bottom_state_continuation_calibrated_prob_v1"
