#!/usr/bin/env python3
"""
Calibrate pooled bottom_state_meta_v1 continuation probabilities.

Purpose:
- use the first real pooled bottom-state model as the raw probability source
- fit post-hoc calibrators for the CONTINUATION class only
- compare raw vs temperature vs beta on validation/test
- emit observer-only payload artifacts for later runtime/panel integration

This is research-only. It does not change live runtime behavior.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from build_bottom_state_meta_v1_feature_manifest import DEFAULT_PARQUET
from train_bottom_state_meta_v1 import (
    CONTINUATION_LABEL_ID,
    DEFAULT_MANIFEST_PATH,
    _json_default,
    load_bottom_state_frame,
    prepare_model_frame,
)


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts" / "research"
LOGS_DIR = ROOT / "logs"
DEFAULT_TRAIN_REPORT = LOGS_DIR / "bottom_state_meta_v1_train_latest.json"
EPS = 1e-6


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clip_prob(values: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.clip(arr, EPS, 1.0 - EPS)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _logit(p: np.ndarray) -> np.ndarray:
    q = _clip_prob(p)
    return np.log(q / (1.0 - q))


def _ece(y_true: np.ndarray, probs: np.ndarray, *, bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = _clip_prob(probs)
    edges = np.linspace(0.0, 1.0, int(bins) + 1)
    total = 0.0
    for idx in range(int(bins)):
        lo = edges[idx]
        hi = edges[idx + 1]
        mask = (p >= lo) & (p < hi if idx < bins - 1 else p <= hi)
        if not np.any(mask):
            continue
        total += float(np.mean(mask)) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(total)


def _round_or_none(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    return round(float(value), digits)


def _calibration_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = _clip_prob(probs)
    return {
        "samples": int(len(y)),
        "base_rate": _round_or_none(float(np.mean(y))) if len(y) else None,
        "mean_pred": _round_or_none(float(np.mean(p))) if len(y) else None,
        "brier": _round_or_none(float(brier_score_loss(y, p))) if len(y) else None,
        "log_loss": _round_or_none(float(log_loss(y, p, labels=[0, 1]))) if len(y) else None,
        "ece_10": _round_or_none(_ece(y, p, bins=10)) if len(y) else None,
    }


def _fit_temperature(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    logits = _logit(probs)
    best_loss = float("inf")
    best_t = 1.0
    for temp in np.geomspace(0.25, 8.0, 400):
        pred = _sigmoid(logits / float(temp))
        loss = float(log_loss(y, pred, labels=[0, 1]))
        if loss < best_loss:
            best_loss = loss
            best_t = float(temp)
    return {"type": "temperature", "temperature": _round_or_none(best_t), "train_log_loss": _round_or_none(best_loss)}


def _predict_temperature(model: Mapping[str, Any], probs: np.ndarray) -> np.ndarray:
    logits = _logit(probs)
    temp = float(model.get("temperature") or 1.0)
    return _clip_prob(_sigmoid(logits / temp))


def _fit_beta(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int32)
    p = _clip_prob(probs)
    x = np.column_stack([np.log(p), -np.log(1.0 - p)])
    clf = LogisticRegression(solver="lbfgs", C=1e6, max_iter=4000)
    clf.fit(x, y)
    train_pred = clf.predict_proba(x)[:, 1]
    return {
        "type": "beta",
        "coef_log_p": _round_or_none(float(clf.coef_[0][0])),
        "coef_log_inv_p": _round_or_none(float(clf.coef_[0][1])),
        "intercept": _round_or_none(float(clf.intercept_[0])),
        "train_log_loss": _round_or_none(float(log_loss(y, train_pred, labels=[0, 1]))),
    }


def _predict_beta(model: Mapping[str, Any], probs: np.ndarray) -> np.ndarray:
    p = _clip_prob(probs)
    z = (
        float(model["coef_log_p"]) * np.log(p)
        + float(model["coef_log_inv_p"]) * (-np.log(1.0 - p))
        + float(model["intercept"])
    )
    return _clip_prob(_sigmoid(z))


def _adaptive_min_selected(total: int) -> int:
    return max(15, min(80, int(round(float(total) * 0.08))))


def _threshold_grid(scores: np.ndarray) -> List[float]:
    vals = _clip_prob(scores)
    out = {round(float(x), 4) for x in np.arange(0.05, 0.96, 0.01)}
    if len(vals):
        qs = np.quantile(vals, np.linspace(0.50, 0.995, 80))
        out.update(round(float(x), 4) for x in qs)
    return sorted(x for x in out if 0.0 < x < 1.0)


def _summarize_selected(frame: pd.DataFrame) -> Dict[str, Any]:
    if frame.empty:
        return {
            "trades": 0,
            "continuation_precision": None,
            "success_rate_1p5x": None,
            "success_rate_2p0x": None,
            "mae_before_1p5x_median_pct": None,
            "mean_score": None,
        }
    return {
        "trades": int(len(frame)),
        "continuation_precision": _round_or_none(float(np.mean(frame["is_continuation"].astype(float)))),
        "success_rate_1p5x": _round_or_none(float(np.mean(frame["hit_1p5x_session"].astype(float))) * 100.0, 2),
        "success_rate_2p0x": _round_or_none(float(np.mean(frame["hit_2p0x_session"].astype(float))) * 100.0, 2),
        "mae_before_1p5x_median_pct": _round_or_none(
            float(pd.to_numeric(frame["future_min_return_15m_pct"], errors="coerce").median()),
            4,
        ),
        "mean_score": _round_or_none(float(pd.to_numeric(frame["score"], errors="coerce").mean())),
    }


def _pick_best_threshold(frame: pd.DataFrame, *, min_selected: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for thr in _threshold_grid(frame["score"].to_numpy(dtype=np.float64)):
        sub = frame.loc[frame["score"] >= float(thr)].copy()
        summary = _summarize_selected(sub)
        rows.append({"threshold": _round_or_none(thr), **summary})
    best: Dict[str, Any] = {}
    for row in rows:
        if int(row["trades"] or 0) < int(min_selected):
            continue
        candidate_key = (
            float(row.get("success_rate_1p5x") or -1.0),
            float(row.get("success_rate_2p0x") or -1.0),
            float(row.get("continuation_precision") or -1.0),
            float(row.get("mae_before_1p5x_median_pct") or -10_000.0),
            int(row.get("trades") or 0),
        )
        best_key = (
            float(best.get("success_rate_1p5x") or -1.0),
            float(best.get("success_rate_2p0x") or -1.0),
            float(best.get("continuation_precision") or -1.0),
            float(best.get("mae_before_1p5x_median_pct") or -10_000.0),
            int(best.get("trades") or 0),
        )
        if not best or candidate_key > best_key:
            best = dict(row)
    return {"best": best, "sweep": rows}


def _jaccard(a: Sequence[str], b: Sequence[str]) -> Optional[float]:
    sa = set(str(x) for x in a)
    sb = set(str(x) for x in b)
    if not sa and not sb:
        return None
    return float(len(sa & sb) / max(1, len(sa | sb)))


def _load_split_frame(
    *,
    parquet_path: Path,
    manifest_path: Path,
    train_report_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    manifest = _load_json(manifest_path)
    train_report = _load_json(train_report_path)
    frame = prepare_model_frame(load_bottom_state_frame(parquet_path), manifest)

    val_dates = set(str(date) for date in train_report.get("val_dates") or [])
    test_dates = set(str(date) for date in train_report.get("test_dates") or [])
    if not val_dates or not test_dates:
        raise RuntimeError("Train report missing val/test dates for calibration")
    val_frame = frame.loc[frame["trade_date"].astype(str).isin(val_dates)].copy()
    test_frame = frame.loc[frame["trade_date"].astype(str).isin(test_dates)].copy()
    if val_frame.empty or test_frame.empty:
        raise RuntimeError("Calibration val/test frame is empty")
    return frame, val_frame, test_frame, manifest, train_report


def _load_pooled_raw_probs(
    *,
    test_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    train_report: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, str]:
    pooled = (train_report.get("pooled_model") or {}).get("artifacts") or {}
    model_path = Path(str(pooled.get("model") or "")).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Pooled model missing: {model_path}")
    feature_columns = [str(col) for col in manifest.get("training_feature_columns") or []]
    booster = xgb.Booster()
    booster.load_model(str(model_path))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        X = frame.loc[:, feature_columns].to_numpy(dtype=np.float32, copy=False)
        dmat = xgb.DMatrix(X, feature_names=feature_columns)
        preds = booster.predict(dmat)
        arr = np.asarray(preds)
        if arr.ndim != 2 or arr.shape[1] <= CONTINUATION_LABEL_ID:
            raise RuntimeError(f"Unexpected pooled prediction shape: {arr.shape}")
        return _clip_prob(arr[:, CONTINUATION_LABEL_ID])

    return predict(val_frame), predict(test_frame), str(model_path)


def build_bottom_state_continuation_calibration(
    *,
    parquet_path: Path,
    manifest_path: Path,
    train_report_path: Path,
) -> Dict[str, Any]:
    _all_frame, val_frame, test_frame, manifest, train_report = _load_split_frame(
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        train_report_path=train_report_path,
    )
    val_raw, test_raw, model_path = _load_pooled_raw_probs(
        test_frame=test_frame,
        val_frame=val_frame,
        train_report=train_report,
        manifest=manifest,
    )

    val_y = val_frame["bottom_state_label_id_v1"].astype(int).eq(CONTINUATION_LABEL_ID).to_numpy(dtype=np.int32)
    test_y = test_frame["bottom_state_label_id_v1"].astype(int).eq(CONTINUATION_LABEL_ID).to_numpy(dtype=np.int32)
    min_selected = _adaptive_min_selected(len(val_frame))
    raw_selected_ids: List[str] = []
    methods: List[Dict[str, Any]] = []

    calibrator_specs: List[Tuple[str, Dict[str, Any], np.ndarray, np.ndarray]] = [
        ("raw_identity", {"type": "identity"}, val_raw, test_raw),
    ]
    temp_model = _fit_temperature(val_y, val_raw)
    calibrator_specs.append(("temperature_continuation", temp_model, _predict_temperature(temp_model, val_raw), _predict_temperature(temp_model, test_raw)))
    beta_model = _fit_beta(val_y, val_raw)
    calibrator_specs.append(("beta_continuation", beta_model, _predict_beta(beta_model, val_raw), _predict_beta(beta_model, test_raw)))

    for name, params, fit_pred, test_pred in calibrator_specs:
        fit_scored = val_frame.copy()
        fit_scored["score"] = fit_pred
        fit_scored["is_continuation"] = val_y.astype(bool)
        test_scored = test_frame.copy()
        test_scored["score"] = test_pred
        test_scored["is_continuation"] = test_y.astype(bool)
        threshold_payload = _pick_best_threshold(fit_scored, min_selected=min_selected)
        best_thr = (threshold_payload.get("best") or {}).get("threshold")
        selected_test = (
            test_scored.loc[test_scored["score"] >= float(best_thr)].copy()
            if best_thr is not None
            else test_scored.iloc[0:0].copy()
        )
        selected_ids = [
            f"{row.trade_date}|{row.symbol}|{row.option_type}|{float(row.strike):.2f}|{row.ts}"
            for row in selected_test.itertuples(index=False)
        ]
        if name == "raw_identity":
            raw_selected_ids = list(selected_ids)
        methods.append(
            {
                "method": name,
                "params": params,
                "fit_calibration": _calibration_metrics(val_y, fit_pred),
                "test_calibration": _calibration_metrics(test_y, test_pred),
                "fit_threshold_pick": threshold_payload.get("best"),
                "holdout_selected": _summarize_selected(selected_test),
                "holdout_selected_overlap_vs_raw_jaccard": _round_or_none(_jaccard(raw_selected_ids, selected_ids))
                if raw_selected_ids
                else None,
            }
        )

    ranked_methods = sorted(
        methods,
        key=lambda row: (
            float(((row.get("test_calibration") or {}).get("ece_10")) or 10**9),
            float(((row.get("test_calibration") or {}).get("log_loss")) or 10**9),
            -float((((row.get("holdout_selected") or {}).get("success_rate_1p5x")) or -1.0)),
            -float((((row.get("holdout_selected") or {}).get("success_rate_2p0x")) or -1.0)),
            -int((((row.get("holdout_selected") or {}).get("trades")) or 0)),
        ),
    )
    best = ranked_methods[0] if ranked_methods else {}

    observer_payload = {
        "generated_at": _now_iso(),
        "mode": "observer_only",
        "score_name": "bottom_state_continuation_calibrated_prob_v1",
        "class_id": CONTINUATION_LABEL_ID,
        "model_path": model_path,
        "train_report_path": str(train_report_path.resolve()),
        "parquet_path": str(parquet_path.resolve()),
        "manifest_path": str(manifest_path.resolve()),
        "recommended_method": best.get("method"),
        "recommended_threshold": ((best.get("fit_threshold_pick") or {}).get("threshold")),
        "test_calibration": best.get("test_calibration"),
        "test_selected_summary": best.get("holdout_selected"),
        "fit_threshold_pick": best.get("fit_threshold_pick"),
        "notes": [
            "Observer-only payload. Do not use directly for broker live autotrade.",
            "Calibrated score is for pooled CONTINUATION class only.",
            "Raw vs calibrated choice is determined by holdout honesty first, buyer outcomes second.",
        ],
    }

    report = {
        "generated_at": _now_iso(),
        "task": "Bottom-state pooled continuation calibration.",
        "scope_notes": [
            "Pooled multiclass winner is treated as the raw continuation probability source.",
            "Calibration target is CONTINUATION vs non-CONTINUATION.",
            "Thresholds are fit on validation only and reported on holdout test only.",
            "Observer payload is read-only; runtime integration remains a later step.",
        ],
        "train_report_path": str(train_report_path.resolve()),
        "pooled_model_path": model_path,
        "val_dates": list(train_report.get("val_dates") or []),
        "test_dates": list(train_report.get("test_dates") or []),
        "val_rows": int(len(val_frame)),
        "test_rows": int(len(test_frame)),
        "raw_holdout_all_rows": _summarize_selected(test_frame.assign(score=test_raw, is_continuation=test_y.astype(bool))),
        "ranked_methods": ranked_methods,
        "observer_payload_preview": observer_payload,
    }
    return {"report": report, "observer_payload": observer_payload}


def _write_outputs(report: Mapping[str, Any], observer_payload: Mapping[str, Any]) -> Dict[str, str]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    tag = _now_tag()

    report_json = LOGS_DIR / f"bottom_state_meta_v1_continuation_calibration_{tag}.json"
    report_md = LOGS_DIR / f"bottom_state_meta_v1_continuation_calibration_{tag}.md"
    latest_report_json = LOGS_DIR / "bottom_state_meta_v1_continuation_calibration_latest.json"
    latest_report_md = LOGS_DIR / "bottom_state_meta_v1_continuation_calibration_latest.md"
    latest_artifact_json = ARTIFACTS_DIR / "bottom_state_meta_v1_continuation_calibration_latest.json"
    versioned_observer_json = ARTIFACTS_DIR / f"bottom_state_meta_v1_observer_payload_{tag}.json"
    latest_observer_json = ARTIFACTS_DIR / "bottom_state_meta_v1_observer_payload_latest.json"

    report_blob = json.dumps(report, indent=2, default=_json_default)
    observer_blob = json.dumps(observer_payload, indent=2, default=_json_default)
    report_json.write_text(report_blob, encoding="utf-8")
    latest_report_json.write_text(report_blob, encoding="utf-8")
    latest_artifact_json.write_text(report_blob, encoding="utf-8")
    versioned_observer_json.write_text(observer_blob, encoding="utf-8")
    latest_observer_json.write_text(observer_blob, encoding="utf-8")

    lines: List[str] = []
    lines.append("# Bottom State Continuation Calibration")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Pooled model: `{report.get('pooled_model_path')}`")
    lines.append(f"- Validation rows: `{report.get('val_rows')}`")
    lines.append(f"- Test rows: `{report.get('test_rows')}`")
    lines.append("")
    for row in report.get("ranked_methods") or []:
        test_cal = row.get("test_calibration") or {}
        hold = row.get("holdout_selected") or {}
        lines.append(
            f"- `{row.get('method')}`: ece=`{test_cal.get('ece_10')}` logloss=`{test_cal.get('log_loss')}` "
            f"thr=`{((row.get('fit_threshold_pick') or {}).get('threshold'))}` trades=`{hold.get('trades')}` "
            f"1.5x=`{hold.get('success_rate_1p5x')}` 2.0x=`{hold.get('success_rate_2p0x')}` "
            f"prec=`{hold.get('continuation_precision')}` overlap_vs_raw=`{row.get('holdout_selected_overlap_vs_raw_jaccard')}`"
        )
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    latest_report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "report_json_latest": str(latest_report_json.resolve()),
        "report_json_versioned": str(report_json.resolve()),
        "report_md_latest": str(latest_report_md.resolve()),
        "report_md_versioned": str(report_md.resolve()),
        "observer_payload_latest": str(latest_observer_json.resolve()),
        "observer_payload_versioned": str(versioned_observer_json.resolve()),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Calibrate pooled bottom-state continuation probability.")
    ap.add_argument("--parquet-path", default=str(DEFAULT_PARQUET), help="Bottom-state parquet path")
    ap.add_argument("--manifest-path", default=str(DEFAULT_MANIFEST_PATH), help="Feature manifest path")
    ap.add_argument("--train-report-path", default=str(DEFAULT_TRAIN_REPORT), help="Latest bottom-state training report")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    out = build_bottom_state_continuation_calibration(
        parquet_path=Path(str(args.parquet_path)).expanduser().resolve(),
        manifest_path=Path(str(args.manifest_path)).expanduser().resolve(),
        train_report_path=Path(str(args.train_report_path)).expanduser().resolve(),
    )
    outputs = _write_outputs(out["report"], out["observer_payload"])
    print(json.dumps(outputs, ensure_ascii=True))


if __name__ == "__main__":
    main()
