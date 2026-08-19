#!/usr/bin/env python3
"""
Train/deploy a guarded ultra-hybrid challenger using gap-open features.

Scope:
- INTRADAY_INDEX_15M
- EOD_INDEX

Design:
- Keep current ultra-hybrid as the reference.
- Build a challenger feature pack by appending gap-open features.
- Re-train all heads for the segment on the same split.
- Only deploy if the challenger clears conservative acceptance gates.
"""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from data_engine import DataEngine
from settings import DB_TABLE_NAME
from train_ultra_hybrid_best_mix import eval_head_models, reg_metrics, train_regressor
from train_ultra_hybrid_fresh import (
    THRESH_OBJECTIVE,
    ULTRA_DIR,
    MANIFEST_PATH,
    apply_intraday_quality_filter,
    build_pair_frame,
    ensure_feature_cols,
    load_manifest,
    load_raw_rows,
    load_segment_meta,
    resolve_feature_columns,
    resolve_spike_min_return_pct,
    segment_source,
    split_time_ordered,
)
from tune_all_models_sandbox import _candidate_specs, _direction_threshold_score
from ultra_model_context import (
    attach_manifest_run_log,
    attach_training_context,
    build_training_context,
)
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
GAP_BASE_FEATURES = [
    "gap_open_prev_close_pct",
    "gap_open_prev_close_abs_pct",
    "gap_open_prev_close_dir",
]


@dataclass
class TrainedClassifier:
    model: xgb.XGBClassifier
    threshold: float
    metrics: Dict[str, Any]
    label: str
    params: Dict[str, Any]


def now_iso() -> str:
    return datetime.now().isoformat()


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    return str(obj)


def make_recent_weights(time_values: np.ndarray) -> np.ndarray:
    n = len(time_values)
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    order = np.argsort(time_values)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.linspace(0.0, 1.0, num=n, dtype=np.float32)
    return np.where(ranks >= 0.80, 1.30, np.where(ranks >= 0.40, 1.00, 0.85)).astype(np.float32)


def gap_feature_columns(feature_cols: List[str]) -> List[str]:
    out = list(feature_cols)
    for side in ("ce", "pe"):
        for base in GAP_BASE_FEATURES:
            col = f"{side}_{base}"
            if col not in out:
                out.append(col)
    return out


def load_candidate_cfg(name: str) -> Dict[str, Any]:
    specs = {row["name"]: row for row in _candidate_specs(["dummy"])}
    if name not in specs:
        raise RuntimeError(f"Unknown candidate spec: {name}")
    return copy.deepcopy(specs[name])


def train_classifier_candidate(
    head_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    base_params: Dict[str, Any],
    candidate_cfg: Dict[str, Any],
) -> TrainedClassifier:
    params = copy.deepcopy(base_params or {})
    params.update(dict((candidate_cfg.get("model_params_override", {}) or {}).get(head_name, {}) or {}))
    params.pop("early_stopping_rounds", None)
    params["objective"] = "binary:logistic"
    params["eval_metric"] = "logloss"
    params.setdefault("n_jobs", 4)
    params.setdefault("random_state", 42)
    params.setdefault("tree_method", "hist")

    cw_key = "direction_class_weight" if head_name == "direction" else "spike_class_weight"
    thr_key = "direction_threshold_weights" if head_name == "direction" else "spike_threshold_weights"
    cw_cfg = dict(candidate_cfg.get(cw_key, {}) or {})
    use_cw = bool(cw_cfg.get("enabled", True))
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    raw_spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
    eff = 1.0
    if use_cw and raw_spw > 0:
        alpha = float(cw_cfg.get("alpha", 1.0))
        cap = float(cw_cfg.get("cap", 6.0))
        min_apply = float(cw_cfg.get("min_apply", 1.02))
        eff = 1.0 + max(0.0, (raw_spw - 1.0)) * alpha
        eff = min(eff, cap)
        if eff >= min_apply:
            params["scale_pos_weight"] = eff
    elif raw_spw > 0:
        params["scale_pos_weight"] = raw_spw

    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    val_proba = model.predict_proba(X_val)[:, 1]
    grid = (
        np.arange(0.35, 0.81, 0.01, dtype=np.float32)
        if head_name == "direction"
        else np.arange(0.20, 0.91, 0.01, dtype=np.float32)
    )
    weights = dict(candidate_cfg.get(thr_key, {}) or {})

    best_thr = 0.5
    best_score = -1.0
    best_val_acc = 0.0
    best_val_bal = 0.0
    best_val_f1 = 0.0
    for thr in grid:
        pred = (val_proba >= thr).astype(np.int32)
        score, acc, bal, f1 = _direction_threshold_score(y_val, pred, weights)
        if score > best_score:
            best_thr = float(thr)
            best_score = float(score)
            best_val_acc = float(acc)
            best_val_bal = float(bal)
            best_val_f1 = float(f1)

    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_thr).astype(np.int32)
    metrics = {
        "accuracy": float(accuracy_score(y_test, test_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, test_pred)),
        "f1": float(f1_score(y_test, test_pred, zero_division=0)),
        "threshold": float(best_thr),
        "val_score": float(best_score),
        "val_accuracy": float(best_val_acc),
        "val_balanced_accuracy": float(best_val_bal),
        "val_f1": float(best_val_f1),
        "raw_scale_pos_weight": float(raw_spw),
        "effective_scale_pos_weight": float(eff),
    }
    return TrainedClassifier(
        model=model,
        threshold=float(best_thr),
        metrics=metrics,
        label=str(candidate_cfg.get("name")),
        params=copy.deepcopy(params),
    )


def choose_best_classifier(
    head_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    base_params: Dict[str, Any],
    candidate_names: List[str],
) -> TrainedClassifier:
    ranked: List[TrainedClassifier] = []
    for name in candidate_names:
        cfg = load_candidate_cfg(name)
        cfg["name"] = name
        ranked.append(
            train_classifier_candidate(
                head_name=head_name,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                base_params=base_params,
                candidate_cfg=cfg,
            )
        )
    ranked.sort(
        key=lambda row: (
            float(row.metrics.get("val_score", 0.0)),
            float(row.metrics.get("balanced_accuracy", 0.0)),
            float(row.metrics.get("accuracy", 0.0)),
        ),
        reverse=True,
    )
    return ranked[0]


def build_segment_frame(seg_key: str) -> Tuple[Dict[str, Any], pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, str, List[str]]:
    seg_dir = ULTRA_DIR / seg_key.lower()
    seg_meta = load_segment_meta(seg_dir)
    src_type = segment_source(seg_key, seg_meta)
    table = intraday_research_table() if src_type.startswith("INTRA") else DB_TABLE_NAME
    symbols = [str(s).upper().strip() for s in (seg_meta.get("symbols") or []) if str(s).strip()]
    if not symbols:
        raise RuntimeError(f"{seg_key}: no symbols in meta")

    current_feature_cols = resolve_feature_columns(seg_key, src_type, list(DataEngine().get_feature_columns()), seg_dir / "feature_columns.pkl")
    paired_base_features = list(DataEngine().get_feature_columns()) + [f for f in GAP_BASE_FEATURES if f not in DataEngine().get_feature_columns()]
    challenger_feature_cols = gap_feature_columns(current_feature_cols)

    df_raw = load_raw_rows(table, symbols)
    df_raw = apply_intraday_quality_filter(df_raw, seg_key)
    if df_raw.is_empty():
        raise RuntimeError(f"{seg_key}: raw data empty")
    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        raise RuntimeError(f"{seg_key}: engineered data empty")

    time_col = "ts" if ("ts" in df_feat.columns and bool(df_feat.select(pl.col("ts").is_not_null().any()).item())) else "date"
    forward_bars = int(seg_meta.get("forward_bars", 2) or 2)
    spike_min_return_pct = resolve_spike_min_return_pct(
        seg_key,
        src_type,
        float((seg_meta.get("head_metrics", {}) or {}).get("spike_label_min_return_pct", 0.6 if src_type.startswith("INTRA") else 1.2)),
    )
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=paired_base_features,
        time_col=time_col,
        forward_bars=forward_bars,
        spike_min_return_pct=spike_min_return_pct,
    )
    if df_pair.is_empty():
        raise RuntimeError(f"{seg_key}: pair frame empty")
    df_pair = ensure_feature_cols(df_pair, challenger_feature_cols)
    train_df, val_df, test_df = split_time_ordered(df_pair, time_col)
    if train_df.is_empty() or val_df.is_empty() or test_df.is_empty():
        raise RuntimeError(f"{seg_key}: invalid split")
    return seg_meta, df_raw, df_pair, train_df, val_df, test_df, time_col, challenger_feature_cols


def acceptance_gate(seg_key: str, before_eval: Dict[str, Any], after_eval: Dict[str, Any]) -> Tuple[bool, str]:
    class_delta = float(after_eval["class_score"] - before_eval["class_score"])
    rmse_delta = float(after_eval["combined_rmse"] - before_eval["combined_rmse"])
    dir_delta = float(after_eval["direction_balanced_accuracy"] - before_eval["direction_balanced_accuracy"])
    spk_delta = float(after_eval["spike_balanced_accuracy"] - before_eval["spike_balanced_accuracy"])

    if class_delta >= 0.005 and rmse_delta <= 0.15:
        return True, f"class_score {class_delta:+.4f}, combined_rmse {rmse_delta:+.4f}"
    if seg_key == "EOD_INDEX" and dir_delta >= 0.01 and spk_delta >= 0.005 and rmse_delta <= 0.25:
        return True, f"dir_bal {dir_delta:+.4f}, spike_bal {spk_delta:+.4f}, combined_rmse {rmse_delta:+.4f}"
    return False, f"class_score {class_delta:+.4f}, combined_rmse {rmse_delta:+.4f}, dir_bal {dir_delta:+.4f}, spike_bal {spk_delta:+.4f}"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"gap_challenger_{run_ts}"
    run_type = "gap_challenger_deploy"
    backup_dir = LOGS_DIR / f"ultra_gap_challenger_backup_{run_ts}"
    backup_dir.mkdir(parents=True, exist_ok=True)
    temp_root = LOGS_DIR / f"ultra_gap_challenger_tmp_{run_ts}"
    temp_root.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest()
    segments_payload = manifest.get("segments", {}) or {}

    report: Dict[str, Any] = {
        "run_started": now_iso(),
        "backup_dir": str(backup_dir),
        "segments": {},
    }
    segment_contexts: Dict[str, Dict[str, Any]] = {}

    shutil.copy2(MANIFEST_PATH, backup_dir / "ultra_hybrid_manifest_before.json")

    segment_plan = {
        "INTRADAY_INDEX_15M": {
            "direction_candidates": ["current_baseline", "reduced_tuned_accuracy", "reduced_tuned_stable"],
            "spike_candidates": ["current_baseline", "reduced_tuned_accuracy", "reduced_tuned_stable"],
        },
        "EOD_INDEX": {
            "direction_candidates": ["current_baseline", "reduced_tuned_accuracy", "reduced_tuned_stable"],
            "spike_candidates": ["current_baseline", "reduced_tuned_accuracy", "reduced_tuned_stable"],
        },
    }

    for seg_key, cfg in segment_plan.items():
        seg_dir = ULTRA_DIR / seg_key.lower()
        seg_backup = backup_dir / seg_key.lower()
        seg_backup.mkdir(parents=True, exist_ok=True)
        for fn in ("direction_model.json", "gain_model.json", "stop_model.json", "spike_model.json", "meta.json", "feature_columns.pkl"):
            src = seg_dir / fn
            if src.exists():
                shutil.copy2(src, seg_backup / fn)

        seg_meta, df_raw, df_pair, train_df, val_df, test_df, time_col, challenger_feature_cols = build_segment_frame(seg_key)
        tmp_seg_dir = temp_root / seg_key.lower()
        tmp_seg_dir.mkdir(parents=True, exist_ok=True)

        X_train = train_df.select(challenger_feature_cols).to_numpy().astype(np.float32)
        X_val = val_df.select(challenger_feature_cols).to_numpy().astype(np.float32)
        X_test = test_df.select(challenger_feature_cols).to_numpy().astype(np.float32)

        y_train_dir = train_df["y_direction"].to_numpy().astype(np.int32)
        y_val_dir = val_df["y_direction"].to_numpy().astype(np.int32)
        y_test_dir = test_df["y_direction"].to_numpy().astype(np.int32)
        y_train_spk = train_df["y_spike"].to_numpy().astype(np.int32)
        y_val_spk = val_df["y_spike"].to_numpy().astype(np.int32)
        y_test_spk = test_df["y_spike"].to_numpy().astype(np.int32)
        y_train_gain = train_df["y_gain"].to_numpy().astype(np.float32)
        y_val_gain = val_df["y_gain"].to_numpy().astype(np.float32)
        y_test_gain = test_df["y_gain"].to_numpy().astype(np.float32)
        y_train_stop = train_df["y_stop"].to_numpy().astype(np.float32)
        y_val_stop = val_df["y_stop"].to_numpy().astype(np.float32)
        y_test_stop = test_df["y_stop"].to_numpy().astype(np.float32)

        current_params = copy.deepcopy((seg_meta.get("best", {}) or {}).get("params", {}) or {})
        if not current_params:
            raise RuntimeError(f"{seg_key}: missing current direction params")

        direction_best = choose_best_classifier(
            head_name="direction",
            X_train=X_train,
            y_train=y_train_dir,
            X_val=X_val,
            y_val=y_val_dir,
            X_test=X_test,
            y_test=y_test_dir,
            base_params=current_params,
            candidate_names=list(cfg["direction_candidates"]),
        )
        spike_best = choose_best_classifier(
            head_name="spike",
            X_train=X_train,
            y_train=y_train_spk,
            X_val=X_val,
            y_val=y_val_spk,
            X_test=X_test,
            y_test=y_test_spk,
            base_params=current_params,
            candidate_names=list(cfg["spike_candidates"]),
        )

        gain_model, gain_metrics = train_regressor(
            X_train=X_train,
            y_train=y_train_gain,
            X_val=X_val,
            y_val=y_val_gain,
            X_test=X_test,
            y_test=y_test_gain,
            params=dict(current_params),
            sample_weight=None,
        )
        stop_model, stop_metrics = train_regressor(
            X_train=X_train,
            y_train=y_train_stop,
            X_val=X_val,
            y_val=y_val_stop,
            X_test=X_test,
            y_test=y_test_stop,
            params=dict(current_params),
            sample_weight=None,
        )

        direction_best.model.save_model(str(tmp_seg_dir / "direction_model.json"))
        spike_best.model.save_model(str(tmp_seg_dir / "spike_model.json"))
        gain_model.save_model(str(tmp_seg_dir / "gain_model.json"))
        stop_model.save_model(str(tmp_seg_dir / "stop_model.json"))

        old_meta = json.loads((seg_backup / "meta.json").read_text(encoding="utf-8"))
        old_features = list(joblib.load(seg_backup / "feature_columns.pkl"))
        old_thr = dict((old_meta.get("segment_thresholds", {}) or {}))
        old_thr.setdefault("direction", float((old_meta.get("best", {}) or {}).get("threshold", 0.5)))
        old_thr.setdefault("spike", float((old_meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)))

        before_eval = eval_head_models(
            test_df=test_df,
            feature_cols=old_features,
            seg_dir=seg_backup,
            direction_thr=float(old_thr["direction"]),
            spike_thr=float(old_thr["spike"]),
        )
        after_eval = eval_head_models(
            test_df=test_df,
            feature_cols=challenger_feature_cols,
            seg_dir=tmp_seg_dir,
            direction_thr=float(direction_best.threshold),
            spike_thr=float(spike_best.threshold),
        )
        deploy_ok, reason = acceptance_gate(seg_key, before_eval, after_eval)

        trained_heads = ["direction", "spike", "gain", "stop"]
        report["segments"][seg_key] = {
            "feature_count_old": int(len(old_features)),
            "feature_count_new": int(len(challenger_feature_cols)),
            "direction_candidate": str(direction_best.label),
            "spike_candidate": str(spike_best.label),
            "deploy_ok": bool(deploy_ok),
            "deploy_reason": str(reason),
            "before": before_eval,
            "after": after_eval,
            "direction_metrics": copy.deepcopy(direction_best.metrics),
            "spike_metrics": copy.deepcopy(spike_best.metrics),
            "gain_metrics": copy.deepcopy(gain_metrics),
            "stop_metrics": copy.deepcopy(stop_metrics),
        }

        if not deploy_ok:
            continue

        shutil.copy2(tmp_seg_dir / "direction_model.json", seg_dir / "direction_model.json")
        shutil.copy2(tmp_seg_dir / "spike_model.json", seg_dir / "spike_model.json")
        shutil.copy2(tmp_seg_dir / "gain_model.json", seg_dir / "gain_model.json")
        shutil.copy2(tmp_seg_dir / "stop_model.json", seg_dir / "stop_model.json")
        joblib.dump(list(challenger_feature_cols), seg_dir / "feature_columns.pkl")

        head_metrics = dict(seg_meta.get("head_metrics", {}) or {})
        head_metrics.update(
            {
                "gain_rmse": float(gain_metrics["rmse"]),
                "gain_mae": float(gain_metrics["mae"]),
                "stop_rmse": float(stop_metrics["rmse"]),
                "stop_mae": float(stop_metrics["mae"]),
                "spike_accuracy": float(spike_best.metrics["accuracy"]),
                "spike_balanced_accuracy": float(spike_best.metrics["balanced_accuracy"]),
                "spike_threshold": float(spike_best.threshold),
                "spike_threshold_objective": THRESH_OBJECTIVE,
                "spike_val_threshold_objective_score": float(spike_best.metrics["val_score"]),
            }
        )
        seg_meta["best"] = {
            "params": copy.deepcopy(direction_best.params),
            "threshold": float(direction_best.threshold),
            "val_accuracy": float(direction_best.metrics["val_accuracy"]),
            "val_threshold_objective_score": float(direction_best.metrics["val_score"]),
            "threshold_objective": THRESH_OBJECTIVE,
            "test_accuracy": float(direction_best.metrics["accuracy"]),
            "test_balanced_accuracy": float(direction_best.metrics["balanced_accuracy"]),
            "pos_train": float(np.mean(y_train_dir)),
            "pos_test": float(np.mean(y_test_dir)),
        }
        seg_meta["heads"] = {
            "gain": str((seg_dir / "gain_model.json").relative_to(ROOT)),
            "stop": str((seg_dir / "stop_model.json").relative_to(ROOT)),
            "spike": str((seg_dir / "spike_model.json").relative_to(ROOT)),
            "direction": str((seg_dir / "direction_model.json").relative_to(ROOT)),
        }
        seg_meta["head_metrics"] = copy.deepcopy(head_metrics)
        seg_meta["segment_thresholds"] = {
            "direction": float(direction_best.threshold),
            "spike": float(spike_best.threshold),
        }
        seg_meta["generated_at"] = now_iso()
        seg_meta["updated_at"] = now_iso()
        seg_meta["rows"] = {
            "raw": int(len(df_raw)),
            "features": int(len(df_pair)),
            "pair": int(len(df_pair)),
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        }
        train_ctx = build_training_context(
            run_id=run_id,
            run_type=run_type,
            segment_key=seg_key,
            source=segment_source(seg_key, seg_meta),
            feature_mode="gap_augmented",
            feature_count=int(len(challenger_feature_cols)),
            time_col=time_col,
            df_raw=df_raw,
            df_pair=df_pair,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            rows=copy.deepcopy(seg_meta["rows"]),
            notes=[f"direction_candidate={direction_best.label}", f"spike_candidate={spike_best.label}", "trained_heads=direction,spike,gain,stop"],
        )
        seg_meta = attach_training_context(seg_meta, train_ctx, keep_history=20)
        segment_contexts[seg_key] = copy.deepcopy(seg_meta.get("training_context", {}))
        (seg_dir / "meta.json").write_text(json.dumps(seg_meta, indent=2, default=json_safe), encoding="utf-8")

        seg_cfg = segments_payload.get(seg_key, {}) or {}
        seg_cfg["params"] = copy.deepcopy(seg_meta["best"]["params"])
        seg_cfg["threshold"] = float(seg_meta["segment_thresholds"]["direction"])
        seg_cfg["feature_kept"] = int(len(challenger_feature_cols))
        seg_cfg["model"] = str((seg_dir / "direction_model.json").relative_to(ROOT))
        seg_cfg["meta"] = str((seg_dir / "meta.json").relative_to(ROOT))
        seg_cfg["feature_columns"] = str((seg_dir / "feature_columns.pkl").relative_to(ROOT))
        seg_cfg["heads"] = copy.deepcopy(seg_meta["heads"])
        seg_cfg["segment_thresholds"] = copy.deepcopy(seg_meta["segment_thresholds"])
        seg_cfg["head_metrics"] = copy.deepcopy(seg_meta["head_metrics"])
        seg_cfg["training_context"] = copy.deepcopy(seg_meta.get("training_context", {}))
        seg_cfg["best_val_acc"] = float(seg_meta["best"]["val_accuracy"])
        seg_cfg["best_test_acc"] = float(seg_meta["best"]["test_accuracy"])
        seg_cfg["best_test_bal_acc"] = float(seg_meta["best"]["test_balanced_accuracy"])
        segments_payload[seg_key] = seg_cfg

    manifest["segments"] = segments_payload
    manifest["updated_at"] = now_iso()
    manifest["gap_challenger_deploy_at"] = now_iso()
    manifest["gap_challenger_backup_dir"] = str(backup_dir)
    manifest = attach_manifest_run_log(
        manifest,
        run_id=run_id,
        run_type=run_type,
        segment_contexts=segment_contexts,
        keep_history=40,
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, default=json_safe), encoding="utf-8")

    report["run_finished"] = now_iso()
    out_json = LOGS_DIR / f"ultra_gap_challenger_report_{run_ts}.json"
    out_md = LOGS_DIR / f"ultra_gap_challenger_report_{run_ts}.md"
    out_latest = LOGS_DIR / "ultra_gap_challenger_report_latest.json"
    out_json.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2, default=json_safe), encoding="utf-8")

    md_lines = [
        "# Ultra Gap Challenger Report",
        "",
        f"- started: {report['run_started']}",
        f"- finished: {report['run_finished']}",
        f"- backup_dir: {report['backup_dir']}",
        "",
    ]
    for seg_key, seg in report["segments"].items():
        before = seg.get("before", {}) or {}
        after = seg.get("after", {}) or {}
        md_lines.extend(
            [
                f"## {seg_key}",
                f"- deploy_ok: {seg.get('deploy_ok')}",
                f"- deploy_reason: {seg.get('deploy_reason')}",
                f"- direction_candidate: {seg.get('direction_candidate')}",
                f"- spike_candidate: {seg.get('spike_candidate')}",
                f"- feature_count: {seg.get('feature_count_old')} -> {seg.get('feature_count_new')}",
                f"- class_score: {before.get('class_score', 0.0):.4f} -> {after.get('class_score', 0.0):.4f}",
                f"- combined_rmse: {before.get('combined_rmse', 0.0):.4f} -> {after.get('combined_rmse', 0.0):.4f}",
                f"- direction_bal: {before.get('direction_balanced_accuracy', 0.0):.4f} -> {after.get('direction_balanced_accuracy', 0.0):.4f}",
                f"- spike_bal: {before.get('spike_balanced_accuracy', 0.0):.4f} -> {after.get('spike_balanced_accuracy', 0.0):.4f}",
                "",
            ]
        )
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"GAP_CHALLENGER_REPORT_JSON={out_json}")
    print(f"GAP_CHALLENGER_REPORT_MD={out_md}")
    print(f"GAP_CHALLENGER_BACKUP_DIR={backup_dir}")


if __name__ == "__main__":
    main()
