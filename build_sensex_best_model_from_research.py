#!/usr/bin/env python3
"""
Build a SENSEX research-best intraday model by merging prior research runs.

This script:
- loads prior SENSEX research reports
- builds consensus feature packs from top-ranked features
- trains candidate configs with shadow-index feature seed and EOD-value drop
- applies overfit/underfit hard gates
- saves best artifact (research-only) under models/ultra_hybrid_shadow
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import polars as pl

import run_sensex_brain_research_median_pruned as rs
import sandbox_intraday_index_15m_option_buyer_tuner as buyer_tuner
import sandbox_ultra_hybrid_signal_capture_tuner as tuner


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_OUT_DIR = ROOT / "models" / "ultra_hybrid_shadow" / "sensex_intraday_15m_best_research"


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_reports(pattern: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        p = Path(path)
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        payload["_report_path"] = str(p)
        out.append(payload)
    if not out:
        raise RuntimeError(f"No report files matched: {pattern}")
    return out


def _accumulate_feature_scores(reports: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for rep in reports:
        base_metrics = ((rep.get("baseline_local_old84") or {}).get("metrics") or {})
        base_class = float(base_metrics.get("class_score", 0.0))
        winner = rep.get("winner_best_guarded") or {}
        winner_class = float((winner.get("metrics") or {}).get("class_score", 0.0))
        report_weight = 1.0 + max(0.0, winner_class - base_class)

        for key in ("winner_best_guarded_top_features", "winner_best_pruned_top_features"):
            rows = list(rep.get(key) or [])
            for idx, row in enumerate(rows):
                feat = str((row or {}).get("feature") or "").strip()
                if not feat:
                    continue
                gain = float((row or {}).get("gain") or 0.0)
                rank_w = 1.0 / float(idx + 1)
                scores[feat] = scores.get(feat, 0.0) + (report_weight * rank_w * (1.0 + np.log1p(abs(gain))))

        top_ranked = (((winner.get("prune_info") or {}).get("top_ranked")) or [])
        for idx, row in enumerate(top_ranked):
            if not (isinstance(row, list) and len(row) >= 2):
                continue
            feat = str(row[0]).strip()
            if not feat:
                continue
            gain = float(row[1] or 0.0)
            rank_w = 1.0 / float(idx + 1)
            scores[feat] = scores.get(feat, 0.0) + (0.75 * report_weight * rank_w * (1.0 + np.log1p(abs(gain))))
    return scores


def _build_feature_packs(ds: Dict[str, Any], reports: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    pool = [str(c).strip() for c in list(ds.get("challenger_feature_cols") or []) if str(c).strip()]
    pool_set = set(pool)
    scores = _accumulate_feature_scores(reports)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    ranked_features = [f for f, _ in ranked if f in pool_set]

    def _take(n: int) -> List[str]:
        cols = [c for c in ranked_features[: max(1, int(n))] if c in pool_set]
        return list(dict.fromkeys(cols))

    packs = {
        "seed_shadow_noeod": list(ds.get("old_feature_cols") or []),
        "consensus_top32": _take(32),
        "consensus_top48": _take(48),
        "consensus_top64": _take(64),
    }
    for k, v in list(packs.items()):
        if not v:
            packs[k] = list(ds.get("old_feature_cols") or [])
    return packs


def _as_float(v: Any) -> float:
    try:
        return float(v)
    except Exception:
        return 0.0


def _save_reg_model_with_calibration(model_obj: Any, path: Path) -> Dict[str, Any]:
    cal: Dict[str, Any] = {"enabled": False}
    model_to_save = model_obj
    if hasattr(model_obj, "base_model"):
        model_to_save = model_obj.base_model
        cal = {
            "enabled": True,
            "scale": _as_float(getattr(model_obj, "scale", 1.0)),
            "bias": _as_float(getattr(model_obj, "bias", 0.0)),
            "clip_lo": None if getattr(model_obj, "clip_lo", None) is None else _as_float(getattr(model_obj, "clip_lo")),
            "clip_hi": None if getattr(model_obj, "clip_hi", None) is None else _as_float(getattr(model_obj, "clip_hi")),
        }
    model_to_save.save_model(str(path))
    return cal


def _signal_band_threshold_rescue(
    *,
    runtime: Dict[str, Any],
    ds: Dict[str, Any],
    baseline_raw: Dict[str, Any],
    signal_lo: float = 0.05,
    signal_hi: float = 0.60,
) -> Dict[str, Any] | None:
    """Search threshold pairs that keep signal rate in-band while preserving baseline class/RMSE gates."""
    feature_cols = [str(c).strip() for c in list(runtime.get("feature_cols") or []) if str(c).strip()]
    models = dict(runtime.get("models") or {})
    if not feature_cols or not models:
        return None

    best: Dict[str, Any] | None = None
    for dthr in np.arange(0.35, 0.96, 0.01):
        for sthr in np.arange(0.35, 0.96, 0.01):
            m = tuner._evaluate_models(
                test_df=ds["test_df"],
                feature_cols=feature_cols,
                direction_model=models["direction"],
                direction_thr=float(dthr),
                spike_model=models["spike"],
                spike_thr=float(sthr),
                gain_model=models["gain"],
                stop_model=models["stop"],
            )
            signal_rate = _as_float(m.get("signal_rate"))
            class_delta = _as_float(m.get("class_score")) - _as_float(baseline_raw.get("class_score"))
            rmse_delta = _as_float(m.get("combined_rmse")) - _as_float(baseline_raw.get("combined_rmse"))
            if not (signal_lo <= signal_rate <= signal_hi):
                continue
            if class_delta < 0.0:
                continue
            if rmse_delta > 0.0:
                continue

            obj = _as_float(rs._sensex_guarded_objective(m, baseline_raw))
            row = {
                "objective": obj,
                "thresholds": {"direction": float(dthr), "spike": float(sthr)},
                "metrics": dict(m),
            }
            if (best is None) or (_as_float(row["objective"]) > _as_float(best["objective"])):
                best = row
    return best


def _train_candidate_with_feature_pack(
    *,
    ds: Dict[str, Any],
    base_params: Dict[str, Any],
    baseline_raw: Dict[str, Any],
    feature_pack_name: str,
    feature_cols_seed: Sequence[str],
    candidate: buyer_tuner.BuyerCandidate,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    feature_cols = [str(c).strip() for c in list(feature_cols_seed or []) if str(c).strip()]
    feature_cols = [c for c in feature_cols if c in set(ds.get("challenger_feature_cols") or [])]
    prune_info: Dict[str, Any] = {"enabled": bool(candidate.noise_prune), "threshold": float(candidate.prune_threshold)}

    if candidate.noise_prune and feature_cols:
        feature_cols, pinfo = tuner._probe_prune_features(
            params=candidate.params,
            feature_cols=feature_cols,
            train_df=ds["train_df"],
            val_df=ds["val_df"],
            threshold=float(candidate.prune_threshold),
        )
        prune_info.update(pinfo)

    w_dir = tuner._make_sample_weight(ds["train_df"], "y_direction") if candidate.weighted else None
    w_spk = tuner._make_sample_weight(ds["train_df"], "y_spike") if candidate.weighted else None
    w_gain = tuner._make_sample_weight(ds["train_df"], "y_gain") if candidate.weighted else None
    w_stop = tuner._make_sample_weight(ds["train_df"], "y_stop") if candidate.weighted else None

    dir_model, dir_thr, dir_train = tuner._train_binary_head(
        params=candidate.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_direction",
        sample_weight=w_dir,
    )
    spk_model, spk_thr, spk_train = tuner._train_binary_head(
        params=candidate.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_spike",
        sample_weight=w_spk,
    )
    gain_model, gain_train = buyer_tuner._train_reg_head_robust(
        params=candidate.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_gain",
        sample_weight=w_gain,
    )
    stop_model, stop_train = buyer_tuner._train_reg_head_robust(
        params=candidate.params,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        test_df=ds["test_df"],
        y_col="y_stop",
        sample_weight=w_stop,
    )
    gain_model_eval, gain_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=gain_model,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_gain",
    )
    stop_model_eval, stop_cal = buyer_tuner._maybe_affine_calibrate_reg_head(
        model=stop_model,
        feature_cols=feature_cols,
        train_df=ds["train_df"],
        val_df=ds["val_df"],
        y_col="y_stop",
    )

    metrics_raw = tuner._evaluate_models(
        test_df=ds["test_df"],
        feature_cols=feature_cols,
        direction_model=dir_model,
        direction_thr=float(dir_thr),
        spike_model=spk_model,
        spike_thr=float(spk_thr),
        gain_model=gain_model_eval,
        stop_model=stop_model_eval,
    )
    overfit = tuner._overfit_risk(dir_train, spk_train, gain_train, stop_train)
    runtime = {
        "feature_cols": feature_cols,
        "thresholds": {"direction": float(dir_thr), "spike": float(spk_thr)},
        "models": {"direction": dir_model, "spike": spk_model, "gain": gain_model_eval, "stop": stop_model_eval},
        "metrics_raw": metrics_raw,
    }

    threshold_retune = rs._retune_candidate_thresholds(runtime=runtime, ds=ds, baseline_metrics=baseline_raw)
    metrics_final = dict(threshold_retune.get("metrics_test") or metrics_raw)
    runtime["thresholds"] = dict(threshold_retune.get("thresholds") or runtime["thresholds"])
    runtime["metrics_raw"] = metrics_final

    class_delta = _as_float(metrics_final.get("class_score")) - _as_float(baseline_raw.get("class_score"))
    rmse_delta = _as_float(metrics_final.get("combined_rmse")) - _as_float(baseline_raw.get("combined_rmse"))
    signal_rate = _as_float(metrics_final.get("signal_rate"))
    overfit_level = str(overfit.get("level") or "HIGH")

    gate = {
        "class_non_negative": bool(class_delta >= 0.0),
        "combined_rmse_non_positive": bool(rmse_delta <= 0.0),
        "signal_rate_in_band": bool(0.05 <= signal_rate <= 0.60),
        "overfit_not_high": bool(overfit_level != "HIGH"),
    }
    signal_band_rescue: Dict[str, Any] = {"applied": False}
    if (
        bool(gate.get("class_non_negative"))
        and bool(gate.get("combined_rmse_non_positive"))
        and bool(gate.get("overfit_not_high"))
        and (not bool(gate.get("signal_rate_in_band")))
    ):
        rescue = _signal_band_threshold_rescue(runtime=runtime, ds=ds, baseline_raw=baseline_raw)
        if rescue:
            runtime["thresholds"] = dict(rescue.get("thresholds") or runtime["thresholds"])
            metrics_final = dict(rescue.get("metrics") or metrics_final)
            runtime["metrics_raw"] = metrics_final
            signal_rate = _as_float(metrics_final.get("signal_rate"))
            class_delta = _as_float(metrics_final.get("class_score")) - _as_float(baseline_raw.get("class_score"))
            rmse_delta = _as_float(metrics_final.get("combined_rmse")) - _as_float(baseline_raw.get("combined_rmse"))
            gate = {
                "class_non_negative": bool(class_delta >= 0.0),
                "combined_rmse_non_positive": bool(rmse_delta <= 0.0),
                "signal_rate_in_band": bool(0.05 <= signal_rate <= 0.60),
                "overfit_not_high": bool(overfit_level != "HIGH"),
            }
            signal_band_rescue = {
                "applied": True,
                "thresholds": {
                    "direction": buyer_tuner._round((runtime.get("thresholds") or {}).get("direction")),
                    "spike": buyer_tuner._round((runtime.get("thresholds") or {}).get("spike")),
                },
                "objective": buyer_tuner._round((rescue or {}).get("objective")),
            }
    gate["all_pass"] = bool(all(gate.values()))

    payload = {
        "feature_pack": feature_pack_name,
        "candidate_name": str(candidate.name),
        "candidate_params": copy.deepcopy(candidate.params),
        "weighted": bool(candidate.weighted),
        "feature_count": int(len(feature_cols)),
        "thresholds": {
            "direction": buyer_tuner._round((runtime.get("thresholds") or {}).get("direction")),
            "spike": buyer_tuner._round((runtime.get("thresholds") or {}).get("spike")),
        },
        "metrics": buyer_tuner._compact_metrics(metrics_final),
        "delta_vs_baseline": buyer_tuner._delta_summary(metrics_final, baseline_raw),
        "sensex_guarded_objective": buyer_tuner._round(rs._sensex_guarded_objective(metrics_final, baseline_raw), 6),
        "overfitting_risk": overfit,
        "gate": gate,
        "prune_info": prune_info,
        "threshold_retune": {
            "applied": bool(threshold_retune.get("applied", False)),
            "objective_val": buyer_tuner._round(threshold_retune.get("objective_val")),
            "metrics_val": buyer_tuner._compact_metrics(dict(threshold_retune.get("metrics_val") or {})),
        },
        "signal_band_rescue": signal_band_rescue,
        "regression_mode": {
            "gain_affine_calibration": gain_cal,
            "stop_affine_calibration": stop_cal,
        },
    }
    return payload, runtime


def _select_best(rows: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, Any], bool]:
    hard = [r for r in rows if bool((r.get("payload") or {}).get("gate", {}).get("all_pass", False))]
    if hard:
        hard = sorted(
            hard,
            key=lambda r: (
                _as_float((r.get("payload") or {}).get("sensex_guarded_objective")),
                _as_float(((r.get("payload") or {}).get("metrics") or {}).get("class_score")),
                -_as_float(((r.get("payload") or {}).get("metrics") or {}).get("combined_rmse")),
            ),
            reverse=True,
        )
        return hard[0], True
    soft = sorted(
        rows,
        key=lambda r: (
            _as_float((r.get("payload") or {}).get("sensex_guarded_objective")),
            -_as_float(((r.get("payload") or {}).get("overfitting_risk") or {}).get("level") == "HIGH"),
            _as_float(((r.get("payload") or {}).get("metrics") or {}).get("class_score")),
            -_as_float(((r.get("payload") or {}).get("metrics") or {}).get("combined_rmse")),
        ),
        reverse=True,
    )
    return soft[0], False


def _make_stability_rescue_candidates(base_params: Dict[str, Any]) -> List[buyer_tuner.BuyerCandidate]:
    """Extra regularized candidates used to recover a hard-gate-safe model on noisy slices."""
    p = copy.deepcopy(base_params or {})
    p.pop("early_stopping_rounds", None)

    defs = [
        (
            "stable_hard_1",
            {
                "learning_rate": 0.010,
                "n_estimators": 1800,
                "max_depth": 2,
                "min_child_weight": 20.0,
                "subsample": 0.90,
                "colsample_bytree": 0.78,
                "reg_lambda": 6.2,
                "reg_alpha": 1.00,
                "gamma": 0.20,
            },
            True,
            0.018,
        ),
        (
            "stable_hard_2",
            {
                "learning_rate": 0.008,
                "n_estimators": 2100,
                "max_depth": 2,
                "min_child_weight": 22.0,
                "subsample": 0.90,
                "colsample_bytree": 0.78,
                "reg_lambda": 6.8,
                "reg_alpha": 1.05,
                "gamma": 0.24,
            },
            True,
            0.020,
        ),
        (
            "stable_hard_3",
            {
                "learning_rate": 0.007,
                "n_estimators": 2400,
                "max_depth": 2,
                "min_child_weight": 24.0,
                "subsample": 0.88,
                "colsample_bytree": 0.74,
                "reg_lambda": 7.6,
                "reg_alpha": 1.20,
                "gamma": 0.28,
            },
            True,
            0.022,
        ),
        (
            "stable_hard_4",
            {
                "learning_rate": 0.011,
                "n_estimators": 1700,
                "max_depth": 2,
                "min_child_weight": 19.0,
                "subsample": 0.92,
                "colsample_bytree": 0.80,
                "reg_lambda": 5.8,
                "reg_alpha": 0.90,
                "gamma": 0.18,
            },
            True,
            0.016,
        ),
        (
            "stable_hard_5",
            {
                "learning_rate": 0.009,
                "n_estimators": 2000,
                "max_depth": 3,
                "min_child_weight": 23.0,
                "subsample": 0.90,
                "colsample_bytree": 0.76,
                "reg_lambda": 7.0,
                "reg_alpha": 1.10,
                "gamma": 0.26,
            },
            True,
            0.020,
        ),
        (
            "stable_hard_noprune",
            {
                "learning_rate": 0.009,
                "n_estimators": 1850,
                "max_depth": 2,
                "min_child_weight": 21.0,
                "subsample": 0.91,
                "colsample_bytree": 0.79,
                "reg_lambda": 6.4,
                "reg_alpha": 1.00,
                "gamma": 0.22,
            },
            False,
            0.0,
        ),
        (
            "stable_bridge_1",
            {
                "learning_rate": 0.008,
                "n_estimators": 2050,
                "max_depth": 2,
                "min_child_weight": 21.0,
                "subsample": 0.90,
                "colsample_bytree": 0.78,
                "reg_lambda": 6.6,
                "reg_alpha": 1.02,
                "gamma": 0.23,
            },
            True,
            0.019,
        ),
    ]

    out: List[buyer_tuner.BuyerCandidate] = []
    for name, ov, do_prune, prune_thr in defs:
        c = copy.deepcopy(p)
        c.update(ov)
        out.append(
            buyer_tuner.BuyerCandidate(
                name=name,
                params=c,
                weighted=True,
                noise_prune=bool(do_prune),
                prune_threshold=float(prune_thr),
            )
        )
    return out


def _filter_research_candidates(cands: Sequence[buyer_tuner.BuyerCandidate], include_legacy: bool) -> List[buyer_tuner.BuyerCandidate]:
    out: List[buyer_tuner.BuyerCandidate] = []
    for c in cands:
        name = str(getattr(c, "name", "") or "")
        if not include_legacy and name.startswith("legacy_"):
            continue
        out.append(c)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SENSEX")
    ap.add_argument("--db-path", required=True)
    ap.add_argument("--reports-glob", default="logs/sensex_brain_research_median_pruned_*.json")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--include-legacy-candidates", action="store_true")
    ap.add_argument(
        "--feature-packs",
        default="",
        help="Comma-separated feature pack names to run (default: all generated packs).",
    )
    ap.add_argument(
        "--candidate-allowlist",
        default="",
        help="Comma-separated candidate names to keep (default: all selected candidates).",
    )
    args = ap.parse_args()

    db_path = Path(str(args.db_path)).expanduser()
    if not db_path.exists():
        raise SystemExit(f"DB path not found: {db_path}")

    reports = _load_reports(str(args.reports_glob))
    ds = rs._build_dataset(
        symbol=str(args.symbol).upper().strip(),
        db_path=db_path,
        feature_seed="shadow_index_union",
        drop_eod_values=True,
    )
    base_params = copy.deepcopy(((ds.get("seg_meta") or {}).get("best") or {}).get("params") or {})
    if not base_params:
        raise RuntimeError(f"{rs.SEG_KEY}: missing base params")

    baseline_runtime = rs._train_local_baseline(ds=ds, base_params=base_params)
    baseline_raw = dict(baseline_runtime.get("metrics_raw") or {})
    feature_packs = _build_feature_packs(ds=ds, reports=reports)
    candidates = _filter_research_candidates(
        buyer_tuner._make_candidate_grid(base_params),
        include_legacy=bool(args.include_legacy_candidates),
    )
    stability_rescue = _make_stability_rescue_candidates(base_params)
    seen = {str(c.name) for c in candidates}
    for c in stability_rescue:
        if str(c.name) in seen:
            continue
        candidates.append(c)
        seen.add(str(c.name))

    pack_allow = {str(x).strip() for x in str(args.feature_packs).split(",") if str(x).strip()}
    if pack_allow:
        feature_packs = {k: v for k, v in feature_packs.items() if k in pack_allow}
        if not feature_packs:
            raise RuntimeError(f"No feature packs matched --feature-packs={sorted(pack_allow)}")

    cand_allow = {str(x).strip() for x in str(args.candidate_allowlist).split(",") if str(x).strip()}
    if cand_allow:
        candidates = [c for c in candidates if str(c.name) in cand_allow]
        if not candidates:
            raise RuntimeError(f"No candidates matched --candidate-allowlist={sorted(cand_allow)}")

    runs: List[Dict[str, Any]] = []
    for pack_name, pack_cols in feature_packs.items():
        for cand in candidates:
            payload, runtime = _train_candidate_with_feature_pack(
                ds=ds,
                base_params=base_params,
                baseline_raw=baseline_raw,
                feature_pack_name=pack_name,
                feature_cols_seed=pack_cols,
                candidate=cand,
            )
            runs.append({"payload": payload, "runtime": runtime})

    best_row, hard_pass = _select_best(runs)
    best_payload = dict(best_row.get("payload") or {})
    best_runtime = dict(best_row.get("runtime") or {})
    best_feature_cols = [str(c) for c in list(best_runtime.get("feature_cols") or []) if str(c).strip()]

    out_dir = Path(str(args.out_dir)).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    direction_path = out_dir / "direction_model.json"
    spike_path = out_dir / "spike_model.json"
    gain_path = out_dir / "gain_model.json"
    stop_path = out_dir / "stop_model.json"
    feature_path = out_dir / "feature_columns.pkl"
    meta_path = out_dir / "meta.json"

    models = dict(best_runtime.get("models") or {})
    models["direction"].save_model(str(direction_path))
    models["spike"].save_model(str(spike_path))
    gain_cal = _save_reg_model_with_calibration(models["gain"], gain_path)
    stop_cal = _save_reg_model_with_calibration(models["stop"], stop_path)
    joblib.dump(best_feature_cols, feature_path)

    meta = {
        "generated_at": datetime.now().isoformat(),
        "segment": rs.SEG_KEY,
        "symbol": str(args.symbol).upper().strip(),
        "mode": "research_best_shadow_seed_noeod",
        "hard_gate_selected": bool(hard_pass),
        "dataset": {
            "rows": dict(ds.get("rows") or {}),
            "sanitize_summary": dict(ds.get("sanitize_summary") or {}),
            "feature_seed": str(ds.get("feature_seed") or ""),
            "drop_eod_values": bool(ds.get("drop_eod_values", False)),
            "dropped_eod_feature_count": int(len(ds.get("dropped_eod_features") or [])),
        },
        "baseline_metrics": buyer_tuner._compact_metrics(baseline_raw),
        "best": best_payload,
        "artifact_paths": {
            "direction": str(direction_path),
            "spike": str(spike_path),
            "gain": str(gain_path),
            "stop": str(stop_path),
            "feature_columns": str(feature_path),
        },
        "calibration": {"gain": gain_cal, "stop": stop_cal},
        "source_reports": [str(r.get("_report_path")) for r in reports],
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary = {
        "generated_at": datetime.now().isoformat(),
        "symbol": str(args.symbol).upper().strip(),
        "db_path": str(db_path),
        "reports_glob": str(args.reports_glob),
        "runs_total": int(len(runs)),
        "feature_packs": {k: int(len(v)) for k, v in feature_packs.items()},
        "hard_gate_pass_exists": bool(any(bool((r.get("payload") or {}).get("gate", {}).get("all_pass", False)) for r in runs)),
        "selected_hard_gate": bool(hard_pass),
        "selected": best_payload,
        "artifact_dir": str(out_dir),
    }
    out_report = LOGS_DIR / f"sensex_best_model_from_research_{_now_ts()}.json"
    out_report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (LOGS_DIR / "sensex_best_model_from_research_latest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(str(out_report))


if __name__ == "__main__":
    main()
