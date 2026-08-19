#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_registry import (
    ensure_feature_columns_safe,
    validate_feature_columns,
)
from operator_clean.feature_contract_resolver import FeatureContractSpec, resolve_feature_contract
from operator_clean.training_dataset import (
    build_operator_clean_training_frame,
    split_symbol_stratified,
)
from operator_clean.sample_weights import sample_weight_column, summarize_sample_weights
from operator_clean.target_ladder import (
    TARGET_LADDER,
    ensure_ladder_outcome_columns,
    target_label_col,
    target_mae_col,
    target_minutes_col,
)


def _import_ml_deps() -> tuple[Any, Any, Any]:
    try:
        import xgboost as xgb
        from sklearn.metrics import log_loss, roc_auc_score
    except Exception as exc:
        raise RuntimeError(
            "Missing ML dependencies for operator clean training. "
            "Install xgboost and scikit-learn in the selected Python environment."
        ) from exc
    return xgb, log_loss, roc_auc_score


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray, roc_auc_score: Any) -> float | None:
    try:
        if len(np.unique(y_true)) < 2:
            return None
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return None


def _safe_logloss(y_true: np.ndarray, y_prob: np.ndarray, log_loss: Any) -> float | None:
    try:
        p = np.clip(y_prob, 1e-6, 1 - 1e-6)
        return float(log_loss(y_true, p, labels=[0, 1]))
    except Exception:
        return None


def _class_weight(y: np.ndarray, sample_weight: np.ndarray | None = None) -> float:
    if sample_weight is None or len(sample_weight) != len(y):
        pos = float(np.sum(y == 1))
        neg = float(np.sum(y == 0))
    else:
        w = sample_weight.astype(float)
        pos = float(np.sum(w[y == 1]))
        neg = float(np.sum(w[y == 0]))
    if pos <= 0 or neg <= 0:
        return 1.0
    return min(8.0, max(1.0, neg / pos))


def _fit_with_optional_early_stop(
    model: Any,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    early_stopping_rounds: int,
    sample_weight_train: np.ndarray | None = None,
    sample_weight_val: np.ndarray | None = None,
) -> None:
    fit_kwargs: dict[str, Any] = {}
    if sample_weight_train is not None and len(sample_weight_train) == len(y_train):
        fit_kwargs["sample_weight"] = sample_weight_train
    if len(X_val) > 0 and len(np.unique(y_val)) >= 2:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False
        if sample_weight_val is not None and len(sample_weight_val) == len(y_val):
            fit_kwargs["sample_weight_eval_set"] = [sample_weight_val]
        if int(early_stopping_rounds) > 0:
            fit_kwargs["early_stopping_rounds"] = int(early_stopping_rounds)

    try:
        model.fit(X_train, y_train, **fit_kwargs)
    except TypeError:
        # Compatibility fallback for environments where sklearn wrapper ignores
        # fit-time early_stopping_rounds.
        fit_kwargs.pop("early_stopping_rounds", None)
        try:
            model.fit(X_train, y_train, **fit_kwargs)
        except TypeError:
            fit_kwargs.pop("sample_weight_eval_set", None)
            model.fit(X_train, y_train, **fit_kwargs)


def _train_side_model(
    *,
    side: str,
    target_tag: str,
    split_frames: dict[str, pd.DataFrame],
    feature_contract: FeatureContractSpec,
    xgb: Any,
    log_loss: Any,
    roc_auc_score: Any,
    model_params: dict[str, Any],
    early_stopping_rounds: int,
    use_sample_weights: bool,
    allow_skip: bool = False,
) -> dict[str, Any]:
    side_txt = str(side or "").upper().strip()
    tag = str(target_tag or "").lower().strip()
    target = f"y_{side_txt.lower()}_{tag}"
    weight_col = sample_weight_column(side_txt, tag)

    train_rows = split_frames["train"]
    val_rows = split_frames["val"]
    test_rows = split_frames["test"]

    active_feature_columns = [str(c) for c in feature_contract.feature_columns]
    X_train = feature_contract.build_frame(train_rows.to_dict("records"))
    X_val = feature_contract.build_frame(val_rows.to_dict("records"))
    X_test = feature_contract.build_frame(test_rows.to_dict("records"))
    for frame in (X_train, X_val, X_test):
        for col in active_feature_columns:
            if col not in frame.columns:
                frame[col] = 0.0
    X_train = X_train[active_feature_columns]
    X_val = X_val[active_feature_columns]
    X_test = X_test[active_feature_columns]
    ensure_feature_columns_safe(active_feature_columns, registry=feature_contract.registry_builder())

    y_train = train_rows[target].to_numpy(dtype=np.int32)
    y_val = val_rows[target].to_numpy(dtype=np.int32)
    y_test = test_rows[target].to_numpy(dtype=np.int32)
    if use_sample_weights:
        train_weight_raw = train_rows[weight_col] if weight_col in train_rows.columns else pd.Series(1.0, index=train_rows.index)
        val_weight_raw = val_rows[weight_col] if weight_col in val_rows.columns else pd.Series(1.0, index=val_rows.index)
        w_train = pd.to_numeric(train_weight_raw, errors="coerce").fillna(1.0).to_numpy(dtype=float)
        w_val = pd.to_numeric(val_weight_raw, errors="coerce").fillna(1.0).to_numpy(dtype=float)
    else:
        w_train = None
        w_val = None

    if len(X_train) == 0:
        raise RuntimeError(f"No training rows for side={side_txt}")
    if len(np.unique(y_train)) < 2:
        if allow_skip:
            return {
                "side": side_txt,
                "target": target,
                "skipped": True,
                "skip_reason": "single_class_train_split",
                "metrics": {
                    "train_rows": int(len(y_train)),
                    "val_rows": int(len(y_val)),
                    "test_rows": int(len(y_test)),
                    "train_positive": int(np.sum(y_train == 1)),
                    "val_positive": int(np.sum(y_val == 1)) if len(y_val) else 0,
                    "test_positive": int(np.sum(y_test == 1)) if len(y_test) else 0,
                },
            }
        raise RuntimeError(f"Training target {target} has a single class in train split.")

    monotone = feature_contract.monotone_constraints(active_feature_columns, side_txt)
    interaction = feature_contract.interaction_constraints(active_feature_columns)

    xgb_params = dict(model_params)
    xgb_params["scale_pos_weight"] = _class_weight(y_train, w_train)
    xgb_params["monotone_constraints"] = monotone
    xgb_params["interaction_constraints"] = interaction

    model = xgb.XGBClassifier(**xgb_params)
    _fit_with_optional_early_stop(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        early_stopping_rounds=early_stopping_rounds,
        sample_weight_train=w_train,
        sample_weight_val=w_val,
    )

    train_prob = model.predict_proba(X_train)[:, 1]
    val_prob = model.predict_proba(X_val)[:, 1] if len(X_val) else np.zeros(0, dtype=float)
    test_prob = model.predict_proba(X_test)[:, 1] if len(X_test) else np.zeros(0, dtype=float)

    metrics = {
        "train_auc": _safe_auc(y_train, train_prob, roc_auc_score),
        "val_auc": _safe_auc(y_val, val_prob, roc_auc_score) if len(y_val) else None,
        "test_auc": _safe_auc(y_test, test_prob, roc_auc_score) if len(y_test) else None,
        "train_logloss": _safe_logloss(y_train, train_prob, log_loss),
        "val_logloss": _safe_logloss(y_val, val_prob, log_loss) if len(y_val) else None,
        "test_logloss": _safe_logloss(y_test, test_prob, log_loss) if len(y_test) else None,
        "train_rows": int(len(y_train)),
        "val_rows": int(len(y_val)),
        "test_rows": int(len(y_test)),
        "train_positive": int(np.sum(y_train == 1)),
        "val_positive": int(np.sum(y_val == 1)) if len(y_val) else 0,
        "test_positive": int(np.sum(y_test == 1)) if len(y_test) else 0,
        "sample_weight_column": weight_col if use_sample_weights else None,
        "train_sample_weight_mean": float(np.mean(w_train)) if w_train is not None and len(w_train) else None,
    }

    return {
        "side": side_txt,
        "target": target,
        "model": model,
        "metrics": metrics,
        "feature_columns": list(active_feature_columns),
        "monotone_constraints": list(monotone),
        "interaction_constraints": interaction,
        "params": xgb_params,
    }


def _median_when_hit(frame: pd.DataFrame, hit_col: str, value_col: str) -> float | None:
    if hit_col not in frame.columns or value_col not in frame.columns:
        return None
    hit = pd.to_numeric(frame[hit_col], errors="coerce").fillna(0).astype(int) == 1
    vals = pd.to_numeric(frame.loc[hit, value_col], errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.median())


def _min_adverse(frame: pd.DataFrame, value_col: str) -> float | None:
    if value_col not in frame.columns:
        return None
    vals = pd.to_numeric(frame[value_col], errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.min())


def _hit_rate(frame: pd.DataFrame, hit_col: str) -> float | None:
    if hit_col not in frame.columns or frame.empty:
        return None
    vals = pd.to_numeric(frame[hit_col], errors="coerce").dropna()
    if vals.empty:
        return None
    return float(vals.mean())


def _buyer_outcome_summary(frame: pd.DataFrame) -> dict[str, Any]:
    frame = ensure_ladder_outcome_columns(frame)
    out: dict[str, Any] = {"rows": int(len(frame))}
    for side in ("ce", "pe"):
        option_close = (
            frame[f"{side}_option_close"]
            if f"{side}_option_close" in frame.columns
            else pd.Series(0.0, index=frame.index)
        )
        side_rows = frame.loc[pd.to_numeric(option_close, errors="coerce").fillna(0.0) > 0].copy()
        side_summary: dict[str, Any] = {
            "rows_with_contract": int(len(side_rows)),
        }
        for tag, _ in TARGET_LADDER:
            side_summary[f"hit_rate_{tag}"] = _hit_rate(side_rows, target_label_col(side, tag))
            side_summary[f"median_minutes_to_{tag}"] = _median_when_hit(side_rows, target_label_col(side, tag), target_minutes_col(side, tag))
            side_summary[f"max_adverse_excursion_before_{tag}_pct"] = _min_adverse(side_rows, target_mae_col(side, tag))
        out[side.upper()] = side_summary
    return out


def add_xgb_training_args(ap: argparse.ArgumentParser) -> None:
    # Conservative defaults: lower LR + tighter tree complexity for less noise.
    ap.add_argument("--learning-rate", type=float, default=0.025)
    ap.add_argument("--n-estimators", type=int, default=1200)
    ap.add_argument("--max-depth", type=int, default=3)
    ap.add_argument("--min-child-weight", type=float, default=12.0)
    ap.add_argument("--gamma", type=float, default=0.35)
    ap.add_argument("--subsample", type=float, default=0.75)
    ap.add_argument("--colsample-bytree", type=float, default=0.70)
    ap.add_argument("--colsample-bylevel", type=float, default=0.90)
    ap.add_argument("--colsample-bynode", type=float, default=0.85)
    ap.add_argument("--reg-alpha", type=float, default=0.60)
    ap.add_argument("--reg-lambda", type=float, default=10.00)
    ap.add_argument("--max-bin", type=int, default=1024)
    ap.add_argument("--max-delta-step", type=float, default=1.0)
    ap.add_argument("--early-stopping-rounds", type=int, default=80)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument(
        "--booster",
        choices=["gbtree", "dart"],
        default="gbtree",
        help="Keep gbtree as the stable baseline; use dart only for offline challenger sweeps.",
    )
    ap.add_argument("--dart-rate-drop", type=float, default=0.10)
    ap.add_argument("--dart-skip-drop", type=float, default=0.50)
    ap.add_argument("--dart-sample-type", choices=["uniform", "weighted"], default="uniform")
    ap.add_argument("--dart-normalize-type", choices=["tree", "forest"], default="tree")
    ap.add_argument("--dart-one-drop", action="store_true")


def build_xgb_model_params_from_args(args: argparse.Namespace) -> dict[str, Any]:
    booster = str(getattr(args, "booster", "gbtree") or "gbtree").strip().lower()
    model_params: dict[str, Any] = {
        "n_estimators": int(args.n_estimators),
        "learning_rate": float(args.learning_rate),
        "max_depth": int(args.max_depth),
        "min_child_weight": float(args.min_child_weight),
        "gamma": float(args.gamma),
        "subsample": float(args.subsample),
        "colsample_bytree": float(args.colsample_bytree),
        "colsample_bylevel": float(args.colsample_bylevel),
        "colsample_bynode": float(args.colsample_bynode),
        "reg_alpha": float(args.reg_alpha),
        "reg_lambda": float(args.reg_lambda),
        "max_delta_step": float(args.max_delta_step),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "max_bin": int(args.max_bin),
        "random_state": 42,
        "n_jobs": int(args.n_jobs),
        "booster": booster,
    }
    if booster == "dart":
        model_params.update(
            {
                "rate_drop": float(args.dart_rate_drop),
                "skip_drop": float(args.dart_skip_drop),
                "sample_type": str(args.dart_sample_type),
                "normalize_type": str(args.dart_normalize_type),
                "one_drop": bool(args.dart_one_drop),
            }
        )
    return model_params


def main() -> int:
    ap = argparse.ArgumentParser(description="Train operator-clean underlying+thin-overlay hybrid models.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--compact-replay-parquet", default="", help="Optional compact replay parquet to bypass raw DuckDB frame rebuild.")
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument("--output-dir", default="models/operator_clean_hybrid_v1")
    ap.add_argument("--model-family", default="", help="Manifest model family name. Default = output directory name.")
    ap.add_argument(
        "--feature-contract",
        default="legacy",
        choices=["legacy", "operator_clean_legacy", "underlying_v1", "operator_clean_underlying_v1", "hybrid_v1", "operator_clean_hybrid_v1", "hybrid"],
        help="Opt-in feature contract. underlying_v1 is the new CE/PE-score-free challenger contract.",
    )
    ap.add_argument("--min-train-rows", type=int, default=250)
    ap.add_argument("--embargo-bars", type=int, default=-1, help="Purge this many 15m bars before validation/test splits; default=horizon-bars.")
    ap.add_argument("--disable-sample-weights", action="store_true", help="Disable mechanics denoise sample weights.")
    ap.add_argument("--train-2p0-heads", action="store_true", help="Also train CE/PE 2.0x stretch heads when label support is sufficient.")
    add_xgb_training_args(ap)
    args = ap.parse_args()

    xgb, log_loss, roc_auc_score = _import_ml_deps()

    output_dir = Path(str(args.output_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if str(args.compact_replay_parquet or "").strip():
        raw = load_compact_replay_events(
            args.compact_replay_parquet,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=args.horizon_bars,
            ensure_sample_weights_present=not bool(args.disable_sample_weights),
        )
    else:
        raw = build_operator_clean_training_frame(
            db_path=args.db_path,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=args.symbols,
            horizon_bars=args.horizon_bars,
        )
    if raw.empty:
        raise RuntimeError("No training rows available from operator tables + intraday labels.")

    feature_contract = resolve_feature_contract(args.feature_contract)

    if "hybrid" in args.feature_contract:
        ohlcv_cols = ['return_1b','return_2b','return_4b','atr_ratio_5b','atr_ratio_10b','vwap_distance_pct','rsi_14','bb_pct_b','volume_surge_flag']
        missing = [c for c in ohlcv_cols if c not in raw.columns]
        if missing:
            logging.warning("hybrid_v1 contract: %d OHLCV columns missing (will be zeros): %s", len(missing), missing)
        else:
            nz = (raw[ohlcv_cols[0]] != 0).sum()
            logging.info("hybrid_v1 contract: %s (nz=%d/%d)", ohlcv_cols[0], nz, len(raw))

    embargo_bars = int(args.horizon_bars) if int(args.embargo_bars) < 0 else int(args.embargo_bars)
    split = split_symbol_stratified(raw, embargo_bars=embargo_bars)
    if len(split["train"]) < int(args.min_train_rows):
        raise RuntimeError(
            f"Insufficient train rows ({len(split['train'])}) for stable operator-clean training."
        )

    model_params = build_xgb_model_params_from_args(args)

    ce_result = _train_side_model(
        side="CE",
        target_tag="1p5x",
        split_frames=split,
        feature_contract=feature_contract,
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=args.early_stopping_rounds,
        use_sample_weights=not bool(args.disable_sample_weights),
    )
    pe_result = _train_side_model(
        side="PE",
        target_tag="1p5x",
        split_frames=split,
        feature_contract=feature_contract,
        xgb=xgb,
        log_loss=log_loss,
        roc_auc_score=roc_auc_score,
        model_params=model_params,
        early_stopping_rounds=args.early_stopping_rounds,
        use_sample_weights=not bool(args.disable_sample_weights),
    )

    ce_path = output_dir / "ce_1p5x_model.json"
    pe_path = output_dir / "pe_1p5x_model.json"
    ce_result["model"].save_model(str(ce_path))
    pe_result["model"].save_model(str(pe_path))

    stretch_results: dict[str, dict[str, Any]] = {}
    stretch_paths: dict[str, Path] = {}
    if bool(args.train_2p0_heads):
        for side in ("CE", "PE"):
            result = _train_side_model(
                side=side,
                target_tag="2p0x",
                split_frames=split,
                feature_contract=feature_contract,
                xgb=xgb,
                log_loss=log_loss,
                roc_auc_score=roc_auc_score,
                model_params=model_params,
                early_stopping_rounds=args.early_stopping_rounds,
                use_sample_weights=not bool(args.disable_sample_weights),
                allow_skip=True,
            )
            stretch_results[side] = result
            if not bool(result.get("skipped", False)):
                path = output_dir / f"{side.lower()}_2p0x_model.json"
                result["model"].save_model(str(path))
                stretch_paths[side] = path

    buyer_summary = _buyer_outcome_summary(raw)

    model_family = str(args.model_family or "").strip() or output_dir.name

    manifest = {
        "family": model_family,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(Path(str(args.db_path)).expanduser().resolve()),
        "source_bounds": {
            "start_date": str(pd.to_datetime(raw["session_date"]).dt.date.min()),
            "end_date": str(pd.to_datetime(raw["session_date"]).dt.date.max()),
        },
        "symbols": sorted(set(str(s) for s in raw["symbol"].dropna().tolist())),
        "horizon_bars": int(args.horizon_bars),
        "embargo_bars": int(embargo_bars),
        "feature_contract": feature_contract.name,
        "feature_columns": list(feature_contract.feature_columns),
        "feature_registry_validation": validate_feature_columns(
            feature_contract.feature_columns,
            registry=feature_contract.registry_builder(),
        ).to_dict(),
        "split_rows": {
            "train": int(len(split["train"])),
            "val": int(len(split["val"])),
            "test": int(len(split["test"])),
        },
        "label_support": {
            target_label_col(side, tag): int(pd.to_numeric(raw[target_label_col(side, tag)], errors="coerce").fillna(0).sum())
            for tag, _ in TARGET_LADDER
            for side in ("ce", "pe")
            if target_label_col(side, tag) in raw.columns
        },
        "buyer_outcome_summary": buyer_summary,
        "sample_weight_summary": summarize_sample_weights(raw),
        "models": {
            "CE": {
                "target": ce_result["target"],
                "path": str(ce_path),
                "metrics": ce_result["metrics"],
                "monotone_constraints": ce_result["monotone_constraints"],
                "interaction_constraints": ce_result["interaction_constraints"],
            },
            "PE": {
                "target": pe_result["target"],
                "path": str(pe_path),
                "metrics": pe_result["metrics"],
                "monotone_constraints": pe_result["monotone_constraints"],
                "interaction_constraints": pe_result["interaction_constraints"],
            },
        },
        "stretch_2p0_models": {
            side: {
                "target": result.get("target"),
                "path": str(stretch_paths[side]) if side in stretch_paths else None,
                "skipped": bool(result.get("skipped", False)),
                "skip_reason": result.get("skip_reason"),
                "metrics": result.get("metrics"),
                "monotone_constraints": result.get("monotone_constraints"),
                "interaction_constraints": result.get("interaction_constraints"),
            }
            for side, result in stretch_results.items()
        },
        "doctrine": {
            "underlying_first": True,
            "thin_option_overlay": True,
            "high_timeframe_priority": ["4H", "1H", "15M", "1M"],
            "exact_contract_buyer_labels": True,
            "sample_weighted_training": not bool(args.disable_sample_weights),
            "purged_embargo_validation": int(embargo_bars) > 0,
            "xgboost_hyperparams": model_params,
            "xgboost_early_stopping_rounds": int(args.early_stopping_rounds),
            "xgboost_constraints": "monotone + interaction",
        },
    }

    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    print(json.dumps({"ok": True, "manifest": str(manifest_path), "rows": len(raw)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
