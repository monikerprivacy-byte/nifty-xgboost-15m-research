#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS, build_feature_frame
from operator_clean.target_ladder import TARGET_LADDER, target_label_col, target_mae_col, target_minutes_col
from operator_clean.training_dataset import split_chronological


def _import_ml_deps() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import xgboost as xgb
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import log_loss, roc_auc_score
    except Exception as exc:
        raise RuntimeError("Missing ML dependencies for specialist calibration audit.") from exc
    return xgb, LogisticRegression, IsotonicRegression, log_loss, roc_auc_score


def _slug(text: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return value or "specialist"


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


def _brier(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        return None
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((p - y) ** 2))


def _ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float | None:
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        return None
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y)
    err = 0.0
    for idx in range(bins):
        lo = edges[idx]
        hi = edges[idx + 1]
        if idx == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(p[mask]))
        acc = float(np.mean(y[mask]))
        err += abs(conf - acc) * (float(np.sum(mask)) / float(total))
    return float(err)


def _bin_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    if len(y_true) == 0 or len(y_true) != len(y_prob):
        return []
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows: list[dict[str, Any]] = []
    for idx in range(bins):
        lo = edges[idx]
        hi = edges[idx + 1]
        if idx == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": idx,
                "lo": float(lo),
                "hi": float(hi),
                "count": int(np.sum(mask)),
                "pred_mean": float(np.mean(p[mask])),
                "obs_rate": float(np.mean(y[mask])),
            }
        )
    return rows


def _sigmoid_fit(
    probs: np.ndarray,
    labels: np.ndarray,
    logistic_regression_cls: Any,
) -> Any | None:
    if len(probs) == 0 or len(np.unique(labels)) < 2:
        return None
    x = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6).reshape(-1, 1)
    y = np.asarray(labels, dtype=int)
    try:
        model = logistic_regression_cls(solver="lbfgs", max_iter=2000)
        model.fit(x, y)
        return model
    except Exception:
        return None


def _sigmoid_apply(model: Any | None, probs: np.ndarray) -> np.ndarray:
    if model is None:
        return np.asarray(probs, dtype=float)
    x = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6).reshape(-1, 1)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=float)


def _isotonic_fit(probs: np.ndarray, labels: np.ndarray, isotonic_cls: Any) -> Any | None:
    if len(probs) == 0 or len(np.unique(labels)) < 2:
        return None
    x = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(labels, dtype=float)
    try:
        model = isotonic_cls(out_of_bounds="clip")
        model.fit(x, y)
        return model
    except Exception:
        return None


def _isotonic_apply(model: Any | None, probs: np.ndarray) -> np.ndarray:
    if model is None:
        return np.asarray(probs, dtype=float)
    x = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return np.asarray(model.predict(x), dtype=float)


def _metric_block(y_true: np.ndarray, y_prob: np.ndarray, log_loss: Any, roc_auc_score: Any) -> dict[str, Any]:
    return {
        "auc": _safe_auc(y_true, y_prob, roc_auc_score),
        "logloss": _safe_logloss(y_true, y_prob, log_loss),
        "brier": _brier(y_true, y_prob),
        "ece_10": _ece(y_true, y_prob, bins=10),
        "rows": int(len(y_true)),
        "positives": int(np.sum(y_true == 1)),
    }


def _pick_best_method(val_metrics: dict[str, dict[str, Any]]) -> str:
    order = ["raw", "sigmoid", "isotonic"]
    scored: list[tuple[float, float, float, str]] = []
    for name in order:
        block = val_metrics.get(name) or {}
        ll = block.get("logloss")
        br = block.get("brier")
        ece = block.get("ece_10")
        ll_v = float(ll) if isinstance(ll, (int, float)) and math.isfinite(ll) else 9e9
        br_v = float(br) if isinstance(br, (int, float)) and math.isfinite(br) else 9e9
        ece_v = float(ece) if isinstance(ece, (int, float)) and math.isfinite(ece) else 9e9
        scored.append((ll_v, br_v, ece_v, name))
    scored.sort()
    return scored[0][3] if scored else "raw"


def _has_valid_logloss(block: dict[str, Any] | None) -> bool:
    if not isinstance(block, dict):
        return False
    value = block.get("logloss")
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _recommend_method(
    val_metrics: dict[str, dict[str, Any]],
    *,
    val_rows: int,
    val_positives: int,
) -> tuple[str, str, str]:
    best_validation = _pick_best_method(val_metrics)
    if val_positives <= 0:
        return "raw", "no_validation_positives", best_validation
    if val_positives < 5 or val_rows < 150:
        if _has_valid_logloss(val_metrics.get("sigmoid")):
            return "sigmoid", "sparse_validation_prefers_sigmoid", best_validation
        return "raw", "sparse_validation_no_sigmoid", best_validation
    if val_positives < 20 or val_rows < 250:
        if _has_valid_logloss(val_metrics.get("sigmoid")):
            return "sigmoid", "moderate_validation_prefers_sigmoid", best_validation
        return "raw", "moderate_validation_no_sigmoid", best_validation
    return best_validation, "dense_validation_best_logloss", best_validation


def _feature_frame(rows: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    frame = build_feature_frame(rows.to_dict("records"))
    for col in feature_columns:
        if col not in frame.columns:
            frame[col] = 0.0
    return frame[feature_columns]


def _summary_from_hits(rows: pd.DataFrame, target_col: str, minutes_col: str, mae_col: str) -> dict[str, Any]:
    if rows.empty:
        return {
            "rows": 0,
            "hit_rate": None,
            "session_any_hit_rate": None,
            "median_minutes_when_hit": None,
            "median_mae_before_hit_pct": None,
        }
    hits = pd.to_numeric(rows[target_col], errors="coerce").fillna(0).astype(int)
    hit_mask = hits == 1
    minutes = pd.to_numeric(rows.loc[hit_mask, minutes_col], errors="coerce").dropna()
    mae = pd.to_numeric(rows.loc[hit_mask, mae_col], errors="coerce").dropna()
    by_session = rows.assign(_hit=hit_mask.astype(int)).groupby("session_date", dropna=False)["_hit"].max()
    return {
        "rows": int(len(rows)),
        "hit_rate": float(hits.mean()) if len(hits) else None,
        "session_any_hit_rate": float(by_session.mean()) if len(by_session) else None,
        "median_minutes_when_hit": float(minutes.median()) if not minutes.empty else None,
        "median_mae_before_hit_pct": float(mae.median()) if not mae.empty else None,
    }


def _topk_metrics(
    rows: pd.DataFrame,
    prob_col: str,
    target_col: str,
    minutes_col: str,
    mae_col: str,
    *,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    if rows.empty:
        return {f"top{k}": _summary_from_hits(rows, target_col, minutes_col, mae_col) for k in ks}
    ranked = rows.sort_values(
        by=["session_date", prob_col, "symbol", "event_ts"],
        ascending=[True, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    out: dict[str, Any] = {}
    grouped = ranked.groupby("session_date", dropna=False, sort=True)
    for k in ks:
        picked = grouped.head(int(k)).copy()
        summary = _summary_from_hits(picked, target_col, minutes_col, mae_col)
        symbol_group = picked.groupby("symbol", dropna=False)[target_col].agg(["count", "mean"]).reset_index()
        symbol_group = symbol_group.sort_values(by=["mean", "count", "symbol"], ascending=[False, False, True])
        summary["top_symbols"] = [
            {
                "symbol": str(row["symbol"]),
                "rows": int(row["count"]),
                "hit_rate": float(row["mean"]),
            }
            for _, row in symbol_group.head(10).iterrows()
        ]
        out[f"top{k}"] = summary
    return out


def _resolve_score_field(manifest: dict[str, Any]) -> str:
    lane = str((manifest.get("specialist_filter") or {}).get("lane") or "").upper()
    if lane == "CE_DEMAND_BOUNCE":
        return "ce_demand_bounce_score"
    if lane == "PE_BREAKDOWN_PRESSURE":
        return "pe_breakdown_pressure_score"
    doctrine = manifest.get("doctrine") or {}
    specialist = str(doctrine.get("specialist") or "").lower()
    side = str(doctrine.get("side") or "").upper()
    if side == "CE" and "demand" in specialist:
        return "ce_demand_bounce_score"
    if side == "PE" and "breakdown" in specialist:
        return "pe_breakdown_pressure_score"
    raise RuntimeError(f"Could not resolve score field from manifest family={manifest.get('family')}")


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Operator Clean Specialist Calibration Audit",
        "",
        f"- Family: `{report['family']}`",
        f"- Side: `{report['side']}`",
        f"- Replay: `{report['scope']['replay_parquet']}`",
        f"- Date range: `{report['scope']['date_min']} -> {report['scope']['date_max']}`",
        f"- Filter threshold: `{report['scope']['threshold']:.6f}`",
        f"- Rows after filter: `train={report['scope']['rows_after_filter']['train']}`, `val={report['scope']['rows_after_filter']['val']}`, `test={report['scope']['rows_after_filter']['test']}`",
        "",
    ]
    for tag, block in report["targets"].items():
        lines.extend(
            [
                f"## {tag}",
                f"- Chosen calibration: `{block['chosen_method']}`",
                f"- Validation winner only: `{block['best_validation_method']}`",
                f"- Selection reason: `{block['selection_reason']}`",
                f"- Validation logloss: raw=`{block['validation']['raw']['logloss']}` sigmoid=`{block['validation']['sigmoid']['logloss']}` isotonic=`{block['validation']['isotonic']['logloss']}`",
                f"- Test metrics ({block['chosen_method']}): "
                f"AUC=`{block['test'][block['chosen_method']]['auc']}`, "
                f"logloss=`{block['test'][block['chosen_method']]['logloss']}`, "
                f"Brier=`{block['test'][block['chosen_method']]['brier']}`, "
                f"ECE10=`{block['test'][block['chosen_method']]['ece_10']}`",
                f"- Top1 selected-side hit rate: `{block['topk_selected_side']['top1']['hit_rate']}`",
                f"- Top3 selected-side hit rate: `{block['topk_selected_side']['top3']['hit_rate']}`",
                f"- Top5 selected-side hit rate: `{block['topk_selected_side']['top5']['hit_rate']}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Lock",
            "- This is calibration and ranking research only.",
            "- No live gate, sizing, runtime, or model promotion is implied by this report.",
            "",
        ]
    )
    return "\n".join(lines)


def run_audit(manifest_path: Path, replay_parquet: Path | None = None, output_dir: Path | None = None) -> dict[str, Any]:
    xgb, LogisticRegression, IsotonicRegression, log_loss, roc_auc_score = _import_ml_deps()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    family = str(manifest.get("family") or manifest_path.parent.name)
    side = str((manifest.get("doctrine") or {}).get("side") or "").upper()
    if side not in {"CE", "PE"}:
        raise RuntimeError(f"Missing side in manifest {manifest_path}")
    feature_columns = [str(col) for col in (manifest.get("feature_columns") or FEATURE_COLUMNS)]
    replay = replay_parquet or Path(str(manifest.get("compact_replay_parquet") or "")).expanduser()
    if not replay or not replay.exists():
        raise RuntimeError(f"Replay parquet not found for {family}: {replay}")
    horizon_bars = int(manifest.get("horizon_bars") or 4)
    embargo_bars = int(manifest.get("embargo_bars") or horizon_bars)
    threshold = float((manifest.get("specialist_filter") or {}).get("resolved_threshold"))
    score_field = _resolve_score_field(manifest)

    raw = load_compact_replay_events(str(replay), horizon_bars=horizon_bars)
    if raw.empty:
        raise RuntimeError(f"No rows loaded from replay {replay}")
    split = split_chronological(raw, embargo_bars=embargo_bars)
    specialist_split: dict[str, pd.DataFrame] = {}
    for name, frame in split.items():
        score = pd.to_numeric(frame.get(score_field), errors="coerce").fillna(0.0)
        specialist_split[name] = frame.loc[score >= threshold].copy().reset_index(drop=True)

    results: dict[str, Any] = {}
    side_lower = side.lower()
    output_base = output_dir or (manifest_path.parent / "calibration_audit")
    output_base.mkdir(parents=True, exist_ok=True)

    for tag, _ in TARGET_LADDER:
        model_block = (manifest.get("models") or {}).get(tag) or {}
        model_path_raw = model_block.get("path")
        if not model_path_raw or bool(model_block.get("skipped", False)):
            continue
        model_path = Path(str(model_path_raw)).expanduser()
        if not model_path.exists():
            continue

        target_col = target_label_col(side_lower, tag)
        minutes_col = target_minutes_col(side_lower, tag)
        mae_col = target_mae_col(side_lower, tag)

        train_rows = specialist_split["train"]
        val_rows = specialist_split["val"]
        test_rows = specialist_split["test"]
        if target_col not in train_rows.columns:
            continue

        model = xgb.XGBClassifier()
        model.load_model(str(model_path))

        X_val = _feature_frame(val_rows, feature_columns)
        X_test = _feature_frame(test_rows, feature_columns)
        y_val = pd.to_numeric(val_rows[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
        y_test = pd.to_numeric(test_rows[target_col], errors="coerce").fillna(0).astype(int).to_numpy()

        raw_val = model.predict_proba(X_val)[:, 1] if len(X_val) else np.zeros(0, dtype=float)
        raw_test = model.predict_proba(X_test)[:, 1] if len(X_test) else np.zeros(0, dtype=float)

        sigmoid_model = _sigmoid_fit(raw_val, y_val, LogisticRegression)
        isotonic_model = _isotonic_fit(raw_val, y_val, IsotonicRegression)

        sig_val = _sigmoid_apply(sigmoid_model, raw_val)
        sig_test = _sigmoid_apply(sigmoid_model, raw_test)
        iso_val = _isotonic_apply(isotonic_model, raw_val)
        iso_test = _isotonic_apply(isotonic_model, raw_test)

        val_metrics = {
            "raw": _metric_block(y_val, raw_val, log_loss, roc_auc_score),
            "sigmoid": _metric_block(y_val, sig_val, log_loss, roc_auc_score),
            "isotonic": _metric_block(y_val, iso_val, log_loss, roc_auc_score),
        }
        test_metrics = {
            "raw": _metric_block(y_test, raw_test, log_loss, roc_auc_score),
            "sigmoid": _metric_block(y_test, sig_test, log_loss, roc_auc_score),
            "isotonic": _metric_block(y_test, iso_test, log_loss, roc_auc_score),
        }
        chosen, selection_reason, best_validation = _recommend_method(
            val_metrics,
            val_rows=int(len(y_val)),
            val_positives=int(np.sum(y_val == 1)),
        )
        chosen_test_prob = {
            "raw": raw_test,
            "sigmoid": sig_test,
            "isotonic": iso_test,
        }[chosen]

        ranked_all = test_rows.copy()
        ranked_all["audit_prob"] = chosen_test_prob
        ranked_selected = ranked_all.loc[
            ranked_all["baseline_selected_side"].astype(str).str.upper().eq(side)
        ].copy()

        results[tag] = {
            "model_path": str(model_path),
            "chosen_method": chosen,
            "best_validation_method": best_validation,
            "selection_reason": selection_reason,
            "validation": val_metrics,
            "test": test_metrics,
            "test_bin_table": _bin_table(y_test, chosen_test_prob, bins=10),
            "topk_all_filtered": _topk_metrics(
                ranked_all,
                "audit_prob",
                target_col,
                minutes_col,
                mae_col,
            ),
            "topk_selected_side": _topk_metrics(
                ranked_selected,
                "audit_prob",
                target_col,
                minutes_col,
                mae_col,
            ),
        }

    report = {
        "family": family,
        "side": side,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "manifest_path": str(manifest_path),
            "replay_parquet": str(replay),
            "date_min": str(pd.to_datetime(raw["session_date"]).dt.date.min()),
            "date_max": str(pd.to_datetime(raw["session_date"]).dt.date.max()),
            "threshold": threshold,
            "score_field": score_field,
            "rows_before_filter": {name: int(len(frame)) for name, frame in split.items()},
            "rows_after_filter": {name: int(len(frame)) for name, frame in specialist_split.items()},
        },
        "targets": results,
        "lock": {
            "mode": "research_only",
            "promotion": "none",
        },
    }

    slug = _slug(family)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_base / f"operator_clean_specialist_calibration_{slug}_{timestamp}.json"
    md_path = output_base / f"operator_clean_specialist_calibration_{slug}_{timestamp}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    (output_base / f"operator_clean_specialist_calibration_{slug}_latest.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_base / f"operator_clean_specialist_calibration_{slug}_latest.md").write_text(
        _render_markdown(report),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate and audit operator-clean specialist heads.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--replay-parquet", default="")
    parser.add_argument("--output-dir", default="logs")
    args = parser.parse_args()

    report = run_audit(
        manifest_path=Path(str(args.manifest)).expanduser().resolve(),
        replay_parquet=Path(str(args.replay_parquet)).expanduser().resolve() if str(args.replay_parquet or "").strip() else None,
        output_dir=Path(str(args.output_dir)).expanduser().resolve(),
    )
    print(
        json.dumps(
            {
                "ok": True,
                "family": report["family"],
                "side": report["side"],
                "targets": list(report["targets"].keys()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
