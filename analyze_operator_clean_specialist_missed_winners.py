#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_operator_clean_specialist_calibration import (
    _feature_frame,
    _isotonic_apply,
    _isotonic_fit,
    _recommend_method,
    _resolve_score_field,
    _sigmoid_apply,
    _sigmoid_fit,
    _slug,
    _import_ml_deps,
)
from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract import FEATURE_COLUMNS
from operator_clean.target_ladder import TARGET_LADDER, target_label_col, target_mae_col, target_minutes_col
from operator_clean.training_dataset import split_chronological


def _apply_calibration(raw_val: np.ndarray, y_val: np.ndarray, raw_test: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    _xgb, LogisticRegression, IsotonicRegression, log_loss, roc_auc_score = _import_ml_deps()
    sigmoid_model = _sigmoid_fit(raw_val, y_val, LogisticRegression)
    isotonic_model = _isotonic_fit(raw_val, y_val, IsotonicRegression)
    sig_val = _sigmoid_apply(sigmoid_model, raw_val)
    iso_val = _isotonic_apply(isotonic_model, raw_val)
    from analyze_operator_clean_specialist_calibration import _metric_block

    val_metrics = {
        "raw": _metric_block(y_val, raw_val, log_loss, roc_auc_score),
        "sigmoid": _metric_block(y_val, sig_val, log_loss, roc_auc_score),
        "isotonic": _metric_block(y_val, iso_val, log_loss, roc_auc_score),
    }
    chosen, selection_reason, best_validation = _recommend_method(
        val_metrics,
        val_rows=int(len(y_val)),
        val_positives=int(np.sum(y_val == 1)),
    )
    calibrated = {
        "raw": raw_test,
        "sigmoid": _sigmoid_apply(sigmoid_model, raw_test),
        "isotonic": _isotonic_apply(isotonic_model, raw_test),
    }[chosen]
    return calibrated, {
        "chosen_method": chosen,
        "selection_reason": selection_reason,
        "best_validation_method": best_validation,
        "validation": val_metrics,
    }


def _winner_rows(
    rows: pd.DataFrame,
    *,
    side: str,
    target_col: str,
    minutes_col: str,
    mae_col: str,
    score_field: str,
    top_k: int,
) -> dict[str, Any]:
    if rows.empty:
        return {
            "winner_count": 0,
            "captured_count": 0,
            "missed_count": 0,
            "captured_share": None,
            "miss_category_counts": {},
            "missed_rows": [],
        }

    work = rows.copy()
    work["target_hit"] = pd.to_numeric(work[target_col], errors="coerce").fillna(0).astype(int)
    work["baseline_selected_side"] = work["baseline_selected_side"].astype(str).str.upper()
    work["is_selected_side"] = work["baseline_selected_side"].eq(side)
    work["audit_rank_all"] = work.groupby("session_date", dropna=False)["audit_prob"].rank(
        method="first", ascending=False
    )

    selected = work.loc[work["is_selected_side"]].copy()
    if not selected.empty:
        selected["audit_rank_selected"] = selected.groupby("session_date", dropna=False)["audit_prob"].rank(
            method="first", ascending=False
        )
        selected = selected[
            [
                "event_id",
                "audit_rank_selected",
            ]
        ]
        work = work.merge(selected, on="event_id", how="left")
    else:
        work["audit_rank_selected"] = np.nan

    winners = work.loc[work["target_hit"] == 1].copy()
    if winners.empty:
        return {
            "winner_count": 0,
            "captured_count": 0,
            "missed_count": 0,
            "captured_share": None,
            "miss_category_counts": {},
            "missed_rows": [],
        }

    captured_mask = winners["is_selected_side"] & winners["audit_rank_selected"].le(float(top_k))
    captured = winners.loc[captured_mask].copy()
    missed = winners.loc[~captured_mask].copy()

    kth = (
        work.loc[work["is_selected_side"]]
        .sort_values(["session_date", "audit_prob"], ascending=[True, False], kind="mergesort")
        .groupby("session_date", dropna=False)
        .nth(max(0, int(top_k) - 1))
        .reset_index()[["session_date", "audit_prob", score_field]]
        .rename(columns={"audit_prob": "session_topk_prob_cut", score_field: "session_topk_score_cut"})
    )
    if not kth.empty:
        missed = missed.merge(kth, on="session_date", how="left")
    else:
        missed["session_topk_prob_cut"] = np.nan
        missed["session_topk_score_cut"] = np.nan

    missed["miss_category"] = np.where(
        ~missed["is_selected_side"],
        "not_selected_side",
        "selected_below_topk",
    )
    missed["prob_gap_to_topk_cut"] = pd.to_numeric(missed["session_topk_prob_cut"], errors="coerce") - pd.to_numeric(
        missed["audit_prob"], errors="coerce"
    )
    missed["score_gap_to_topk_cut"] = pd.to_numeric(missed["session_topk_score_cut"], errors="coerce") - pd.to_numeric(
        missed[score_field], errors="coerce"
    )

    extra_cols = [
        "symbol",
        "session_date",
        "event_ts",
        "baseline_selected_side",
        "audit_prob",
        "audit_rank_all",
        "audit_rank_selected",
        score_field,
        "one_side_thin_risk_norm",
        "stale_quote_risk_norm",
        "zone_no_power_risk_norm",
        "execution_friction_norm",
        "net_power_mtf_signed",
        "money_flow_stack_signed",
        minutes_col,
        mae_col,
        "miss_category",
        "prob_gap_to_topk_cut",
        "score_gap_to_topk_cut",
    ]
    present_cols = ["event_id"] + [col for col in extra_cols if col in missed.columns]

    miss_category = missed["miss_category"].value_counts(dropna=False).to_dict()
    symbol_rank = (
        missed.groupby("symbol", dropna=False)["target_hit"]
        .agg(["count"])
        .reset_index()
        .sort_values(by=["count", "symbol"], ascending=[False, True])
    )
    session_rank = (
        missed.groupby("session_date", dropna=False)["target_hit"]
        .agg(["count"])
        .reset_index()
        .sort_values(by=["count", "session_date"], ascending=[False, True])
    )

    return {
        "winner_count": int(len(winners)),
        "captured_count": int(len(captured)),
        "missed_count": int(len(missed)),
        "captured_share": float(len(captured) / len(winners)) if len(winners) else None,
        "miss_category_counts": {str(k): int(v) for k, v in miss_category.items()},
        "missed_symbol_rank": [
            {"symbol": str(row["symbol"]), "missed_rows": int(row["count"])}
            for _, row in symbol_rank.head(10).iterrows()
        ],
        "missed_session_rank": [
            {"session_date": str(row["session_date"]), "missed_rows": int(row["count"])}
            for _, row in session_rank.head(10).iterrows()
        ],
        "missed_rows": missed[present_cols].sort_values(
            ["session_date", "audit_prob", "symbol"], ascending=[True, False, True], kind="mergesort"
        ).to_dict("records"),
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Operator Clean Specialist Missed Winners",
        "",
        f"- Family: `{report['family']}`",
        f"- Side: `{report['side']}`",
        f"- Replay: `{report['scope']['replay_parquet']}`",
        f"- Targets: `{', '.join(report['scope']['targets'])}`",
        f"- Top-k: `{report['scope']['top_k']}`",
        "",
    ]
    for tag, block in report["targets"].items():
        lines.extend(
            [
                f"## {tag}",
                f"- Calibration: `{block['calibration']['chosen_method']}`",
                f"- Winners: `{block['winner_count']}`",
                f"- Captured: `{block['captured_count']}`",
                f"- Missed: `{block['missed_count']}`",
                f"- Miss categories: `{block['miss_category_counts']}`",
                f"- Top missed symbols: `{block['missed_symbol_rank'][:5]}`",
                "",
            ]
        )
    lines.extend(
        [
            "## Lock",
            "- This is a missed-winner diagnostic only.",
            "- No live gate or sizing promotion is implied by this report.",
            "",
        ]
    )
    return "\n".join(lines)


def _json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, default=str) + "\n"


def run_audit(
    manifest_path: Path,
    *,
    replay_parquet: Path | None = None,
    output_dir: Path | None = None,
    targets: list[str] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    xgb, _logistic, _iso, _log_loss, _roc_auc = _import_ml_deps()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    family = str(manifest.get("family") or manifest_path.parent.name)
    side = str((manifest.get("doctrine") or {}).get("side") or "").upper()
    if side not in {"CE", "PE"}:
        raise RuntimeError(f"Missing side in manifest {manifest_path}")
    replay = replay_parquet or Path(str(manifest.get("compact_replay_parquet") or "")).expanduser()
    if not replay.exists():
        raise RuntimeError(f"Replay parquet not found: {replay}")
    threshold = float((manifest.get("specialist_filter") or {}).get("resolved_threshold"))
    score_field = _resolve_score_field(manifest)
    horizon_bars = int(manifest.get("horizon_bars") or 4)
    embargo_bars = int(manifest.get("embargo_bars") or horizon_bars)
    feature_columns = [str(col) for col in (manifest.get("feature_columns") or FEATURE_COLUMNS)]

    raw = load_compact_replay_events(str(replay), horizon_bars=horizon_bars)
    split = split_chronological(raw, embargo_bars=embargo_bars)
    filtered = {}
    for name, frame in split.items():
        score = pd.to_numeric(frame.get(score_field), errors="coerce").fillna(0.0)
        filtered[name] = frame.loc[score >= threshold].copy().reset_index(drop=True)

    selected_targets = targets or [tag for tag, mult in TARGET_LADDER if mult >= 1.5]
    results: dict[str, Any] = {}
    side_lower = side.lower()
    out_dir = output_dir or Path("logs")
    out_dir.mkdir(parents=True, exist_ok=True)

    for tag in selected_targets:
        model_path = Path(str(((manifest.get("models") or {}).get(tag) or {}).get("path") or "")).expanduser()
        if not model_path.exists():
            continue
        model = xgb.XGBClassifier()
        model.load_model(str(model_path))

        target_col = target_label_col(side_lower, tag)
        minutes_col = target_minutes_col(side_lower, tag)
        mae_col = target_mae_col(side_lower, tag)

        val_rows = filtered["val"]
        test_rows = filtered["test"].copy()
        X_val = _feature_frame(val_rows, feature_columns)
        X_test = _feature_frame(test_rows, feature_columns)
        y_val = pd.to_numeric(val_rows[target_col], errors="coerce").fillna(0).astype(int).to_numpy()
        raw_val = model.predict_proba(X_val)[:, 1] if len(X_val) else np.zeros(0, dtype=float)
        raw_test = model.predict_proba(X_test)[:, 1] if len(X_test) else np.zeros(0, dtype=float)
        calibrated_test, calibration_info = _apply_calibration(raw_val, y_val, raw_test)
        test_rows["audit_prob"] = calibrated_test
        results[tag] = {
            "calibration": calibration_info,
            **_winner_rows(
                test_rows,
                side=side,
                target_col=target_col,
                minutes_col=minutes_col,
                mae_col=mae_col,
                score_field=score_field,
                top_k=int(top_k),
            ),
        }

    report = {
        "family": family,
        "side": side,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "manifest_path": str(manifest_path),
            "replay_parquet": str(replay),
            "threshold": threshold,
            "score_field": score_field,
            "targets": list(selected_targets),
            "top_k": int(top_k),
            "rows_after_filter": {name: int(len(frame)) for name, frame in filtered.items()},
        },
        "targets": results,
        "lock": {"mode": "research_only", "promotion": "none"},
    }

    slug = _slug(f"{family}_missed_winners")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"operator_clean_specialist_missed_winners_{slug}_{ts}.json"
    md_path = out_dir / f"operator_clean_specialist_missed_winners_{slug}_{ts}.md"
    json_path.write_text(_json_text(report), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    (out_dir / f"operator_clean_specialist_missed_winners_{slug}_latest.json").write_text(
        _json_text(report), encoding="utf-8"
    )
    (out_dir / f"operator_clean_specialist_missed_winners_{slug}_latest.md").write_text(
        _render_markdown(report), encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit specialist missed winners on the test slice.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--replay-parquet", default="")
    ap.add_argument("--targets", default="1p5x,2p0x")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--output-dir", default="logs")
    args = ap.parse_args()

    targets = [str(x).strip() for x in str(args.targets or "").split(",") if str(x).strip()]
    report = run_audit(
        manifest_path=Path(str(args.manifest)).expanduser().resolve(),
        replay_parquet=Path(str(args.replay_parquet)).expanduser().resolve() if str(args.replay_parquet or "").strip() else None,
        output_dir=Path(str(args.output_dir)).expanduser().resolve(),
        targets=targets,
        top_k=int(args.top_k),
    )
    print(
        json.dumps(
            {
                "ok": True,
                "family": report["family"],
                "targets": list(report["targets"].keys()),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
