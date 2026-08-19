#!/usr/bin/env python3
"""
Research-only exact-contract buyer replay for the NIFTY stock-volume fusion sidecar.

Goal:
- keep the current pair-model + fusion sidecar setup unchanged
- rebuild exact CE / PE contract truth from 1m option paths for the same pair rows
- train a simple exact-side router on those exact pair rows
- compare baseline same-count watchlist vs fusion-filtered watchlist on buyer metrics

No production mutation.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sandbox_futures_ma_regime_research as futreg
import sandbox_intraday_index_cepe_specialist_tuner as tuner
import sandbox_nifty_weighted_stock_volume_obv_sidecar_gate_research as sidecar
from side_buyer_eval_utils import jsonify, summarize_predicted_side_trades
from train_ultra_hybrid_fresh import (
    apply_intraday_quality_filter,
    load_raw_rows,
    train_spike,
)


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
TARGET_SYMBOL = "NIFTY"
PRICES = ("ce_close", "pe_close")


def _now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _round(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    try:
        fv = float(v)
    except Exception:
        return v
    if not np.isfinite(fv):
        return None
    return round(float(fv), d)


def _safe_mean(values: Sequence[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def _safe_median(values: Sequence[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.median(np.asarray(arr, dtype=np.float64)))


def _pair_split_dates(ctx: Dict[str, Any]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for name in ("train_base", "val_base", "test_base"):
        df = ctx[name]
        out[name] = sorted({str(x)[:10] for x in df["ts"].to_list()})
    return out


def _load_recent_options_1m(required_dates: Sequence[str]) -> pd.DataFrame:
    options = futreg.load_options_1m().copy()
    options["symbol"] = options["symbol"].astype(str).str.upper()
    options = options.loc[options["symbol"] == TARGET_SYMBOL].copy()
    options["date"] = pd.to_datetime(options["date"]).dt.date
    want = {pd.Timestamp(x).date() for x in required_dates}
    options = options.loc[options["date"].isin(want)].copy()
    if options.empty:
        raise RuntimeError("No recent 1m option rows found for exact replay dates.")
    options["ts"] = pd.to_datetime(options["ts"])
    options["expiry_date"] = pd.to_datetime(options["expiry_date"]).dt.date
    return options.sort_values(["date", "option_type", "expiry_date", "strike", "ts"]).reset_index(drop=True)


def _build_contract_paths(options: pd.DataFrame) -> Dict[Tuple[date, str, date, float], pd.DataFrame]:
    options = options.copy()
    if "date" not in options.columns:
        options["date"] = pd.to_datetime(options["ts"]).dt.date
    out: Dict[Tuple[date, str, date, float], pd.DataFrame] = {}
    cols = ["ts", "open", "high", "low", "close", "vol", "oi", "date", "option_type", "expiry_date", "strike"]
    for key, grp in options.groupby(["date", "option_type", "expiry_date", "strike"], sort=False):
        out[(key[0], str(key[1]), key[2], float(key[3]))] = grp[cols].sort_values("ts").reset_index(drop=True)
    return out


def _load_pair_source_options_15m(source_table: str) -> pd.DataFrame:
    import polars as pl

    raw = load_raw_rows(source_table, [TARGET_SYMBOL])
    raw = apply_intraday_quality_filter(raw, "INTRADAY_INDEX_15M")
    if raw.is_empty():
        raise RuntimeError("Pair-source raw rows empty for 15m proxy replay.")
    bars = raw.group_by(["symbol", "strike", "expiry_date", "ts", "option_type"]).agg(
        [
            pl.col("open").drop_nulls().last().alias("open"),
            pl.col("high").max().alias("high"),
            pl.col("low").min().alias("low"),
            pl.col("close").drop_nulls().last().alias("close"),
            pl.col("vol").sum().alias("vol"),
            pl.col("oi").drop_nulls().last().alias("oi"),
        ]
    ).sort(["ts", "strike", "expiry_date", "option_type"])
    out = bars.to_pandas()
    out["ts"] = pd.to_datetime(out["ts"])
    out["expiry_date"] = pd.to_datetime(out["expiry_date"]).dt.date
    out["date"] = out["ts"].dt.date
    out["symbol"] = out["symbol"].astype(str).str.upper()
    return out


def _max_multiplier(path: pd.DataFrame, entry_ts: pd.Timestamp, entry_px: float) -> float:
    if path.empty or entry_px <= 0:
        return 0.0
    p = path.loc[path["ts"] >= entry_ts].copy()
    if p.empty:
        return 0.0
    high = pd.to_numeric(p["high"], errors="coerce").dropna()
    if high.empty:
        return 0.0
    return float(high.max() / float(entry_px))


def _truth_for_pair_row(row: pd.Series, contract_paths: Dict[Tuple[date, str, date, float], pd.DataFrame]) -> Dict[str, Any]:
    ts = pd.Timestamp(row["ts"])
    day = ts.date()
    strike = float(row["strike"])
    expiry = pd.Timestamp(row["expiry_date"]).date()

    ce_path = contract_paths.get((day, "CE", expiry, strike))
    pe_path = contract_paths.get((day, "PE", expiry, strike))
    if ce_path is None or pe_path is None:
        return {"status": "missing_contract_path"}

    ce_entry = float(row["ce_close"])
    pe_entry = float(row["pe_close"])
    if not np.isfinite(ce_entry) or ce_entry <= 0 or not np.isfinite(pe_entry) or pe_entry <= 0:
        return {"status": "invalid_entry_price"}

    ce_hit_15, ce_m15, ce_t15 = futreg._first_touch(ce_path, entry_ts=ts, entry_px=ce_entry, mult=1.5)
    ce_hit_20, ce_m20, _ = futreg._first_touch(ce_path, entry_ts=ts, entry_px=ce_entry, mult=2.0)
    pe_hit_15, pe_m15, pe_t15 = futreg._first_touch(pe_path, entry_ts=ts, entry_px=pe_entry, mult=1.5)
    pe_hit_20, pe_m20, _ = futreg._first_touch(pe_path, entry_ts=ts, entry_px=pe_entry, mult=2.0)

    ce_payload = {
        "hit_1p5x": int(ce_hit_15),
        "hit_2p0x": int(ce_hit_20),
        "minutes_to_1p5x": ce_m15,
        "minutes_to_2p0x": ce_m20,
        "mae_before_1p5x_pct": futreg._mae_before(ce_path, entry_ts=ts, entry_px=ce_entry, until_ts=ce_t15),
        "max_multiplier": _max_multiplier(ce_path, ts, ce_entry),
    }
    pe_payload = {
        "hit_1p5x": int(pe_hit_15),
        "hit_2p0x": int(pe_hit_20),
        "minutes_to_1p5x": pe_m15,
        "minutes_to_2p0x": pe_m20,
        "mae_before_1p5x_pct": futreg._mae_before(pe_path, entry_ts=ts, entry_px=pe_entry, until_ts=pe_t15),
        "max_multiplier": _max_multiplier(pe_path, ts, pe_entry),
    }
    label = futreg._resolve_label(ce_payload, pe_payload)
    if label not in {"CE", "PE"}:
        return {
            "status": "neutral_label",
            "label": str(label),
            "ce_hit_1p5x": ce_payload["hit_1p5x"],
            "pe_hit_1p5x": pe_payload["hit_1p5x"],
        }
    return {
        "status": "ok",
        "label": label,
        "ce_hit_1p5x": ce_payload["hit_1p5x"],
        "pe_hit_1p5x": pe_payload["hit_1p5x"],
        "ce_hit_2p0x": ce_payload["hit_2p0x"],
        "pe_hit_2p0x": pe_payload["hit_2p0x"],
        "ce_minutes_to_1p5x": ce_payload["minutes_to_1p5x"],
        "pe_minutes_to_1p5x": pe_payload["minutes_to_1p5x"],
        "ce_minutes_to_2p0x": ce_payload["minutes_to_2p0x"],
        "pe_minutes_to_2p0x": pe_payload["minutes_to_2p0x"],
        "ce_mae_before_1p5x_pct": ce_payload["mae_before_1p5x_pct"],
        "pe_mae_before_1p5x_pct": pe_payload["mae_before_1p5x_pct"],
        "ce_max_multiplier": ce_payload["max_multiplier"],
        "pe_max_multiplier": pe_payload["max_multiplier"],
    }


def _build_exact_frame(split_name: str, split_df, contract_paths: Dict[Tuple[date, str, date, float], pd.DataFrame]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    frame = split_df.to_pandas().reset_index(drop=True).copy()
    truth_rows: List[Dict[str, Any]] = []
    counters = {"ok": 0, "missing_contract_path": 0, "invalid_entry_price": 0, "neutral_label": 0}
    for idx, row in frame.iterrows():
        truth = _truth_for_pair_row(row, contract_paths)
        status = str(truth.get("status", "unknown"))
        counters[status] = counters.get(status, 0) + 1
        if status != "ok":
            continue
        payload = row.to_dict()
        payload["pair_row_id"] = int(idx)
        payload.update({k: v for k, v in truth.items() if k != "status"})
        payload["y_ce_1p5x"] = int(payload["ce_hit_1p5x"])
        payload["y_pe_1p5x"] = int(payload["pe_hit_1p5x"])
        truth_rows.append(payload)
    out = pd.DataFrame(truth_rows)
    if not out.empty:
        out["date"] = pd.to_datetime(out["ts"]).dt.date
    coverage = {
        "split": split_name,
        "raw_rows": int(len(frame)),
        "exact_rows": int(len(out)),
        "coverage_rate_pct": float((len(out) / len(frame)) * 100.0) if len(frame) else 0.0,
        "status_counts": counters,
    }
    return out, coverage


def _fit_side_router(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> Dict[str, Any]:
    train_ready = tuner._feature_ready_subframe(train_df, feature_cols)
    val_ready = tuner._feature_ready_subframe(val_df, feature_cols)
    if train_ready.empty or val_ready.empty:
        raise RuntimeError("Exact router feature-ready train/val frame empty.")

    ce_model = tuner._fit_head(train_ready, val_ready, feature_cols, "y_ce_1p5x")
    pe_model = tuner._fit_head(train_ready, val_ready, feature_cols, "y_pe_1p5x")
    ce_val_probs = tuner._predict_prob(ce_model, val_ready, feature_cols)
    pe_val_probs = tuner._predict_prob(pe_model, val_ready, feature_cols)
    ce_thr = tuner._pick_threshold(
        ce_val_probs,
        val_ready["y_ce_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(val_ready) * 0.08)),
    )
    pe_thr = tuner._pick_threshold(
        pe_val_probs,
        val_ready["y_pe_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(val_ready) * 0.08)),
    )
    return {
        "feature_cols": list(feature_cols),
        "train_ready": train_ready,
        "val_ready": val_ready,
        "ce_model": ce_model,
        "pe_model": pe_model,
        "ce_threshold": ce_thr,
        "pe_threshold": pe_thr,
    }


def _predict_side_router(router: Dict[str, Any], test_df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    test_ready = tuner._feature_ready_subframe(test_df, router["feature_cols"])
    if test_ready.empty:
        raise RuntimeError("Exact router feature-ready test frame empty.")
    ce_probs = tuner._predict_prob(router["ce_model"], test_ready, router["feature_cols"])
    pe_probs = tuner._predict_prob(router["pe_model"], test_ready, router["feature_cols"])
    return test_ready, ce_probs, pe_probs


def _chosen_side_labels(ce_probs: np.ndarray, pe_probs: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(ce_probs) >= np.asarray(pe_probs), "CE", "PE")


def _chosen_truth_vector(df: pd.DataFrame, pred_labels: Sequence[str], tag: str) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce = pd.to_numeric(df[f"ce_hit_{tag}"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df[f"pe_hit_{tag}"], errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _chosen_minutes_vector(df: pd.DataFrame, pred_labels: Sequence[str], tag: str) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce = pd.to_numeric(df[f"ce_minutes_to_{tag}"], errors="coerce").to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df[f"pe_minutes_to_{tag}"], errors="coerce").to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _chosen_mae_vector(df: pd.DataFrame, pred_labels: Sequence[str]) -> np.ndarray:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    ce = pd.to_numeric(df["ce_mae_before_1p5x_pct"], errors="coerce").to_numpy(dtype=np.float32)
    pe = pd.to_numeric(df["pe_mae_before_1p5x_pct"], errors="coerce").to_numpy(dtype=np.float32)
    return np.where(pred == "CE", ce, pe).astype(np.float32)


def _policy_summary(
    df: pd.DataFrame,
    pred_labels: Sequence[str],
    allow_mask: np.ndarray,
    *,
    name: str,
) -> Dict[str, Any]:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    allow = np.asarray(allow_mask, dtype=bool)
    sub = df.loc[allow].copy().reset_index(drop=True)
    labels = pred[allow].tolist()
    if sub.empty:
        return {
            "name": str(name),
            "trades": 0,
            "summary": {"samples": 0, "selected_counts": {}, "per_side": {}},
            "chosen_side_hit_1p5x": None,
            "chosen_side_hit_2p0x": None,
            "chosen_side_median_minutes_to_1p5x": None,
            "chosen_side_mae_before_1p5x_median_pct": None,
        }
    summary = summarize_predicted_side_trades(sub, labels, tags=("1p5x", "2p0x"), minutes_tag="1p5x")
    chosen_hit_15 = _chosen_truth_vector(sub, labels, "1p5x")
    chosen_hit_20 = _chosen_truth_vector(sub, labels, "2p0x")
    chosen_min = _chosen_minutes_vector(sub, labels, "1p5x")
    chosen_mae = _chosen_mae_vector(sub, labels)
    return jsonify(
        {
            "name": str(name),
            "trades": int(len(sub)),
            "summary": summary,
            "chosen_side_hit_1p5x": _safe_mean(chosen_hit_15),
            "chosen_side_hit_2p0x": _safe_mean(chosen_hit_20),
            "chosen_side_median_minutes_to_1p5x": _safe_median(chosen_min),
            "chosen_side_mae_before_1p5x_median_pct": _safe_median(chosen_mae),
        }
    )


def _delta_summary(fusion: Dict[str, Any], baseline: Dict[str, Any]) -> Dict[str, Any]:
    return jsonify(
        {
            "trades_delta": int(fusion.get("trades", 0) or 0) - int(baseline.get("trades", 0) or 0),
            "chosen_side_hit_1p5x_delta": (
                None
                if fusion.get("chosen_side_hit_1p5x") is None or baseline.get("chosen_side_hit_1p5x") is None
                else float(fusion["chosen_side_hit_1p5x"] - baseline["chosen_side_hit_1p5x"])
            ),
            "chosen_side_hit_2p0x_delta": (
                None
                if fusion.get("chosen_side_hit_2p0x") is None or baseline.get("chosen_side_hit_2p0x") is None
                else float(fusion["chosen_side_hit_2p0x"] - baseline["chosen_side_hit_2p0x"])
            ),
            "chosen_side_minutes_to_1p5x_improvement": (
                None
                if fusion.get("chosen_side_median_minutes_to_1p5x") is None or baseline.get("chosen_side_median_minutes_to_1p5x") is None
                else float(baseline["chosen_side_median_minutes_to_1p5x"] - fusion["chosen_side_median_minutes_to_1p5x"])
            ),
            "chosen_side_mae_before_1p5x_pct_improvement": (
                None
                if fusion.get("chosen_side_mae_before_1p5x_median_pct") is None or baseline.get("chosen_side_mae_before_1p5x_median_pct") is None
                else float(fusion["chosen_side_mae_before_1p5x_median_pct"] - baseline["chosen_side_mae_before_1p5x_median_pct"])
            ),
        }
    )


def _top_examples(
    df: pd.DataFrame,
    pred_labels: Sequence[str],
    score: np.ndarray,
    allow_mask: np.ndarray,
    n: int = 8,
) -> List[Dict[str, Any]]:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    frame = df.loc[np.asarray(allow_mask, dtype=bool)].copy().reset_index(drop=True)
    if frame.empty:
        return []
    score_sel = np.asarray(score, dtype=np.float32)[np.asarray(allow_mask, dtype=bool)]
    labels = pred[np.asarray(allow_mask, dtype=bool)]
    frame["pred_side"] = labels
    frame["selection_score"] = score_sel
    frame["chosen_hit_1p5x"] = _chosen_truth_vector(frame, labels, "1p5x")
    frame["chosen_hit_2p0x"] = _chosen_truth_vector(frame, labels, "2p0x")
    frame["chosen_minutes_to_1p5x"] = _chosen_minutes_vector(frame, labels, "1p5x")
    frame["chosen_mae_before_1p5x_pct"] = _chosen_mae_vector(frame, labels)
    keep_cols = [
        "ts",
        "strike",
        "expiry_date",
        "label",
        "pred_side",
        "selection_score",
        "chosen_hit_1p5x",
        "chosen_hit_2p0x",
        "chosen_minutes_to_1p5x",
        "chosen_mae_before_1p5x_pct",
        "ce_close",
        "pe_close",
    ]
    return jsonify(frame.sort_values("selection_score", ascending=False).head(int(n))[keep_cols].to_dict(orient="records"))


def _train_fusion_sidecar(ctx: Dict[str, Any], baseline_bundle: Dict[str, Any], stock_features: List[str]) -> Dict[str, Any]:
    X_train, feature_names = sidecar._build_sidecar_frame(ctx["train_aug"], baseline_bundle["splits"]["train"], stock_features, True)
    X_val, _ = sidecar._build_sidecar_frame(ctx["val_aug"], baseline_bundle["splits"]["val"], stock_features, True)
    X_test, _ = sidecar._build_sidecar_frame(ctx["test_aug"], baseline_bundle["splits"]["test"], stock_features, True)

    y_train = sidecar._y_arrays(ctx["train_base"])
    y_val = sidecar._y_arrays(ctx["val_base"])
    y_test = sidecar._y_arrays(ctx["test_base"])

    side_params = dict(ctx["params"])
    side_params["n_estimators"] = int(min(int(side_params.get("n_estimators", 500) or 500), 500))
    side_params["max_depth"] = int(min(int(side_params.get("max_depth", 3) or 3), 3))

    model, thr, metrics = train_spike(
        params=side_params,
        X_train=X_train,
        y_train=y_train["spike"],
        X_val=X_val,
        y_val=y_val["spike"],
        X_test=X_test,
        y_test=y_test["spike"],
    )
    val_prob = model.predict_proba(X_val)[:, 1].astype(np.float64)
    test_prob = model.predict_proba(X_test)[:, 1].astype(np.float64)
    candidate_val = sidecar._candidate_mask(baseline_bundle["splits"]["val"], sidecar._mode_profile(), baseline_bundle["thresholds"])
    candidate_test = sidecar._candidate_mask(baseline_bundle["splits"]["test"], sidecar._mode_profile(), baseline_bundle["thresholds"])
    val_choice = sidecar._choose_fraction(val_prob, candidate_val, y_val["gain"], y_val["spike"], y_val["direction"])
    keep_fraction = float(val_choice["keep_fraction"])
    test_mask = sidecar._top_fraction_mask(test_prob, candidate_test, keep_fraction)
    baseline_same_count_mask = sidecar._same_count_baseline_mask(
        test_mask,
        baseline_bundle["splits"]["test"]["spike_score"],
        candidate_test,
    )
    return {
        "feature_names": feature_names,
        "model_threshold": float(thr),
        "metrics": metrics,
        "validation_keep_choice": val_choice,
        "candidate_val": candidate_val,
        "candidate_test": candidate_test,
        "test_prob": test_prob,
        "test_mask": test_mask,
        "baseline_same_count_mask": baseline_same_count_mask,
    }


def run_research() -> Dict[str, Any]:
    ctx = sidecar._prepare_frames()
    split_dates = _pair_split_dates(ctx)
    required_dates = sorted(set(split_dates["train_base"] + split_dates["val_base"] + split_dates["test_base"]))
    options_1m = _load_recent_options_1m(required_dates)
    contract_paths_1m = _build_contract_paths(options_1m)
    exact_train_1m, train_cov_1m = _build_exact_frame("train_1m", ctx["train_base"], contract_paths_1m)
    exact_val_1m, val_cov_1m = _build_exact_frame("val_1m", ctx["val_base"], contract_paths_1m)
    exact_test_1m, test_cov_1m = _build_exact_frame("test_1m", ctx["test_base"], contract_paths_1m)

    pair_source_options = _load_pair_source_options_15m(ctx["source_table"])
    contract_paths = _build_contract_paths(pair_source_options)
    exact_train, train_cov = _build_exact_frame("train_15m_proxy", ctx["train_base"], contract_paths)
    exact_val, val_cov = _build_exact_frame("val_15m_proxy", ctx["val_base"], contract_paths)
    exact_test, test_cov = _build_exact_frame("test_15m_proxy", ctx["test_base"], contract_paths)
    if exact_train.empty or exact_val.empty or exact_test.empty:
        raise RuntimeError("15m pair-source buyer replay frame empty in at least one split.")

    baseline_bundle = sidecar._build_baseline_predictions(ctx)
    stock_features = sidecar._load_pruned_features()
    fusion = _train_fusion_sidecar(ctx, baseline_bundle, stock_features)

    feature_cols = list(ctx["baseline_feature_cols"])
    router = _fit_side_router(exact_train, exact_val, feature_cols)
    test_ready, ce_probs, pe_probs = _predict_side_router(router, exact_test)
    pred_labels = _chosen_side_labels(ce_probs, pe_probs)

    pair_row_ids = test_ready["pair_row_id"].astype(int).to_numpy()
    candidate_exact = np.asarray(fusion["candidate_test"], dtype=bool)[pair_row_ids]
    test_prob_exact = np.asarray(fusion["test_prob"], dtype=np.float64)[pair_row_ids]
    baseline_spike_score_exact = np.asarray(baseline_bundle["splits"]["test"]["spike_score"], dtype=np.float64)[pair_row_ids]

    keep_fraction = float((fusion["validation_keep_choice"] or {}).get("keep_fraction", 1.0) or 1.0)
    fusion_mask_exact = sidecar._top_fraction_mask(test_prob_exact, candidate_exact, keep_fraction)
    baseline_same_count_exact = sidecar._same_count_baseline_mask(
        fusion_mask_exact,
        baseline_spike_score_exact,
        candidate_exact,
    )

    allow_ce = ce_probs >= float((router["ce_threshold"] or {}).get("threshold") or -1e9)
    allow_pe = pe_probs >= float((router["pe_threshold"] or {}).get("threshold") or -1e9)
    chosen_allow = np.where(pred_labels == "CE", allow_ce, allow_pe)

    baseline_no_gate = _policy_summary(test_ready, pred_labels, baseline_same_count_exact, name="baseline_same_count_no_side_gate")
    fusion_no_gate = _policy_summary(test_ready, pred_labels, fusion_mask_exact, name="fusion_no_side_gate")
    baseline_side_gate = _policy_summary(
        test_ready,
        pred_labels,
        baseline_same_count_exact & chosen_allow,
        name="baseline_same_count_side_thresholds",
    )
    fusion_side_gate = _policy_summary(
        test_ready,
        pred_labels,
        fusion_mask_exact & chosen_allow,
        name="fusion_side_thresholds",
    )

    main_delta = _delta_summary(fusion_no_gate, baseline_no_gate)
    threshold_delta = _delta_summary(fusion_side_gate, baseline_side_gate)
    verdict = "no_15m_proxy_buyer_lift"
    if (
        main_delta.get("chosen_side_hit_1p5x_delta") is not None
        and float(main_delta["chosen_side_hit_1p5x_delta"]) > 0.0
        and (main_delta.get("chosen_side_hit_2p0x_delta") is None or float(main_delta["chosen_side_hit_2p0x_delta"]) >= 0.0)
    ):
        verdict = "fusion_15m_proxy_buyer_lift"

    return jsonify(
        {
            "generated_at": datetime.now().isoformat(),
            "target_symbol": TARGET_SYMBOL,
            "pair_split_dates": split_dates,
            "pair_rows": ctx["rows"],
            "pair_overlap": ctx["overlap"],
            "truth_mode": "15m_pair_source_contract_proxy",
            "pair_sidecar_reproduction": {
                "keep_fraction": keep_fraction,
                "candidate_pool_test": int(np.sum(fusion["candidate_test"])),
                "candidate_pool_test_exact": int(np.sum(candidate_exact)),
                "pair_level_delta_vs_same_count_baseline": {
                    "actual_mean_return_pct": float(
                        sidecar._selection_stats(
                            fusion["test_mask"],
                            sidecar._y_arrays(ctx["test_base"])["gain"],
                            sidecar._y_arrays(ctx["test_base"])["spike"],
                            sidecar._y_arrays(ctx["test_base"])["direction"],
                        )["actual_mean_return_pct"]
                        - sidecar._selection_stats(
                            fusion["baseline_same_count_mask"],
                            sidecar._y_arrays(ctx["test_base"])["gain"],
                            sidecar._y_arrays(ctx["test_base"])["spike"],
                            sidecar._y_arrays(ctx["test_base"])["direction"],
                        )["actual_mean_return_pct"]
                    ),
                    "actual_spike_rate": float(
                        sidecar._selection_stats(
                            fusion["test_mask"],
                            sidecar._y_arrays(ctx["test_base"])["gain"],
                            sidecar._y_arrays(ctx["test_base"])["spike"],
                            sidecar._y_arrays(ctx["test_base"])["direction"],
                        )["actual_spike_rate"]
                        - sidecar._selection_stats(
                            fusion["baseline_same_count_mask"],
                            sidecar._y_arrays(ctx["test_base"])["gain"],
                            sidecar._y_arrays(ctx["test_base"])["spike"],
                            sidecar._y_arrays(ctx["test_base"])["direction"],
                        )["actual_spike_rate"]
                    ),
                },
            },
            "one_min_exact_coverage_diagnostic": {
                "train": train_cov_1m,
                "val": val_cov_1m,
                "test": test_cov_1m,
                "note": "1m exact-contract truth from current preferred source stack did not cover the training window, so replay uses the aligned 15m pair-source contract path instead.",
            },
            "exact_truth_coverage": {
                "train": train_cov,
                "val": val_cov,
                "test": test_cov,
            },
            "router": {
                "feature_count": int(len(feature_cols)),
                "feature_cols": feature_cols,
                "ce_threshold": {k: (router["ce_threshold"] or {}).get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
                "pe_threshold": {k: (router["pe_threshold"] or {}).get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
                "rows": {
                    "train_exact": int(len(exact_train)),
                    "val_exact": int(len(exact_val)),
                    "test_exact_raw": int(len(exact_test)),
                    "test_exact_feature_ready": int(len(test_ready)),
                },
            },
            "exact_replay": {
                "baseline_same_count_no_side_gate": baseline_no_gate,
                "fusion_no_side_gate": fusion_no_gate,
                "baseline_same_count_side_thresholds": baseline_side_gate,
                "fusion_side_thresholds": fusion_side_gate,
                "delta_no_side_gate": main_delta,
                "delta_side_thresholds": threshold_delta,
                "top_fusion_examples": _top_examples(test_ready, pred_labels, test_prob_exact, fusion_mask_exact),
                "top_baseline_examples": _top_examples(test_ready, pred_labels, baseline_spike_score_exact, baseline_same_count_exact),
            },
            "verdict": verdict,
        }
    )


def render_markdown(report: Dict[str, Any]) -> str:
    exact = report["exact_replay"]
    no_gate = exact["delta_no_side_gate"]
    thresh = exact["delta_side_thresholds"]
    fusion = exact["fusion_no_side_gate"]
    baseline = exact["baseline_same_count_no_side_gate"]
    lines = [
        "# NIFTY Fusion Sidecar Exact Buyer Replay",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Target: `{report['target_symbol']}`",
        f"- Verdict: `{report['verdict']}`",
        f"- Truth mode: `{report['truth_mode']}`",
        f"- Pair overlap: `{report['pair_overlap']['date_min']}` -> `{report['pair_overlap']['date_max']}` | days `{report['pair_overlap']['days']}`",
        f"- Pair test dates: `{', '.join(report['pair_split_dates']['test_base'])}`",
        f"- Fusion keep fraction: `{report['pair_sidecar_reproduction']['keep_fraction']:.2f}`",
        "",
        "## 1m Diagnostic Coverage",
        f"- Train 1m exact: `{report['one_min_exact_coverage_diagnostic']['train']['exact_rows']}` / `{report['one_min_exact_coverage_diagnostic']['train']['raw_rows']}` "
        f"(`{report['one_min_exact_coverage_diagnostic']['train']['coverage_rate_pct']:.1f}%`)",
        f"- Val 1m exact: `{report['one_min_exact_coverage_diagnostic']['val']['exact_rows']}` / `{report['one_min_exact_coverage_diagnostic']['val']['raw_rows']}` "
        f"(`{report['one_min_exact_coverage_diagnostic']['val']['coverage_rate_pct']:.1f}%`)",
        f"- Test 1m exact: `{report['one_min_exact_coverage_diagnostic']['test']['exact_rows']}` / `{report['one_min_exact_coverage_diagnostic']['test']['raw_rows']}` "
        f"(`{report['one_min_exact_coverage_diagnostic']['test']['coverage_rate_pct']:.1f}%`)",
        "",
        "## Exact Truth Coverage",
        f"- Train exact: `{report['exact_truth_coverage']['train']['exact_rows']}` / `{report['exact_truth_coverage']['train']['raw_rows']}` "
        f"(`{report['exact_truth_coverage']['train']['coverage_rate_pct']:.1f}%`)",
        f"- Val exact: `{report['exact_truth_coverage']['val']['exact_rows']}` / `{report['exact_truth_coverage']['val']['raw_rows']}` "
        f"(`{report['exact_truth_coverage']['val']['coverage_rate_pct']:.1f}%`)",
        f"- Test exact: `{report['exact_truth_coverage']['test']['exact_rows']}` / `{report['exact_truth_coverage']['test']['raw_rows']}` "
        f"(`{report['exact_truth_coverage']['test']['coverage_rate_pct']:.1f}%`)",
        "",
        "## Main Compare: Same-Count Baseline Vs Fusion (No Side Gate)",
        f"- Baseline trades: `{baseline['trades']}` | chosen-side hit 1.5x `{_round(baseline['chosen_side_hit_1p5x'])}` | "
        f"chosen-side hit 2.0x `{_round(baseline['chosen_side_hit_2p0x'])}` | median minutes `{_round(baseline['chosen_side_median_minutes_to_1p5x'])}` | "
        f"median MAE `{_round(baseline['chosen_side_mae_before_1p5x_median_pct'])}`",
        f"- Fusion trades: `{fusion['trades']}` | chosen-side hit 1.5x `{_round(fusion['chosen_side_hit_1p5x'])}` | "
        f"chosen-side hit 2.0x `{_round(fusion['chosen_side_hit_2p0x'])}` | median minutes `{_round(fusion['chosen_side_median_minutes_to_1p5x'])}` | "
        f"median MAE `{_round(fusion['chosen_side_mae_before_1p5x_median_pct'])}`",
        f"- Delta 1.5x hit: `{_round(no_gate['chosen_side_hit_1p5x_delta'])}`",
        f"- Delta 2.0x hit: `{_round(no_gate['chosen_side_hit_2p0x_delta'])}`",
        f"- Minutes improvement: `{_round(no_gate['chosen_side_minutes_to_1p5x_improvement'])}`",
        f"- MAE improvement: `{_round(no_gate['chosen_side_mae_before_1p5x_pct_improvement'])}`",
        "",
        "## Side-Threshold Policy",
        f"- Delta 1.5x hit: `{_round(thresh['chosen_side_hit_1p5x_delta'])}`",
        f"- Delta 2.0x hit: `{_round(thresh['chosen_side_hit_2p0x_delta'])}`",
        f"- Minutes improvement: `{_round(thresh['chosen_side_minutes_to_1p5x_improvement'])}`",
        f"- MAE improvement: `{_round(thresh['chosen_side_mae_before_1p5x_pct_improvement'])}`",
        "",
        "## Router",
        f"- Feature count: `{report['router']['feature_count']}`",
        f"- CE threshold: `{_round(report['router']['ce_threshold']['threshold'])}` | val selected `{report['router']['ce_threshold']['selected']}` | "
        f"val hit `{_round(report['router']['ce_threshold']['hit_rate_1p5x'])}`",
        f"- PE threshold: `{_round(report['router']['pe_threshold']['threshold'])}` | val selected `{report['router']['pe_threshold']['selected']}` | "
        f"val hit `{_round(report['router']['pe_threshold']['hit_rate_1p5x'])}`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = _now_ts()
    report = run_research()
    out_json = LOGS_DIR / f"nifty_weighted_stock_volume_fusion_buyer_replay_{run_id}.json"
    out_md = LOGS_DIR / f"nifty_weighted_stock_volume_fusion_buyer_replay_{run_id}.md"
    latest_json = LOGS_DIR / "nifty_weighted_stock_volume_fusion_buyer_replay_latest.json"
    latest_md = LOGS_DIR / "nifty_weighted_stock_volume_fusion_buyer_replay_latest.md"
    text_json = json.dumps(report, indent=2, default=jsonify)
    text_md = render_markdown(report)
    out_json.write_text(text_json, encoding="utf-8")
    out_md.write_text(text_md, encoding="utf-8")
    latest_json.write_text(text_json, encoding="utf-8")
    latest_md.write_text(text_md, encoding="utf-8")
    print(text_json)


if __name__ == "__main__":
    main()
