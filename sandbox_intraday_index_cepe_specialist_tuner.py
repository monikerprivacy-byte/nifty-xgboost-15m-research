#!/usr/bin/env python3
"""
Research-only index CE/PE specialist side-router tuner.

What it does:
- Builds an old-data CE/PE event frame for index symbols.
- Merges selected index pair-feature overlays (trend geometry + pressure) onto those events.
- Trains separate CE and PE 1.5x specialist heads.
- Chooses disciplined side thresholds on validation only.
- Compares feature variants on holdout windows.

Evaluation only: no model deployment / overwrite.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

import sandbox_cepe_futures_include_exclude_research as cepe_fut
import sandbox_futures_ma_regime_research as futreg
import sandbox_feature_family_geometry_research as geom_research
import sandbox_ultra_hybrid_signal_capture_tuner as signal_tuner
from data_engine import DataEngine
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades
from train_ultra_hybrid_fresh import build_pair_frame, ensure_feature_cols


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEG_KEY = "INTRADAY_INDEX_15M"
JOIN_MINUTES = 1
THRESH_GRID = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
MIN_SPLIT_ROWS = 8
MIN_TRAIN_SIDE_POS = 4
MIN_VAL_SIDE_POS = 1
MIN_HEAD_TRAIN_POS = 1
MIN_HEAD_VAL_POS = 1
PAIR_VIEW_WARMUP_DAYS = 14

TREND_GEOM_WINNERS = [
    "ce_trend_geom_dist_close_ema21_pct",
    "pe_trend_geom_dist_close_ema21_pct",
    "ce_trend_geom_close_vs_mid_pct",
    "pe_trend_geom_close_vs_mid_pct",
    "ce_trend_geom_ema21_slope_1_pct",
    "pe_trend_geom_ema21_slope_1_pct",
    "ce_trend_geom_slope_accel_3_pct",
    "pe_trend_geom_slope_accel_3_pct",
]

PRESSURE_WINNERS = [
    "ce_signal_directional_pressure",
    "pe_signal_directional_pressure",
    "ce_signal_force_efficiency",
    "pe_signal_force_efficiency",
    "ce_signal_range_to_body",
    "pe_signal_range_to_body",
    "ce_signal_wick_skew",
    "pe_signal_wick_skew",
]

CEPE_OVERLAY = [
    "cepe_geom_slope_gap_1_pct",
]

FEATURE_VARIANTS: Dict[str, List[str]] = {
    "base_option_only": list(cepe_fut.OPTION_FEATURES),
    "base_plus_trend_geom": list(cepe_fut.OPTION_FEATURES + TREND_GEOM_WINNERS),
    "base_plus_pressure": list(cepe_fut.OPTION_FEATURES + PRESSURE_WINNERS),
    "base_plus_trend_pressure": list(cepe_fut.OPTION_FEATURES + TREND_GEOM_WINNERS + PRESSURE_WINNERS),
    "base_plus_trend_pressure_cepe": list(
        cepe_fut.OPTION_FEATURES + TREND_GEOM_WINNERS + PRESSURE_WINNERS + CEPE_OVERLAY
    ),
}


@dataclass
class SpecialistVariant:
    name: str
    feature_cols: List[str]


class _ConstantClassifier:
    def __init__(self, prob_one: float) -> None:
        self.prob_one = float(np.clip(prob_one, 0.0, 1.0))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = int(len(X))
        p1 = np.full(n, self.prob_one, dtype=np.float32)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1]).astype(np.float32)


_PAIR_VIEW_CACHE: Dict[Tuple[str, str, str], pd.DataFrame] = {}


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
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


def _manifest_params() -> Dict[str, Any]:
    manifest = json.loads((ROOT / "models" / "ultra_hybrid" / "ultra_hybrid_manifest.json").read_text(encoding="utf-8"))
    seg = ((manifest.get("segments") or {}).get(SEG_KEY)) or {}
    params = copy.deepcopy((seg.get("params") or {}))
    params.pop("early_stopping_rounds", None)
    params["objective"] = "binary:logistic"
    params["eval_metric"] = "logloss"
    params.setdefault("tree_method", "hist")
    params.setdefault("n_jobs", 6)
    params.setdefault("random_state", 42)
    return params


def _event_date_window(raw_event_dates: Sequence[Any]) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    event_dates = sorted(pd.Series(list(raw_event_dates or [])).dropna().tolist())
    if not event_dates:
        return None, None, None
    event_min = pd.Timestamp(event_dates[0]).normalize()
    event_max = pd.Timestamp(event_dates[-1]).normalize()
    warmup_start = event_min - pd.Timedelta(days=int(PAIR_VIEW_WARMUP_DAYS))
    return event_min, event_max, warmup_start


def _pair_feature_view(scope: str, raw_event_dates: Sequence[Any]) -> pd.DataFrame:
    event_min, event_max, warmup_start = _event_date_window(raw_event_dates)
    empty_cols = list(dict.fromkeys(["symbol", "ts"] + PRESSURE_WINNERS + TREND_GEOM_WINNERS + CEPE_OVERLAY))
    if event_min is None or event_max is None or warmup_start is None:
        return pd.DataFrame(columns=empty_cols)

    cache_key = (str(scope), str(event_min.date()), str(event_max.date()))
    cached = _PAIR_VIEW_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    options = futreg.load_options_1m().copy()
    options["symbol"] = options["symbol"].astype(str).str.upper()
    if scope == "nifty_only":
        options = options.loc[options["symbol"] == "NIFTY"].copy()
    else:
        options = options.loc[options["symbol"].isin(["NIFTY", "BANKNIFTY"])].copy()

    options = options.loc[
        (pd.to_datetime(options["date"]).dt.normalize() >= warmup_start)
        & (pd.to_datetime(options["date"]).dt.normalize() <= event_max)
    ].copy()
    if options.empty:
        out = pd.DataFrame(columns=empty_cols)
        _PAIR_VIEW_CACHE[cache_key] = out
        return out.copy()

    df_raw = pl.from_pandas(options)
    df_raw = signal_tuner._augment_signal_capture_features(df_raw, intraday_mode=True)

    de = DataEngine()
    df_feat = de.engineer_all_features(df_raw)
    if df_feat.is_empty():
        out = pd.DataFrame(columns=empty_cols)
        _PAIR_VIEW_CACHE[cache_key] = out
        return out.copy()

    base_features = list(de.get_feature_columns()) + list(signal_tuner.SIGNAL_CAPTURE_BASES)
    df_pair = build_pair_frame(
        df_feat=df_feat,
        base_features=base_features,
        time_col="ts",
        forward_bars=2,
        spike_min_return_pct=1.5,
    )
    if df_pair.is_empty():
        out = pd.DataFrame(columns=empty_cols)
        _PAIR_VIEW_CACHE[cache_key] = out
        return out.copy()

    df_pair = geom_research._augment_feature_family_geometry(df_pair, time_col="ts")
    df_pair = ensure_feature_cols(df_pair, empty_cols)
    pair_view = df_pair.select(empty_cols).to_pandas()
    pair_view["symbol"] = pair_view["symbol"].astype(str).str.upper()
    pair_view["ts"] = pd.to_datetime(pair_view["ts"])
    pair_view = pair_view.loc[
        (pair_view["ts"].dt.normalize() >= event_min)
        & (pair_view["ts"].dt.normalize() <= event_max)
    ].copy()
    pair_view = (
        pair_view.drop_duplicates(subset=["symbol", "ts"], keep="first")
        .sort_values(["symbol", "ts"])
        .reset_index(drop=True)
    )
    _PAIR_VIEW_CACHE[cache_key] = pair_view
    return pair_view.copy()


def _side_target_stats(df: pd.DataFrame) -> Dict[str, Any]:
    if df.empty:
        return {
            "rows": 0,
            "ce_positive_1p5x": 0,
            "pe_positive_1p5x": 0,
            "label_counts": {},
        }
    return jsonify(
        {
            "rows": int(len(df)),
            "ce_positive_1p5x": int(pd.to_numeric(df["y_ce_1p5x"], errors="coerce").fillna(0).sum()),
            "pe_positive_1p5x": int(pd.to_numeric(df["y_pe_1p5x"], errors="coerce").fillna(0).sum()),
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
        }
    )


def _check_side_coverage(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
    stats = {
        "train": _side_target_stats(train_df),
        "val": _side_target_stats(val_df),
        "test": _side_target_stats(test_df),
    }
    issues: List[str] = []

    for split_name, split_stats in stats.items():
        rows = int(split_stats.get("rows", 0) or 0)
        if rows < MIN_SPLIT_ROWS:
            issues.append(f"{split_name}_rows_lt_{MIN_SPLIT_ROWS}")

    train_ce = int(stats["train"]["ce_positive_1p5x"])
    train_pe = int(stats["train"]["pe_positive_1p5x"])
    val_ce = int(stats["val"]["ce_positive_1p5x"])
    val_pe = int(stats["val"]["pe_positive_1p5x"])

    if train_ce < MIN_TRAIN_SIDE_POS:
        issues.append(f"train_ce_positive_lt_{MIN_TRAIN_SIDE_POS}")
    if train_pe < MIN_TRAIN_SIDE_POS:
        issues.append(f"train_pe_positive_lt_{MIN_TRAIN_SIDE_POS}")
    if val_ce < MIN_VAL_SIDE_POS:
        issues.append(f"val_ce_positive_lt_{MIN_VAL_SIDE_POS}")
    if val_pe < MIN_VAL_SIDE_POS:
        issues.append(f"val_pe_positive_lt_{MIN_VAL_SIDE_POS}")

    return {
        "ok": len(issues) == 0,
        "issues": issues,
        "stats": stats,
        "minimums": {
            "rows_per_split": int(MIN_SPLIT_ROWS),
            "train_side_positive_1p5x": int(MIN_TRAIN_SIDE_POS),
            "val_side_positive_1p5x": int(MIN_VAL_SIDE_POS),
        },
    }


def _head_target_stats(df: pd.DataFrame, target_col: str) -> Dict[str, Any]:
    if df.empty:
        return {"rows": 0, "positives": 0, "negatives": 0, "date_min": None, "date_max": None}
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int)
    positives = int(y.sum())
    negatives = int(len(df) - positives)
    return jsonify(
        {
            "rows": int(len(df)),
            "positives": positives,
            "negatives": negatives,
            "date_min": str(pd.Series(df["date"]).min()) if "date" in df.columns else None,
            "date_max": str(pd.Series(df["date"]).max()) if "date" in df.columns else None,
        }
    )


def _select_head_split(train_pool_df: pd.DataFrame, target_col: str, head_name: str) -> Dict[str, Any]:
    train_pool = train_pool_df.copy().reset_index(drop=True)
    if train_pool.empty:
        return {
            "ok": False,
            "head": str(head_name),
            "target_col": str(target_col),
            "error": "empty_train_pool",
        }
    unique_dates = sorted(pd.Series(train_pool["date"]).drop_duplicates().tolist())
    if len(unique_dates) < 2:
        return {
            "ok": False,
            "head": str(head_name),
            "target_col": str(target_col),
            "error": "insufficient_unique_dates",
            "unique_dates": [str(x) for x in unique_dates],
        }

    candidates: List[Dict[str, Any]] = []
    for val_len in range(1, len(unique_dates)):
        val_dates = unique_dates[-val_len:]
        train_dates = unique_dates[:-val_len]
        train_df = train_pool.loc[train_pool["date"].isin(train_dates)].copy().reset_index(drop=True)
        val_df = train_pool.loc[train_pool["date"].isin(val_dates)].copy().reset_index(drop=True)
        train_stats = _head_target_stats(train_df, target_col)
        val_stats = _head_target_stats(val_df, target_col)
        issues: List[str] = []
        if int(train_stats["rows"]) < MIN_SPLIT_ROWS:
            issues.append(f"train_rows_lt_{MIN_SPLIT_ROWS}")
        if int(val_stats["rows"]) < MIN_SPLIT_ROWS:
            issues.append(f"val_rows_lt_{MIN_SPLIT_ROWS}")
        if int(train_stats["positives"]) < MIN_HEAD_TRAIN_POS:
            issues.append(f"train_positive_lt_{MIN_HEAD_TRAIN_POS}")
        if int(val_stats["positives"]) < MIN_HEAD_VAL_POS:
            issues.append(f"val_positive_lt_{MIN_HEAD_VAL_POS}")
        candidate = {
            "head": str(head_name),
            "target_col": str(target_col),
            "val_len": int(val_len),
            "train_dates": [str(x) for x in train_dates],
            "val_dates": [str(x) for x in val_dates],
            "train_stats": train_stats,
            "val_stats": val_stats,
            "issues": issues,
        }
        candidates.append(candidate)
        if not issues:
            candidate["ok"] = True
            candidate["train_df"] = train_df
            candidate["val_df"] = val_df
            return candidate

    return {
        "ok": False,
        "head": str(head_name),
        "target_col": str(target_col),
        "error": "no_valid_head_split",
        "candidates": candidates,
        "minimums": {
            "rows_per_split": int(MIN_SPLIT_ROWS),
            "train_positive": int(MIN_HEAD_TRAIN_POS),
            "val_positive": int(MIN_HEAD_VAL_POS),
        },
    }


def _build_event_frame_bundle(holdout_days: int, scope: str) -> Dict[str, Any]:
    events = cepe_fut.build_cepe_only_events().copy()
    events["symbol"] = events["symbol"].astype(str).str.upper()
    if scope == "nifty_only":
        events = events.loc[events["symbol"] == "NIFTY"].copy()
    elif scope != "all_index":
        raise RuntimeError(f"Unsupported scope: {scope}")
    raw_dates = sorted(pd.Series(events["date"]).drop_duplicates().tolist())
    for col in list(dict.fromkeys(PRESSURE_WINNERS + TREND_GEOM_WINNERS + CEPE_OVERLAY)):
        if col not in events.columns:
            events[str(col)] = np.nan
    merged = events.copy()
    merged = merged.replace([np.inf, -np.inf], np.nan).reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["date"]).dt.date
    merged["y_ce_1p5x"] = pd.to_numeric(merged["ce_hit_1p5x"], errors="coerce").fillna(0).astype(int)
    merged["y_pe_1p5x"] = pd.to_numeric(merged["pe_hit_1p5x"], errors="coerce").fillna(0).astype(int)
    merged_dates = sorted(pd.Series(merged["date"]).drop_duplicates().tolist()) if not merged.empty else []
    return {
        "frame": merged,
        "meta": {
            "raw_event_dates": [str(x) for x in raw_dates],
            "pair_feature_dates": [str(x) for x in raw_dates],
            "merged_dates": [str(x) for x in merged_dates],
            "raw_event_date_max": str(raw_dates[-1]) if raw_dates else None,
            "pair_feature_date_max": str(raw_dates[-1]) if raw_dates else None,
            "merged_date_max": str(merged_dates[-1]) if merged_dates else None,
        },
    }


def _build_event_frame(holdout_days: int, scope: str) -> pd.DataFrame:
    return _build_event_frame_bundle(holdout_days=holdout_days, scope=scope)["frame"]


def _check_event_frame_tail_coverage(bundle: Dict[str, Any], holdout_days: int) -> Dict[str, Any]:
    meta = dict(bundle.get("meta") or {})
    raw_dates = [str(x) for x in (meta.get("raw_event_dates") or [])]
    merged_dates = [str(x) for x in (meta.get("merged_dates") or [])]
    expected_holdout_dates = raw_dates[-int(holdout_days):] if raw_dates else []
    missing_holdout_dates = [str(x) for x in expected_holdout_dates if str(x) not in set(merged_dates)]
    return {
        "ok": len(missing_holdout_dates) == 0,
        "expected_holdout_dates": expected_holdout_dates,
        "missing_holdout_dates": missing_holdout_dates,
        "raw_event_date_max": meta.get("raw_event_date_max"),
        "pair_feature_date_max": meta.get("pair_feature_date_max"),
        "merged_date_max": meta.get("merged_date_max"),
    }


def _split_frame(frame: pd.DataFrame, holdout_days: int) -> Dict[str, Any]:
    unique_dates = sorted(pd.Series(frame["date"]).drop_duplicates().tolist())
    if len(unique_dates) < max(holdout_days + 2, 8):
        raise RuntimeError(f"insufficient unique dates for holdout={holdout_days}; found={len(unique_dates)}")
    holdout_dates = unique_dates[-holdout_days:]
    holdout_start = holdout_dates[0]
    train_pool = frame.loc[frame["date"] < holdout_start].copy().reset_index(drop=True)
    test_df = frame.loc[frame["date"].isin(holdout_dates)].copy().reset_index(drop=True)
    train_dates = sorted(pd.Series(train_pool["date"]).drop_duplicates().tolist())
    if len(train_dates) < 2:
        raise RuntimeError(f"too few train dates for holdout={holdout_days}")
    if train_pool.empty or test_df.empty:
        raise RuntimeError(f"invalid split for holdout={holdout_days}")
    return {
        "train_pool_df": train_pool,
        "test_df": test_df,
        "holdout_dates": [str(x) for x in holdout_dates],
    }


def _feature_ready_subframe(df: pd.DataFrame, feature_cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        if col not in out.columns:
            out[str(col)] = np.nan
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.dropna(subset=list(feature_cols)).reset_index(drop=True)
    return out


def _make_model(y: np.ndarray) -> Any:
    y = np.asarray(y, dtype=np.int32)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0:
        return _ConstantClassifier(0.0)
    if neg == 0:
        return _ConstantClassifier(1.0)
    params = _manifest_params()
    params["scale_pos_weight"] = float(neg / max(1, pos))
    return xgb.XGBClassifier(**params)


def _fit_head(train_df: pd.DataFrame, val_df: pd.DataFrame, feature_cols: Sequence[str], target_col: str) -> Any:
    x_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_train = train_df[target_col].to_numpy(dtype=np.int32)
    x_val = val_df[list(feature_cols)].to_numpy(dtype=np.float32)
    y_val = val_df[target_col].to_numpy(dtype=np.int32)
    model = _make_model(y_train)
    if isinstance(model, _ConstantClassifier):
        return model
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    return model


def _predict_prob(model: Any, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    x = df[list(feature_cols)].to_numpy(dtype=np.float32)
    return np.asarray(model.predict_proba(x)[:, 1], dtype=np.float32)


def _pick_threshold(probs: np.ndarray, truth: np.ndarray, min_selected: int) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    p = np.asarray(probs, dtype=np.float32)
    y = np.asarray(truth, dtype=np.int32)
    for thr in THRESH_GRID.tolist():
        mask = p >= float(thr)
        selected = int(np.sum(mask))
        hits_15 = int(np.sum(y[mask] == 1)) if selected else 0
        rows.append(
            {
                "threshold": float(thr),
                "selected": selected,
                "hit_rate_1p5x": (hits_15 / selected) if selected else None,
            }
        )
    valid = [row for row in rows if int(row["selected"]) >= int(min_selected)]
    if not valid:
        valid = [row for row in rows if int(row["selected"]) > 0]
    if not valid:
        return {"threshold": None, "selected": 0, "hit_rate_1p5x": None, "sweep": rows}
    best = max(
        valid,
        key=lambda row: (
            float(row.get("hit_rate_1p5x") or -1.0),
            int(row.get("selected", 0)),
            float(row.get("threshold", 0.0)),
        ),
    )
    out = dict(best)
    out["sweep"] = rows
    return out


def _weighted_selected_hit(summary: Dict[str, Any], tag: str) -> Optional[float]:
    per_side = (summary or {}).get("per_side") or {}
    numer = 0.0
    denom = 0
    for side in ("CE", "PE"):
        block = per_side.get(side) or {}
        selected = int(block.get("selected", 0) or 0)
        rate = block.get(f"hit_rate_{tag}")
        if selected <= 0 or rate is None:
            continue
        numer += float(rate) * selected
        denom += selected
    if denom <= 0:
        return None
    return float(numer / float(denom))


def _summarize_router(df: pd.DataFrame, ce_probs: np.ndarray, pe_probs: np.ndarray, ce_thr: Optional[float], pe_thr: Optional[float]) -> Dict[str, Any]:
    pred = np.where(np.asarray(ce_probs) >= np.asarray(pe_probs), "CE", "PE")
    if ce_thr is None and pe_thr is None:
        allow = np.ones(len(pred), dtype=bool)
    else:
        allow_ce = np.zeros(len(pred), dtype=bool) if ce_thr is None else (np.asarray(ce_probs) >= float(ce_thr))
        allow_pe = np.zeros(len(pred), dtype=bool) if pe_thr is None else (np.asarray(pe_probs) >= float(pe_thr))
        allow = np.where(pred == "CE", allow_ce, allow_pe)
    sub = df.loc[allow].copy().reset_index(drop=True)
    labels = pred[allow].tolist()
    if sub.empty:
        return {
            "trades": 0,
            "summary": {"samples": 0, "selected_counts": {}, "per_side": {}},
            "chosen_side_hit_1p5x": None,
            "chosen_side_hit_2p0x": None,
        }
    summary = summarize_predicted_side_trades(sub, labels, tags=("1p5x", "2p0x"), minutes_tag="1p5x")
    return jsonify(
        {
            "trades": int(len(sub)),
            "summary": summary,
            "chosen_side_hit_1p5x": _weighted_selected_hit(summary, "1p5x"),
            "chosen_side_hit_2p0x": _weighted_selected_hit(summary, "2p0x"),
        }
    )


def _train_variant(split: Dict[str, Any], variant: SpecialistVariant) -> Dict[str, Any]:
    train_pool_df = _feature_ready_subframe(split["train_pool_df"], variant.feature_cols)
    test_df = _feature_ready_subframe(split["test_df"], variant.feature_cols)
    if train_pool_df.empty or test_df.empty:
        return {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {"train_pool": int(len(train_pool_df)), "test": int(len(test_df))},
            "error": "empty_feature_ready_split",
        }

    ce_head = _select_head_split(train_pool_df, target_col="y_ce_1p5x", head_name="CE")
    pe_head = _select_head_split(train_pool_df, target_col="y_pe_1p5x", head_name="PE")
    head_coverage = {
        "train_pool": _side_target_stats(train_pool_df),
        "test": _side_target_stats(test_df),
        "ce_head": jsonify({k: v for k, v in ce_head.items() if k not in ("train_df", "val_df")}),
        "pe_head": jsonify({k: v for k, v in pe_head.items() if k not in ("train_df", "val_df")}),
    }
    if not bool(ce_head.get("ok")) or not bool(pe_head.get("ok")):
        return {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {"train_pool": int(len(train_pool_df)), "test": int(len(test_df))},
            "coverage_guard": head_coverage,
            "error": "insufficient_head_split_coverage",
        }

    ce_train_df = ce_head["train_df"]
    ce_val_df = ce_head["val_df"]
    pe_train_df = pe_head["train_df"]
    pe_val_df = pe_head["val_df"]

    ce_model = _fit_head(ce_train_df, ce_val_df, variant.feature_cols, "y_ce_1p5x")
    pe_model = _fit_head(pe_train_df, pe_val_df, variant.feature_cols, "y_pe_1p5x")

    ce_val_probs = _predict_prob(ce_model, ce_val_df, variant.feature_cols)
    pe_val_probs = _predict_prob(pe_model, pe_val_df, variant.feature_cols)
    ce_test_probs = _predict_prob(ce_model, test_df, variant.feature_cols)
    pe_test_probs = _predict_prob(pe_model, test_df, variant.feature_cols)

    ce_thr = _pick_threshold(
        ce_val_probs,
        ce_val_df["y_ce_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(ce_val_df) * 0.08)),
    )
    pe_thr = _pick_threshold(
        pe_val_probs,
        pe_val_df["y_pe_1p5x"].to_numpy(dtype=np.int32),
        min_selected=max(1, int(len(pe_val_df) * 0.08)),
    )

    no_gate = _summarize_router(test_df, ce_test_probs, pe_test_probs, None, None)
    side_gate = _summarize_router(test_df, ce_test_probs, pe_test_probs, ce_thr.get("threshold"), pe_thr.get("threshold"))

    return jsonify(
        {
            "feature_count": int(len(variant.feature_cols)),
            "rows": {
                "train_pool": int(len(train_pool_df)),
                "ce_train": int(len(ce_train_df)),
                "ce_val": int(len(ce_val_df)),
                "pe_train": int(len(pe_train_df)),
                "pe_val": int(len(pe_val_df)),
                "test": int(len(test_df)),
            },
            "coverage_guard": head_coverage,
            "ce_threshold": {k: ce_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "pe_threshold": {k: pe_thr.get(k) for k in ("threshold", "selected", "hit_rate_1p5x")},
            "router_no_gate": no_gate,
            "router_side_thresholds": side_gate,
        }
    )


def _variant_objective(payload: Dict[str, Any]) -> Tuple[float, float, int]:
    gated = payload.get("router_side_thresholds") or {}
    h15 = gated.get("chosen_side_hit_1p5x")
    h20 = gated.get("chosen_side_hit_2p0x")
    return (
        -1.0 if h15 is None else float(h15),
        -1.0 if h20 is None else float(h20),
        int(gated.get("trades") or 0),
    )


def _coverage_digest(frame: pd.DataFrame) -> Dict[str, Any]:
    return jsonify(
        {
            "rows": int(len(frame)),
            "date_min": str(frame["date"].min()) if not frame.empty else None,
            "date_max": str(frame["date"].max()) if not frame.empty else None,
            "symbols": sorted(pd.Series(frame["symbol"]).drop_duplicates().astype(str).tolist()),
            "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()} if not frame.empty else {},
            "ce_hit_1p5x": roundish(pd.to_numeric(frame["ce_hit_1p5x"], errors="coerce").mean()),
            "pe_hit_1p5x": roundish(pd.to_numeric(frame["pe_hit_1p5x"], errors="coerce").mean()),
        }
    )


def _run_holdout(holdout_days: int, scope: str) -> Dict[str, Any]:
    bundle = _build_event_frame_bundle(holdout_days=holdout_days, scope=scope)
    tail_guard = _check_event_frame_tail_coverage(bundle, holdout_days=holdout_days)
    if not bool(tail_guard["ok"]):
        raise RuntimeError(
            "stale_pair_feature_tail:"
            f" expected_holdout_dates={tail_guard['expected_holdout_dates']}"
            f" missing_holdout_dates={tail_guard['missing_holdout_dates']}"
            f" raw_event_date_max={tail_guard['raw_event_date_max']}"
            f" pair_feature_date_max={tail_guard['pair_feature_date_max']}"
            f" merged_date_max={tail_guard['merged_date_max']}"
        )
    frame = bundle["frame"]
    split = _split_frame(frame, holdout_days=holdout_days)
    variants_out: Dict[str, Any] = {}
    best_name = ""
    best_key = (-1.0, -1.0, -1)
    for name, feature_cols in FEATURE_VARIANTS.items():
        payload = _train_variant(split, SpecialistVariant(name=name, feature_cols=list(feature_cols)))
        variants_out[name] = payload
        if payload.get("error"):
            continue
        key = _variant_objective(payload)
        if key > best_key:
            best_key = key
            best_name = name
    return jsonify(
        {
            "holdout_days": int(holdout_days),
            "holdout_dates": list(split["holdout_dates"]),
            "coverage": _coverage_digest(frame),
            "variants": variants_out,
            "best_variant": best_name,
            "best_objective": {
                "chosen_side_hit_1p5x": _round(best_key[0]),
                "chosen_side_hit_2p0x": _round(best_key[1]),
                "trades": int(best_key[2]),
            },
        }
    )


def run_research(holdout_days_list: Sequence[int], scope: str) -> Dict[str, Any]:
    windows: List[Dict[str, Any]] = []
    skipped_holdouts: List[Dict[str, Any]] = []
    for holdout in holdout_days_list:
        try:
            windows.append(_run_holdout(holdout_days=int(holdout), scope=scope))
        except Exception as exc:
            skipped_holdouts.append({"holdout_days": int(holdout), "error": str(exc)})

    agg: Dict[str, Any] = {}
    for name in FEATURE_VARIANTS:
        hits15: List[float] = []
        hits20: List[float] = []
        trades: List[int] = []
        wins = 0
        for win in windows:
            payload = ((win.get("variants") or {}).get(name)) or {}
            gated = payload.get("router_side_thresholds") or {}
            h15 = gated.get("chosen_side_hit_1p5x")
            h20 = gated.get("chosen_side_hit_2p0x")
            tr = int(gated.get("trades") or 0)
            if h15 is not None:
                hits15.append(float(h15))
            if h20 is not None:
                hits20.append(float(h20))
            trades.append(tr)
            if str(win.get("best_variant") or "") == name:
                wins += 1
        agg[name] = {
            "wins": int(wins),
            "mean_chosen_side_hit_1p5x": _round(np.mean(np.asarray(hits15, dtype=np.float64)) if hits15 else None),
            "mean_chosen_side_hit_2p0x": _round(np.mean(np.asarray(hits20, dtype=np.float64)) if hits20 else None),
            "mean_trades": _round(np.mean(np.asarray(trades, dtype=np.float64)) if trades else None),
        }
    return jsonify(
        {
            "generated_at": now_iso(),
            "mode": "evaluation_only_no_deploy",
            "goal": "index_cepe_specialist_side_router_challenger",
            "scope": str(scope),
            "join_rule": "event-centered selected CE/PE contract overlay",
            "holdout_days_list": [int(x) for x in holdout_days_list],
            "completed_holdout_days": [int(win.get("holdout_days") or 0) for win in windows],
            "skipped_holdouts": skipped_holdouts,
            "variants": list(FEATURE_VARIANTS.keys()),
            "windows": windows,
            "aggregate_summary": agg,
        }
    )


def _markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Index CEPE Specialist Tuner")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Scope: `{report.get('scope')}`")
    lines.append(f"- Join rule: `{report.get('join_rule')}`")
    lines.append(f"- Requested holdouts: `{', '.join(str(x) for x in (report.get('holdout_days_list') or []))}`")
    lines.append(f"- Completed holdouts: `{', '.join(str(x) for x in (report.get('completed_holdout_days') or []))}`")
    lines.append("")
    skipped = report.get("skipped_holdouts") or []
    if skipped:
        lines.append("## Skipped Holdouts")
        for item in skipped:
            lines.append(f"- holdout `{item.get('holdout_days')}` skipped: `{item.get('error')}`")
        lines.append("")
    lines.append("## Aggregate")
    for name, block in (report.get("aggregate_summary") or {}).items():
        lines.append(
            f"- `{name}`: wins=`{block.get('wins')}` "
            f"mean_1.5x=`{block.get('mean_chosen_side_hit_1p5x')}` "
            f"mean_2.0x=`{block.get('mean_chosen_side_hit_2p0x')}` "
            f"mean_trades=`{block.get('mean_trades')}`"
        )
    lines.append("")
    lines.append("## Windows")
    for win in report.get("windows") or []:
        lines.append(
            f"- holdout `{win.get('holdout_days')}` dates `{', '.join(win.get('holdout_dates') or [])}` "
            f"best `{win.get('best_variant')}` objective `{win.get('best_objective')}` coverage `{win.get('coverage')}`"
        )
        for name, payload in (win.get("variants") or {}).items():
            if payload.get("error"):
                lines.append(
                    f"  - `{name}`: error=`{payload.get('error')}` "
                    f"rows=`{payload.get('rows')}` "
                    f"coverage_guard=`{payload.get('coverage_guard')}`"
                )
                continue
            gated = payload.get("router_side_thresholds") or {}
            lines.append(
                f"  - `{name}`: trades=`{gated.get('trades')}` "
                f"1.5x=`{gated.get('chosen_side_hit_1p5x')}` "
                f"2.0x=`{gated.get('chosen_side_hit_2p0x')}` "
                f"CEthr=`{(payload.get('ce_threshold') or {}).get('threshold')}` "
                f"PEthr=`{(payload.get('pe_threshold') or {}).get('threshold')}`"
            )
        lines.append("")
    lines.append("## Note")
    lines.append("- This runner is stage-1 only: CE/PE specialist side-router on old data.")
    lines.append("- It does not deploy, overwrite, or touch the live runtime.")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run index CE/PE specialist side-router tuner.")
    parser.add_argument("--holdout-days-list", type=str, default="2,5,10,20")
    parser.add_argument("--scope", type=str, default="all_index", choices=["all_index", "nifty_only"])
    args = parser.parse_args()
    holdouts = [int(x.strip()) for x in str(args.holdout_days_list).split(",") if x.strip()]
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = run_research(holdout_days_list=holdouts, scope=str(args.scope))
    ts = now_ts()
    out_json = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_tuner_{ts}.json"
    out_md = LOGS_DIR / f"sandbox_intraday_index_cepe_specialist_tuner_{ts}.md"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_md.write_text(_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
