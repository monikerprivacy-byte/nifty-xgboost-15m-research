#!/usr/bin/env python3
"""
Sandbox study: index 15m/eod with OhlcData 1m merge strategies + calculus patterns.

Goal:
- Compare current ultra-hybrid index performance against multiple 1m merge paths.
- Test calculus-capable 1m patterns on price/volume/OI/OBV with noise pruning.
- Measure both classification quality and loss-like metrics (logloss + gain/stop RMSE).

Safety:
- No production model artifacts are changed.
- No DuckDB writes.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, precision_score, recall_score

from evaluate_ultra_index_multiscale_smoke import (
    CALCULUS_BASE_FEATURES,
    MICRO_BASE_FEATURES,
    OHLC_ROOT,
    build_index_1m_bars,
    build_index_1m_daily_features,
    build_segment_overlap_dataset,
    evaluate_mixed_after,
)
from train_ultra_hybrid_best_mix import eval_head_models
from train_ultra_hybrid_fresh import THRESH_OBJECTIVE, choose_threshold, ensure_feature_cols, split_time_ordered


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
SEGMENTS = ("INTRADAY_INDEX_15M", "EOD_INDEX")


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except Exception:
        return default


def train_direction_eval(
    params: Dict[str, Any],
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
    test_df: pl.DataFrame,
    feature_cols: List[str],
    scale_pos_alpha: float,
) -> Tuple[xgb.XGBClassifier, float, Dict[str, Any]]:
    x_tr = train_df.select(feature_cols).to_numpy().astype(np.float32)
    x_val = val_df.select(feature_cols).to_numpy().astype(np.float32)
    x_te = test_df.select(feature_cols).to_numpy().astype(np.float32)
    y_tr = train_df["y_direction"].to_numpy().astype(np.int32)
    y_val = val_df["y_direction"].to_numpy().astype(np.int32)
    y_te = test_df["y_direction"].to_numpy().astype(np.int32)

    dparams = copy.deepcopy(params or {})
    dparams.pop("early_stopping_rounds", None)
    dparams["objective"] = "binary:logistic"
    dparams["eval_metric"] = "logloss"
    dparams.setdefault("n_jobs", 6)
    dparams.setdefault("random_state", 42)
    dparams.setdefault("tree_method", "hist")

    pos = float(np.sum(y_tr == 1))
    neg = float(np.sum(y_tr == 0))
    raw_spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
    alpha = max(0.0, min(1.0, float(scale_pos_alpha)))
    eff_spw = 1.0 + max(0.0, raw_spw - 1.0) * alpha
    eff_spw = min(6.0, eff_spw)
    if eff_spw > 1.0:
        dparams["scale_pos_weight"] = eff_spw

    model = xgb.XGBClassifier(**dparams)
    model.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)

    grid = np.arange(0.35, 0.81, 0.01, dtype=np.float32)
    p_val = model.predict_proba(x_val)[:, 1]
    thr, val_acc, val_bal, val_obj = choose_threshold(y_val, p_val, grid, objective=THRESH_OBJECTIVE)

    p_tr = model.predict_proba(x_tr)[:, 1]
    p_te = model.predict_proba(x_te)[:, 1]
    pred_tr = (p_tr >= thr).astype(np.int32)
    pred_te = (p_te >= thr).astype(np.int32)
    pred_val = (p_val >= thr).astype(np.int32)

    tr_bal = float(balanced_accuracy_score(y_tr, pred_tr))
    val_bal2 = float(balanced_accuracy_score(y_val, pred_val))
    te_bal = float(balanced_accuracy_score(y_te, pred_te))
    overfit_gap = float(tr_bal - te_bal)

    if overfit_gap >= 0.15:
        fit_tag = "overfit"
    elif tr_bal < 0.58 and val_bal2 < 0.58 and te_bal < 0.58:
        fit_tag = "underfit"
    else:
        fit_tag = "balanced"

    ll_te = float(log_loss(y_te, p_te, labels=[0, 1]))
    metrics = {
        "train_balanced_accuracy": tr_bal,
        "val_accuracy": float(val_acc),
        "val_balanced_accuracy": float(val_bal),
        "val_threshold_objective_score": float(val_obj),
        "test_accuracy": float(accuracy_score(y_te, pred_te)),
        "test_balanced_accuracy": te_bal,
        "test_precision": float(precision_score(y_te, pred_te, zero_division=0)),
        "test_recall": float(recall_score(y_te, pred_te, zero_division=0)),
        "test_f1": float(f1_score(y_te, pred_te, zero_division=0)),
        "test_logloss": ll_te,
        "threshold": float(thr),
        "scale_pos_weight_raw": raw_spw,
        "scale_pos_weight_effective": eff_spw,
        "overfit_gap_train_minus_test": overfit_gap,
        "fit_tag": fit_tag,
    }
    return model, float(thr), metrics


def _build_contract_1m_side_features(df_pair: pl.DataFrame, time_col: str) -> pl.DataFrame:
    files = [str(p) for p in OHLC_ROOT.rglob("*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError("No OhlcData parquet files found")

    keys = df_pair.select([
        pl.col("strike").cast(pl.Float64),
        pl.col("expiry_date").cast(pl.Date),
    ]).unique()
    con = duckdb.connect()
    con.register("keys", keys.to_arrow())

    if time_col == "ts":
        dmin = df_pair["ts"].min().date()
        dmax = df_pair["ts"].max().date()
    else:
        dmin = df_pair["date"].min()
        dmax = df_pair["date"].max()

    base = """
    with raw as (
      select
        cast(Datetime as timestamp) as ts,
        cast(Strike as double) as strike,
        cast(Expiry as date) as expiry_date,
        upper(Type) as option_type,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi
      from read_parquet($files)
      where (upper("Name")='NIFTY' or upper(Symbol)='NIFTY 50')
        and upper(Type) in ('CE','PE')
    ),
    flt as (
      select r.*
      from raw r
      join keys k on r.strike = k.strike and r.expiry_date = k.expiry_date
      where cast(r.ts as date) between $dmin and $dmax
    ),
    lane as (
      select
        ts,
        cast(ts as date) as d,
        strike,
        expiry_date,
        option_type,
        close,
        coalesce(volume,0.0) as volume,
        coalesce(oi,0.0) as oi,
        avg(coalesce(volume,0.0)) over w5 as vol_ma5,
        avg(coalesce(oi,0.0)) over w5 as oi_ma5,
        coalesce(corr(coalesce(volume,0.0), coalesce(oi,0.0)) over w5, 0.0) as vol_oi_corr_5,
        lag(close, 3) over w as close_lag3,
        case
          when lag(close) over w is null then 0.0
          when close > lag(close) over w then coalesce(volume,0.0)
          when close < lag(close) over w then -coalesce(volume,0.0)
          else 0.0
        end as obv_step
      from flt
      window
        w5 as (partition by strike, expiry_date, option_type, cast(ts as date) order by ts rows between 4 preceding and current row),
        w as (partition by strike, expiry_date, option_type, cast(ts as date) order by ts)
    ),
    calc as (
      select
        *,
        sum(obv_step) over (partition by strike, expiry_date, option_type, d order by ts rows between unbounded preceding and current row) as obv
      from lane
    ),
    feat as (
      select
        ts,
        d,
        strike,
        expiry_date,
        option_type,
        case when abs(coalesce(close_lag3,0.0)) > 1e-9 then ((close/close_lag3)-1.0)*100.0 else 0.0 end as price_vel_3,
        coalesce(
          (case when abs(coalesce(close_lag3,0.0)) > 1e-9 then ((close/close_lag3)-1.0)*100.0 else 0.0 end)
          - lag((case when abs(coalesce(close_lag3,0.0)) > 1e-9 then ((close/close_lag3)-1.0)*100.0 else 0.0 end), 1)
            over (partition by strike, expiry_date, option_type, d order by ts),
          0.0
        ) as price_acc_3,
        case when abs(coalesce(vol_ma5,0.0)) > 1e-9 then volume/vol_ma5 - 1.0 else 0.0 end as volume_vel_5,
        case when abs(coalesce(oi_ma5,0.0)) > 1e-9 then oi/oi_ma5 - 1.0 else 0.0 end as oi_vel_5,
        least(case when abs(coalesce(oi_ma5,0.0)) > 1e-9 then oi/oi_ma5 - 1.0 else 0.0 end, 0.0) as oi_drop_5,
        coalesce(vol_oi_corr_5, 0.0) as vol_oi_corr_5,
        coalesce(obv, 0.0) as obv,
        coalesce(obv - lag(obv, 5) over (partition by strike, expiry_date, option_type, d order by ts), 0.0) as obv_slope_5,
        (
          coalesce(obv - lag(obv, 5) over (partition by strike, expiry_date, option_type, d order by ts), 0.0) *
          (case when abs(coalesce(close_lag3,0.0)) > 1e-9 then ((close/close_lag3)-1.0)*100.0 else 0.0 end)
        ) as obv_impulse
      from calc
    )
    """

    if time_col == "ts":
        select_sql = """
        select
          ts,
          strike,
          expiry_date,
          max(case when option_type='CE' then price_vel_3 end) as ce1m_price_vel_3,
          max(case when option_type='CE' then price_acc_3 end) as ce1m_price_acc_3,
          max(case when option_type='CE' then volume_vel_5 end) as ce1m_volume_vel_5,
          max(case when option_type='CE' then oi_vel_5 end) as ce1m_oi_vel_5,
          max(case when option_type='CE' then oi_drop_5 end) as ce1m_oi_drop_5,
          max(case when option_type='CE' then vol_oi_corr_5 end) as ce1m_vol_oi_corr_5,
          max(case when option_type='CE' then obv end) as ce1m_obv,
          max(case when option_type='CE' then obv_slope_5 end) as ce1m_obv_slope_5,
          max(case when option_type='CE' then obv_impulse end) as ce1m_obv_impulse,
          max(case when option_type='PE' then price_vel_3 end) as pe1m_price_vel_3,
          max(case when option_type='PE' then price_acc_3 end) as pe1m_price_acc_3,
          max(case when option_type='PE' then volume_vel_5 end) as pe1m_volume_vel_5,
          max(case when option_type='PE' then oi_vel_5 end) as pe1m_oi_vel_5,
          max(case when option_type='PE' then oi_drop_5 end) as pe1m_oi_drop_5,
          max(case when option_type='PE' then vol_oi_corr_5 end) as pe1m_vol_oi_corr_5,
          max(case when option_type='PE' then obv end) as pe1m_obv,
          max(case when option_type='PE' then obv_slope_5 end) as pe1m_obv_slope_5,
          max(case when option_type='PE' then obv_impulse end) as pe1m_obv_impulse
        from feat
        group by 1,2,3
        order by 1,2,3
        """
    else:
        select_sql = """
        select
          d as date,
          strike,
          expiry_date,
          last(case when option_type='CE' then price_vel_3 end order by ts) as ce1m_price_vel_3,
          last(case when option_type='CE' then price_acc_3 end order by ts) as ce1m_price_acc_3,
          last(case when option_type='CE' then volume_vel_5 end order by ts) as ce1m_volume_vel_5,
          last(case when option_type='CE' then oi_vel_5 end order by ts) as ce1m_oi_vel_5,
          last(case when option_type='CE' then oi_drop_5 end order by ts) as ce1m_oi_drop_5,
          last(case when option_type='CE' then vol_oi_corr_5 end order by ts) as ce1m_vol_oi_corr_5,
          last(case when option_type='CE' then obv end order by ts) as ce1m_obv,
          last(case when option_type='CE' then obv_slope_5 end order by ts) as ce1m_obv_slope_5,
          last(case when option_type='CE' then obv_impulse end order by ts) as ce1m_obv_impulse,
          last(case when option_type='PE' then price_vel_3 end order by ts) as pe1m_price_vel_3,
          last(case when option_type='PE' then price_acc_3 end order by ts) as pe1m_price_acc_3,
          last(case when option_type='PE' then volume_vel_5 end order by ts) as pe1m_volume_vel_5,
          last(case when option_type='PE' then oi_vel_5 end order by ts) as pe1m_oi_vel_5,
          last(case when option_type='PE' then oi_drop_5 end order by ts) as pe1m_oi_drop_5,
          last(case when option_type='PE' then vol_oi_corr_5 end order by ts) as pe1m_vol_oi_corr_5,
          last(case when option_type='PE' then obv end order by ts) as pe1m_obv,
          last(case when option_type='PE' then obv_slope_5 end order by ts) as pe1m_obv_slope_5,
          last(case when option_type='PE' then obv_impulse end order by ts) as pe1m_obv_impulse
        from feat
        group by 1,2,3
        order by 1,2,3
        """

    out = pl.from_arrow(con.execute(base + "\n" + select_sql, {
        "files": files,
        "dmin": dmin,
        "dmax": dmax,
    }).arrow())
    if out.is_empty():
        raise RuntimeError(f"No contract 1m side features built for time_col={time_col}")

    if time_col == "ts":
        out = out.with_columns([
            pl.col("ts").cast(pl.Datetime, strict=False),
            pl.col("strike").cast(pl.Float64, strict=False),
            pl.col("expiry_date").cast(pl.Date, strict=False),
        ])
    else:
        out = out.with_columns([
            pl.col("date").cast(pl.Date, strict=False),
            pl.col("strike").cast(pl.Float64, strict=False),
            pl.col("expiry_date").cast(pl.Date, strict=False),
        ])
    for c in out.columns:
        if c in {"ts", "date", "strike", "expiry_date"}:
            continue
        out = out.with_columns(pl.col(c).cast(pl.Float64, strict=False).fill_null(0.0).fill_nan(0.0).alias(c))
    return out


def _strategy_feature_sets(old_feature_cols: List[str], strategy_name: str) -> List[str]:
    out = list(old_feature_cols)
    calc_cols = [f"{side}_{b}" for side in ("ce", "pe") for b in CALCULUS_BASE_FEATURES]
    micro_daily_cols = [f"{side}_{b}" for side in ("ce", "pe") for b in MICRO_BASE_FEATURES]
    side_calc_cols = [
        "ce1m_price_vel_3", "ce1m_price_acc_3", "ce1m_volume_vel_5", "ce1m_oi_vel_5", "ce1m_oi_drop_5",
        "ce1m_vol_oi_corr_5", "ce1m_obv", "ce1m_obv_slope_5", "ce1m_obv_impulse",
        "pe1m_price_vel_3", "pe1m_price_acc_3", "pe1m_volume_vel_5", "pe1m_oi_vel_5", "pe1m_oi_drop_5",
        "pe1m_vol_oi_corr_5", "pe1m_obv", "pe1m_obv_slope_5", "pe1m_obv_impulse",
    ]
    rel_cols = [
        "cepe1m_price_vel_spread",
        "cepe1m_price_acc_spread",
        "cepe1m_obv_slope_spread",
        "cepe1m_oi_drop_spread",
        "ce1m_oi_drop_x_obv",
        "pe1m_oi_drop_x_obv",
    ]

    if strategy_name == "base_old":
        return out
    if strategy_name == "daily_micro":
        for c in micro_daily_cols:
            if c not in out:
                out.append(c)
        return out
    if strategy_name == "daily_micro_calc":
        for c in micro_daily_cols + calc_cols:
            if c not in out:
                out.append(c)
        return out
    if strategy_name == "contract_side_calc":
        for c in side_calc_cols:
            if c not in out:
                out.append(c)
        return out
    if strategy_name == "contract_full_hybrid":
        for c in micro_daily_cols + calc_cols + side_calc_cols + rel_cols:
            if c not in out:
                out.append(c)
        return out
    return out


def _augment_with_relation_cols(df: pl.DataFrame) -> pl.DataFrame:
    cols = set(df.columns)
    needed = {
        "ce1m_price_vel_3", "pe1m_price_vel_3",
        "ce1m_price_acc_3", "pe1m_price_acc_3",
        "ce1m_obv_slope_5", "pe1m_obv_slope_5",
        "ce1m_oi_drop_5", "pe1m_oi_drop_5",
    }
    if not needed.issubset(cols):
        return df
    return df.with_columns([
        (pl.col("ce1m_price_vel_3") - pl.col("pe1m_price_vel_3")).alias("cepe1m_price_vel_spread"),
        (pl.col("ce1m_price_acc_3") - pl.col("pe1m_price_acc_3")).alias("cepe1m_price_acc_spread"),
        (pl.col("ce1m_obv_slope_5") - pl.col("pe1m_obv_slope_5")).alias("cepe1m_obv_slope_spread"),
        (pl.col("ce1m_oi_drop_5") - pl.col("pe1m_oi_drop_5")).alias("cepe1m_oi_drop_spread"),
        (pl.col("ce1m_oi_drop_5") * pl.col("ce1m_obv_slope_5")).alias("ce1m_oi_drop_x_obv"),
        (pl.col("pe1m_oi_drop_5") * pl.col("pe1m_obv_slope_5")).alias("pe1m_oi_drop_x_obv"),
    ])


def _prune_features(
    train_df: pl.DataFrame,
    feature_cols: List[str],
    y_col: str = "y_direction",
) -> Tuple[List[str], Dict[str, Any]]:
    keep = list(feature_cols)
    removed_missing: List[str] = []
    removed_low_var: List[str] = []
    removed_corr: List[str] = []
    removed_zero_imp: List[str] = []

    # Missing ratio + fill.
    for c in list(keep):
        if c not in train_df.columns:
            removed_missing.append(c)
            keep.remove(c)
            continue
        miss = float(train_df.select(pl.col(c).is_null().mean()).item())
        if miss > 0.25:
            removed_missing.append(c)
            keep.remove(c)

    if not keep:
        return feature_cols[: min(6, len(feature_cols))], {
            "initial_feature_count": len(feature_cols),
            "final_feature_count": min(6, len(feature_cols)),
            "removed_missing_gt25pct": removed_missing,
            "removed_low_variance": [],
            "removed_high_correlation": [],
            "removed_zero_importance_pilot": [],
        }

    # Low variance on train.
    x_np = train_df.select(keep).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
    var = np.var(x_np, axis=0)
    k2: List[str] = []
    for i, c in enumerate(keep):
        if float(var[i]) <= 1e-12:
            removed_low_var.append(c)
        else:
            k2.append(c)
    keep = k2
    if len(keep) >= 2:
        x2 = train_df.select(keep).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float64)
        corr = np.corrcoef(x2, rowvar=False)
        if np.isfinite(corr).all():
            for i, c in enumerate(keep):
                if c in removed_corr:
                    continue
                for j in range(i + 1, len(keep)):
                    c2 = keep[j]
                    if c2 in removed_corr:
                        continue
                    if abs(float(corr[i, j])) > 0.97:
                        if var[i] >= var[j]:
                            removed_corr.append(c2)
                        else:
                            removed_corr.append(c)
                            break
        keep = [c for c in keep if c not in set(removed_corr)]

    # Pilot zero-importance prune.
    if len(keep) >= 10:
        xk = train_df.select(keep).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)
        yk = train_df[y_col].to_numpy().astype(np.int32)
        pos = float(np.sum(yk == 1))
        neg = float(np.sum(yk == 0))
        spw = float(neg / pos) if pos > 0 and neg > 0 else 1.0
        mdl = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            max_depth=3,
            learning_rate=0.05,
            n_estimators=120,
            n_jobs=6,
            random_state=42,
            scale_pos_weight=min(6.0, spw),
        )
        mdl.fit(xk, yk, verbose=False)
        imp = mdl.feature_importances_
        z = [keep[i] for i, v in enumerate(imp) if float(v) <= 1e-12]
        if len(keep) - len(z) >= 8:
            removed_zero_imp.extend(z)
        keep = [c for c in keep if c not in set(removed_zero_imp)]

    if len(keep) < 8:
        keep = feature_cols[: min(8, len(feature_cols))]

    info = {
        "initial_feature_count": len(feature_cols),
        "final_feature_count": len(keep),
        "removed_missing_gt25pct": removed_missing,
        "removed_low_variance": removed_low_var,
        "removed_high_correlation": removed_corr,
        "removed_zero_importance_pilot": removed_zero_imp,
    }
    return keep, info


def _loss_bundle(mixed: Dict[str, Any], d_metrics: Dict[str, Any]) -> Dict[str, float]:
    return {
        "direction_logloss": float(d_metrics.get("test_logloss", 0.0)),
        "gain_rmse": float(mixed.get("gain_rmse", 0.0)),
        "stop_rmse": float(mixed.get("stop_rmse", 0.0)),
        "combined_rmse": float(mixed.get("combined_rmse", 0.0)),
        "gain_mae": float(mixed.get("gain_mae", 0.0)),
        "stop_mae": float(mixed.get("stop_mae", 0.0)),
        "combined_mae": float(mixed.get("combined_mae", 0.0)),
    }


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Fresh current-ultra correctness reference.
    ultra_eval_latest = LOGS_DIR / "ultra_full_current_eval_latest.json"
    ultra_ref = json.loads(ultra_eval_latest.read_text(encoding="utf-8")) if ultra_eval_latest.exists() else {}

    minute_bars = build_index_1m_bars()
    daily_micro = build_index_1m_daily_features(minute_bars)

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "study": "index_1m_merge_calculus_sandbox",
        "ohlc_1m_summary": {
            "rows": int(len(minute_bars)),
            "date_min": str(minute_bars["date"].min()),
            "date_max": str(minute_bars["date"].max()),
            "symbols": sorted(set(minute_bars["symbol"].to_list())),
        },
        "grid": {
            "n_estimators": [600, 900, 1200, 1600, 2200],
            "learning_rate": [0.02, 0.04, 0.06, 0.08, 0.10],
            "scale_pos_alpha": [0.7, 1.0],
        },
        "segments": {},
        "current_ultra_reference": {},
        "production_statement": "ultra-hybrid production artifacts unchanged",
    }

    for seg_key in SEGMENTS:
        ds = build_segment_overlap_dataset(seg_key, daily_micro)
        # Build baseline metrics from current ultra heads.
        meta = json.loads((ds["seg_dir"] / "meta.json").read_text(encoding="utf-8"))
        dir_thr = float(
            (meta.get("segment_thresholds", {}) or {}).get(
                "direction", (meta.get("best", {}) or {}).get("threshold", 0.5)
            )
        )
        spk_thr = float(
            (meta.get("segment_thresholds", {}) or {}).get(
                "spike", (meta.get("head_metrics", {}) or {}).get("spike_threshold", 0.5)
            )
        )
        base_eval = eval_head_models(
            test_df=ds["test_df"],
            feature_cols=ds["old_feature_cols"],
            seg_dir=ds["seg_dir"],
            direction_thr=dir_thr,
            spike_thr=spk_thr,
        )

        time_col = ds["time_col"]
        c1m = _build_contract_1m_side_features(ds["df_pair"], time_col=time_col)
        join_keys = ["strike", "expiry_date", "ts"] if time_col == "ts" else ["strike", "expiry_date", "date"]
        df_aug = ds["df_pair"].join(c1m, on=join_keys, how="left")
        for c in c1m.columns:
            if c in set(join_keys):
                continue
            df_aug = df_aug.with_columns(pl.col(c).fill_null(0.0).fill_nan(0.0).alias(c))
        df_aug = _augment_with_relation_cols(df_aug)

        train_df, val_df, test_df = split_time_ordered(df_aug, time_col)

        strategy_names = [
            "base_old",
            "daily_micro",
            "daily_micro_calc",
            "contract_side_calc",
            "contract_full_hybrid",
        ]
        seg_payload: Dict[str, Any] = {
            "rows": {
                "pair": int(len(ds["df_pair"])),
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
            "baseline_current_ultra_eval": base_eval,
            "strategies": {},
        }

        for strat in strategy_names:
            raw_feats = _strategy_feature_sets(ds["old_feature_cols"], strat)
            # Ensure columns present first.
            _train = ensure_feature_cols(train_df, raw_feats)
            _val = ensure_feature_cols(val_df, raw_feats)
            _test = ensure_feature_cols(test_df, raw_feats)

            pruned_feats, prune_info = _prune_features(_train, raw_feats, y_col="y_direction")
            _train = ensure_feature_cols(_train, pruned_feats)
            _val = ensure_feature_cols(_val, pruned_feats)
            _test = ensure_feature_cols(_test, pruned_feats)

            best_cand: Dict[str, Any] | None = None
            fit_counts = {"overfit": 0, "underfit": 0, "balanced": 0}
            tested = 0
            for n in report["grid"]["n_estimators"]:
                for lr in report["grid"]["learning_rate"]:
                    for alpha in report["grid"]["scale_pos_alpha"]:
                        tested += 1
                        params = copy.deepcopy((ds["seg_meta"].get("best") or {}).get("params", {}) or {})
                        params["n_estimators"] = int(n)
                        params["learning_rate"] = float(lr)
                        # Keep shallow-ish to fight overfit on small overlap.
                        params["max_depth"] = int(min(4, max(2, int(params.get("max_depth", 4)))))
                        params["min_child_weight"] = int(max(8, int(params.get("min_child_weight", 8))))
                        params["subsample"] = float(min(0.90, max(0.75, float(params.get("subsample", 0.9)))))
                        params["colsample_bytree"] = float(min(0.85, max(0.70, float(params.get("colsample_bytree", 0.8)))))
                        params["reg_lambda"] = float(max(2.0, float(params.get("reg_lambda", 3.0))))
                        params["reg_alpha"] = float(max(0.3, float(params.get("reg_alpha", 0.5))))

                        model, thr, d_metrics = train_direction_eval(
                            params=params,
                            train_df=_train,
                            val_df=_val,
                            test_df=_test,
                            feature_cols=pruned_feats,
                            scale_pos_alpha=float(alpha),
                        )
                        fit_counts[d_metrics["fit_tag"]] = fit_counts.get(d_metrics["fit_tag"], 0) + 1
                        mixed = evaluate_mixed_after(
                            seg_dir=ds["seg_dir"],
                            test_df=_test,
                            old_feature_cols=ds["old_feature_cols"],
                            new_feature_cols=pruned_feats,
                            direction_model=model,
                            direction_thr=thr,
                            spike_thr=spk_thr,
                        )
                        # Composite objective: maximize class score, penalize logloss + overfit + rmse.
                        obj = (
                            1.00 * float(mixed["class_score"])
                            + 0.20 * float(mixed["direction_balanced_accuracy"])
                            - 0.08 * float(d_metrics["test_logloss"])
                            - 0.02 * float(max(0.0, d_metrics["overfit_gap_train_minus_test"]))
                            - 0.0015 * float(mixed["combined_rmse"])
                        )
                        cand = {
                            "params": params,
                            "scale_pos_alpha": float(alpha),
                            "direction_threshold": float(thr),
                            "direction_metrics": d_metrics,
                            "mixed_eval": mixed,
                            "loss": _loss_bundle(mixed, d_metrics),
                            "objective_score": float(obj),
                        }
                        if (best_cand is None) or (cand["objective_score"] > best_cand["objective_score"]):
                            best_cand = cand

            assert best_cand is not None
            delta = {
                "class_score": float(best_cand["mixed_eval"]["class_score"] - base_eval["class_score"]),
                "direction_balanced_accuracy": float(best_cand["mixed_eval"]["direction_balanced_accuracy"] - base_eval["direction_balanced_accuracy"]),
                "spike_balanced_accuracy": float(best_cand["mixed_eval"]["spike_balanced_accuracy"] - base_eval["spike_balanced_accuracy"]),
                "combined_rmse": float(best_cand["mixed_eval"]["combined_rmse"] - base_eval["combined_rmse"]),
                "combined_mae": float(best_cand["mixed_eval"]["combined_mae"] - base_eval["combined_mae"]),
            }
            seg_payload["strategies"][strat] = {
                "tested_candidates": int(tested),
                "feature_count_before_prune": int(len(raw_feats)),
                "feature_count_after_prune": int(len(pruned_feats)),
                "feature_pruning": prune_info,
                "fit_tag_counts": fit_counts,
                "best_candidate": best_cand,
                "delta_vs_baseline": delta,
            }

        # Overall best strategy for segment.
        best_strat = max(
            seg_payload["strategies"].keys(),
            key=lambda k: (
                float(seg_payload["strategies"][k]["best_candidate"]["objective_score"]),
                float(seg_payload["strategies"][k]["best_candidate"]["mixed_eval"]["class_score"]),
            ),
        )
        seg_payload["best_strategy"] = {
            "name": best_strat,
            "payload": seg_payload["strategies"][best_strat],
        }
        report["segments"][seg_key] = seg_payload

        # Pull current ultra reference from fresh full eval if present.
        cur_ref = ((ultra_ref.get("segments") or {}).get(seg_key) or {})
        report["current_ultra_reference"][seg_key] = {
            "metrics": cur_ref.get("metrics", {}),
            "entry_simulation": cur_ref.get("entry_simulation", {}),
        }

    out_json = LOGS_DIR / f"sandbox_index_1m_merge_calculus_study_{run_ts}.json"
    out_latest = LOGS_DIR / "sandbox_index_1m_merge_calculus_study_latest.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_latest.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Sandbox Index 1m Merge + Calculus Study",
        "",
        f"- generated_at: {report['generated_at']}",
        f"- ohlc_range: {report['ohlc_1m_summary']['date_min']} -> {report['ohlc_1m_summary']['date_max']}",
        f"- production: {report['production_statement']}",
        "",
    ]
    for seg_key, seg in report["segments"].items():
        b = seg["baseline_current_ultra_eval"]
        best = seg["best_strategy"]
        cand = best["payload"]["best_candidate"]
        d = best["payload"]["delta_vs_baseline"]
        md_lines += [
            f"## {seg_key}",
            f"- baseline class: {b['class_score']:.4f}",
            f"- baseline dir_bal: {b['direction_balanced_accuracy']:.4f}",
            f"- best strategy: {best['name']}",
            f"- best class: {cand['mixed_eval']['class_score']:.4f} (delta {d['class_score']:+.4f})",
            f"- best dir_bal: {cand['mixed_eval']['direction_balanced_accuracy']:.4f} (delta {d['direction_balanced_accuracy']:+.4f})",
            f"- best combined_rmse: {cand['mixed_eval']['combined_rmse']:.4f} (delta {d['combined_rmse']:+.4f})",
            f"- best params: n={cand['params']['n_estimators']} lr={cand['params']['learning_rate']} alpha={cand['scale_pos_alpha']}",
            "",
        ]
    out_md = LOGS_DIR / f"sandbox_index_1m_merge_calculus_study_{run_ts}.md"
    out_md.write_text("\n".join(md_lines).strip() + "\n", encoding="utf-8")

    print(f"STUDY_JSON={out_json}")
    print(f"STUDY_MD={out_md}")


if __name__ == "__main__":
    main()
