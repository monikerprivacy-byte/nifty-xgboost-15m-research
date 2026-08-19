#!/usr/bin/env python3
"""
Smoke test for standalone 1m NIFTY session-gate model.

This model is an upper-layer pre-filter (gate) and does not modify ultra-hybrid artifacts.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import TimeSeriesSplit

from settings import DB_PATH
from utils.intraday_table_router import intraday_research_table


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OHLC_ROOT = ROOT / "OhlcData"

PASS_RULES = {
    "balanced_accuracy_min": 0.55,
    "precision_min": 0.50,
    "min_positive_label_ratio": 0.30,
    "max_overfit_gap": 0.15,
    "min_passing_folds": 3,  # do not allow "only 1 of 5 folds passes"
}


def _ohlc_files() -> List[str]:
    files = [str(p) for p in OHLC_ROOT.rglob("*.parquet") if p.is_file()]
    if not files:
        raise RuntimeError(f"No parquet files found under {OHLC_ROOT}")
    return files


def _safe_float(x: Any) -> float | None:
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return None
        return float(x)
    except Exception:
        return None


def load_open_window_features(files: List[str]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    con = duckdb.connect()
    sql = """
    with nifty_rows as (
      select
        cast(Datetime as timestamp) as ts,
        cast(cast(Datetime as timestamp) as date) as d,
        upper(Type) as typ,
        cast(Open as double) as open,
        cast(High as double) as high,
        cast(Low as double) as low,
        cast(Close as double) as close,
        cast(Volume as double) as volume,
        cast(OI as double) as oi
      from read_parquet($files)
      where (upper("Name") = 'NIFTY' or upper(Symbol) = 'NIFTY 50')
        and upper(Type) in ('CE', 'PE', 'FUT', 'EQ')
    ),
    minute_under as (
      select
        d,
        typ,
        date_trunc('minute', ts) as minute_ts,
        first(open order by ts) as open_m,
        max(high) as high_m,
        min(low) as low_m,
        last(close order by ts) as close_m,
        sum(coalesce(volume, 0.0)) as vol_m
      from nifty_rows
      where typ in ('FUT', 'EQ')
      group by 1, 2, 3
    ),
    day_under as (
      select
        d,
        typ,
        first(open_m order by minute_ts) filter (
          where cast(minute_ts as time) >= time '09:15:00'
            and cast(minute_ts as time) <= time '09:20:00'
        ) as open_915,
        last(close_m order by minute_ts) filter (
          where cast(minute_ts as time) >= time '09:15:00'
            and cast(minute_ts as time) <= time '09:45:00'
        ) as close_945,
        max(high_m) filter (
          where cast(minute_ts as time) >= time '09:15:00'
            and cast(minute_ts as time) < time '09:45:00'
        ) as hi_30,
        min(low_m) filter (
          where cast(minute_ts as time) >= time '09:15:00'
            and cast(minute_ts as time) < time '09:45:00'
        ) as lo_30,
        sum(vol_m) filter (
          where cast(minute_ts as time) >= time '09:15:00'
            and cast(minute_ts as time) < time '09:30:00'
        ) as vol_first_15,
        sum(vol_m) filter (
          where cast(minute_ts as time) >= time '09:30:00'
            and cast(minute_ts as time) < time '09:45:00'
        ) as vol_last_15,
        last(close_m order by minute_ts) as day_last_close
      from minute_under
      group by 1, 2
    ),
    eq_under as (
      select * from day_under where typ = 'EQ'
    ),
    fut_under as (
      select * from day_under where typ = 'FUT'
    ),
    anchor_under as (
      select
        coalesce(eq_under.d, fut_under.d) as d,
        coalesce(eq_under.open_915, fut_under.open_915) as open_915,
        coalesce(eq_under.close_945, fut_under.close_945) as close_945,
        coalesce(eq_under.hi_30, fut_under.hi_30) as hi_30,
        coalesce(eq_under.lo_30, fut_under.lo_30) as lo_30,
        coalesce(eq_under.vol_first_15, fut_under.vol_first_15) as vol_first_15,
        coalesce(eq_under.vol_last_15, fut_under.vol_last_15) as vol_last_15,
        coalesce(eq_under.day_last_close, fut_under.day_last_close) as day_last_close
      from eq_under
      full outer join fut_under
        on eq_under.d = fut_under.d
    ),
    option_open as (
      select
        d,
        typ,
        sum(coalesce(volume, 0.0)) filter (
          where cast(ts as time) >= time '09:15:00'
            and cast(ts as time) < time '09:45:00'
        ) as vol_30,
        sum(coalesce(oi, 0.0)) filter (
          where cast(ts as time) >= time '09:15:00'
            and cast(ts as time) < time '09:45:00'
        ) as oi_30
      from nifty_rows
      where typ in ('CE', 'PE')
      group by 1, 2
    ),
    ce_open as (
      select d, vol_30 as ce_vol_30, oi_30 as ce_oi_30 from option_open where typ = 'CE'
    ),
    pe_open as (
      select d, vol_30 as pe_vol_30, oi_30 as pe_oi_30 from option_open where typ = 'PE'
    ),
    merged as (
      select
        a.d,
        a.open_915,
        a.close_945,
        a.hi_30,
        a.lo_30,
        a.vol_first_15,
        a.vol_last_15,
        a.day_last_close,
        ce.ce_vol_30,
        ce.ce_oi_30,
        pe.pe_vol_30,
        pe.pe_oi_30
      from anchor_under a
      left join ce_open ce on a.d = ce.d
      left join pe_open pe on a.d = pe.d
    ),
    final as (
      select
        d as date,
        open_915,
        close_945,
        hi_30,
        lo_30,
        vol_first_15,
        vol_last_15,
        day_last_close,
        lag(day_last_close) over (order by d) as prev_close,
        ce_vol_30,
        pe_vol_30,
        ce_oi_30,
        pe_oi_30
      from merged
      order by d
    )
    select
      date,
      case
        when abs(coalesce(prev_close, 0.0)) > 1e-9
        then (open_915 - prev_close) / prev_close * 100.0
        else null
      end as gap_pct,
      case
        when abs(coalesce(open_915, 0.0)) > 1e-9
        then (hi_30 - lo_30) / open_915 * 100.0
        else null
      end as open_range_pct,
      case
        when abs(coalesce(pe_vol_30, 0.0)) > 1e-9
        then ce_vol_30 / pe_vol_30
        else null
      end as vol_ratio_cepe,
      case
        when abs(coalesce(pe_oi_30, 0.0)) > 1e-9
        then ce_oi_30 / pe_oi_30
        else null
      end as oi_ratio_cepe,
      -- FUT/EQ index volumes can be zero in early windows; smooth denominator
      -- so the feature remains usable instead of becoming all-null.
      (coalesce(vol_last_15, 0.0) + 1.0) / (coalesce(vol_first_15, 0.0) + 1.0) as vol_acceleration,
      case
        when abs(coalesce(open_915, 0.0)) > 1e-9
        then (close_945 - open_915) / open_915 * 100.0
        else null
      end as follow_through_pct,
      case
        when abs(coalesce(prev_close, 0.0)) > 1e-9
             and abs((open_915 - prev_close) / prev_close * 100.0) > 1e-9
             and abs(coalesce(open_915, 0.0)) > 1e-9
        then (
          ((hi_30 - lo_30) / open_915 * 100.0)
          / abs((open_915 - prev_close) / prev_close * 100.0)
        )
        else null
      end as price_range_vs_gap
    from final
    where open_915 is not null
    order by date
    """
    df = con.execute(sql, {"files": files}).fetchdf()
    if df.empty:
        raise RuntimeError("No opening-window features could be generated from OhlcData.")

    coverage = {
        "feature_date_min": str(df["date"].min()),
        "feature_date_max": str(df["date"].max()),
        "feature_days_raw": int(df.shape[0]),
    }
    return df, coverage


def load_realized_labels() -> pd.DataFrame:
    con = duckdb.connect(DB_PATH, read_only=True)
    intraday_table = intraday_research_table()
    sql = f"""
    select
      cast(ts as timestamp) as ts,
      cast(date as date) as date,
      cast(strike as double) as strike,
      upper(option_type) as option_type,
      cast(underlying_price as double) as underlying_price
    from {intraday_table}
    where upper(symbol) = 'NIFTY'
      and cast(ts as time) >= time '09:15:00'
      and cast(ts as time) <= time '14:45:00'
      and option_type in ('CE', 'PE')
      and underlying_price is not null
      and strike is not null
    order by date, ts
    """
    raw = con.execute(sql).fetchdf()
    if raw.empty:
        return pd.DataFrame(columns=["date", "label", "realized_move_pct"])

    labels: List[Dict[str, Any]] = []
    for d, day in raw.groupby("date", sort=True):
        day = day.sort_values("ts")
        open_rows = day[(day["ts"].dt.time >= datetime.strptime("09:15:00", "%H:%M:%S").time())]
        if open_rows.empty:
            continue

        open_ts = open_rows["ts"].min()
        open_slice = day[day["ts"] == open_ts]
        if open_slice.empty:
            continue

        und_open = float(open_slice["underlying_price"].median())
        if not np.isfinite(und_open) or abs(und_open) < 1e-9:
            continue

        open_slice = open_slice.copy()
        open_slice["dist"] = (open_slice["strike"] - und_open).abs()
        atm_row = open_slice.sort_values(["dist", "strike"]).iloc[0]
        atm = float(atm_row["strike"])

        atm_day = day[day["strike"] == atm]
        if atm_day.empty:
            continue
        if not {"CE", "PE"}.issubset(set(atm_day["option_type"].unique().tolist())):
            continue

        und_series = atm_day.sort_values("ts")["underlying_price"].dropna()
        if und_series.empty:
            continue

        und_start = float(und_series.iloc[0])
        und_end = float(und_series.iloc[-1])
        if abs(und_start) < 1e-9:
            continue

        move_pct = ((und_end / und_start) - 1.0) * 100.0
        label = 1 if abs(move_pct) >= 0.4 else 0
        labels.append({
            "date": pd.to_datetime(d).date(),
            "label": int(label),
            "realized_move_pct": float(move_pct),
        })

    return pd.DataFrame(labels)


def prune_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[List[str], Dict[str, Any]]:
    x = df[feature_cols].copy()
    removed_low_var: List[str] = []
    removed_high_corr: List[str] = []
    removed_low_importance: List[str] = []

    var = x.var(axis=0, skipna=True).fillna(0.0)
    for c in feature_cols:
        if float(var.get(c, 0.0)) <= 1e-12:
            removed_low_var.append(c)

    keep = [c for c in feature_cols if c not in set(removed_low_var)]
    if len(keep) >= 2:
        corr = x[keep].corr().abs().fillna(0.0)
        for i, c in enumerate(keep):
            if c in removed_high_corr:
                continue
            for c2 in keep[i + 1:]:
                if c2 in removed_high_corr:
                    continue
                if float(corr.loc[c, c2]) > 0.98:
                    # Drop the lower-variance feature as likely more noisy.
                    if float(var.get(c, 0.0)) >= float(var.get(c2, 0.0)):
                        removed_high_corr.append(c2)
                    else:
                        removed_high_corr.append(c)
                        break

    keep = [c for c in keep if c not in set(removed_high_corr)]

    # Pilot importance pruning (mild): drop zero-importance features only if >=4 features remain.
    if len(keep) >= 5:
        n = len(df)
        split = max(10, int(n * 0.8))
        pilot_train = df.iloc[:split]
        x_train = pilot_train[keep].to_numpy(dtype=np.float32)
        y_train = pilot_train["label"].to_numpy(dtype=np.int32)
        pos = float(np.sum(y_train == 1))
        neg = float(np.sum(y_train == 0))
        scale_pos_weight = float(neg / pos) if pos > 0 and neg > 0 else 1.0

        pilot = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            max_depth=3,
            n_estimators=200,
            learning_rate=0.05,
            n_jobs=6,
            scale_pos_weight=scale_pos_weight,
        )
        pilot.fit(x_train, y_train, verbose=False)
        imp = pilot.feature_importances_
        zero_imp = [keep[i] for i, v in enumerate(imp) if float(v) <= 1e-12]
        if len(keep) - len(zero_imp) >= 4:
            removed_low_importance.extend(zero_imp)

    keep = [c for c in keep if c not in set(removed_low_importance)]
    if len(keep) < 4:
        keep = feature_cols[:4]

    info = {
        "initial_feature_count": len(feature_cols),
        "final_feature_count": len(keep),
        "removed_low_variance": removed_low_var,
        "removed_high_correlation": removed_high_corr,
        "removed_zero_importance_pilot": removed_low_importance,
        "final_features": keep,
    }
    return keep, info


def evaluate_candidates(
    df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    x = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int32)
    tscv = TimeSeriesSplit(n_splits=5)

    candidates: List[Dict[str, Any]] = []
    for n_estimators in (100, 200, 300):
        for learning_rate in (0.05, 0.1):
            folds: List[Dict[str, Any]] = []
            importances: List[np.ndarray] = []
            for fold_i, (tr_idx, te_idx) in enumerate(tscv.split(x), start=1):
                x_train, x_test = x[tr_idx], x[te_idx]
                y_train, y_test = y[tr_idx], y[te_idx]

                pos = float(np.sum(y_train == 1))
                neg = float(np.sum(y_train == 0))
                scale_pos_weight = float(neg / pos) if pos > 0 and neg > 0 else 1.0

                model = xgb.XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=42,
                    max_depth=3,
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    n_jobs=6,
                    scale_pos_weight=scale_pos_weight,  # learning/imbalance weightage adjustment
                )
                model.fit(x_train, y_train, verbose=False)

                y_pred_test = (model.predict_proba(x_test)[:, 1] >= 0.5).astype(np.int32)
                y_pred_train = (model.predict_proba(x_train)[:, 1] >= 0.5).astype(np.int32)

                bal_test = float(balanced_accuracy_score(y_test, y_pred_test))
                bal_train = float(balanced_accuracy_score(y_train, y_pred_train))
                overfit_gap = float(bal_train - bal_test)
                precision = float(precision_score(y_test, y_pred_test, zero_division=0))
                recall = float(recall_score(y_test, y_pred_test, zero_division=0))
                f1 = float(f1_score(y_test, y_pred_test, zero_division=0))

                fold_pass = bool(
                    (bal_test > PASS_RULES["balanced_accuracy_min"]) and
                    (precision > PASS_RULES["precision_min"]) and
                    (overfit_gap < PASS_RULES["max_overfit_gap"])
                )
                folds.append({
                    "fold": fold_i,
                    "balanced_accuracy_test": bal_test,
                    "precision_test": precision,
                    "recall_test": recall,
                    "f1_test": f1,
                    "balanced_accuracy_train": bal_train,
                    "overfit_gap_train_minus_test": overfit_gap,
                    "fold_pass": fold_pass,
                })
                importances.append(model.feature_importances_)

            mean_bal = float(np.mean([f["balanced_accuracy_test"] for f in folds]))
            mean_prec = float(np.mean([f["precision_test"] for f in folds]))
            mean_rec = float(np.mean([f["recall_test"] for f in folds]))
            mean_f1 = float(np.mean([f["f1_test"] for f in folds]))
            mean_overfit_gap = float(np.mean([f["overfit_gap_train_minus_test"] for f in folds]))
            pass_count = int(sum(1 for f in folds if f["fold_pass"]))

            imp_mean = np.mean(np.vstack(importances), axis=0) if importances else np.zeros(len(feature_cols))
            feature_importance = {
                feature_cols[i]: float(imp_mean[i]) for i in range(len(feature_cols))
            }

            candidates.append({
                "params": {
                    "max_depth": 3,
                    "n_estimators": int(n_estimators),
                    "learning_rate": float(learning_rate),
                },
                "folds": folds,
                "mean_metrics": {
                    "balanced_accuracy_test": mean_bal,
                    "precision_test": mean_prec,
                    "recall_test": mean_rec,
                    "f1_test": mean_f1,
                    "mean_overfit_gap": mean_overfit_gap,
                    "passing_folds": pass_count,
                },
                "feature_importance_mean": feature_importance,
            })

    best = sorted(
        candidates,
        key=lambda c: (
            float(c["mean_metrics"]["balanced_accuracy_test"]),
            float(c["mean_metrics"]["f1_test"]),
            float(c["mean_metrics"]["precision_test"]),
        ),
        reverse=True,
    )[0]
    return best, candidates


def build_verdict(best: Dict[str, Any], positive_ratio: float) -> Tuple[str, List[str]]:
    mm = best["mean_metrics"]
    reasons: List[str] = []

    cond_bal = float(mm["balanced_accuracy_test"]) > PASS_RULES["balanced_accuracy_min"]
    cond_prec = float(mm["precision_test"]) > PASS_RULES["precision_min"]
    cond_ratio = float(positive_ratio) >= PASS_RULES["min_positive_label_ratio"]
    cond_overfit = float(mm["mean_overfit_gap"]) < PASS_RULES["max_overfit_gap"]
    cond_folds = int(mm["passing_folds"]) >= PASS_RULES["min_passing_folds"]

    if not cond_bal:
        reasons.append(
            f"balanced_accuracy={mm['balanced_accuracy_test']:.4f} <= {PASS_RULES['balanced_accuracy_min']:.2f}"
        )
    if not cond_prec:
        reasons.append(
            f"precision={mm['precision_test']:.4f} <= {PASS_RULES['precision_min']:.2f}"
        )
    if not cond_ratio:
        reasons.append(
            f"positive_label_ratio={positive_ratio:.4f} < {PASS_RULES['min_positive_label_ratio']:.2f}"
        )
    if not cond_overfit:
        reasons.append(
            f"mean_overfit_gap={mm['mean_overfit_gap']:.4f} >= {PASS_RULES['max_overfit_gap']:.2f}"
        )
    if not cond_folds:
        reasons.append(
            f"passing_folds={mm['passing_folds']} < {PASS_RULES['min_passing_folds']}"
        )

    if cond_bal and cond_prec and cond_ratio and cond_overfit and cond_folds:
        return "PASS", ["All smoke pass criteria met."]

    soft_ok = (
        (float(mm["balanced_accuracy_test"]) >= 0.52) and
        (float(mm["precision_test"]) >= 0.48) and
        (int(mm["passing_folds"]) >= 2)
    )
    if soft_ok:
        return "MARGINAL", reasons
    return "FAIL", reasons


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    files = _ohlc_files()

    features_df, coverage = load_open_window_features(files)
    coverage_end = pd.to_datetime(coverage["feature_date_max"]).date()
    coverage_gate = datetime.strptime("2025-10-01", "%Y-%m-%d").date()

    result: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "task": "smoke_1m_session_gate",
        "pass_rules": PASS_RULES,
        "ohlc_coverage": coverage,
        "warnings": [],
        "ultra_hybrid_artifacts": "unchanged",
    }

    if coverage_end < coverage_gate:
        warning = "ohlcdata_coverage_ends_before_2025-10-01"
        result["warnings"].append(warning)
        result["verdict"] = "FAIL"
        result["verdict_reasons"] = [warning]
        out_path = LOGS_DIR / f"smoke_1m_session_gate_{datetime.now().strftime('%Y%m%d')}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("WARNING: OhlcData NIFTY coverage ends before 2025-10-01. Stopping.")
        print(f"SMOKE_JSON={out_path}")
        return

    labels_df = load_realized_labels()
    if labels_df.empty:
        result["warnings"].append("no_labels_from_intraday_research_table")
        result["verdict"] = "FAIL"
        result["verdict_reasons"] = ["no_labels_from_intraday_research_table"]
        out_path = LOGS_DIR / f"smoke_1m_session_gate_{datetime.now().strftime('%Y%m%d')}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("WARNING: No labels from DuckDB intraday data. Stopping.")
        print(f"SMOKE_JSON={out_path}")
        return

    features_df["date"] = pd.to_datetime(features_df["date"]).dt.date
    merged = features_df.merge(labels_df, on="date", how="inner")

    feature_cols = [
        "gap_pct",
        "open_range_pct",
        "vol_ratio_cepe",
        "oi_ratio_cepe",
        "vol_acceleration",
        "follow_through_pct",
        "price_range_vs_gap",
    ]

    before_drop = int(merged.shape[0])
    merged = merged.dropna(subset=feature_cols + ["label"]).sort_values("date").reset_index(drop=True)
    day_count = int(merged.shape[0])

    label_counts = merged["label"].value_counts(dropna=False).to_dict()
    label_0 = int(label_counts.get(0, 0))
    label_1 = int(label_counts.get(1, 0))
    positive_ratio = float(label_1 / day_count) if day_count > 0 else 0.0

    result["dataset"] = {
        "days_after_join_before_nan_drop": before_drop,
        "day_count_used_after_nan_drop": day_count,
        "label_distribution": {"0": label_0, "1": label_1},
        "positive_label_ratio": positive_ratio,
    }

    if day_count < 60:
        warn = "insufficient overlap — smoke not meaningful"
        result["warnings"].append(warn)
        result["verdict"] = "FAIL"
        result["verdict_reasons"] = [warn]
        out_path = LOGS_DIR / f"smoke_1m_session_gate_{datetime.now().strftime('%Y%m%d')}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print("WARNING: insufficient overlap — smoke not meaningful")
        print(f"SMOKE_JSON={out_path}")
        return

    pruned_features, prune_info = prune_features(merged, feature_cols)
    best, all_candidates = evaluate_candidates(merged, pruned_features)
    verdict, reasons = build_verdict(best, positive_ratio)

    result["feature_pruning"] = prune_info
    result["best_candidate"] = {
        "params": best["params"],
        "mean_metrics": best["mean_metrics"],
        "per_fold_metrics": best["folds"],
        "feature_importance_mean": best["feature_importance_mean"],
    }
    result["candidate_count"] = len(all_candidates)
    result["verdict"] = verdict
    result["verdict_reasons"] = reasons
    result["production_statement"] = "ultra-hybrid production artifacts unchanged"

    out_path = LOGS_DIR / f"smoke_1m_session_gate_{datetime.now().strftime('%Y%m%d')}.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"Day count used: {day_count}")
    print(f"Label distribution: 0={label_0}, 1={label_1}")
    print(f"Best params: {best['params']}")
    print(f"Verdict: {verdict} | reasons={reasons}")
    print("ultra-hybrid production artifacts unchanged")
    print(f"SMOKE_JSON={out_path}")


if __name__ == "__main__":
    main()
