#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as cepe_fut
import sandbox_stocks_cepe_underlying_include_exclude_research as stocks_cepe
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _required_trade_cols(tags: Sequence[str], minutes_tag: Optional[str]) -> List[str]:
    cols = ["symbol", "date", "event_ts", "label"]
    for side in ("ce", "pe"):
        for tag in tags:
            cols.append(f"{side}_hit_{tag}")
        if minutes_tag is not None:
            cols.append(f"{side}_minutes_to_{minutes_tag}")
        cols.append(f"{side}_mae_before_1p5x_pct")
    return cols


def _aggregate_metric_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    df = pd.DataFrame(rows)
    out: Dict[str, Any] = {"folds": int(len(df))}
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        if "minutes" in str(col) or "mae" in str(col):
            out[f"{col}_median"] = float(s.median())
        else:
            out[f"{col}_mean"] = float(s.mean())
    return jsonify(out)


def _binary_model() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=220,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=4,
        subsample=0.90,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
    )


def _adaptive_side_predict(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    label_to_id: Mapping[str, int],
    keep_ratio: float = 0.45,
    min_keep: int = 10,
) -> Tuple[np.ndarray, Dict[str, List[Tuple[str, float]]]]:
    ranks: Dict[str, List[Tuple[str, float]]] = {}
    probs: Dict[str, np.ndarray] = {}
    keep_n = min(len(feature_cols), max(min_keep, int(round(len(feature_cols) * float(keep_ratio)))))
    X_test_full = test_df[list(feature_cols)].to_numpy(dtype=np.float32)

    for side in ("CE", "PE"):
        y = (train_df["label"].astype(str) == side).astype(int).to_numpy(dtype=np.int64)
        if int(np.sum(y)) == 0:
            ranks[side] = []
            probs[side] = np.zeros(len(test_df), dtype=np.float32)
            continue
        if int(np.sum(y)) == len(y):
            ranks[side] = []
            probs[side] = np.ones(len(test_df), dtype=np.float32)
            continue

        probe = _binary_model()
        neg = int(np.sum(y == 0))
        pos = int(np.sum(y == 1))
        if pos > 0 and neg > 0:
            probe.set_params(scale_pos_weight=float(neg / max(1, pos)))
        X_train = train_df[list(feature_cols)].to_numpy(dtype=np.float32)
        probe.fit(X_train, y)
        raw_imp = probe.get_booster().get_score(importance_type="gain")
        ranked = sorted(((f, float(raw_imp.get(f, 0.0))) for f in feature_cols), key=lambda x: x[1], reverse=True)
        keep = [f for f, _ in ranked[:keep_n]]
        if not keep:
            keep = list(feature_cols[:min(len(feature_cols), keep_n)])
        ranks[side] = ranked[:15]

        final = _binary_model()
        if pos > 0 and neg > 0:
            final.set_params(scale_pos_weight=float(neg / max(1, pos)))
        final.fit(train_df[keep].to_numpy(dtype=np.float32), y)
        probs[side] = final.predict_proba(test_df[keep].to_numpy(dtype=np.float32))[:, 1].astype(np.float32)

    pred = np.where(probs["CE"] >= probs["PE"], int(label_to_id["CE"]), int(label_to_id["PE"]))
    return pred.astype(np.int64), ranks


def _run_compare(
    frame: pd.DataFrame,
    *,
    scenarios: Mapping[str, Dict[str, Any]],
    evaluate_fn,
    id_to_label: Mapping[int, str],
    tags: Sequence[str],
    minutes_tag: Optional[str],
) -> Dict[str, Any]:
    unique_dates = np.asarray(sorted(pd.Series(frame["date"]).drop_duplicates().tolist()))
    if len(unique_dates) < 8:
        return {"error": f"Too few unique dates: {len(unique_dates)}"}
    n_splits = 3 if len(unique_dates) < 16 else 4
    tscv = TimeSeriesSplit(n_splits=n_splits)
    trade_cols = _required_trade_cols(tags, minutes_tag)

    out: Dict[str, Any] = {}
    for name, cfg in scenarios.items():
        fold_metrics: List[Dict[str, Any]] = []
        pooled_parts: List[pd.DataFrame] = []
        ce_rank_counts: Dict[str, int] = defaultdict(int)
        pe_rank_counts: Dict[str, int] = defaultdict(int)
        for train_idx, test_idx in tscv.split(unique_dates):
            train_dates = set(unique_dates[train_idx].tolist())
            test_dates = set(unique_dates[test_idx].tolist())
            train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
            test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
            if train_df.empty or test_df.empty:
                continue
            if cfg["mode"] == "global":
                pred = cfg["fit_predict_fn"](train_df, test_df, cfg["feature_cols"])
                ranks = None
            else:
                pred, ranks = _adaptive_side_predict(
                    train_df,
                    test_df,
                    cfg["feature_cols"],
                    label_to_id=cfg["label_to_id"],
                    keep_ratio=float(cfg.get("keep_ratio", 0.45)),
                    min_keep=int(cfg.get("min_keep", 10)),
                )
            metrics = evaluate_fn(test_df, pred)
            fold_metrics.append(metrics)
            tmp = test_df[trade_cols].copy()
            tmp["pred_label"] = [id_to_label[int(x)] for x in np.asarray(pred, dtype=np.int64)]
            pooled_parts.append(tmp)
            if ranks:
                for feat, _ in ranks.get("CE", [])[:10]:
                    ce_rank_counts[str(feat)] += 1
                for feat, _ in ranks.get("PE", [])[:10]:
                    pe_rank_counts[str(feat)] += 1

        pooled_side = {}
        if pooled_parts:
            pooled = pd.concat(pooled_parts, ignore_index=True)
            pooled_side = summarize_predicted_side_trades(
                pooled,
                pooled["pred_label"].astype(str).tolist(),
                tags=tags,
                minutes_tag=minutes_tag,
            )
        out[name] = {
            "aggregate": _aggregate_metric_rows(fold_metrics),
            "pooled_side_metrics": pooled_side,
            "top_ce_features": [
                {"feature": feat, "fold_top10_count": int(cnt)}
                for feat, cnt in sorted(ce_rank_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]
            ],
            "top_pe_features": [
                {"feature": feat, "fold_top10_count": int(cnt)}
                for feat, cnt in sorted(pe_rank_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]
            ],
        }
    return jsonify(out)


def run_nifty_adaptive() -> Dict[str, Any]:
    frame = cepe_fut.build_cepe_only_events()
    feature_cols = cepe_fut.OPTION_FEATURES + cepe_fut.FUTURES_FEATURES
    frame = frame.loc[frame[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    frame = frame.loc[frame["symbol"] == "NIFTY"].copy().reset_index(drop=True)
    scenarios = {
        "global_option_only": {
            "mode": "global",
            "fit_predict_fn": cepe_fut._fit_predict,
            "feature_cols": cepe_fut.OPTION_FEATURES,
        },
        "global_option_plus_futures": {
            "mode": "global",
            "fit_predict_fn": cepe_fut._fit_predict,
            "feature_cols": cepe_fut.OPTION_FEATURES + cepe_fut.FUTURES_FEATURES,
        },
        "adaptive_option_only": {
            "mode": "adaptive",
            "feature_cols": cepe_fut.OPTION_FEATURES,
            "label_to_id": cepe_fut.LABEL_TO_ID,
            "keep_ratio": 0.50,
            "min_keep": 10,
        },
        "adaptive_option_plus_futures": {
            "mode": "adaptive",
            "feature_cols": cepe_fut.OPTION_FEATURES + cepe_fut.FUTURES_FEATURES,
            "label_to_id": cepe_fut.LABEL_TO_ID,
            "keep_ratio": 0.45,
            "min_keep": 12,
        },
    }
    compare = _run_compare(
        frame,
        scenarios=scenarios,
        evaluate_fn=cepe_fut._evaluate,
        id_to_label=cepe_fut.ID_TO_LABEL,
        tags=("1p5x", "2p0x"),
        minutes_tag="1p5x",
    )
    return {
        "coverage": {
            "events": int(len(frame)),
            "date_min": str(frame["date"].min()) if not frame.empty else None,
            "date_max": str(frame["date"].max()) if not frame.empty else None,
            "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()} if not frame.empty else {},
        },
        "scenario_compare": compare,
    }


def run_stocks_adaptive() -> Dict[str, Any]:
    frame = stocks_cepe.build_stock_cepe_events()
    symbol_dummies = pd.get_dummies(frame["symbol"], prefix="sym", dtype=float)
    frame = pd.concat([frame, symbol_dummies], axis=1)
    control_features = list(symbol_dummies.columns)
    use_cols = control_features + stocks_cepe.OPTION_FEATURES + stocks_cepe.UNDERLYING_FEATURES
    frame = frame.loc[frame[use_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    label_pivot = (
        frame.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    frame = frame.loc[frame["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    scenarios = {
        "global_option_only": {
            "mode": "global",
            "fit_predict_fn": stocks_cepe._fit_predict,
            "feature_cols": control_features + stocks_cepe.OPTION_FEATURES,
        },
        "global_option_plus_underlying": {
            "mode": "global",
            "fit_predict_fn": stocks_cepe._fit_predict,
            "feature_cols": control_features + stocks_cepe.OPTION_FEATURES + stocks_cepe.UNDERLYING_FEATURES,
        },
        "adaptive_option_only": {
            "mode": "adaptive",
            "feature_cols": control_features + stocks_cepe.OPTION_FEATURES,
            "label_to_id": stocks_cepe.LABEL_TO_ID,
            "keep_ratio": 0.50,
            "min_keep": 12,
        },
        "adaptive_option_plus_underlying": {
            "mode": "adaptive",
            "feature_cols": control_features + stocks_cepe.OPTION_FEATURES + stocks_cepe.UNDERLYING_FEATURES,
            "label_to_id": stocks_cepe.LABEL_TO_ID,
            "keep_ratio": 0.40,
            "min_keep": 14,
        },
    }
    compare = _run_compare(
        frame,
        scenarios=scenarios,
        evaluate_fn=stocks_cepe._evaluate,
        id_to_label=stocks_cepe.ID_TO_LABEL,
        tags=("1p3x", "1p5x", "2p0x"),
        minutes_tag="1p5x",
    )
    return {
        "balanced_symbols": balanced_symbols,
        "coverage": {
            "events": int(len(frame)),
            "date_min": str(frame["date"].min()) if not frame.empty else None,
            "date_max": str(frame["date"].max()) if not frame.empty else None,
            "label_counts": {str(k): int(v) for k, v in frame["label"].value_counts().to_dict().items()} if not frame.empty else {},
        },
        "scenario_compare": compare,
    }


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Side Adaptive Feature Weight Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Goal: test whether CE-specific and PE-specific top features should be adaptively weighted via side-specialist models.")
    lines.append("")
    for lane_name in ("nifty_only_cepe", "balanced_stocks_cepe"):
        block = report.get(lane_name) or {}
        lines.append(f"## {lane_name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        sc = block.get("scenario_compare") or {}
        for scenario, payload in sc.items():
            agg = payload.get("aggregate") or {}
            side = (payload.get("pooled_side_metrics") or {}).get("per_side") or {}
            lines.append(
                f"- `{scenario}`: bal_acc=`{agg.get('balanced_accuracy_mean')}` "
                f"CE1.5=`{((side.get('CE') or {}).get('hit_rate_1p5x'))}` "
                f"PE1.5=`{((side.get('PE') or {}).get('hit_rate_1p5x'))}`"
            )
            if str(scenario).startswith("adaptive"):
                lines.append(f"  - top CE features: `{payload.get('top_ce_features')}`")
                lines.append(f"  - top PE features: `{payload.get('top_pe_features')}`")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": now_iso(),
        "task": "Adaptive side-feature weighting research on pure CE/PE datasets.",
        "nifty_only_cepe": run_nifty_adaptive(),
        "balanced_stocks_cepe": run_stocks_adaptive(),
    }
    ts = now_ts()
    out_json = LOGS_DIR / f"side_adaptive_feature_weight_research_{ts}.json"
    out_md = LOGS_DIR / f"side_adaptive_feature_weight_research_{ts}.md"
    out_json.write_text(json.dumps(jsonify(report), indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
