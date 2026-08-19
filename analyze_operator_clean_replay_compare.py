#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from operator_clean.compact_replay import load_compact_replay_events
from operator_clean.feature_contract_resolver import resolve_feature_contract
from operator_clean.training_dataset import build_operator_clean_training_frame, split_symbol_stratified


def _import_xgboost() -> Any:
    try:
        import xgboost as xgb
    except Exception as exc:
        raise RuntimeError("xgboost is required for replay compare.") from exc
    return xgb


def _balanced_accuracy(actual: np.ndarray, pred: np.ndarray) -> float | None:
    mask = np.isin(actual, [0, 1]) & np.isin(pred, [0, 1])
    if int(mask.sum()) == 0:
        return None
    a = actual[mask]
    p = pred[mask]
    ce_mask = a == 1
    pe_mask = a == 0
    if int(ce_mask.sum()) == 0 or int(pe_mask.sum()) == 0:
        return None
    ce_recall = float((p[ce_mask] == 1).mean())
    pe_recall = float((p[pe_mask] == 0).mean())
    return (ce_recall + pe_recall) / 2.0


def _side_metrics(label_ce: np.ndarray, label_pe: np.ndarray, pred_side: np.ndarray) -> dict[str, float | int | None]:
    actual_ce = (label_ce == 1) & (label_pe == 0)
    actual_pe = (label_pe == 1) & (label_ce == 0)
    decisive = actual_ce | actual_pe

    actual_side = np.full(len(pred_side), -1, dtype=np.int8)
    actual_side[actual_ce] = 1
    actual_side[actual_pe] = 0

    pred_side_i = np.where(pred_side == "CE", 1, 0).astype(np.int8)
    bal_acc = _balanced_accuracy(actual_side, pred_side_i)

    wrong_pe_when_actual_ce = float((pred_side[actual_ce] == "PE").mean()) if int(actual_ce.sum()) else None
    wrong_ce_when_actual_pe = float((pred_side[actual_pe] == "CE").mean()) if int(actual_pe.sum()) else None
    decisive_acc = float((pred_side[decisive] == np.where(actual_ce[decisive], "CE", "PE")).mean()) if int(decisive.sum()) else None

    return {
        "rows": int(len(pred_side)),
        "decisive_rows": int(decisive.sum()),
        "actual_ce_rows": int(actual_ce.sum()),
        "actual_pe_rows": int(actual_pe.sum()),
        "balanced_accuracy_side": bal_acc,
        "decisive_accuracy": decisive_acc,
        "wrong_pe_when_actual_ce": wrong_pe_when_actual_ce,
        "wrong_ce_when_actual_pe": wrong_ce_when_actual_pe,
    }


def _chosen_hit_metrics(
    y_ce_1p5x: np.ndarray,
    y_pe_1p5x: np.ndarray,
    y_ce_2p0x: np.ndarray,
    y_pe_2p0x: np.ndarray,
    pred_side: np.ndarray,
) -> dict[str, float]:
    chosen_1p5 = np.where(pred_side == "CE", y_ce_1p5x, y_pe_1p5x)
    chosen_2p0 = np.where(pred_side == "CE", y_ce_2p0x, y_pe_2p0x)
    return {
        "chosen_hit_rate_1p5x": float(np.mean(chosen_1p5)),
        "chosen_hit_rate_2p0x": float(np.mean(chosen_2p0)),
    }


def _build_atm_series(
    db_path: Path,
    start_date: str,
    end_date: str,
    symbols: list[str],
    required_buckets: pd.DataFrame,
) -> dict[tuple[str, str], pd.DataFrame]:
    if required_buckets.empty:
        return {}
    sym_vals = ",".join([f"'{s}'" for s in symbols])
    query = f"""
        WITH required AS (
            SELECT
                UPPER(symbol) AS symbol,
                CAST(event_ts AS TIMESTAMP) AS event_ts
            FROM required_buckets
        ),
        ranked AS (
            SELECT
                UPPER(i.symbol) AS symbol,
                UPPER(i.option_type) AS side,
                r.event_ts AS event_ts,
                CAST(i.close AS DOUBLE) AS option_close,
                ROW_NUMBER() OVER (
                    PARTITION BY UPPER(i.symbol), UPPER(i.option_type), r.event_ts
                    ORDER BY
                        ABS(CAST(i.strike AS DOUBLE) - CAST(i.underlying_price AS DOUBLE)) ASC,
                        CAST(i.expiry_date AS DATE) ASC,
                        CAST(i.ts AS TIMESTAMP) DESC,
                        COALESCE(i.vol, 0) DESC,
                        COALESCE(i.oi, 0) DESC
                ) AS rn
            FROM intraday_options_data i
            INNER JOIN required r
                ON UPPER(i.symbol) = r.symbol
               AND time_bucket(INTERVAL '15 minutes', CAST(i.ts AS TIMESTAMP)) = r.event_ts
            WHERE CAST(i.date AS DATE) BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
              AND UPPER(i.symbol) IN ({sym_vals})
              AND i.close IS NOT NULL
              AND i.underlying_price IS NOT NULL
        )
        SELECT symbol, side, event_ts, option_close
        FROM ranked
        WHERE rn = 1
        ORDER BY symbol, side, event_ts
    """
    out: dict[tuple[str, str], pd.DataFrame] = {}
    with duckdb.connect(str(db_path), read_only=True) as conn:
        conn.register("required_buckets", required_buckets)
        df = conn.execute(query, [start_date, end_date]).fetchdf()
    if df.empty:
        return out
    df["event_ts"] = pd.to_datetime(df["event_ts"])
    for (symbol, side), grp in df.groupby(["symbol", "side"], sort=False):
        g = grp.sort_values("event_ts").reset_index(drop=True)
        out[(str(symbol), str(side))] = g[["event_ts", "option_close"]]
    return out


def _build_required_buckets(eval_df: pd.DataFrame, horizon_bars: int) -> pd.DataFrame:
    if eval_df.empty:
        return pd.DataFrame(columns=["symbol", "event_ts"])
    base = eval_df[["symbol", "event_ts"]].copy()
    base["symbol"] = base["symbol"].astype(str).str.upper()
    base["event_ts"] = pd.to_datetime(base["event_ts"]).dt.floor("15min")
    frames: list[pd.DataFrame] = []
    for k in range(0, int(horizon_bars) + 1):
        x = base.copy()
        if k > 0:
            x["event_ts"] = x["event_ts"] + pd.to_timedelta(15 * k, unit="m")
        frames.append(x[["symbol", "event_ts"]])
    out = pd.concat(frames, ignore_index=True).drop_duplicates()
    out = out.sort_values(["symbol", "event_ts"]).reset_index(drop=True)
    return out


def _path_metrics(
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    atm_series: dict[tuple[str, str], pd.DataFrame],
    horizon_bars: int,
) -> dict[str, float | int | None]:
    t1_mins: list[float] = []
    t2_mins: list[float] = []
    mae_before_t1: list[float] = []
    mae_before_t2: list[float] = []
    path_rows = 0

    for idx, row in eval_df.iterrows():
        side = str(pred_side[idx])
        key = (str(row["symbol"]).upper(), side)
        ser = atm_series.get(key)
        if ser is None or ser.empty:
            continue
        ts = pd.to_datetime(row["event_ts"])
        matches = np.where(ser["event_ts"].to_numpy() == ts)[0]
        if len(matches) == 0:
            continue
        pos = int(matches[-1])
        entry = float(row["ce_option_close"] if side == "CE" else row["pe_option_close"])
        if not np.isfinite(entry) or entry <= 0:
            continue
        fut = ser["option_close"].iloc[pos + 1 : pos + 1 + int(horizon_bars)].to_numpy(dtype=float)
        if len(fut) == 0:
            continue
        path_rows += 1
        ret = fut / entry - 1.0

        t1_idx = np.where(fut >= (1.5 * entry))[0]
        if len(t1_idx) > 0:
            j = int(t1_idx[0])
            t1_mins.append(float((j + 1) * 15))
            mae_before_t1.append(float(np.min(ret[:j]) if j > 0 else 0.0))

        t2_idx = np.where(fut >= (2.0 * entry))[0]
        if len(t2_idx) > 0:
            j = int(t2_idx[0])
            t2_mins.append(float((j + 1) * 15))
            mae_before_t2.append(float(np.min(ret[:j]) if j > 0 else 0.0))

    def _med(xs: list[float]) -> float | None:
        return float(np.median(xs)) if xs else None

    return {
        "rows_with_path": int(path_rows),
        "median_minutes_to_1p5x_hit": _med(t1_mins),
        "median_minutes_to_2p0x_hit": _med(t2_mins),
        "median_mae_before_1p5x_hit": _med(mae_before_t1),
        "median_mae_before_2p0x_hit": _med(mae_before_t2),
    }


def _load_challenger_pred(eval_df: pd.DataFrame, model_dir: Path) -> dict[str, Any]:
    xgb = _import_xgboost()
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    feature_contract = resolve_feature_contract(manifest.get("feature_contract"))

    ce_model = xgb.XGBClassifier()
    pe_model = xgb.XGBClassifier()
    ce_model.load_model(str(model_dir / "ce_1p5x_model.json"))
    pe_model.load_model(str(model_dir / "pe_1p5x_model.json"))

    feat = feature_contract.build_frame(eval_df.to_dict("records"))
    model_cols = [str(c) for c in (manifest.get("feature_columns") or feature_contract.feature_columns)]
    for col in model_cols:
        if col not in feat.columns:
            feat[col] = 0.0
    feat = feat[model_cols]
    ce_prob = ce_model.predict_proba(feat)[:, 1]
    pe_prob = pe_model.predict_proba(feat)[:, 1]
    side = np.where(ce_prob >= pe_prob, "CE", "PE")
    return {
        "side": side,
        "ce_prob": ce_prob,
        "pe_prob": pe_prob,
        "features": feat.reset_index(drop=True),
    }


def _slice_metrics(
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    y_ce_1p5: np.ndarray,
    y_pe_1p5: np.ndarray,
    y_ce_2p0: np.ndarray,
    y_pe_2p0: np.ndarray,
    atm_series: dict[tuple[str, str], pd.DataFrame],
    horizon_bars: int,
    mask: np.ndarray | None = None,
) -> dict[str, float | int | None]:
    if mask is None:
        mask = np.ones(len(eval_df), dtype=bool)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return {
            "rows": 0,
            "decisive_rows": 0,
            "actual_ce_rows": 0,
            "actual_pe_rows": 0,
            "balanced_accuracy_side": None,
            "decisive_accuracy": None,
            "wrong_pe_when_actual_ce": None,
            "wrong_ce_when_actual_pe": None,
            "chosen_hit_rate_1p5x": None,
            "chosen_hit_rate_2p0x": None,
            "rows_with_path": 0,
            "median_minutes_to_1p5x_hit": None,
            "median_minutes_to_2p0x_hit": None,
            "median_mae_before_1p5x_hit": None,
            "median_mae_before_2p0x_hit": None,
            "coverage": 0.0,
        }
    e = eval_df.iloc[idx].reset_index(drop=True)
    s = pred_side[idx]
    ce15 = y_ce_1p5[idx]
    pe15 = y_pe_1p5[idx]
    ce20 = y_ce_2p0[idx]
    pe20 = y_pe_2p0[idx]
    out: dict[str, float | int | None] = {}
    out.update(_side_metrics(ce15, pe15, s))
    out.update(_chosen_hit_metrics(ce15, pe15, ce20, pe20, s))
    out.update(_path_metrics(e, s, atm_series, horizon_bars))
    out["coverage"] = float(len(idx) / len(eval_df)) if len(eval_df) else 0.0
    return out


def _regime_labels(feat: pd.DataFrame, stress_threshold: float) -> pd.DataFrame:
    df = feat.copy()
    for col in (
        "session_open_drive_flag",
        "session_midday_flag",
        "session_close_drive_flag",
        "impact_depth_stress_norm",
        "fragility_norm",
        "execution_friction_norm",
        "replenishment_norm",
    ):
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    session_label = np.where(
        df["session_open_drive_flag"] >= 0.5,
        "open",
        np.where(
            df["session_close_drive_flag"] >= 0.5,
            "close",
            np.where(df["session_midday_flag"] >= 0.5, "mid", "unknown"),
        ),
    )
    stress_score = (
        0.40 * df["impact_depth_stress_norm"].to_numpy(dtype=float)
        + 0.25 * df["fragility_norm"].to_numpy(dtype=float)
        + 0.20 * df["execution_friction_norm"].to_numpy(dtype=float)
        + 0.15 * (1.0 - df["replenishment_norm"].to_numpy(dtype=float))
    )
    return pd.DataFrame(
        {
            "session_label": session_label,
            "stress_score": np.clip(stress_score, 0.0, 1.0),
            "is_stress": stress_score >= float(stress_threshold),
        }
    )


def _split_metrics(
    eval_df: pd.DataFrame,
    pred_side: np.ndarray,
    y_ce_1p5: np.ndarray,
    y_pe_1p5: np.ndarray,
    y_ce_2p0: np.ndarray,
    y_pe_2p0: np.ndarray,
    atm_series: dict[tuple[str, str], pd.DataFrame],
    horizon_bars: int,
    labels: pd.DataFrame,
) -> dict[str, Any]:
    out: dict[str, Any] = {"session": {}, "stress": {}}
    session_col = labels["session_label"].to_numpy()
    for session_name in ("open", "mid", "close", "unknown"):
        mask = session_col == session_name
        if int(mask.sum()) == 0:
            continue
        out["session"][session_name] = _slice_metrics(
            eval_df=eval_df,
            pred_side=pred_side,
            y_ce_1p5=y_ce_1p5,
            y_pe_1p5=y_pe_1p5,
            y_ce_2p0=y_ce_2p0,
            y_pe_2p0=y_pe_2p0,
            atm_series=atm_series,
            horizon_bars=horizon_bars,
            mask=mask,
        )
    stress_col = labels["is_stress"].to_numpy(dtype=bool)
    for name, mask in {
        "stress": stress_col,
        "normal": ~stress_col,
    }.items():
        if int(mask.sum()) == 0:
            continue
        out["stress"][name] = _slice_metrics(
            eval_df=eval_df,
            pred_side=pred_side,
            y_ce_1p5=y_ce_1p5,
            y_pe_1p5=y_pe_1p5,
            y_ce_2p0=y_ce_2p0,
            y_pe_2p0=y_pe_2p0,
            atm_series=atm_series,
            horizon_bars=horizon_bars,
            mask=mask,
        )
    out["stress"]["stress_rows"] = int(stress_col.sum())
    out["stress"]["normal_rows"] = int((~stress_col).sum())
    return out


def _stress_abstain_validation(
    pred_side: np.ndarray,
    ce_prob: np.ndarray,
    pe_prob: np.ndarray,
    y_ce_1p5: np.ndarray,
    y_pe_1p5: np.ndarray,
    y_ce_2p0: np.ndarray,
    y_pe_2p0: np.ndarray,
    is_stress: np.ndarray,
) -> dict[str, Any]:
    side_prob = np.maximum(ce_prob, pe_prob)
    margin = np.abs(ce_prob - pe_prob)
    stress = is_stress.astype(bool)
    rows = len(pred_side)
    stress_rows = int(stress.sum())

    prob_grid = [0.55, 0.58, 0.60, 0.62, 0.65]
    margin_grid = [0.03, 0.05, 0.07, 0.10]
    grid: list[dict[str, float | int | None]] = []
    for p_thr in prob_grid:
        for m_thr in margin_grid:
            stress_accept = (side_prob >= p_thr) & (margin >= m_thr)
            accept = (~stress) | stress_accept
            accepted = int(accept.sum())
            if accepted == 0:
                continue
            s = pred_side[accept]
            ce15 = y_ce_1p5[accept]
            pe15 = y_pe_1p5[accept]
            ce20 = y_ce_2p0[accept]
            pe20 = y_pe_2p0[accept]
            m_side = _side_metrics(ce15, pe15, s)
            m_hit = _chosen_hit_metrics(ce15, pe15, ce20, pe20, s)
            cov = float(accepted / rows) if rows else 0.0
            stress_cov = float(int(stress_accept.sum()) / stress_rows) if stress_rows else None
            # Utility favors 1.5x capture with controlled abstain.
            utility = (
                float(m_hit["chosen_hit_rate_1p5x"]) * 1.0
                + float(m_hit["chosen_hit_rate_2p0x"]) * 0.5
                - (1.0 - cov) * 0.25
            )
            grid.append(
                {
                    "stress_min_side_prob": float(p_thr),
                    "stress_min_margin": float(m_thr),
                    "accepted_rows": int(accepted),
                    "overall_coverage": cov,
                    "stress_coverage": stress_cov,
                    "balanced_accuracy_side": m_side["balanced_accuracy_side"],
                    "decisive_accuracy": m_side["decisive_accuracy"],
                    "wrong_pe_when_actual_ce": m_side["wrong_pe_when_actual_ce"],
                    "wrong_ce_when_actual_pe": m_side["wrong_ce_when_actual_pe"],
                    "chosen_hit_rate_1p5x": m_hit["chosen_hit_rate_1p5x"],
                    "chosen_hit_rate_2p0x": m_hit["chosen_hit_rate_2p0x"],
                    "utility": float(utility),
                }
            )
    if not grid:
        return {"grid": [], "recommended": None}
    ranked = sorted(grid, key=lambda r: (float(r["utility"]), float(r["chosen_hit_rate_1p5x"])), reverse=True)
    return {"grid": ranked, "recommended": ranked[0]}


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay compare baseline side score vs operator-clean challenger.")
    ap.add_argument("--db-path", default="data/nifty_options_master.duckdb")
    ap.add_argument("--compact-replay-parquet", default="", help="Optional compact replay parquet to bypass raw DuckDB frame rebuild.")
    ap.add_argument("--challenger-model-dir", required=True)
    ap.add_argument("--start-date", default="2026-03-18")
    ap.add_argument("--end-date", default="2026-04-17")
    ap.add_argument("--symbols", default="NIFTY,BANKNIFTY,SENSEX")
    ap.add_argument("--horizon-bars", type=int, default=4)
    ap.add_argument(
        "--embargo-bars",
        type=int,
        default=-1,
        help="Purge this many 15m bars before validation/test splits; default=horizon-bars.",
    )
    ap.add_argument("--stress-threshold", type=float, default=0.65)
    args = ap.parse_args()

    db_path = Path(str(args.db_path)).expanduser().resolve()
    model_dir = Path(str(args.challenger_model_dir)).expanduser().resolve()
    symbols = [s.strip().upper() for s in str(args.symbols).split(",") if s.strip()]

    if str(args.compact_replay_parquet or "").strip():
        frame = load_compact_replay_events(
            args.compact_replay_parquet,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=symbols,
            horizon_bars=int(args.horizon_bars),
            ensure_sample_weights_present=False,
        )
    else:
        frame = build_operator_clean_training_frame(
            db_path=db_path,
            start_date=args.start_date,
            end_date=args.end_date,
            symbols=symbols,
            horizon_bars=int(args.horizon_bars),
        )
    if frame.empty:
        raise RuntimeError("No rows in replay frame for requested range/symbols.")

    embargo_bars = int(args.horizon_bars) if int(args.embargo_bars) < 0 else int(args.embargo_bars)
    split = split_symbol_stratified(frame, embargo_bars=embargo_bars)
    eval_df = split["test"].reset_index(drop=True)
    if eval_df.empty:
        raise RuntimeError("No test rows in replay split.")

    baseline_side = np.where(
        pd.to_numeric(eval_df["ce_trade_score_final"], errors="coerce").fillna(50.0).to_numpy()
        >= pd.to_numeric(eval_df["pe_trade_score_final"], errors="coerce").fillna(50.0).to_numpy(),
        "CE",
        "PE",
    )
    challenger_pred = _load_challenger_pred(eval_df, model_dir=model_dir)
    challenger_side = challenger_pred["side"]
    challenger_ce_prob = np.asarray(challenger_pred["ce_prob"], dtype=float)
    challenger_pe_prob = np.asarray(challenger_pred["pe_prob"], dtype=float)
    feat = challenger_pred["features"]
    labels = _regime_labels(feat, stress_threshold=float(args.stress_threshold))

    y_ce_1p5 = eval_df["y_ce_1p5x"].to_numpy(dtype=np.int8)
    y_pe_1p5 = eval_df["y_pe_1p5x"].to_numpy(dtype=np.int8)
    y_ce_2p0 = eval_df["y_ce_2p0x"].to_numpy(dtype=np.int8)
    y_pe_2p0 = eval_df["y_pe_2p0x"].to_numpy(dtype=np.int8)

    required_buckets = _build_required_buckets(eval_df, int(args.horizon_bars))
    atm_series = _build_atm_series(
        db_path=db_path,
        start_date=str(args.start_date),
        end_date=str(args.end_date),
        symbols=symbols,
        required_buckets=required_buckets,
    )

    baseline = _slice_metrics(
        eval_df=eval_df,
        pred_side=baseline_side,
        y_ce_1p5=y_ce_1p5,
        y_pe_1p5=y_pe_1p5,
        y_ce_2p0=y_ce_2p0,
        y_pe_2p0=y_pe_2p0,
        atm_series=atm_series,
        horizon_bars=int(args.horizon_bars),
    )
    challenger = _slice_metrics(
        eval_df=eval_df,
        pred_side=challenger_side,
        y_ce_1p5=y_ce_1p5,
        y_pe_1p5=y_pe_1p5,
        y_ce_2p0=y_ce_2p0,
        y_pe_2p0=y_pe_2p0,
        atm_series=atm_series,
        horizon_bars=int(args.horizon_bars),
    )
    baseline_splits = _split_metrics(
        eval_df=eval_df,
        pred_side=baseline_side,
        y_ce_1p5=y_ce_1p5,
        y_pe_1p5=y_pe_1p5,
        y_ce_2p0=y_ce_2p0,
        y_pe_2p0=y_pe_2p0,
        atm_series=atm_series,
        horizon_bars=int(args.horizon_bars),
        labels=labels,
    )
    challenger_splits = _split_metrics(
        eval_df=eval_df,
        pred_side=challenger_side,
        y_ce_1p5=y_ce_1p5,
        y_pe_1p5=y_pe_1p5,
        y_ce_2p0=y_ce_2p0,
        y_pe_2p0=y_pe_2p0,
        atm_series=atm_series,
        horizon_bars=int(args.horizon_bars),
        labels=labels,
    )
    stress_validation = _stress_abstain_validation(
        pred_side=challenger_side,
        ce_prob=challenger_ce_prob,
        pe_prob=challenger_pe_prob,
        y_ce_1p5=y_ce_1p5,
        y_pe_1p5=y_pe_1p5,
        y_ce_2p0=y_ce_2p0,
        y_pe_2p0=y_pe_2p0,
        is_stress=labels["is_stress"].to_numpy(dtype=bool),
    )

    def _delta(key: str) -> float | None:
        a = baseline.get(key)
        b = challenger.get(key)
        if a is None or b is None:
            return None
        return float(b) - float(a)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scope": {
            "db_path": str(db_path),
            "challenger_model_dir": str(model_dir),
            "start_date": str(args.start_date),
            "end_date": str(args.end_date),
            "symbols": symbols,
            "horizon_bars": int(args.horizon_bars),
            "embargo_bars": int(embargo_bars),
            "stress_threshold": float(args.stress_threshold),
            "split_rows": {k: int(len(v)) for k, v in split.items()},
        },
        "baseline_score_argmax": baseline,
        "challenger_xgb_argmax": challenger,
        "regime_splits": {
            "baseline_score_argmax": baseline_splits,
            "challenger_xgb_argmax": challenger_splits,
        },
        "stress_abstain_validation_challenger": stress_validation,
        "challenger_probability_summary": {
            "ce_prob_mean": float(np.mean(challenger_ce_prob)),
            "pe_prob_mean": float(np.mean(challenger_pe_prob)),
            "side_prob_mean": float(np.mean(np.maximum(challenger_ce_prob, challenger_pe_prob))),
            "margin_mean": float(np.mean(np.abs(challenger_ce_prob - challenger_pe_prob))),
        },
        "delta_challenger_minus_baseline": {
            "balanced_accuracy_side": _delta("balanced_accuracy_side"),
            "decisive_accuracy": _delta("decisive_accuracy"),
            "wrong_pe_when_actual_ce": _delta("wrong_pe_when_actual_ce"),
            "wrong_ce_when_actual_pe": _delta("wrong_ce_when_actual_pe"),
            "chosen_hit_rate_1p5x": _delta("chosen_hit_rate_1p5x"),
            "chosen_hit_rate_2p0x": _delta("chosen_hit_rate_2p0x"),
            "median_minutes_to_1p5x_hit": _delta("median_minutes_to_1p5x_hit"),
            "median_minutes_to_2p0x_hit": _delta("median_minutes_to_2p0x_hit"),
            "median_mae_before_1p5x_hit": _delta("median_mae_before_1p5x_hit"),
            "median_mae_before_2p0x_hit": _delta("median_mae_before_2p0x_hit"),
        },
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = Path("logs") / f"operator_clean_replay_compare_{ts}.json"
    out_md = Path("logs") / f"operator_clean_replay_compare_{ts}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = []
    md.append("# Operator-Clean Replay Compare")
    md.append("")
    md.append(f"- generated_at: `{report['generated_at']}`")
    md.append(f"- challenger_model_dir: `{model_dir}`")
    md.append(f"- window: `{args.start_date} -> {args.end_date}`")
    md.append(f"- symbols: `{','.join(symbols)}`")
    md.append("")
    md.append("## Baseline")
    md.append(json.dumps(baseline, indent=2))
    md.append("")
    md.append("## Challenger")
    md.append(json.dumps(challenger, indent=2))
    md.append("")
    md.append("## Delta (challenger - baseline)")
    md.append(json.dumps(report["delta_challenger_minus_baseline"], indent=2))
    md.append("")
    md.append("## Regime Splits")
    md.append(json.dumps(report["regime_splits"], indent=2))
    md.append("")
    md.append("## Stress Abstain Validation (challenger)")
    md.append(json.dumps(report["stress_abstain_validation_challenger"], indent=2))
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")

    latest_json = Path("logs") / "operator_clean_replay_compare_latest.json"
    latest_md = Path("logs") / "operator_clean_replay_compare_latest.md"
    latest_json.write_text(out_json.read_text(encoding="utf-8"), encoding="utf-8")
    latest_md.write_text(out_md.read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({"ok": True, "report_json": str(out_json), "report_md": str(out_md)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
