#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sandbox_eod15m_side_weight_fusion_research as fusion
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"

LABEL_TO_ID = {"CE": 0, "PE": 1}
ID_TO_LABEL = {v: k for k, v in LABEL_TO_ID.items()}

CAPS = {
    "broad": 1.0,
    "moderate_30pct": 0.30,
    "strict_20pct": 0.20,
    "ultra_10pct": 0.10,
}
MIN_SELECTED = {
    "broad": 12,
    "moderate_30pct": 8,
    "strict_20pct": 5,
    "ultra_10pct": 3,
}
MARGIN_GRID = [0.00, 0.03, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20]
LAYER_CONF_GRID = [0.00, 0.05]
AGREEMENT_MODES = (
    "none",
    "two_of_three",
    "fifteen_eod_core",
    "fifteen_eod_core_1m_not_opposite",
    "fifteen_eod_core_1m_confirm",
)

WEIGHT_SEARCH = {
    "index_all": [
        (0.0, 0.75, 0.25),
        (0.1, 0.4, 0.5),
        (0.1, 0.5, 0.4),
        (0.2, 0.3, 0.5),
        (0.2, 0.4, 0.4),
        (0.3, 0.3, 0.4),
        (0.3, 0.4, 0.3),
        (0.4, 0.2, 0.4),
    ],
    "index_nifty_only": [
        (0.0, 0.75, 0.25),
        (0.0, 0.5, 0.5),
        (0.1, 0.4, 0.5),
        (0.1, 0.5, 0.4),
        (0.2, 0.3, 0.5),
        (0.2, 0.4, 0.4),
        (0.3, 0.3, 0.4),
    ],
    "stocks_all": [
        (0.0, 0.75, 0.25),
        (0.1, 0.6, 0.3),
        (0.2, 0.8, 0.0),
        (0.2, 0.7, 0.1),
        (0.3, 0.7, 0.0),
        (0.3, 0.6, 0.1),
        (0.4, 0.5, 0.1),
    ],
    "stocks_balanced_ge3": [
        (0.0, 0.75, 0.25),
        (0.2, 0.8, 0.0),
        (0.4, 0.2, 0.4),
        (0.5, 0.0, 0.5),
        (0.6, 0.0, 0.4),
        (0.6, 0.2, 0.2),
    ],
}


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _candidate_pool(dataset_name: str) -> List[Tuple[float, float, float]]:
    vals = WEIGHT_SEARCH.get(dataset_name)
    if vals:
        return list(vals)
    return list(fusion._candidate_pool())


def _coverage(df: pd.DataFrame) -> Dict[str, Any]:
    return jsonify(
        {
            "events": int(len(df)),
            "date_min": str(df["date"].min()) if not df.empty else None,
            "date_max": str(df["date"].max()) if not df.empty else None,
            "symbols": int(df["symbol"].nunique()) if not df.empty else 0,
            "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if "label" in df.columns else {},
            "gap_regimes": {str(k): int(v) for k, v in df["gap_regime"].value_counts().to_dict().items()} if "gap_regime" in df.columns else {},
        }
    )


def _layer_side_and_conf(proba_pe: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
    p = pd.to_numeric(proba_pe, errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    side = np.where(p >= 0.5, "PE", "CE").astype(object)
    conf = np.abs(p - 0.5)
    return side, conf


def _selected_preds(
    df: pd.DataFrame,
    *,
    w_opt: float,
    w_15: float,
    w_eod: float,
    margin: float,
    agreement_mode: str,
    layer_conf_min: float,
    require_regime_align: bool,
) -> np.ndarray:
    p_opt = pd.to_numeric(df["proba_option_pe"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    p_15 = pd.to_numeric(df["proba_intraday_pe"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    p_eod = pd.to_numeric(df["proba_eod_pe"], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
    p = float(w_opt) * p_opt + float(w_15) * p_15 + float(w_eod) * p_eod

    pred = np.full(len(df), "NONE", dtype=object)
    pred[p >= 0.5 + float(margin)] = "PE"
    pred[p <= 0.5 - float(margin)] = "CE"

    opt_side, opt_conf = _layer_side_and_conf(pd.Series(p_opt))
    i15_side, i15_conf = _layer_side_and_conf(pd.Series(p_15))
    eod_side, eod_conf = _layer_side_and_conf(pd.Series(p_eod))

    opt_match = (opt_side == pred) & (opt_conf >= float(layer_conf_min))
    i15_match = (i15_side == pred) & (i15_conf >= float(layer_conf_min))
    eod_match = (eod_side == pred) & (eod_conf >= float(layer_conf_min))
    opt_opp = (pred != "NONE") & (opt_side != pred) & (opt_conf >= float(layer_conf_min))

    if agreement_mode == "none":
        agree_mask = np.ones(len(df), dtype=bool)
    elif agreement_mode == "two_of_three":
        agree_mask = (opt_match.astype(int) + i15_match.astype(int) + eod_match.astype(int)) >= 2
    elif agreement_mode == "fifteen_eod_core":
        agree_mask = i15_match & eod_match
    elif agreement_mode == "fifteen_eod_core_1m_not_opposite":
        agree_mask = i15_match & eod_match & (~opt_opp)
    elif agreement_mode == "fifteen_eod_core_1m_confirm":
        agree_mask = i15_match & eod_match & opt_match
    else:
        raise ValueError(f"Unknown agreement mode: {agreement_mode}")

    if require_regime_align:
        gap = df["gap_regime"].astype(str).to_numpy(dtype=object)
        regime_ok = np.where(
            gap == "gap_up",
            pred == "CE",
            np.where(gap == "gap_down", pred == "PE", True),
        ).astype(bool)
    else:
        regime_ok = np.ones(len(df), dtype=bool)

    selected = (pred != "NONE") & agree_mask & regime_ok
    out = np.full(len(df), "NONE", dtype=object)
    out[selected] = pred[selected]
    return out


def _candidate_metrics(fold_frames: Sequence[pd.DataFrame], preds_by_fold: Sequence[np.ndarray]) -> Dict[str, Any]:
    fold_rows: List[Dict[str, Any]] = []
    pooled_frames: List[pd.DataFrame] = []
    pooled_preds: List[str] = []
    pooled_hit13: List[float] = []
    pooled_hit15: List[float] = []
    pooled_hit20: List[float] = []
    pooled_t15: List[float] = []
    pooled_mae15: List[float] = []

    for df, pred in zip(fold_frames, preds_by_fold):
        pred = np.asarray(pred, dtype=object)
        mask = pred != "NONE"
        sel = df.loc[mask].copy().reset_index(drop=True)
        sel_preds = pred[mask].tolist()
        row: Dict[str, Any] = {
            "selected": int(mask.sum()),
            "fold_events": int(len(df)),
            "signal_rate": float(mask.mean()) if len(df) else 0.0,
        }
        if not sel.empty:
            summary = summarize_predicted_side_trades(sel, sel_preds, tags=("1p3x", "1p5x", "2p0x"), minutes_tag="1p5x")
            row["accuracy"] = float(summary.get("overall_accuracy") or 0.0)
            fold_hit13: List[float] = []
            fold_hit15: List[float] = []
            fold_hit20: List[float] = []
            mins = [
                float(sel.iloc[i]["ce_minutes_to_1p5x"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_minutes_to_1p5x"])
                for i in range(len(sel))
                if pd.notna(sel.iloc[i]["ce_minutes_to_1p5x"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_minutes_to_1p5x"])
            ]
            mae = [
                float(sel.iloc[i]["ce_mae_before_1p5x_pct"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_mae_before_1p5x_pct"])
                for i in range(len(sel))
                if pd.notna(sel.iloc[i]["ce_mae_before_1p5x_pct"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_mae_before_1p5x_pct"])
            ]
            for i in range(len(sel)):
                h13 = float(sel.iloc[i]["ce_hit_1p3x"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_hit_1p3x"])
                h15 = float(sel.iloc[i]["ce_hit_1p5x"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_hit_1p5x"])
                h20 = float(sel.iloc[i]["ce_hit_2p0x"] if sel_preds[i] == "CE" else sel.iloc[i]["pe_hit_2p0x"])
                fold_hit13.append(h13)
                fold_hit15.append(h15)
                fold_hit20.append(h20)
                pooled_hit13.append(h13)
                pooled_hit15.append(h15)
                pooled_hit20.append(h20)
            pooled_t15.extend(mins)
            pooled_mae15.extend(mae)
            row["chosen_side_hit_rate_1p3x"] = float(np.mean(np.asarray(fold_hit13, dtype=np.float64))) if fold_hit13 else 0.0
            row["chosen_side_hit_rate_1p5x"] = float(np.mean(np.asarray(fold_hit15, dtype=np.float64))) if fold_hit15 else 0.0
            row["chosen_side_hit_rate_2p0x"] = float(np.mean(np.asarray(fold_hit20, dtype=np.float64))) if fold_hit20 else 0.0
            row["median_minutes_to_1p5x"] = float(np.median(np.asarray(mins, dtype=np.float64))) if mins else None
            row["mae_before_1p5x_median_pct"] = float(np.median(np.asarray(mae, dtype=np.float64))) if mae else None
            pooled_frames.append(sel)
            pooled_preds.extend(sel_preds)
        else:
            row["accuracy"] = 0.0
            row["chosen_side_hit_rate_1p3x"] = 0.0
            row["chosen_side_hit_rate_1p5x"] = 0.0
            row["chosen_side_hit_rate_2p0x"] = 0.0
            row["median_minutes_to_1p5x"] = None
            row["mae_before_1p5x_median_pct"] = None
        fold_rows.append(row)

    pooled_summary: Dict[str, Any] = {}
    pooled_selected = int(sum(int(r["selected"]) for r in fold_rows))
    total_events = int(sum(int(r["fold_events"]) for r in fold_rows))
    signal_rate = float(pooled_selected / total_events) if total_events else 0.0
    if pooled_frames:
        pooled_df = pd.concat(pooled_frames, ignore_index=True)
        pooled_summary = summarize_predicted_side_trades(
            pooled_df,
            pooled_preds,
            tags=("1p3x", "1p5x", "2p0x"),
            minutes_tag="1p5x",
        )
    pooled_summary["selected"] = pooled_selected
    pooled_summary["events"] = total_events
    pooled_summary["signal_rate"] = signal_rate
    pooled_summary["folds_with_selection"] = int(sum(1 for r in fold_rows if int(r["selected"]) > 0))
    pooled_summary["folds_total"] = int(len(fold_rows))
    pooled_summary["fold_signal_rate_mean"] = float(np.mean([float(r["signal_rate"]) for r in fold_rows])) if fold_rows else 0.0
    pooled_summary["fold_hit_rate_1p5x_mean"] = float(np.mean([float(r["chosen_side_hit_rate_1p5x"]) for r in fold_rows])) if fold_rows else 0.0
    pooled_summary["fold_accuracy_mean"] = float(np.mean([float(r["accuracy"]) for r in fold_rows])) if fold_rows else 0.0
    pooled_summary["chosen_side_hit_rate_1p3x"] = float(np.mean(np.asarray(pooled_hit13, dtype=np.float64))) if pooled_hit13 else 0.0
    pooled_summary["chosen_side_hit_rate_1p5x"] = float(np.mean(np.asarray(pooled_hit15, dtype=np.float64))) if pooled_hit15 else 0.0
    pooled_summary["chosen_side_hit_rate_2p0x"] = float(np.mean(np.asarray(pooled_hit20, dtype=np.float64))) if pooled_hit20 else 0.0
    pooled_summary["chosen_side_median_minutes_to_1p5x"] = float(np.median(np.asarray(pooled_t15, dtype=np.float64))) if pooled_t15 else None
    pooled_summary["chosen_side_mae_before_1p5x_median_pct"] = float(np.median(np.asarray(pooled_mae15, dtype=np.float64))) if pooled_mae15 else None
    return {"pooled": jsonify(pooled_summary), "folds": jsonify(fold_rows)}


def _candidate_score(metrics: Dict[str, Any]) -> float:
    pooled = metrics.get("pooled") or {}
    return float(
        0.45 * float(pooled.get("chosen_side_hit_rate_1p5x") or 0.0)
        + 0.25 * float(pooled.get("chosen_side_hit_rate_2p0x") or 0.0)
        + 0.10 * float(pooled.get("chosen_side_hit_rate_1p3x") or 0.0)
        + 0.10 * float(pooled.get("overall_accuracy") or 0.0)
        + 0.05 * float((pooled.get("folds_with_selection") or 0) / max(1, int(pooled.get("folds_total") or 1)))
        + 0.05 * float(1.0 - float(pooled.get("signal_rate") or 0.0))
    )


def _sort_key(cand: Dict[str, Any]) -> Tuple[float, float, float, float, int]:
    pooled = cand["metrics"]["pooled"]
    return (
        float(cand["score"]),
        float(pooled.get("chosen_side_hit_rate_1p5x") or 0.0),
        float(pooled.get("chosen_side_hit_rate_2p0x") or 0.0),
        float(pooled.get("overall_accuracy") or 0.0),
        -int(pooled.get("selected") or 0),
    )


def _search_dataset(
    frame: pd.DataFrame,
    *,
    name: str,
    option_cols: Sequence[str],
    intraday_cols: Sequence[str],
    eod_cols: Sequence[str],
) -> Dict[str, Any]:
    print(f"[stage] search dataset={name}")
    frame = frame.copy().sort_values(["date", "symbol", "event_ts"]).reset_index(drop=True)
    fold_frames = fusion._prepare_folds(
        frame,
        option_cols=option_cols,
        intraday_cols=intraday_cols,
        eod_cols=eod_cols,
    )
    if not fold_frames:
        return {"dataset": name, "error": "Too few unique dates after filtering", "coverage": _coverage(frame)}

    best_by_cap: Dict[str, Optional[Dict[str, Any]]] = {k: None for k in CAPS}
    tested = 0

    for w_opt, w_15, w_eod in _candidate_pool(name):
        for margin in MARGIN_GRID:
            for agreement_mode in AGREEMENT_MODES:
                for layer_conf in LAYER_CONF_GRID:
                    for regime_align in (False, True):
                        preds = [
                            _selected_preds(
                                df,
                                w_opt=w_opt,
                                w_15=w_15,
                                w_eod=w_eod,
                                margin=margin,
                                agreement_mode=agreement_mode,
                                layer_conf_min=layer_conf,
                                require_regime_align=regime_align,
                            )
                            for df in fold_frames
                        ]
                        metrics = _candidate_metrics(fold_frames, preds)
                        pooled = metrics["pooled"]
                        tested += 1
                        score = _candidate_score(metrics)
                        cand = {
                            "params": {
                                "weights": {"option_1m": w_opt, "intraday_15m": w_15, "eod_prev": w_eod},
                                "margin": float(margin),
                                "agreement_mode": agreement_mode,
                                "layer_conf_min": float(layer_conf),
                                "require_regime_align": bool(regime_align),
                            },
                            "metrics": metrics,
                            "score": roundish(score, 6),
                        }
                        for cap_name, cap_val in CAPS.items():
                            if float(pooled.get("signal_rate") or 0.0) > float(cap_val):
                                continue
                            if int(pooled.get("selected") or 0) < int(MIN_SELECTED[cap_name]):
                                continue
                            cur = best_by_cap.get(cap_name)
                            if cur is None or _sort_key(cand) > _sort_key(cur):
                                best_by_cap[cap_name] = cand
    print(f"[stage] done dataset={name} tested={tested}")

    return jsonify(
        {
            "dataset": name,
            "coverage": _coverage(frame),
            "tested_candidates": int(tested),
            "best_by_signal_cap": best_by_cap,
        }
    )


def build_report() -> Dict[str, Any]:
    eod_ctx = fusion._load_prev_eod_context()

    print("[stage] build index events")
    index_events = fusion.build_index_events_extended()
    index_events = fusion._enrich_with_eod(index_events, eod_ctx, gap_col="gap_pct")
    index_nifty = index_events.loc[index_events["symbol"] == "NIFTY"].copy().reset_index(drop=True)

    print("[stage] build stock events")
    stock_events = fusion.stk_cepe.build_stock_cepe_events()
    stock_events = fusion._enrich_with_eod(stock_events, eod_ctx, gap_col="ul_gap_from_prev_close_pct")
    balanced_symbols = (
        stock_events.groupby(["symbol", "label"]).size().unstack(fill_value=0).reset_index()
        .loc[lambda x: (x.get("CE", 0) >= 3) & (x.get("PE", 0) >= 3), "symbol"]
        .astype(str)
        .tolist()
    )
    stock_balanced = stock_events.loc[stock_events["symbol"].isin(balanced_symbols)].copy().reset_index(drop=True)

    results = {
        "index_all": {"note": "skipped_in_strict_primary_lane_run"},
        "stocks_all": {"note": "skipped_in_strict_primary_lane_run"},
        "index_nifty_only": _search_dataset(
            index_nifty,
            name="index_nifty_only",
            option_cols=fusion.idx_cepe.OPTION_FEATURES,
            intraday_cols=fusion.INDEX_INTRADAY_FEATURES,
            eod_cols=fusion.EOD_PREV_FEATURES,
        ),
        "stocks_balanced_ge3": _search_dataset(
            stock_balanced,
            name="stocks_balanced_ge3",
            option_cols=fusion.stk_cepe.OPTION_FEATURES,
            intraday_cols=fusion.STOCK_INTRADAY_FEATURES,
            eod_cols=fusion.EOD_PREV_FEATURES,
        ),
    }
    return jsonify(
        {
            "generated_at": now_iso(),
            "task": "Strict low-signal multitimeframe research using 1m option layer + 15m intraday context + previous-day EOD prior, ranked for low signal and high 1.3x/1.5x/2.0x capture.",
            "caps": CAPS,
            "agreement_modes": list(AGREEMENT_MODES),
        "notes": {
            "thesis": "Use EOD as bias, 15m as structure, and 1m as trigger/confirm layer rather than equal-weight raw fusion.",
            "primary_honest_lanes": {
                "index": "index_nifty_only",
                "stocks": "stocks_balanced_ge3",
            },
            "selection": "Each candidate can emit CE, PE, or NONE; low-signal ranking is done under explicit signal-rate caps.",
        },
        "results": results,
        }
    )


def _md_side_block(side_block: Dict[str, Any]) -> str:
    if not side_block:
        return "n/a"
    return (
        f"sel={side_block.get('selected')} "
        f"acc={side_block.get('accuracy')} "
        f"1.3x={side_block.get('hit_rate_1p3x')} "
        f"1.5x={side_block.get('hit_rate_1p5x')} "
        f"2.0x={side_block.get('hit_rate_2p0x')}"
    )


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Strict Low-Signal Multitimeframe Research")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Notes: `{report.get('notes')}`")
    lines.append("")

    for name in ("index_nifty_only", "stocks_balanced_ge3"):
        block = (report.get("results") or {}).get(name) or {}
        lines.append(f"## {name}")
        lines.append(f"- Coverage: `{block.get('coverage')}`")
        if block.get("error"):
            lines.append(f"- Error: `{block.get('error')}`")
            lines.append("")
            continue
        lines.append(f"- Tested candidates: `{block.get('tested_candidates')}`")
        bests = block.get("best_by_signal_cap") or {}
        for cap_name in ("broad", "moderate_30pct", "strict_20pct", "ultra_10pct"):
            best = bests.get(cap_name) or {}
            if not best:
                lines.append(f"- `{cap_name}`: no candidate met support cap")
                continue
            pooled = ((best.get("metrics") or {}).get("pooled") or {})
            lines.append(
                f"- `{cap_name}`: params=`{best.get('params')}` "
                f"selected=`{pooled.get('selected')}` signal_rate=`{pooled.get('signal_rate')}` "
                f"acc=`{pooled.get('overall_accuracy')}` score=`{best.get('score')}`"
            )
            lines.append(
                f"  chosen-side CE=`{_md_side_block(((pooled.get('per_side') or {}).get('CE') or {}))}` "
                f"| PE=`{_md_side_block(((pooled.get('per_side') or {}).get('PE') or {}))}`"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    print("[stage] build report start")
    report = build_report()
    ts = now_ts()
    out_json = LOGS_DIR / f"multiframe_low_signal_quality_research_{ts}.json"
    out_md = LOGS_DIR / f"multiframe_low_signal_quality_research_{ts}.md"
    latest_json = LOGS_DIR / "multiframe_low_signal_quality_research_latest.json"
    latest_md = LOGS_DIR / "multiframe_low_signal_quality_research_latest.md"
    txt_json = json.dumps(report, indent=2)
    txt_md = to_markdown(report)
    out_json.write_text(txt_json, encoding="utf-8")
    out_md.write_text(txt_md, encoding="utf-8")
    latest_json.write_text(txt_json, encoding="utf-8")
    latest_md.write_text(txt_md, encoding="utf-8")
    print(str(out_md))
    print(str(out_json))
    print(str(latest_md))
    print(str(latest_json))


if __name__ == "__main__":
    main()
