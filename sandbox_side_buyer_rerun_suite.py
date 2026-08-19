#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

import sandbox_cepe_futures_include_exclude_research as cepe_fut
import sandbox_cepe_open_bias_issue_research as open_bias
import sandbox_contract_1p3_1p5_2x_findings_research as contract_findings
import sandbox_data_feed_live_adaptive_research as feed_live
import sandbox_data_feed_buyer_mode_correction_research as feed_fix
import sandbox_futures_ma_regime_research as futreg
import sandbox_stocks_cepe_underlying_include_exclude_research as stocks_cepe
from side_buyer_eval_utils import jsonify, roundish, summarize_predicted_side_trades, summarize_side_truth, top_pct_hit_rates


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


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


def _required_trade_cols(tags: Sequence[str], minutes_tag: Optional[str]) -> List[str]:
    cols = ["symbol", "date", "event_ts", "label"]
    for side in ("ce", "pe"):
        for tag in tags:
            cols.append(f"{side}_hit_{tag}")
        if minutes_tag is not None:
            cols.append(f"{side}_minutes_to_{minutes_tag}")
        cols.append(f"{side}_mae_before_1p5x_pct")
    return cols


def _run_side_compare(
    frame: pd.DataFrame,
    *,
    scenarios: Mapping[str, Sequence[str]],
    fit_predict_fn,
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
    for scenario, feature_cols in scenarios.items():
        fold_metrics: List[Dict[str, Any]] = []
        pooled_parts: List[pd.DataFrame] = []
        for train_idx, test_idx in tscv.split(unique_dates):
            train_dates = set(unique_dates[train_idx].tolist())
            test_dates = set(unique_dates[test_idx].tolist())
            train_df = frame.loc[frame["date"].isin(train_dates)].copy().reset_index(drop=True)
            test_df = frame.loc[frame["date"].isin(test_dates)].copy().reset_index(drop=True)
            if train_df.empty or test_df.empty:
                continue
            pred = fit_predict_fn(train_df, test_df, feature_cols)
            metrics = evaluate_fn(test_df, pred)
            fold_metrics.append(metrics)
            tmp = test_df[trade_cols].copy()
            tmp["pred_label"] = [id_to_label[int(x)] for x in np.asarray(pred, dtype=np.int64)]
            pooled_parts.append(tmp)

        pooled_side = {}
        if pooled_parts:
            pooled = pd.concat(pooled_parts, ignore_index=True)
            pooled_side = summarize_predicted_side_trades(
                pooled,
                pooled["pred_label"].astype(str).tolist(),
                tags=tags,
                minutes_tag=minutes_tag,
            )
        out[str(scenario)] = {
            "aggregate": _aggregate_metric_rows(fold_metrics),
            "pooled_side_metrics": pooled_side,
        }
    return jsonify(out)


def run_feed_side_rerun() -> Dict[str, Any]:
    days: Dict[str, Any] = {}
    for path in feed_live.FEED_FILES:
        feed = feed_live.load_feed(path)
        events = list(feed.get("events") or [])
        by_contract, _ = feed_fix.build_future_indexes(events)

        first_underlying: Dict[str, float] = {}
        latest_underlying: Dict[str, float] = {}
        rows: List[Dict[str, Any]] = []
        for ev in events:
            sym = str(ev.symbol)
            if sym not in first_underlying:
                first_underlying[sym] = float(ev.underlying)
            latest_underlying[sym] = float(ev.underlying)
            base_score = float(ev.base_score)
            overlay_score = float(
                feed_fix.market_state_overlay_score(
                    ev,
                    first_underlying_by_symbol=first_underlying,
                    latest_underlying_by_symbol=latest_underlying,
                )
            )
            fast_ret = feed_fix.event_max_return(ev, by_contract, horizon_sec=1800)
            hold_ret = feed_fix.event_max_return(ev, by_contract) if str(ev.ts_iso)[11:16] <= "12:00" else None
            rows.append(
                {
                    "symbol": ev.symbol,
                    "symbol_type": ev.symbol_type,
                    "side": ev.side,
                    "base_score": base_score,
                    "overlay_score": overlay_score,
                    "fast_hit_1p5x": None if fast_ret is None else float(fast_ret >= 0.50),
                    "hold_hit_1p3x": None if hold_ret is None else float(hold_ret >= 0.30),
                    "hold_hit_1p5x": None if hold_ret is None else float(hold_ret >= 0.50),
                }
            )
        df = pd.DataFrame(rows)
        side_blocks: Dict[str, Any] = {}
        for side in ("CE", "PE"):
            g = df.loc[df["side"] == side].copy().reset_index(drop=True)
            if g.empty:
                continue
            side_blocks[side] = {
                "fast_exact_30m_1p5": {
                    "truth": {"samples": int(len(g)), "hit_rate_1p5x": roundish(pd.to_numeric(g["fast_hit_1p5x"], errors="coerce").mean())},
                    "base": top_pct_hit_rates(g["base_score"].tolist(), g["fast_hit_1p5x"].tolist()),
                    "overlay": top_pct_hit_rates(g["overlay_score"].tolist(), g["fast_hit_1p5x"].tolist()),
                },
                "hold_to_eod_le12_1p3": {
                    "truth": {"samples": int(pd.to_numeric(g["hold_hit_1p3x"], errors="coerce").notna().sum()), "hit_rate_1p3x": roundish(pd.to_numeric(g["hold_hit_1p3x"], errors="coerce").mean())},
                    "base": top_pct_hit_rates(g["base_score"].tolist(), g["hold_hit_1p3x"].tolist()),
                    "overlay": top_pct_hit_rates(g["overlay_score"].tolist(), g["hold_hit_1p3x"].tolist()),
                },
                "hold_to_eod_le12_1p5": {
                    "truth": {"samples": int(pd.to_numeric(g["hold_hit_1p5x"], errors="coerce").notna().sum()), "hit_rate_1p5x": roundish(pd.to_numeric(g["hold_hit_1p5x"], errors="coerce").mean())},
                    "base": top_pct_hit_rates(g["base_score"].tolist(), g["hold_hit_1p5x"].tolist()),
                    "overlay": top_pct_hit_rates(g["overlay_score"].tolist(), g["hold_hit_1p5x"].tolist()),
                },
                "hold_to_eod_le12_by_symbol_type_1p5": {
                    symbol_type: {
                        "samples": int(len(ss)),
                        "hit_rate_1p5x": roundish(pd.to_numeric(ss["hold_hit_1p5x"], errors="coerce").mean()),
                    }
                    for symbol_type, ss in g.groupby("symbol_type", sort=False)
                },
            }
        days[str(feed.get("date"))] = {
            "feed_file": str(path),
            "events": int(len(df)),
            "side_blocks": side_blocks,
        }
    return jsonify({"days": days})


def run_open_bias_side_rerun() -> Dict[str, Any]:
    options = open_bias.load_options_1m()
    panel = open_bias.build_underlying_panel(options)
    day = open_bias.build_day_features(panel)
    frame = open_bias.build_entry_frame(options, day)
    policies = [
        "always_ce",
        "always_pe",
        "gap_continuation",
        "gap_mean_reversion",
        "open_continuation",
        "open_mean_reversion",
        "clean_break_continuation",
        "dirty_break_mean_reversion",
        "gap_down_clean_break_pe",
        "gap_up_clean_break_ce",
        "gap_down_reversal_ce",
        "gap_up_reversal_pe",
        "strong_gap_continuation",
    ]
    policy_stats: Dict[str, Any] = {}
    top_ce: List[Dict[str, Any]] = []
    top_pe: List[Dict[str, Any]] = []
    for policy in policies:
        x = frame.copy()
        x["chosen_side"] = x.apply(lambda r: open_bias._choose_policy_side(r, policy), axis=1)
        x = x.loc[x["chosen_side"].notna()].copy().reset_index(drop=True)
        if x.empty:
            continue
        side_metrics = summarize_predicted_side_trades(
            x,
            x["chosen_side"].astype(str).tolist(),
            tags=("1p3x", "1p5x", "2p0x"),
            minutes_tag="1p5x",
        )
        policy_stats[policy] = {
            "sample": int(len(x)),
            "overall_accuracy": side_metrics.get("overall_accuracy"),
            "per_side": side_metrics.get("per_side"),
        }
        ce_block = (side_metrics.get("per_side") or {}).get("CE") or {}
        pe_block = (side_metrics.get("per_side") or {}).get("PE") or {}
        if int(ce_block.get("selected", 0)) > 0:
            top_ce.append(
                {
                    "policy": policy,
                    "selected": int(ce_block.get("selected", 0)),
                    "hit_rate_1p3x": ce_block.get("hit_rate_1p3x"),
                    "hit_rate_1p5x": ce_block.get("hit_rate_1p5x"),
                    "hit_rate_2p0x": ce_block.get("hit_rate_2p0x"),
                    "accuracy": ce_block.get("accuracy"),
                }
            )
        if int(pe_block.get("selected", 0)) > 0:
            top_pe.append(
                {
                    "policy": policy,
                    "selected": int(pe_block.get("selected", 0)),
                    "hit_rate_1p3x": pe_block.get("hit_rate_1p3x"),
                    "hit_rate_1p5x": pe_block.get("hit_rate_1p5x"),
                    "hit_rate_2p0x": pe_block.get("hit_rate_2p0x"),
                    "accuracy": pe_block.get("accuracy"),
                }
            )
    top_ce = sorted(top_ce, key=lambda r: (float(r.get("hit_rate_1p5x") or 0.0), float(r.get("hit_rate_1p3x") or 0.0), int(r.get("selected") or 0)), reverse=True)[:8]
    top_pe = sorted(top_pe, key=lambda r: (float(r.get("hit_rate_1p5x") or 0.0), float(r.get("hit_rate_1p3x") or 0.0), int(r.get("selected") or 0)), reverse=True)[:8]
    return jsonify(
        {
            "coverage": {
                "events": int(len(frame)),
                "date_min": str(frame["date"].min()),
                "date_max": str(frame["date"].max()),
                "events_by_segment": {str(k): int(v) for k, v in frame["segment"].value_counts().to_dict().items()},
            },
            "policy_stats": policy_stats,
            "top_ce_policies": top_ce,
            "top_pe_policies": top_pe,
        }
    )


def run_contract_findings_side_rerun() -> Dict[str, Any]:
    con = duckdb.connect(str(contract_findings.DB_PATH), read_only=True)
    try:
        panel = contract_findings._load_underlying_panel(con)
        opt = contract_findings._load_contract_panel(con)
        prev_eod = contract_findings._load_prev_eod(con)
    finally:
        con.close()

    day = contract_findings._build_day_features(panel)
    day = day.merge(prev_eod, on=["symbol", "d"], how="left")
    day = contract_findings._add_breadth(day)
    opp = contract_findings._day_contract_opportunity(day, opt)
    x = day.merge(opp, on=["symbol", "d"], how="left").sort_values(["symbol", "d"]).reset_index(drop=True)

    rules = {
        "open_abs_q70": x["open_abs_pct"] >= x["open_abs_q70"],
        "open_low_flip_q30": x["open_flip_rate"] <= x["open_flip_q30"],
        "open_vol_ratio_q70": x["open_vol_ratio20"] >= x["open_vol_ratio_q70"],
        "open_imb_q70": x["open_imb_abs"] >= x["open_imb_q70"],
        "break_present": x["break_side"] != 0,
        "break_clean_no_reentry": (x["break_side"] != 0) & (x["reentry_1015"] == 0),
        "fifteen_m_align": x["post_break_15m_align"] == 1,
        "one_h_accel": x["accel_1h"] == 1,
        "eod_prev_trend_align_break": (x["break_side"] != 0) & (x["prev_trend_sign"] == x["break_side"]),
        "eod_prev_absret_high_q70": x["prev_absret1"] >= x["eod_prev_absret_q70"],
        "breadth_consensus_high_q80": x["breadth_consensus_break"] >= x["breadth_q80"],
        "combo_old_findings_core": (
            (x["open_abs_pct"] >= x["open_abs_q70"])
            & (x["open_flip_rate"] <= x["open_flip_q30"])
            & (x["open_vol_ratio20"] >= x["open_vol_ratio_q70"])
            & (x["break_side"] != 0)
        ),
        "combo_multiframe_full": (
            (x["open_abs_pct"] >= x["open_abs_q70"])
            & (x["open_flip_rate"] <= x["open_flip_q30"])
            & (x["break_side"] != 0)
            & (x["post_break_15m_align"] == 1)
            & (x["accel_1h"] == 1)
            & (x["prev_trend_sign"] == x["break_side"])
        ),
    }

    side_report: Dict[str, Any] = {}
    for side, mask in {"CE": x["break_side"] > 0, "PE": x["break_side"] < 0}.items():
        g = x.loc[mask].copy().reset_index(drop=True)
        targets: Dict[str, Any] = {}
        for tag in ("1p3x", "1p5x", "2p0x"):
            hit_col = f"hit_dir_{tag}"
            ttm_col = f"ttm_dir_{tag}_min"
            lifts = contract_findings._lift_block(g, hit_col, rules, min_support=6)
            top_rules = []
            for rule_name, payload in (((lifts.get("rules") or {}) if isinstance(lifts, dict) else {}) or {}).items():
                top_rules.append(
                    {
                        "rule": rule_name,
                        "signals": int((payload or {}).get("signals", 0)),
                        "rate": (payload or {}).get("rate"),
                        "lift": (payload or {}).get("lift"),
                    }
                )
            top_rules = sorted(top_rules, key=lambda r: (float(r.get("lift") or 0.0), float(r.get("rate") or 0.0), int(r.get("signals") or 0)), reverse=True)[:8]
            targets[tag] = {
                "sample_days": int(len(g)),
                "baseline_dir_rate": roundish(pd.to_numeric(g[hit_col], errors="coerce").fillna(0.0).mean()),
                "median_ttm_dir_min": roundish(pd.to_numeric(g[ttm_col], errors="coerce").dropna().median()) if ttm_col in g.columns else None,
                "top_rules": top_rules,
            }
        side_report[side] = targets
    return jsonify(
        {
            "coverage": {
                "day_rows": int(len(x)),
                "period_start": str(x["d"].min()),
                "period_end": str(x["d"].max()),
                "ce_break_days": int((x["break_side"] > 0).sum()),
                "pe_break_days": int((x["break_side"] < 0).sum()),
            },
            "side_targets": side_report,
        }
    )


def run_regime_side_rerun() -> Dict[str, Any]:
    fut15 = futreg.add_futures_features(futreg.load_futures_15m())
    options = futreg.load_options_1m()
    events = futreg.build_event_frame(fut15, options)
    feature_needed = futreg.BASE_FEATURES + futreg.REGIME_NUMERIC_FEATURES + futreg.REGIME_ONEHOT_FEATURES
    events = events.loc[events[feature_needed].notna().all(axis=1)].copy().reset_index(drop=True)

    truth_by_state: Dict[str, Any] = {}
    for state, g in events.groupby("market_state", sort=False):
        truth_by_state[str(state)] = {
            "sample": int(len(g)),
            "ce_buyer": summarize_side_truth(g, side="CE", tags=("1p5x", "2p0x"), minutes_tag="1p5x"),
            "pe_buyer": summarize_side_truth(g, side="PE", tags=("1p5x", "2p0x"), minutes_tag="1p5x"),
        }

    scenarios = {
        "baseline_no_regime": {"feature_cols": futreg.BASE_FEATURES, "mode": "global_model"},
        "regime_rule_only": {"feature_cols": [], "mode": "rule"},
        "baseline_plus_regime_features": {"feature_cols": futreg.BASE_FEATURES + futreg.REGIME_NUMERIC_FEATURES + futreg.REGIME_ONEHOT_FEATURES, "mode": "global_model"},
        "regime_specialist_models": {"feature_cols": futreg.BASE_FEATURES, "mode": "specialists"},
    }
    unique_dates = np.asarray(sorted(pd.Series(events["date"]).drop_duplicates().tolist()))
    tscv = TimeSeriesSplit(n_splits=4)
    scenario_out: Dict[str, Any] = {}
    trade_cols = _required_trade_cols(("1p5x", "2p0x"), "1p5x")

    for name, cfg in scenarios.items():
        fold_metrics: List[Dict[str, Any]] = []
        pooled_parts: List[pd.DataFrame] = []
        for train_idx, test_idx in tscv.split(unique_dates):
            train_dates = set(unique_dates[train_idx].tolist())
            test_dates = set(unique_dates[test_idx].tolist())
            train_df = events.loc[events["date"].isin(train_dates)].copy().reset_index(drop=True)
            test_df = events.loc[events["date"].isin(test_dates)].copy().reset_index(drop=True)
            if train_df.empty or test_df.empty:
                continue
            if cfg["mode"] == "rule":
                pred = futreg._predict_regime_rule(test_df["market_state"])
            elif cfg["mode"] == "specialists":
                pred = futreg._fit_predict_specialists(train_df, test_df, cfg["feature_cols"])
            else:
                pred = futreg._fit_predict_global_model(train_df, test_df, cfg["feature_cols"])
            metrics = futreg._evaluate_predictions(test_df, pred)
            fold_metrics.append(metrics)
            tmp = test_df[trade_cols].copy()
            tmp["pred_label"] = [futreg.ID_TO_LABEL[int(x)] for x in np.asarray(pred, dtype=np.int64)]
            pooled_parts.append(tmp)
        pooled_side = {}
        if pooled_parts:
            pooled = pd.concat(pooled_parts, ignore_index=True)
            pooled_side = summarize_predicted_side_trades(
                pooled,
                pooled["pred_label"].astype(str).tolist(),
                tags=("1p5x", "2p0x"),
                minutes_tag="1p5x",
            )
        scenario_out[name] = {
            "aggregate": _aggregate_metric_rows(fold_metrics),
            "pooled_side_metrics": pooled_side,
        }

    return jsonify(
        {
            "coverage": {
                "events": int(len(events)),
                "date_min": str(events["date"].min()),
                "date_max": str(events["date"].max()),
                "symbols": int(events["symbol"].nunique()),
            },
            "truth_by_market_state": truth_by_state,
            "scenario_compare": scenario_out,
        }
    )


def run_cepe_futures_side_rerun() -> Dict[str, Any]:
    frame = cepe_fut.build_cepe_only_events()
    feature_cols = cepe_fut.OPTION_FEATURES + cepe_fut.FUTURES_FEATURES
    frame = frame.loc[frame[feature_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    datasets = {
        "all_cepe": frame,
        "nifty_only_cepe": frame.loc[frame["symbol"] == "NIFTY"].copy().reset_index(drop=True),
    }
    scenarios = {
        "option_only": cepe_fut.OPTION_FEATURES,
        "futures_only": cepe_fut.FUTURES_FEATURES,
        "option_plus_futures": cepe_fut.OPTION_FEATURES + cepe_fut.FUTURES_FEATURES,
    }
    out: Dict[str, Any] = {}
    for name, df in datasets.items():
        out[name] = {
            "coverage": {
                "events": int(len(df)),
                "date_min": str(df["date"].min()) if not df.empty else None,
                "date_max": str(df["date"].max()) if not df.empty else None,
                "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if not df.empty else {},
            },
            "truth": {
                "ce_buyer": summarize_side_truth(df, side="CE", tags=("1p5x", "2p0x"), minutes_tag="1p5x") if not df.empty else {},
                "pe_buyer": summarize_side_truth(df, side="PE", tags=("1p5x", "2p0x"), minutes_tag="1p5x") if not df.empty else {},
            },
            "scenario_compare": _run_side_compare(
                df,
                scenarios=scenarios,
                fit_predict_fn=cepe_fut._fit_predict,
                evaluate_fn=cepe_fut._evaluate,
                id_to_label=cepe_fut.ID_TO_LABEL,
                tags=("1p5x", "2p0x"),
                minutes_tag="1p5x",
            ) if not df.empty else {"error": "empty dataset"},
        }
    return jsonify(out)


def run_stocks_cepe_side_rerun() -> Dict[str, Any]:
    frame = stocks_cepe.build_stock_cepe_events()
    symbol_dummies = pd.get_dummies(frame["symbol"], prefix="sym", dtype=float)
    frame = pd.concat([frame, symbol_dummies], axis=1)
    control_features = list(symbol_dummies.columns)
    use_cols = control_features + stocks_cepe.OPTION_FEATURES + stocks_cepe.UNDERLYING_FEATURES
    frame = frame.loc[frame[use_cols].notna().all(axis=1)].copy().reset_index(drop=True)
    label_pivot = (
        frame.groupby(["symbol", "label"]).size().unstack(fill_value=0).reindex(columns=["CE", "PE"], fill_value=0)
    )
    balanced_ge3_symbols = [str(sym) for sym, row in label_pivot.iterrows() if int(row["CE"]) >= 3 and int(row["PE"]) >= 3]
    balanced = frame.loc[frame["symbol"].isin(balanced_ge3_symbols)].copy().reset_index(drop=True)
    datasets = {
        "all_stocks_cepe": frame,
        "balanced_ge3_stocks_cepe": balanced,
    }
    scenarios = {
        "option_only": control_features + stocks_cepe.OPTION_FEATURES,
        "underlying_only_paper_style": control_features + stocks_cepe.UNDERLYING_FEATURES,
        "option_plus_underlying": control_features + stocks_cepe.OPTION_FEATURES + stocks_cepe.UNDERLYING_FEATURES,
    }
    out: Dict[str, Any] = {
        "balanced_ge3_symbols": balanced_ge3_symbols,
    }
    for name, df in datasets.items():
        out[name] = {
            "coverage": {
                "events": int(len(df)),
                "date_min": str(df["date"].min()) if not df.empty else None,
                "date_max": str(df["date"].max()) if not df.empty else None,
                "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()} if not df.empty else {},
            },
            "truth": {
                "ce_buyer": summarize_side_truth(df, side="CE", tags=("1p3x", "1p5x", "2p0x"), minutes_tag="1p5x") if not df.empty else {},
                "pe_buyer": summarize_side_truth(df, side="PE", tags=("1p3x", "1p5x", "2p0x"), minutes_tag="1p5x") if not df.empty else {},
            },
            "scenario_compare": _run_side_compare(
                df,
                scenarios=scenarios,
                fit_predict_fn=stocks_cepe._fit_predict,
                evaluate_fn=stocks_cepe._evaluate,
                id_to_label=stocks_cepe.ID_TO_LABEL,
                tags=("1p3x", "1p5x", "2p0x"),
                minutes_tag="1p5x",
            ) if (not df.empty and df["date"].nunique() >= 8) else {"error": "too few rows or dates"},
        }
    return jsonify(out)


def to_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Side-Buyer Worthy Rerun Suite")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append("- Scope: worthy reruns under strict `CE buyer` / `PE buyer` lens across feed and pure-data studies.")
    lines.append("")

    feed = report.get("feed_side_rerun") or {}
    lines.append("## Feed")
    for d, payload in (feed.get("days") or {}).items():
        lines.append(f"- `{d}`:")
        for side in ("CE", "PE"):
            block = ((payload.get("side_blocks") or {}).get(side) or {})
            hold = ((block.get("hold_to_eod_le12_1p5") or {}).get("truth") or {})
            fast = ((block.get("fast_exact_30m_1p5") or {}).get("truth") or {})
            lines.append(
                f"  - `{side}` fast1.5=`{fast.get('hit_rate_1p5x')}` hold1.5=`{hold.get('hit_rate_1p5x')}`"
            )
    lines.append("")

    ob = report.get("open_bias_side_rerun") or {}
    lines.append("## Open Bias")
    for title, rows in (("Top CE policies", ob.get("top_ce_policies") or []), ("Top PE policies", ob.get("top_pe_policies") or [])):
        lines.append(f"- {title}:")
        for row in rows[:4]:
            lines.append(
                f"  - `{row.get('policy')}` sel=`{row.get('selected')}` hit1.5=`{row.get('hit_rate_1p5x')}` hit2.0=`{row.get('hit_rate_2p0x')}`"
            )
    lines.append("")

    cf = report.get("contract_findings_side_rerun") or {}
    lines.append("## Contract Findings")
    for side in ("CE", "PE"):
        block = ((cf.get("side_targets") or {}).get(side) or {}).get("1p5x") or {}
        top = block.get("top_rules") or []
        if top:
            lines.append(
                f"- `{side}` best 1.5x rule: `{top[0].get('rule')}` lift=`{top[0].get('lift')}` rate=`{top[0].get('rate')}`"
            )
    lines.append("")

    regime = report.get("futures_regime_side_rerun") or {}
    lines.append("## Futures Regime")
    for state, block in (regime.get("truth_by_market_state") or {}).items():
        ce = (block.get("ce_buyer") or {}).get("hit_rate_1p5x")
        pe = (block.get("pe_buyer") or {}).get("hit_rate_1p5x")
        lines.append(f"- `{state}` truth: CE1.5=`{ce}` PE1.5=`{pe}`")
    lines.append("")

    fut = report.get("cepe_futures_side_rerun") or {}
    lines.append("## Futures Include/Exclude")
    nifty = fut.get("nifty_only_cepe") or {}
    nifty_sc = nifty.get("scenario_compare") or {}
    for scenario in ("option_only", "futures_only", "option_plus_futures"):
        agg = ((nifty_sc.get(scenario) or {}).get("aggregate") or {})
        side = ((nifty_sc.get(scenario) or {}).get("pooled_side_metrics") or {}).get("per_side") or {}
        lines.append(
            f"- `{scenario}` bal_acc=`{agg.get('balanced_accuracy_mean')}` CE1.5=`{((side.get('CE') or {}).get('hit_rate_1p5x'))}` PE1.5=`{((side.get('PE') or {}).get('hit_rate_1p5x'))}`"
        )
    lines.append("")

    st = report.get("stocks_cepe_side_rerun") or {}
    lines.append("## Stocks Underlying Include/Exclude")
    bal = st.get("balanced_ge3_stocks_cepe") or {}
    bal_sc = bal.get("scenario_compare") or {}
    for scenario in ("option_only", "underlying_only_paper_style", "option_plus_underlying"):
        agg = ((bal_sc.get(scenario) or {}).get("aggregate") or {})
        side = ((bal_sc.get(scenario) or {}).get("pooled_side_metrics") or {}).get("per_side") or {}
        lines.append(
            f"- `{scenario}` bal_acc=`{agg.get('balanced_accuracy_mean')}` CE1.5=`{((side.get('CE') or {}).get('hit_rate_1p5x'))}` PE1.5=`{((side.get('PE') or {}).get('hit_rate_1p5x'))}`"
        )
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at": now_iso(),
        "task": "Worthy side-buyer reruns across feed and pure-data studies.",
        "feed_side_rerun": run_feed_side_rerun(),
        "open_bias_side_rerun": run_open_bias_side_rerun(),
        "contract_findings_side_rerun": run_contract_findings_side_rerun(),
        "futures_regime_side_rerun": run_regime_side_rerun(),
        "cepe_futures_side_rerun": run_cepe_futures_side_rerun(),
        "stocks_cepe_side_rerun": run_stocks_cepe_side_rerun(),
    }

    ts = now_ts()
    out_json = LOGS_DIR / f"side_buyer_rerun_suite_{ts}.json"
    out_md = LOGS_DIR / f"side_buyer_rerun_suite_{ts}.md"
    out_json.write_text(json.dumps(jsonify(report), indent=2), encoding="utf-8")
    out_md.write_text(to_markdown(report), encoding="utf-8")
    print(str(out_md))
    print(str(out_json))


if __name__ == "__main__":
    main()
