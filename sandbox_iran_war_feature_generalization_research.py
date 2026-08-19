#!/usr/bin/env python3
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sandbox_cepe_formula_fibo_volume_research as formula


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
WAR_START = date(2026, 2, 28)


def now_iso() -> str:
    return datetime.now().isoformat()


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not np.isfinite(val):
            return None
        return round(val, 6)
    if isinstance(obj, (datetime, date, pd.Timestamp)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def safe_mean(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def _dataset_meta(df: pd.DataFrame) -> Dict[str, Any]:
    dates = sorted(pd.Series(df["date"]).drop_duplicates().tolist())
    return {
        "rows": int(len(df)),
        "dates": int(len(dates)),
        "date_list": [str(d) for d in dates],
        "label_counts": {str(k): int(v) for k, v in df["label"].value_counts().to_dict().items()},
    }


def _top_feature_union(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    top_n_each: int = 8,
) -> Dict[str, Any]:
    ce_feats = formula._fit_importance(df, feature_cols, "ce_hit_1p5x", top_n=top_n_each)
    pe_feats = formula._fit_importance(df, feature_cols, "pe_hit_1p5x", top_n=top_n_each)
    union_order: List[str] = []
    seen = set()
    for row in ce_feats + pe_feats:
        feat = str(row["feature"])
        if feat not in seen:
            seen.add(feat)
            union_order.append(feat)
    return {
        "ce_top": ce_feats,
        "pe_top": pe_feats,
        "union": union_order,
    }


def _router_compare(
    df: pd.DataFrame,
    feature_map: Mapping[str, Sequence[str]],
) -> Dict[str, Any]:
    safe_map: Dict[str, Sequence[str]] = {}
    out: Dict[str, Any] = {}
    for name, cols in feature_map.items():
        if len(list(cols)) == 0:
            out[name] = {"supported": False, "rows": int(len(df)), "dates": int(df["date"].nunique() if not df.empty else 0)}
        else:
            safe_map[name] = cols
    if safe_map:
        out.update(formula.run_router_family_suite(df, safe_map))
    return out


def _side_compare(
    df: pd.DataFrame,
    feature_map: Mapping[str, Sequence[str]],
    target_col: str,
    mode: str,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, cols in feature_map.items():
        if len(list(cols)) == 0:
            out[name] = {"supported": False, "rows": int(len(df)), "dates": int(df["date"].nunique() if not df.empty else 0)}
        else:
            out[name] = formula.run_side_task(df, cols, target_col, mode)
    return out


def _leader(block: Mapping[str, Any], metric: str, reverse: bool = True) -> Optional[Dict[str, Any]]:
    rows = []
    for family, metrics in block.items():
        if not bool(metrics.get("supported")):
            continue
        val = metrics.get(metric)
        if val is None:
            continue
        rows.append({"family": family, metric: val})
    if not rows:
        return None
    rows.sort(key=lambda r: float(r[metric]), reverse=reverse)
    return rows[0]


def build_report(summary: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Iran-War Regime Feature Generalization Research")
    lines.append("")
    lines.append(f"- Generated: `{summary['generated_at']}`")
    lines.append("- Current-world clarification:")
    lines.append("  - Used `2026-02-28` as the war-window start, based on recent reporting about the Israeli strike on Iran beginning that phase of the conflict.")
    lines.append("  - As of `2026-03-14`, that is about two weeks, not one month.")
    for src in summary["sources"]:
        lines.append(f"  - [{src['label']}]({src['url']})")
    lines.append("")

    lines.append("## Local Window Coverage")
    for seg, meta in summary["coverage"].items():
        lines.append(f"### {seg}")
        lines.append(f"- war_window: rows={meta['war']['rows']} dates={meta['war']['dates']} dates={meta['war']['date_list']}")
        lines.append(f"- pre_war: rows={meta['pre']['rows']} dates={meta['pre']['dates']} dates={meta['pre']['date_list']}")
        lines.append("")

    lines.append("## War-Window Top Features")
    for seg, block in summary["top_features"].items():
        lines.append(f"### {seg}")
        ce_line = ", ".join([f"{r['feature']} ({r['importance']})" for r in block["war"]["ce_top"][:6]]) if block["war"]["ce_top"] else "none"
        pe_line = ", ".join([f"{r['feature']} ({r['importance']})" for r in block["war"]["pe_top"][:6]]) if block["war"]["pe_top"] else "none"
        lines.append(f"- war CE top: {ce_line}")
        lines.append(f"- war PE top: {pe_line}")
        lines.append(f"- war union features: {block['war']['union']}")
        pre_ce = ", ".join([f"{r['feature']} ({r['importance']})" for r in block["pre"]["ce_top"][:6]]) if block["pre"]["ce_top"] else "none"
        pre_pe = ", ".join([f"{r['feature']} ({r['importance']})" for r in block["pre"]["pe_top"][:6]]) if block["pre"]["pe_top"] else "none"
        lines.append(f"- pre CE top: {pre_ce}")
        lines.append(f"- pre PE top: {pre_pe}")
        lines.append("")

    lines.append("## Router Backtests")
    for seg, blocks in summary["router_tests"].items():
        lines.append(f"### {seg}")
        for test_name, test_block in blocks.items():
            lead = _leader(test_block, "chosen_side_hit_rate_1p5x_mean", reverse=True)
            if not lead:
                lines.append(f"- `{test_name}`: unsupported")
                continue
            metrics = test_block[lead["family"]]
            lines.append(
                f"- `{test_name}` best: `{lead['family']}` -> "
                f"`1.5x={metrics.get('chosen_side_hit_rate_1p5x_mean')}`, "
                f"`2.0x={metrics.get('chosen_side_hit_rate_2p0x_mean')}`, "
                f"`bal_acc={metrics.get('balanced_accuracy_mean')}`"
            )
        lines.append("")

    lines.append("## Side Task Checks")
    for seg, blocks in summary["task_tests"].items():
        lines.append(f"### {seg}")
        for task_name, test_block in blocks.items():
            lead = _leader(test_block, "roc_auc_mean", reverse=True)
            if lead:
                lines.append(f"- `{task_name}` best: `{lead['family']}` -> `roc_auc={lead['roc_auc_mean']}`")
        lines.append("")

    lines.append("## Verdict")
    for item in summary["verdict"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    generated_at = now_iso()
    ts = now_ts()

    index_router = formula._index_router_dataset()
    stock_router = formula._stock_router_dataset()

    index_router, index_formula = formula._add_formula_features(index_router)
    stock_router, stock_formula = formula._add_formula_features(stock_router)

    stock_symbol_dummies = list(stock_router.attrs.get("symbol_dummy_cols", []))
    base_index = list(formula.cepe_fut.OPTION_FEATURES)
    base_stock = stock_symbol_dummies + list(formula.stocks_cepe.OPTION_FEATURES) + list(formula.stocks_cepe.UNDERLYING_FEATURES)

    index_universe = list(dict.fromkeys(base_index + index_formula["distance_connection"] + index_formula["volume_ratio"] + index_formula["fibo_levels"] + index_formula["fibo_intervals"] + index_formula["control_levels"] + index_formula["control_intervals"]))
    stock_universe = list(dict.fromkeys(base_stock + stock_formula["distance_connection"] + stock_formula["volume_ratio"] + stock_formula["fibo_levels"] + stock_formula["fibo_intervals"] + stock_formula["control_levels"] + stock_formula["control_intervals"]))

    index_clean = formula._clean_complete(index_router, index_universe)
    stock_clean = formula._clean_complete(stock_router, stock_universe)

    index_war = index_clean.loc[index_clean["date"] >= WAR_START].copy().reset_index(drop=True)
    index_pre = index_clean.loc[index_clean["date"] < WAR_START].copy().reset_index(drop=True)
    stock_war = stock_clean.loc[stock_clean["date"] >= WAR_START].copy().reset_index(drop=True)
    stock_pre = stock_clean.loc[stock_clean["date"] < WAR_START].copy().reset_index(drop=True)

    top_features = {
        "index_nifty_only": {
            "war": _top_feature_union(index_war, index_universe),
            "pre": _top_feature_union(index_pre, index_universe),
        },
        "stocks_all_usable": {
            "war": _top_feature_union(stock_war, stock_universe),
            "pre": _top_feature_union(stock_pre, stock_universe),
        },
    }

    router_tests = {
        "index_nifty_only": {
            "war_window": _router_compare(
                index_war,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
            ),
            "pre_war": _router_compare(
                index_pre,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
            ),
        },
        "stocks_all_usable": {
            "war_window": _router_compare(
                stock_war,
                {
                    "base": base_stock,
                    "war_top_union": top_features["stocks_all_usable"]["war"]["union"],
                    "pre_top_union": top_features["stocks_all_usable"]["pre"]["union"],
                },
            ),
            "pre_war": _router_compare(
                stock_pre,
                {
                    "base": base_stock,
                    "war_top_union": top_features["stocks_all_usable"]["war"]["union"],
                    "pre_top_union": top_features["stocks_all_usable"]["pre"]["union"],
                },
            ),
        },
    }

    task_tests = {
        "index_nifty_only": {
            "war_pe_hit_1p5x": _side_compare(
                index_war,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
                "pe_hit_1p5x",
                "classification",
            ),
            "pre_pe_hit_1p5x": _side_compare(
                index_pre,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
                "pe_hit_1p5x",
                "classification",
            ),
            "war_ce_hit_1p5x": _side_compare(
                index_war,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
                "ce_hit_1p5x",
                "classification",
            ),
            "pre_ce_hit_1p5x": _side_compare(
                index_pre,
                {
                    "base": base_index,
                    "war_top_union": top_features["index_nifty_only"]["war"]["union"],
                    "pre_top_union": top_features["index_nifty_only"]["pre"]["union"],
                },
                "ce_hit_1p5x",
                "classification",
            ),
        },
        "stocks_all_usable": {
            "war_pe_hit_1p5x": _side_compare(
                stock_war,
                {
                    "base": base_stock,
                    "war_top_union": top_features["stocks_all_usable"]["war"]["union"],
                    "pre_top_union": top_features["stocks_all_usable"]["pre"]["union"],
                },
                "pe_hit_1p5x",
                "classification",
            ),
            "pre_pe_hit_1p5x": _side_compare(
                stock_pre,
                {
                    "base": base_stock,
                    "war_top_union": top_features["stocks_all_usable"]["war"]["union"],
                    "pre_top_union": top_features["stocks_all_usable"]["pre"]["union"],
                },
                "pe_hit_1p5x",
                "classification",
            ),
        },
    }

    verdict: List[str] = []
    idx_war_router_best = _leader(router_tests["index_nifty_only"]["war_window"], "chosen_side_hit_rate_1p5x_mean")
    idx_pre_router_best = _leader(router_tests["index_nifty_only"]["pre_war"], "chosen_side_hit_rate_1p5x_mean")
    stk_war_router_best = _leader(router_tests["stocks_all_usable"]["war_window"], "chosen_side_hit_rate_1p5x_mean")
    stk_pre_router_best = _leader(router_tests["stocks_all_usable"]["pre_war"], "chosen_side_hit_rate_1p5x_mean")

    if idx_war_router_best:
        verdict.append(
            f"Index war-window best router family was `{idx_war_router_best['family']}`; if that is not `war_top_union`, then war-regime top features did not beat base even inside the war window."
        )
    if idx_pre_router_best:
        verdict.append(
            f"Index pre-war backtest best router family was `{idx_pre_router_best['family']}`; this is the main generalization check for whether war-picked features survive backward."
        )
    if stk_war_router_best:
        verdict.append(
            f"Stocks war-window best router family was `{stk_war_router_best['family']}`; stock evidence is weaker because the post-`2026-02-28` local window has only {len(sorted(stock_war['date'].unique().tolist()))} dates."
        )
    if stk_pre_router_best:
        verdict.append(
            f"Stocks pre-war best router family was `{stk_pre_router_best['family']}`; use this over war-window-only intuition because the older sample is larger."
        )
    verdict.append("Because the war-window local sample is small, treat feature importance as regime hint, not permanent law.")

    summary = {
        "generated_at": generated_at,
        "sources": [
            {
                "label": "AP report on Feb 28, 2026 strike",
                "url": "https://apnews.com/article/israel-iran-us-embassies-jd-vance-01eb1576a213f36f3a61c50a661f7095",
            },
            {
                "label": "AP live updates on Israel-Iran conflict",
                "url": "https://apnews.com/live/iran-tehran-israel-trump-news-06-30-2026",
            },
        ],
        "coverage": {
            "index_nifty_only": {"war": _dataset_meta(index_war), "pre": _dataset_meta(index_pre)},
            "stocks_all_usable": {"war": _dataset_meta(stock_war), "pre": _dataset_meta(stock_pre)},
        },
        "top_features": jsonify(top_features),
        "router_tests": jsonify(router_tests),
        "task_tests": jsonify(task_tests),
        "verdict": verdict,
    }

    md_text = build_report(summary)
    json_path = LOGS_DIR / f"iran_war_feature_generalization_research_{ts}.json"
    md_path = LOGS_DIR / f"iran_war_feature_generalization_research_{ts}.md"
    latest_json = LOGS_DIR / "iran_war_feature_generalization_research_latest.json"
    latest_md = LOGS_DIR / "iran_war_feature_generalization_research_latest.md"

    json_path.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    latest_json.write_text(json.dumps(jsonify(summary), indent=2), encoding="utf-8")
    latest_md.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"Wrote {md_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
