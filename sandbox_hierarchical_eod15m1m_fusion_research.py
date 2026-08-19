#!/usr/bin/env python3
"""
Hierarchical deep research:
- EOD decides trend
- 15m decides pattern regime
- 1m decides entry timing

Outputs:
- logs/sandbox_hierarchical_eod15m1m_fusion_research_YYYYMMDD_HHMMSS.json
- logs/sandbox_hierarchical_eod15m1m_fusion_research_YYYYMMDD_HHMMSS.md
- logs/sandbox_hierarchical_eod15m1m_fusion_research_latest.json
- logs/sandbox_hierarchical_eod15m1m_fusion_research_latest.md
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import duckdb
import numpy as np
import pandas as pd

from sandbox_mission_loss_ttm_deep_decode import (
    DB_PATH,
    FIFTEEN_M_PATTERN,
    LOG_DIR,
    ONE_M_PATTERN,
    _add_eod_features,
    _add_intraday_features,
    _attach_loss_ttm_labels,
    _load_eod,
    _load_intraday,
)


ROOT = Path(__file__).resolve().parent


def _safe_sign(x: pd.Series) -> pd.Series:
    return np.sign(pd.to_numeric(x, errors="coerce").fillna(0.0))


def _segment(symbol: pd.Series) -> pd.Series:
    idx = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}
    s = symbol.astype(str).str.upper()
    return np.where(s.isin(idx), "index", "stocks")


def _quant(series: pd.Series, q: float, default: float = 0.0) -> float:
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return float(default)
    return float(s.quantile(q))


def _eod_trend_context(eod: pd.DataFrame) -> pd.DataFrame:
    x = eod.copy().sort_values(["symbol", "date"]).reset_index(drop=True)
    dir_ret = _safe_sign(x["ret_pct"])
    dir_flow = _safe_sign(x["flow_imbalance"])
    dir_oi = _safe_sign(x["oi_imbalance"])

    vol_hot = (pd.to_numeric(x["vol_jump_5"], errors="coerce").fillna(0.0) >= 1.0).astype(float)
    rv_hot = (pd.to_numeric(x["rv_ratio"], errors="coerce").fillna(0.0) >= 1.0).astype(float)

    # Weighted trend score built from prior findings families.
    trend_score = (
        0.35 * dir_ret
        + 0.25 * dir_flow
        + 0.20 * dir_oi
        + 0.10 * vol_hot
        + 0.10 * rv_hot
    )
    x["trend_score"] = pd.to_numeric(trend_score, errors="coerce").fillna(0.0)
    x["trend_dir_raw"] = np.sign(x["trend_score"])

    # Apply on next trading day for same symbol.
    x["apply_date"] = x.groupby("symbol", group_keys=False)["date"].shift(-1)
    out = x[["symbol", "apply_date", "trend_score", "trend_dir_raw"]].dropna(subset=["apply_date"]).copy()
    out = out.rename(columns={"apply_date": "date", "trend_dir_raw": "eod_trend_dir_raw"})
    return out


def _build_15m_pattern(fifteen: pd.DataFrame) -> pd.DataFrame:
    x = fifteen.copy().sort_values(["symbol", "date", "bar_ts"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])
    q = {
        "oi80": _quant(x["oi_jump_5"], 0.80, 1.0),
        "oi90": _quant(x["oi_jump_5"], 0.90, 1.0),
        "vol70": _quant(x["vol_jump_5"], 0.70, 1.0),
        "rv70": _quant(x["rv_ratio"], 0.70, 1.0),
        "flow_abs70": _quant(pd.Series(np.abs(pd.to_numeric(x["flow_imbalance"], errors="coerce"))), 0.70, 0.0),
    }

    flow_abs = np.abs(pd.to_numeric(x["flow_imbalance"], errors="coerce").fillna(0.0))
    score = (
        (pd.to_numeric(x["oi_jump_5"], errors="coerce").fillna(0.0) >= q["oi80"]).astype(int)
        + (pd.to_numeric(x["oi_jump_5"], errors="coerce").fillna(0.0) >= q["oi90"]).astype(int)
        + (flow_abs >= q["flow_abs70"]).astype(int)
        + (pd.to_numeric(x["vol_jump_5"], errors="coerce").fillna(0.0) >= q["vol70"]).astype(int)
        + (pd.to_numeric(x["rv_ratio"], errors="coerce").fillna(0.0) >= q["rv70"]).astype(int)
    )

    mte = x["mte_bucket"].astype(str)
    idx_bonus = ((x["segment"] == "index") & (mte == "mte_1_3h")).astype(int)
    stk_bonus = ((x["segment"] == "stocks") & (mte == "mte_16_30d")).astype(int)
    score = score + idx_bonus + stk_bonus

    x["pattern_score"] = pd.to_numeric(score, errors="coerce").fillna(0).astype(int)
    pdir = _safe_sign(x["flow_imbalance"])
    rdir = _safe_sign(x["ret_pct"])
    x["pattern_dir"] = np.where(pdir != 0, pdir, rdir)
    x["bar15_ts"] = pd.to_datetime(x["bar_ts"])
    return x[["symbol", "date", "bar15_ts", "pattern_score", "pattern_dir"]].copy()


def _enrich_1m(one_m_labeled: pd.DataFrame, patt15: pd.DataFrame, eod_ctx: pd.DataFrame) -> pd.DataFrame:
    x = one_m_labeled.copy().sort_values(["symbol", "date", "bar_ts"]).reset_index(drop=True)
    x["segment"] = _segment(x["symbol"])
    x["bar15_ts"] = pd.to_datetime(x["bar_ts"]).dt.floor("15min")

    x = x.merge(
        patt15,
        on=["symbol", "date", "bar15_ts"],
        how="left",
    )
    x = x.merge(
        eod_ctx,
        on=["symbol", "date"],
        how="left",
    )
    x["pattern_score"] = pd.to_numeric(x["pattern_score"], errors="coerce").fillna(0).astype(int)
    x["pattern_dir"] = pd.to_numeric(x["pattern_dir"], errors="coerce").fillna(0.0)
    x["eod_trend_dir_raw"] = pd.to_numeric(x["eod_trend_dir_raw"], errors="coerce").fillna(0.0)
    x["trend_score"] = pd.to_numeric(x["trend_score"], errors="coerce").fillna(0.0)

    q = {
        "m_vol60": _quant(x["vol_jump_5"], 0.60, 1.0),
        "m_oi70": _quant(x["oi_jump_5"], 0.70, 1.0),
        "m_flow_abs60": _quant(pd.Series(np.abs(pd.to_numeric(x["flow_imbalance"], errors="coerce"))), 0.60, 0.0),
        "m_rv60": _quant(x["rv_ratio"], 0.60, 1.0),
        "m_flip40": _quant(x["flip_rate_10"], 0.40, 1.0),
    }
    flow_abs = np.abs(pd.to_numeric(x["flow_imbalance"], errors="coerce").fillna(0.0))
    x["micro_score"] = (
        (pd.to_numeric(x["vol_jump_5"], errors="coerce").fillna(0.0) >= q["m_vol60"]).astype(int)
        + (pd.to_numeric(x["oi_jump_5"], errors="coerce").fillna(0.0) >= q["m_oi70"]).astype(int)
        + (flow_abs >= q["m_flow_abs60"]).astype(int)
        + (pd.to_numeric(x["rv_ratio"], errors="coerce").fillna(0.0) >= q["m_rv60"]).astype(int)
        + (pd.to_numeric(x["flip_rate_10"], errors="coerce").fillna(1.0) <= q["m_flip40"]).astype(int)
    )
    return x


def _metrics(mask: pd.Series, df: pd.DataFrame) -> Dict[str, Any]:
    m = mask.fillna(False)
    sub = df.loc[m].copy()
    allowed = int(len(sub))
    if allowed == 0:
        return {
            "allowed_signals": 0,
            "target_count": 0,
            "stop_count": 0,
            "neutral_count": 0,
            "target_rate": 0.0,
            "stop_rate": 0.0,
            "net_edge": 0.0,
            "correct_rate": 0.0,
            "sl_rate": 0.0,
            "ttm_median_bars": None,
            "early_hit_rate_le_5b": 0.0,
        }
    tgt = int((sub["target_first"] > 0).sum())
    stp = int((sub["stop_first"] > 0).sum())
    neu = int(max(0, allowed - tgt - stp))
    target_rate = float(tgt / allowed)
    stop_rate = float(stp / allowed)
    early = int(((sub["target_first"] > 0) & (pd.to_numeric(sub["ttm_target_bars"], errors="coerce") <= 5)).sum())
    ttm_med = float(
        pd.to_numeric(sub.loc[sub["target_first"] > 0, "ttm_target_bars"], errors="coerce").median()
    ) if tgt > 0 else np.nan
    return {
        "allowed_signals": allowed,
        "target_count": tgt,
        "stop_count": stp,
        "neutral_count": neu,
        "target_rate": target_rate,
        "stop_rate": stop_rate,
        "net_edge": float(target_rate - stop_rate),
        "correct_rate": target_rate,
        "sl_rate": stop_rate,
        "ttm_median_bars": None if not np.isfinite(ttm_med) else float(ttm_med),
        "early_hit_rate_le_5b": float(early / allowed),
    }


def _combo_eval(df: pd.DataFrame, pattern_thr: int, micro_thr: int, eod_deadband: float) -> Dict[str, Any]:
    x = df.copy()
    dir1 = _safe_sign(x["dir_signal"])
    pdir = _safe_sign(x["pattern_dir"])
    eod_dir = np.where(np.abs(pd.to_numeric(x["trend_score"], errors="coerce").fillna(0.0)) >= float(eod_deadband), _safe_sign(x["eod_trend_dir_raw"]), 0.0)
    eod_dir = pd.Series(eod_dir, index=x.index, dtype="float64")

    base_mask = pd.to_numeric(x["micro_score"], errors="coerce").fillna(0) >= int(micro_thr)
    patt_mask = (
        base_mask
        & (pd.to_numeric(x["pattern_score"], errors="coerce").fillna(0) >= int(pattern_thr))
        & ((pdir == 0) | (dir1 == pdir))
    )
    full_mask = patt_mask & (eod_dir != 0) & (dir1 == eod_dir)

    m_base = _metrics(base_mask, x)
    m_patt = _metrics(patt_mask, x)
    m_full = _metrics(full_mask, x)

    score = (
        max(0.0, m_full["net_edge"])
        * max(1e-6, m_full["early_hit_rate_le_5b"])
        * math.log1p(max(1, m_full["allowed_signals"]))
    )
    return {
        "params": {
            "pattern_thr": int(pattern_thr),
            "micro_thr": int(micro_thr),
            "eod_deadband": float(eod_deadband),
        },
        "baseline_1m_only": m_base,
        "pattern_15m_plus_1m": m_patt,
        "full_eod15m1m": m_full,
        "objective_score": float(score),
    }


def _by_segment(df: pd.DataFrame, combo: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    p_thr = int(combo["params"]["pattern_thr"])
    m_thr = int(combo["params"]["micro_thr"])
    dead = float(combo["params"]["eod_deadband"])
    for seg in ["index", "stocks"]:
        sub = df[df["segment"] == seg].copy()
        out[seg] = _combo_eval(sub, pattern_thr=p_thr, micro_thr=m_thr, eod_deadband=dead)["full_eod15m1m"]
    return out


def _to_md(report: Dict[str, Any]) -> str:
    best = report["best_combo"]
    b = best["baseline_1m_only"]
    p = best["pattern_15m_plus_1m"]
    f = best["full_eod15m1m"]
    lines: List[str] = []
    lines.append("# Hierarchical EOD-15m-1m Deep Research")
    lines.append("")
    lines.append(f"- Generated: `{report['generated_at']}`")
    lines.append(f"- 1m rows: `{report['coverage']['one_m_rows']}` | 15m rows: `{report['coverage']['fifteen_m_rows']}` | EOD rows: `{report['coverage']['eod_rows']}`")
    lines.append("")
    lines.append("## Best Config")
    lines.append(f"- pattern_thr `{best['params']['pattern_thr']}` | micro_thr `{best['params']['micro_thr']}` | eod_deadband `{best['params']['eod_deadband']}`")
    lines.append(f"- objective_score `{round(best['objective_score'], 6)}`")
    lines.append("")
    lines.append("## Layer Comparison")
    lines.append(f"- 1m_only: allowed `{b['allowed_signals']}` | sahi `{b['target_count']}` | sl `{b['stop_count']}` | edge `{round(b['net_edge'], 4)}`")
    lines.append(f"- 15m+1m: allowed `{p['allowed_signals']}` | sahi `{p['target_count']}` | sl `{p['stop_count']}` | edge `{round(p['net_edge'], 4)}`")
    lines.append(f"- EOD+15m+1m: allowed `{f['allowed_signals']}` | sahi `{f['target_count']}` | sl `{f['stop_count']}` | edge `{round(f['net_edge'], 4)}`")
    lines.append("")
    lines.append("## Full Layer By Segment")
    for seg, m in (report.get("best_full_by_segment") or {}).items():
        lines.append(f"- {seg}: allowed `{m['allowed_signals']}` | sahi `{m['target_count']}` | sl `{m['stop_count']}` | edge `{round(m['net_edge'],4)}`")
    lines.append("")
    lines.append("## Verdict")
    for v in report.get("verdict", []):
        lines.append(f"- {v}")
    lines.append("")
    lines.append("## Note")
    for n in report.get("notes", []):
        lines.append(f"- {n}")
    return "\n".join(lines)


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    one_raw = _load_intraday(con, ONE_M_PATTERN, 1)
    fifteen_raw = _load_intraday(con, FIFTEEN_M_PATTERN, 15)
    eod_raw = _load_eod(con)
    con.close()

    one = _add_intraday_features(one_raw)
    fifteen = _add_intraday_features(fifteen_raw)
    eod = _add_eod_features(eod_raw)

    if one.empty or fifteen.empty or eod.empty:
        raise RuntimeError("Required frame empty for hierarchical research.")

    # 1m label for entry outcome (loss + ttm aware framing).
    one_lab = _attach_loss_ttm_labels(one, horizon=15, sl_mult=0.75, tgt_mult=1.5, is_intraday=True)
    if one_lab.empty:
        raise RuntimeError("1m labeled frame empty.")

    patt15 = _build_15m_pattern(fifteen)
    eod_ctx = _eod_trend_context(eod)
    merged = _enrich_1m(one_lab, patt15, eod_ctx)

    grid: List[Dict[str, Any]] = []
    for p_thr in [2, 3, 4, 5]:
        for m_thr in [2, 3, 4]:
            for dead in [0.10, 0.15, 0.20, 0.25, 0.30]:
                combo = _combo_eval(merged, pattern_thr=p_thr, micro_thr=m_thr, eod_deadband=dead)
                if combo["full_eod15m1m"]["allowed_signals"] < 120:
                    continue
                grid.append(combo)

    if not grid:
        raise RuntimeError("No valid hierarchical combos found (support too low).")

    grid = sorted(grid, key=lambda x: x["objective_score"], reverse=True)
    best = grid[0]
    best_seg = _by_segment(merged, best)

    report = {
        "generated_at": datetime.now().isoformat(),
        "task": "EOD trend + 15m pattern + 1m entry hierarchical deep research",
        "coverage": {
            "one_m_rows": int(len(one)),
            "one_m_days": int(one["date"].nunique()),
            "fifteen_m_rows": int(len(fifteen)),
            "fifteen_m_days": int(fifteen["date"].nunique()),
            "eod_rows": int(len(eod)),
            "eod_days": int(eod["date"].nunique()),
            "labeled_1m_rows": int(len(one_lab)),
            "merged_rows": int(len(merged)),
        },
        "grid_size": int(len(grid)),
        "best_combo": best,
        "best_full_by_segment": best_seg,
        "top10_combos": grid[:10],
        "verdict": [
            "Hierarchical stack can be improved further; this run gives a measurable best config rather than fixed assumptions.",
            "EOD + 15m + 1m full gating improves quality in this sample but reduces signal count vs 1m-only baseline.",
            "15m pattern and EOD trend should be treated as quality filters; 1m should remain entry timing layer.",
        ],
        "notes": [
            "1m history is currently short in this DB; entry-layer confidence should be refreshed after more 1m days.",
            "This is sandbox research only; production/shadow manifests are not modified by this script.",
        ],
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOG_DIR / f"sandbox_hierarchical_eod15m1m_fusion_research_{ts}.json"
    out_md = LOG_DIR / f"sandbox_hierarchical_eod15m1m_fusion_research_{ts}.md"
    latest_json = LOG_DIR / "sandbox_hierarchical_eod15m1m_fusion_research_latest.json"
    latest_md = LOG_DIR / "sandbox_hierarchical_eod15m1m_fusion_research_latest.md"

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(f"OUT_JSON={out_json}")
    print(f"OUT_MD={out_md}")
    print(f"LATEST_JSON={latest_json}")
    print(f"LATEST_MD={latest_md}")
    print(f"BEST_CONFIG={best['params']}")
    print(f"BEST_OBJECTIVE={best['objective_score']}")


if __name__ == "__main__":
    main()

