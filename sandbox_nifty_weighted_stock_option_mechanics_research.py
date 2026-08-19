from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.live_dump_reader import discover_session_dates, load_session_rows


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
OUTPUT_JSON = LOGS_DIR / "sandbox_nifty_weighted_stock_option_mechanics_research_latest.json"
OUTPUT_MD = LOGS_DIR / "sandbox_nifty_weighted_stock_option_mechanics_research_latest.md"

TRACKED_STOCK_WEIGHTS = {
    "HDFCBANK": 11.83,
    "ICICIBANK": 8.58,
    "RELIANCE": 8.20,
    "BHARTIARTL": 4.56,
    "SBIN": 4.34,
    "AXISBANK": 3.46,
    "KOTAKBANK": 2.66,
    "BAJFINANCE": 2.30,
}
TOTAL_TRACKED_WEIGHT = sum(TRACKED_STOCK_WEIGHTS.values())
TRACKED_STOCK_WEIGHT_NORM = {
    symbol: weight / TOTAL_TRACKED_WEIGHT for symbol, weight in TRACKED_STOCK_WEIGHTS.items()
}
TRACKED_SYMBOLS = set(TRACKED_STOCK_WEIGHTS) | {"NIFTY"}
SIDE_SET = {"CE", "PE"}
VALID_GRADE_MULT = {"GREEN": 1.0, "AMBER": 0.92, "RED": 0.78}


@dataclass
class RowSnapshot:
    ts: float
    minute_key: str
    day: str
    symbol: str
    side: str
    selection_confidence_pct: float
    candidate_prob_pct: float
    composite_confidence_pct: float
    confidence_pct: float
    underlying: float
    contract_ltp: float
    auto_quality_pass: bool
    live_side_balance_issue: bool
    live_side_balance_class: str
    feed_quality_grade: str
    block_reason: str
    switch_reason: str
    source_label: str


def safe_float(value: Any, default: float = math.nan) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def quality_multiplier(row: RowSnapshot) -> float:
    mult = VALID_GRADE_MULT.get((row.feed_quality_grade or "").upper(), 0.88)
    if not row.auto_quality_pass:
        mult *= 0.85
    balance_class = (row.live_side_balance_class or "").upper()
    if row.live_side_balance_issue:
        mult *= 0.82
    if balance_class in {"THIN", "1SIDE", "ONE_SIDE", "MIXED"}:
        mult *= 0.82
    return mult


def discover_dump_inputs() -> list[tuple[str, str, str, list[dict[str, Any]]]]:
    inputs: list[tuple[str, str, str, list[dict[str, Any]]]] = []
    for session_date in discover_session_dates(root=ROOT):
        source, rows = load_session_rows(session_date, root=ROOT)
        if not rows:
            continue
        inputs.append((session_date, str(source.kind), str(source.path), rows))
    return inputs


def parse_line_to_snapshot(raw: dict[str, Any], source_label: str) -> RowSnapshot | None:
    symbol = raw.get("symbol")
    side = (raw.get("side") or raw.get("option_type") or "").upper()
    ts_iso = raw.get("ts_iso")
    if symbol not in TRACKED_SYMBOLS or side not in SIDE_SET or not ts_iso:
        return None
    record_type = raw.get("record_type") or raw.get("type") or raw.get("event")
    if record_type == "runtime_event":
        return None
    minute_key = ts_iso[:16]
    return RowSnapshot(
        ts=safe_float(raw.get("ts"), 0.0),
        minute_key=minute_key,
        day=minute_key[:10],
        symbol=symbol,
        side=side,
        selection_confidence_pct=safe_float(
            raw.get("selection_confidence_pct"),
            safe_float(raw.get("confidence_pct")),
        ),
        candidate_prob_pct=safe_float(
            raw.get("candidate_prob_pct"),
            safe_float(raw.get("selected_prob_pct"), safe_float(raw.get("composite_confidence_pct"))),
        ),
        composite_confidence_pct=safe_float(
            raw.get("composite_confidence_pct"),
            safe_float(raw.get("candidate_prob_pct"), safe_float(raw.get("confidence_pct"))),
        ),
        confidence_pct=safe_float(raw.get("confidence_pct")),
        underlying=safe_float(raw.get("underlying")),
        contract_ltp=safe_float(
            raw.get("contract_ltp"),
            safe_float(raw.get("contract_current_price"), safe_float(raw.get("current_price"))),
        ),
        auto_quality_pass=bool(raw.get("auto_quality_pass", True)),
        live_side_balance_issue=bool(raw.get("live_side_balance_issue", False)),
        live_side_balance_class=str(raw.get("live_side_balance_class") or ""),
        feed_quality_grade=str(raw.get("feed_quality_grade") or ""),
        block_reason=str(raw.get("entry_block_reason") or raw.get("block_reason") or ""),
        switch_reason=str(raw.get("switch_reason") or ""),
        source_label=source_label,
    )


def aggregate_latest_rows(inputs: list[tuple[str, str, str, list[dict[str, Any]]]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    latest: dict[tuple[str, str, str], RowSnapshot] = {}
    source_stats: dict[str, dict[str, Any]] = {}

    def ingest_rows(rows: list[dict[str, Any]], source_label: str, source_path: str, source_kind: str) -> None:
        rows_seen = 0
        tracked_rows = 0
        first_ts = None
        last_ts = None
        for raw in rows:
            rows_seen += 1
            snap = parse_line_to_snapshot(raw, source_label)
            if snap is None:
                continue
            tracked_rows += 1
            if first_ts is None:
                first_ts = snap.minute_key
            last_ts = snap.minute_key
            key = (snap.minute_key, snap.symbol, snap.side)
            prior = latest.get(key)
            if prior is None or snap.ts >= prior.ts:
                latest[key] = snap
        source_stats[source_label] = {
            "path": source_path,
            "source_kind": source_kind,
            "rows_seen": rows_seen,
            "tracked_rows": tracked_rows,
            "first_minute": first_ts,
            "last_minute": last_ts,
        }

    for session_date, source_kind, source_path, rows in inputs:
        ingest_rows(rows, session_date, source_path, source_kind)

    records = []
    for snap in latest.values():
        quality_mult = quality_multiplier(snap)
        records.append(
            {
                "day": snap.day,
                "minute": pd.to_datetime(snap.minute_key, format="%Y-%m-%dT%H:%M"),
                "symbol": snap.symbol,
                "side": snap.side,
                "selection_confidence_pct": snap.selection_confidence_pct,
                "candidate_prob_pct": snap.candidate_prob_pct,
                "composite_confidence_pct": snap.composite_confidence_pct,
                "confidence_pct": snap.confidence_pct,
                "underlying": snap.underlying,
                "contract_ltp": snap.contract_ltp,
                "quality_multiplier": quality_mult,
                "selection_confidence_adj_pct": snap.selection_confidence_pct * quality_mult,
                "candidate_prob_adj_pct": snap.candidate_prob_pct * quality_mult,
                "block_reason": snap.block_reason,
                "switch_reason": snap.switch_reason,
                "source_label": snap.source_label,
                "weight_norm": TRACKED_STOCK_WEIGHT_NORM.get(snap.symbol, math.nan),
            }
        )
    df = pd.DataFrame.from_records(records)
    if df.empty:
        raise RuntimeError("No tracked minute rows were found in dumps.")
    return df.sort_values(["minute", "symbol", "side"]).reset_index(drop=True), source_stats


def build_stock_minute_panel(df: pd.DataFrame) -> pd.DataFrame:
    stock_df = df[df["symbol"].isin(TRACKED_STOCK_WEIGHTS)].copy()
    group_cols = ["day", "minute", "side"]
    panel_rows = []
    for (day, minute, side), grp in stock_df.groupby(group_cols, sort=True):
        weights = grp["weight_norm"].fillna(0.0)
        coverage = float(weights.sum())
        if coverage <= 0:
            continue
        panel_rows.append(
            {
                "day": day,
                "minute": minute,
                "side": side,
                "coverage_weight": coverage,
                "selection_weighted_pct": float(np.average(grp["selection_confidence_pct"], weights=weights)),
                "selection_weighted_adj_pct": float(np.average(grp["selection_confidence_adj_pct"], weights=weights)),
                "candidate_weighted_pct": float(np.average(grp["candidate_prob_pct"], weights=weights)),
                "candidate_weighted_adj_pct": float(np.average(grp["candidate_prob_adj_pct"], weights=weights)),
                "composite_weighted_pct": float(np.average(grp["composite_confidence_pct"], weights=weights)),
            }
        )
    side_panel = pd.DataFrame(panel_rows)
    ce = side_panel[side_panel["side"] == "CE"].drop(columns=["side"]).rename(
        columns={c: f"stock_ce_{c}" for c in side_panel.columns if c not in {"day", "minute", "side"}}
    )
    pe = side_panel[side_panel["side"] == "PE"].drop(columns=["side"]).rename(
        columns={c: f"stock_pe_{c}" for c in side_panel.columns if c not in {"day", "minute", "side"}}
    )
    out = ce.merge(pe, on=["day", "minute"], how="outer")
    out["stock_sel_spread_raw"] = out["stock_ce_selection_weighted_pct"] - out["stock_pe_selection_weighted_pct"]
    out["stock_sel_spread_adj"] = out["stock_ce_selection_weighted_adj_pct"] - out["stock_pe_selection_weighted_adj_pct"]
    out["stock_cand_spread_raw"] = out["stock_ce_candidate_weighted_pct"] - out["stock_pe_candidate_weighted_pct"]
    out["stock_cand_spread_adj"] = out["stock_ce_candidate_weighted_adj_pct"] - out["stock_pe_candidate_weighted_adj_pct"]
    out["stock_dual_heat_adj"] = out[
        ["stock_ce_selection_weighted_adj_pct", "stock_pe_selection_weighted_adj_pct"]
    ].min(axis=1)
    return out.sort_values(["day", "minute"]).reset_index(drop=True)


def build_index_minute_panel(df: pd.DataFrame) -> pd.DataFrame:
    idx = df[df["symbol"] == "NIFTY"].copy()
    ce = idx[idx["side"] == "CE"].copy().rename(
        columns={c: f"nifty_ce_{c}" for c in idx.columns if c not in {"day", "minute", "symbol", "side"}}
    )
    pe = idx[idx["side"] == "PE"].copy().rename(
        columns={c: f"nifty_pe_{c}" for c in idx.columns if c not in {"day", "minute", "symbol", "side"}}
    )
    ce = ce.drop(columns=["symbol", "side"])
    pe = pe.drop(columns=["symbol", "side"])
    panel = ce.merge(pe, on=["day", "minute"], how="outer")
    panel["nifty_underlying"] = panel[
        ["nifty_ce_underlying", "nifty_pe_underlying"]
    ].mean(axis=1, skipna=True)
    panel["nifty_sel_spread_raw"] = panel["nifty_ce_selection_confidence_pct"] - panel["nifty_pe_selection_confidence_pct"]
    panel["nifty_sel_spread_adj"] = (
        panel["nifty_ce_selection_confidence_adj_pct"] - panel["nifty_pe_selection_confidence_adj_pct"]
    )
    panel["nifty_cand_spread_raw"] = panel["nifty_ce_candidate_prob_pct"] - panel["nifty_pe_candidate_prob_pct"]
    panel["nifty_cand_spread_adj"] = panel["nifty_ce_candidate_prob_adj_pct"] - panel["nifty_pe_candidate_prob_adj_pct"]
    return panel.sort_values(["day", "minute"]).reset_index(drop=True)


def add_forward_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["day", "minute"]).copy()
    grouped = panel.groupby("day", group_keys=False)
    panel["nifty_under_ret_1m_pct"] = grouped["nifty_underlying"].pct_change() * 100.0
    panel["nifty_ce_ret_1m_pct"] = grouped["nifty_ce_contract_ltp"].pct_change(fill_method=None) * 100.0
    panel["nifty_pe_ret_1m_pct"] = grouped["nifty_pe_contract_ltp"].pct_change(fill_method=None) * 100.0
    for horizon in (1, 3, 5):
        panel[f"nifty_under_fwd_{horizon}m_pct"] = (
            grouped["nifty_underlying"].shift(-horizon) / panel["nifty_underlying"] - 1.0
        ) * 100.0
        panel[f"nifty_ce_fwd_{horizon}m_pct"] = (
            grouped["nifty_ce_contract_ltp"].shift(-horizon) / panel["nifty_ce_contract_ltp"] - 1.0
        ) * 100.0
        panel[f"nifty_pe_fwd_{horizon}m_pct"] = (
            grouped["nifty_pe_contract_ltp"].shift(-horizon) / panel["nifty_pe_contract_ltp"] - 1.0
        ) * 100.0
    return panel


def corr_for_future_horizon(base: pd.Series, target: pd.Series, horizon: int) -> float | None:
    shifted = target.groupby(level=0).shift(-horizon)
    joined = pd.concat([base, shifted], axis=1).dropna()
    if len(joined) < 50:
        return None
    return float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))


def compute_lead_lag(panel: pd.DataFrame) -> dict[str, Any]:
    lag_frame = panel.set_index(["day", "minute"]).sort_index()
    metrics = {
        "stock_sel_spread_adj_to_nifty_under_future": {},
        "stock_sel_spread_adj_to_nifty_sel_spread_future": {},
        "nifty_sel_spread_adj_to_nifty_under_future": {},
    }
    base_stock = lag_frame["stock_sel_spread_adj"]
    idx_spread = lag_frame["nifty_sel_spread_adj"]
    under_ret = lag_frame["nifty_under_ret_1m_pct"]
    for horizon in range(0, 6):
        metrics["stock_sel_spread_adj_to_nifty_under_future"][str(horizon)] = corr_for_future_horizon(
            base_stock, under_ret, horizon
        )
        metrics["stock_sel_spread_adj_to_nifty_sel_spread_future"][str(horizon)] = corr_for_future_horizon(
            base_stock, idx_spread, horizon
        )
        metrics["nifty_sel_spread_adj_to_nifty_under_future"][str(horizon)] = corr_for_future_horizon(
            idx_spread, under_ret, horizon
        )
    return metrics


def next_confirm_minutes(
    panel: pd.DataFrame,
    event_mask: pd.Series,
    bullish: bool,
    idx_up: float,
    idx_dn: float,
) -> list[float]:
    confirm_lags: list[float] = []
    for _, day_df_orig in panel.groupby("day", sort=False):
        day_indices = day_df_orig.index
        day_events = event_mask.loc[day_indices].reset_index(drop=True)
        day_df = day_df_orig.reset_index(drop=True)
        if not day_events.any():
            continue
        for pos in day_events[day_events].index:
            found = None
            for step in range(0, 6):
                nxt = pos + step
                if nxt >= len(day_df):
                    break
                spread = day_df.loc[nxt, "nifty_sel_spread_adj"]
                strong = spread >= idx_up if bullish else spread <= idx_dn
                if bool(strong):
                    found = float(step)
                    break
            if found is not None:
                confirm_lags.append(found)
    return confirm_lags


def prior_strong_rate(
    panel: pd.DataFrame,
    event_mask: pd.Series,
    column: str,
    bullish: bool,
    up_threshold: float,
    dn_threshold: float,
    lookback: int = 2,
) -> float | None:
    hits = 0
    total = 0
    for _, day_df_orig in panel.groupby("day", sort=False):
        day_indices = day_df_orig.index
        day_events = event_mask.loc[day_indices].reset_index(drop=True)
        day_df = day_df_orig.reset_index(drop=True)
        for pos in day_events[day_events].index:
            total += 1
            start = max(0, pos - lookback)
            window = day_df.loc[start:pos, column]
            if bullish:
                strong = bool((window >= up_threshold).any())
            else:
                strong = bool((window <= dn_threshold).any())
            hits += int(strong)
    if total == 0:
        return None
    return round(hits / total, 4)


def build_event_stats(panel: pd.DataFrame) -> dict[str, Any]:
    valid = panel[
        panel["stock_ce_coverage_weight"].ge(0.75)
        & panel["stock_pe_coverage_weight"].ge(0.75)
        & panel["nifty_underlying"].notna()
    ].copy()
    valid = valid.reset_index(drop=True)
    stock_up = float(valid["stock_sel_spread_adj"].quantile(0.70))
    stock_dn = float(valid["stock_sel_spread_adj"].quantile(0.30))
    idx_up = float(valid["nifty_sel_spread_adj"].quantile(0.70))
    idx_dn = float(valid["nifty_sel_spread_adj"].quantile(0.30))
    near_zero = float(valid["stock_sel_spread_adj"].abs().quantile(0.40))

    def summarize(mask: pd.Series, side: str, bullish: bool) -> dict[str, Any]:
        grp = valid[mask].copy()
        if grp.empty:
            return {"count": 0}
        fwd_col = "nifty_ce_fwd_5m_pct" if side == "CE" else "nifty_pe_fwd_5m_pct"
        price_col = "nifty_under_fwd_3m_pct"
        sign = 1.0 if side == "CE" else -1.0
        signed_price = grp[price_col] * sign
        confirm_lags = next_confirm_minutes(valid, mask, bullish, idx_up, idx_dn)
        return {
            "count": int(len(grp)),
            "avg_stock_sel_spread_adj": round(float(grp["stock_sel_spread_adj"].mean()), 3),
            "avg_nifty_sel_spread_adj": round(float(grp["nifty_sel_spread_adj"].mean()), 3),
            "avg_nifty_under_fwd_3m_pct": round(float(grp[price_col].mean()), 3),
            "same_sign_3m_rate": round(float((signed_price > 0).mean()), 4),
            "avg_nifty_side_fwd_5m_pct": round(float(grp[fwd_col].mean()), 3),
            "side_hit_10pct_5m": round(float((grp[fwd_col] >= 10.0).mean()), 4),
            "side_hit_20pct_5m": round(float((grp[fwd_col] >= 20.0).mean()), 4),
            "median_confirm_lag_min": round(float(np.median(confirm_lags)), 2) if confirm_lags else None,
            "confirm_within_5m_rate": round(float(len(confirm_lags) / len(grp)), 4) if len(grp) else None,
        }

    bull_stock_lead = (valid["stock_sel_spread_adj"] >= stock_up) & (valid["nifty_sel_spread_adj"] < idx_up)
    bull_sync = (valid["stock_sel_spread_adj"] >= stock_up) & (valid["nifty_sel_spread_adj"] >= idx_up)
    bear_stock_lead = (valid["stock_sel_spread_adj"] <= stock_dn) & (valid["nifty_sel_spread_adj"] > idx_dn)
    bear_sync = (valid["stock_sel_spread_adj"] <= stock_dn) & (valid["nifty_sel_spread_adj"] <= idx_dn)
    dual_pressure = (
        valid["stock_ce_selection_weighted_adj_pct"].ge(valid["stock_ce_selection_weighted_adj_pct"].quantile(0.55))
        & valid["stock_pe_selection_weighted_adj_pct"].ge(valid["stock_pe_selection_weighted_adj_pct"].quantile(0.55))
        & valid["stock_sel_spread_adj"].abs().le(near_zero)
    )

    dual = valid[dual_pressure].copy()
    dual_stats = {
        "count": int(len(dual)),
        "avg_dual_heat_adj": round(float(dual["stock_dual_heat_adj"].mean()), 3) if len(dual) else None,
        "avg_abs_nifty_under_fwd_3m_pct": round(float(dual["nifty_under_fwd_3m_pct"].abs().mean()), 3) if len(dual) else None,
        "avg_nifty_ce_fwd_5m_pct": round(float(dual["nifty_ce_fwd_5m_pct"].mean()), 3) if len(dual) else None,
        "avg_nifty_pe_fwd_5m_pct": round(float(dual["nifty_pe_fwd_5m_pct"].mean()), 3) if len(dual) else None,
        "ce_hit_10pct_5m": round(float((dual["nifty_ce_fwd_5m_pct"] >= 10.0).mean()), 4) if len(dual) else None,
        "pe_hit_10pct_5m": round(float((dual["nifty_pe_fwd_5m_pct"] >= 10.0).mean()), 4) if len(dual) else None,
    }

    return {
        "thresholds": {
            "stock_sel_spread_adj_q70": round(stock_up, 3),
            "stock_sel_spread_adj_q30": round(stock_dn, 3),
            "nifty_sel_spread_adj_q70": round(idx_up, 3),
            "nifty_sel_spread_adj_q30": round(idx_dn, 3),
            "near_zero_abs_q40": round(near_zero, 3),
        },
        "bull_stock_led": summarize(bull_stock_lead, "CE", True),
        "bull_synchronized": summarize(bull_sync, "CE", True),
        "bear_stock_led": summarize(bear_stock_lead, "PE", False),
        "bear_synchronized": summarize(bear_sync, "PE", False),
        "dual_pressure": dual_stats,
    }


def compute_big_move_breakdown(panel: pd.DataFrame) -> dict[str, Any]:
    valid = panel[
        panel["stock_ce_coverage_weight"].ge(0.75)
        & panel["stock_pe_coverage_weight"].ge(0.75)
        & panel["nifty_under_fwd_3m_pct"].notna()
    ].copy()
    valid = valid.reset_index(drop=True)
    bull_cut = float(valid["nifty_under_fwd_3m_pct"].quantile(0.85))
    bear_cut = float(valid["nifty_under_fwd_3m_pct"].quantile(0.15))
    stock_cut = float(valid["stock_sel_spread_adj"].quantile(0.70))
    stock_bear_cut = float(valid["stock_sel_spread_adj"].quantile(0.30))
    idx_cut = float(valid["nifty_sel_spread_adj"].quantile(0.70))
    idx_bear_cut = float(valid["nifty_sel_spread_adj"].quantile(0.30))

    def breakdown(mask: pd.Series, bullish: bool) -> dict[str, Any]:
        grp = valid[mask].copy()
        if grp.empty:
            return {"count": 0}
        stock_now = grp["stock_sel_spread_adj"] >= stock_cut if bullish else grp["stock_sel_spread_adj"] <= stock_bear_cut
        idx_now = grp["nifty_sel_spread_adj"] >= idx_cut if bullish else grp["nifty_sel_spread_adj"] <= idx_bear_cut
        confirm_lags = next_confirm_minutes(valid, mask, bullish, idx_cut, idx_bear_cut)
        return {
            "count": int(len(grp)),
            "stock_same_min_strong_rate": round(float(stock_now.mean()), 4),
            "index_same_min_strong_rate": round(float(idx_now.mean()), 4),
            "stock_prev2m_strong_rate": prior_strong_rate(
                valid, mask, "stock_sel_spread_adj", bullish, stock_cut, stock_bear_cut, lookback=2
            ),
            "index_prev2m_strong_rate": prior_strong_rate(
                valid, mask, "nifty_sel_spread_adj", bullish, idx_cut, idx_bear_cut, lookback=2
            ),
            "median_index_confirm_lag_min": round(float(np.median(confirm_lags)), 2) if confirm_lags else None,
            "index_confirm_within_5m_rate": round(float(len(confirm_lags) / len(grp)), 4) if len(grp) else None,
        }

    return {
        "bull_big_move_threshold_fwd_3m_pct": round(bull_cut, 3),
        "bear_big_move_threshold_fwd_3m_pct": round(bear_cut, 3),
        "bull_big_moves": breakdown(valid["nifty_under_fwd_3m_pct"] >= bull_cut, True),
        "bear_big_moves": breakdown(valid["nifty_under_fwd_3m_pct"] <= bear_cut, False),
    }


def compute_stock_roles(df: pd.DataFrame, panel: pd.DataFrame) -> list[dict[str, Any]]:
    stock = df[df["symbol"].isin(TRACKED_STOCK_WEIGHTS)].copy()
    stock_panel = (
        stock.pivot_table(
            index=["day", "minute", "symbol"],
            columns="side",
            values="selection_confidence_adj_pct",
            aggfunc="last",
        )
        .reset_index()
        .rename_axis(None, axis=1)
    )
    stock_panel["stock_net_adj"] = stock_panel.get("CE") - stock_panel.get("PE")
    merged = stock_panel.merge(
        panel[
            [
                "day",
                "minute",
                "nifty_under_ret_1m_pct",
                "nifty_under_fwd_3m_pct",
                "nifty_sel_spread_adj",
            ]
        ],
        on=["day", "minute"],
        how="left",
    )
    roles = []
    for symbol, grp in merged.groupby("symbol", sort=False):
        g = grp.dropna(subset=["stock_net_adj", "nifty_under_fwd_3m_pct", "nifty_sel_spread_adj"])
        if len(g) < 50:
            continue
        lead_corrs = {}
        idx = g.set_index(["day", "minute"]).sort_index()
        base = idx["stock_net_adj"]
        under = idx["nifty_under_ret_1m_pct"]
        conf = idx["nifty_sel_spread_adj"]
        for horizon in range(0, 6):
            lead_corrs[horizon] = corr_for_future_horizon(base, under, horizon)
        best_lag = max(
            (lag for lag, corr in lead_corrs.items() if corr is not None),
            key=lambda lag: abs(lead_corrs[lag]),
        )
        roles.append(
            {
                "symbol": symbol,
                "tracked_weight_norm_pct": round(TRACKED_STOCK_WEIGHT_NORM[symbol] * 100.0, 2),
                "corr_to_nifty_fwd_3m_pct": round(float(g["stock_net_adj"].corr(g["nifty_under_fwd_3m_pct"])), 4),
                "corr_to_nifty_conf_spread": round(float(g["stock_net_adj"].corr(g["nifty_sel_spread_adj"])), 4),
                "best_price_lead_lag_min": int(best_lag),
                "best_price_lead_corr": round(float(lead_corrs[best_lag]), 4),
                "avg_stock_net_adj": round(float(g["stock_net_adj"].mean()), 3),
            }
        )
    roles.sort(key=lambda row: abs(row["best_price_lead_corr"]), reverse=True)
    return roles


def to_builtin(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_builtin(v) for v in value]
    return value


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# NIFTY Weighted Stock Option Mechanics Research",
        "",
        f"- Generated: `{summary['generated_at']}`",
        f"- Usable minute rows: `{summary['dataset']['usable_minutes']}` across `{summary['dataset']['trading_days']}` trading days",
        f"- Dump inputs: `{summary['dataset']['dump_session_count']}` row-rich sessions + `live_intraday_snapshots.jsonl` overlap",
        "",
        "## Tracked NIFTY Basket Weights",
    ]
    for symbol, weight in summary["weights"]["tracked_normalized_pct"].items():
        lines.append(f"- `{symbol}` `{weight:.2f}%`")

    lines.extend(
        [
            "",
            "## Lead-Lag Correlation",
            "- `stock_sel_spread_adj -> future NIFTY 1m return`: "
            + ", ".join(
                f"`lag {lag}` {corr:.4f}" if corr is not None else f"`lag {lag}` n/a"
                for lag, corr in summary["lead_lag"]["stock_sel_spread_adj_to_nifty_under_future"].items()
            ),
            "- `stock_sel_spread_adj -> future NIFTY confidence spread`: "
            + ", ".join(
                f"`lag {lag}` {corr:.4f}" if corr is not None else f"`lag {lag}` n/a"
                for lag, corr in summary["lead_lag"]["stock_sel_spread_adj_to_nifty_sel_spread_future"].items()
            ),
            "- `NIFTY confidence spread -> future NIFTY 1m return`: "
            + ", ".join(
                f"`lag {lag}` {corr:.4f}" if corr is not None else f"`lag {lag}` n/a"
                for lag, corr in summary["lead_lag"]["nifty_sel_spread_adj_to_nifty_under_future"].items()
            ),
            "",
            "## Event Regimes",
        ]
    )
    for label, stats in summary["event_regimes"].items():
        if label == "thresholds":
            continue
        lines.append(f"### {label.replace('_', ' ').title()}")
        for key, value in stats.items():
            lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Big Move Breakdown"])
    for key, value in summary["big_move_breakdown"].items():
        if isinstance(value, dict):
            lines.append(f"### {key.replace('_', ' ').title()}")
            for inner_key, inner_value in value.items():
                lines.append(f"- `{inner_key}`: `{inner_value}`")
        else:
            lines.append(f"- `{key}`: `{value}`")

    lines.extend(["", "## Stock Roles"])
    for row in summary["stock_roles"][:8]:
        lines.append(
            "- `{symbol}` weight `{tracked_weight_norm_pct}%` | price lead lag `{best_price_lead_lag_min}` "
            "| price corr `{best_price_lead_corr}` | conf corr `{corr_to_nifty_conf_spread}` | "
            "fwd3m corr `{corr_to_nifty_fwd_3m_pct}`".format(**row)
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    inputs = discover_dump_inputs()
    df, source_stats = aggregate_latest_rows(inputs)
    stock_panel = build_stock_minute_panel(df)
    index_panel = build_index_minute_panel(df)
    panel = add_forward_metrics(stock_panel.merge(index_panel, on=["day", "minute"], how="inner"))
    usable = panel[
        panel["stock_ce_coverage_weight"].ge(0.75)
        & panel["stock_pe_coverage_weight"].ge(0.75)
        & panel["nifty_underlying"].notna()
    ].copy()
    lead_lag = compute_lead_lag(usable)
    event_regimes = build_event_stats(usable)
    big_move_breakdown = compute_big_move_breakdown(usable)
    stock_roles = compute_stock_roles(df, usable)

    summary = {
        "generated_at": pd.Timestamp.now(tz="Asia/Kolkata").isoformat(),
        "dataset": {
            "dump_session_count": len(inputs),
            "source_stats": source_stats,
            "minute_rows_all": int(len(panel)),
            "usable_minutes": int(len(usable)),
            "trading_days": int(usable["day"].nunique()),
            "date_range": [str(usable["day"].min()), str(usable["day"].max())],
            "stock_ce_coverage_median": round(float(usable["stock_ce_coverage_weight"].median()), 4),
            "stock_pe_coverage_median": round(float(usable["stock_pe_coverage_weight"].median()), 4),
        },
        "weights": {
            "raw_pct": TRACKED_STOCK_WEIGHTS,
            "tracked_normalized_pct": {
                symbol: round(weight * 100.0, 4) for symbol, weight in TRACKED_STOCK_WEIGHT_NORM.items()
            },
        },
        "lead_lag": lead_lag,
        "event_regimes": event_regimes,
        "big_move_breakdown": big_move_breakdown,
        "stock_roles": stock_roles,
    }
    OUTPUT_JSON.write_text(json.dumps(to_builtin(summary), indent=2))
    OUTPUT_MD.write_text(render_markdown(to_builtin(summary)))
    print(json.dumps(to_builtin(summary), indent=2))


if __name__ == "__main__":
    main()
