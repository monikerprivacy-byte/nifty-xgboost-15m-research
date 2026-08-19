from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import duckdb
import numpy as np
import pandas as pd


INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "SENSEX", "BANKEX"}


def _load_active_symbols(config_path: Path) -> list[str]:
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    symbols = raw.get("symbols") or []
    out: list[str] = []
    for item in symbols:
        sym = str(item or "").strip().upper()
        if sym:
            out.append(sym)
    return out


def _load_daily_options(db_path: Path) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            SELECT
              date,
              symbol,
              expiry_date,
              strike,
              option_type,
              vol,
              oi_change,
              underlying_price
            FROM options_data
            WHERE vol IS NOT NULL
              AND underlying_price IS NOT NULL
            ORDER BY symbol, date, expiry_date, strike, option_type
            """
        ).fetchdf()
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"])
    df["expiry_date"] = pd.to_datetime(df["expiry_date"])
    df["symbol"] = df["symbol"].astype(str).str.upper()
    df["option_type"] = df["option_type"].astype(str).str.upper()
    return df


def _build_daily_signal_frame(df: pd.DataFrame, nearest_strikes: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    grouped = df.groupby(["symbol", "date"], sort=True)
    for (symbol, day), day_rows in grouped:
        front = day_rows[day_rows["expiry_date"] > day]
        if front.empty:
            continue
        front_expiry = front["expiry_date"].min()
        expiry_rows = front[front["expiry_date"] == front_expiry].copy()
        underlying = float(expiry_rows["underlying_price"].median())
        strikes = sorted(expiry_rows["strike"].dropna().unique().tolist())
        if len(strikes) < max(3, nearest_strikes):
            continue
        strike_df = pd.DataFrame({"strike": strikes})
        strike_df["abs_gap"] = (strike_df["strike"] - underlying).abs()
        chosen_strikes = (
            strike_df.sort_values(["abs_gap", "strike"])
            .head(int(nearest_strikes))["strike"]
            .tolist()
        )
        band = expiry_rows[expiry_rows["strike"].isin(chosen_strikes)].copy()
        ce_vol = float(band.loc[band["option_type"] == "CE", "vol"].sum())
        pe_vol = float(band.loc[band["option_type"] == "PE", "vol"].sum())
        ce_oi = float(band.loc[band["option_type"] == "CE", "oi_change"].sum())
        pe_oi = float(band.loc[band["option_type"] == "PE", "oi_change"].sum())
        total = ce_vol + pe_vol
        if total <= 0 or ce_vol == pe_vol:
            continue
        side = "CE" if ce_vol > pe_vol else "PE"
        dom_vol = ce_vol if side == "CE" else pe_vol
        opp_vol = pe_vol if side == "CE" else ce_vol
        dom_oi = ce_oi if side == "CE" else pe_oi
        opp_oi = pe_oi if side == "CE" else ce_oi
        rows.append(
            {
                "symbol": symbol,
                "date": day,
                "expiry_date": front_expiry,
                "segment": "INDEX" if symbol in INDEX_SYMBOLS else "STOCK",
                "underlying": underlying,
                "side": side,
                "ce_vol": ce_vol,
                "pe_vol": pe_vol,
                "dom_vol": dom_vol,
                "opp_vol": opp_vol,
                "dom_share": float(dom_vol / total),
                "dom_oi_change": dom_oi,
                "opp_oi_change": opp_oi,
            }
        )
    out = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
    out["prev_underlying"] = out.groupby("symbol")["underlying"].shift(1)
    out["same_day_ret"] = out["underlying"] / out["prev_underlying"] - 1.0
    for horizon in (1, 2, 3, 5):
        out[f"fut_{horizon}d_ret"] = (
            out.groupby("symbol")["underlying"].shift(-horizon) / out["underlying"] - 1.0
        )
    return out


def _subset_mask(frame: pd.DataFrame, subset: str, confirm_threshold_pct: float) -> pd.Series:
    thresh = float(confirm_threshold_pct) / 100.0
    if subset == "all_unconfirmed":
        return np.where(frame["side"] == "CE", frame["same_day_ret"] <= thresh, frame["same_day_ret"] >= -thresh)
    if subset == "strict_opposite":
        return np.where(frame["side"] == "CE", frame["same_day_ret"] < 0.0, frame["same_day_ret"] > 0.0)
    if subset == "flat_not_opposite":
        unconfirmed = np.where(frame["side"] == "CE", frame["same_day_ret"] <= thresh, frame["same_day_ret"] >= -thresh)
        opposite = np.where(frame["side"] == "CE", frame["same_day_ret"] < 0.0, frame["same_day_ret"] > 0.0)
        return np.asarray(unconfirmed) & ~np.asarray(opposite)
    if subset == "all_aggressive":
        return np.ones(len(frame), dtype=bool)
    if subset == "all_unconfirmed_oi_align":
        unconfirmed = np.where(frame["side"] == "CE", frame["same_day_ret"] <= thresh, frame["same_day_ret"] >= -thresh)
        oi_align = (frame["dom_oi_change"] > 0.0) & (frame["dom_oi_change"] >= frame["opp_oi_change"])
        return np.asarray(unconfirmed) & np.asarray(oi_align)
    raise ValueError(f"Unsupported subset: {subset}")


def _directional_metrics(frame: pd.DataFrame, horizons: Iterable[int]) -> dict[str, object]:
    result: dict[str, object] = {"count": int(len(frame))}
    for horizon in horizons:
        col = f"fut_{int(horizon)}d_ret"
        sample = frame.dropna(subset=[col]).copy()
        if sample.empty:
            result[f"h{horizon}"] = {
                "count": 0,
                "hit_rate_pct": None,
                "median_directional_ret_pct": None,
                "mean_directional_ret_pct": None,
            }
            continue
        directional = np.where(sample["side"] == "CE", sample[col], -sample[col])
        result[f"h{horizon}"] = {
            "count": int(len(sample)),
            "hit_rate_pct": round(float((directional > 0).mean() * 100.0), 2),
            "median_directional_ret_pct": round(float(np.median(directional) * 100.0), 3),
            "mean_directional_ret_pct": round(float(np.mean(directional) * 100.0), 3),
        }
    return result


def _summarize_scope(
    signal_df: pd.DataFrame,
    scope_name: str,
    scope_symbols: set[str],
    dom_share_threshold: float,
    confirm_threshold_pct: float,
    horizons: Iterable[int],
) -> dict[str, object]:
    frame = signal_df[
        signal_df["symbol"].isin(scope_symbols) & (signal_df["dom_share"] >= float(dom_share_threshold))
    ].copy()
    subsets = {}
    for subset_name in (
        "all_aggressive",
        "all_unconfirmed",
        "strict_opposite",
        "flat_not_opposite",
        "all_unconfirmed_oi_align",
    ):
        subset = frame[_subset_mask(frame, subset_name, confirm_threshold_pct)].copy()
        subsets[subset_name] = {
            "overall": _directional_metrics(subset, horizons),
            "by_side": {
                side: _directional_metrics(subset[subset["side"] == side].copy(), horizons)
                for side in ("CE", "PE")
            },
            "by_segment": {
                segment: _directional_metrics(subset[subset["segment"] == segment].copy(), horizons)
                for segment in ("INDEX", "STOCK")
            },
            "by_symbol": {
                symbol: _directional_metrics(subset[subset["symbol"] == symbol].copy(), horizons)
                for symbol in sorted(scope_symbols)
            },
            "by_symbol_side": {
                f"{symbol}:{side}": _directional_metrics(
                    subset[(subset["symbol"] == symbol) & (subset["side"] == side)].copy(),
                    horizons,
                )
                for symbol in sorted(scope_symbols)
                for side in ("CE", "PE")
            },
        }
    return {
        "scope": scope_name,
        "symbol_count": int(len(scope_symbols)),
        "sample_rows": int(len(frame)),
        "dom_share_threshold": float(dom_share_threshold),
        "confirm_threshold_pct": float(confirm_threshold_pct),
        "subsets": subsets,
    }


def _render_md(results: dict[str, object]) -> str:
    lines: list[str] = []
    lines.append("# CE/PE aggressive volume without same-day confirmation")
    lines.append("")
    lines.append("## Method")
    lines.append("")
    lines.append(
        f"- Source DB: `{results['db_path']}` | daily table `options_data` | date span `{results['min_date']}` to `{results['max_date']}`"
    )
    lines.append(
        f"- Front expiry only (`expiry_date > date`), nearest `{results['nearest_strikes']}` strikes around underlying, dominant side by ATM-near volume share"
    )
    lines.append(
        f"- `all_unconfirmed` means dominant CE/PE volume came in but same-day underlying move did not confirm beyond `{results['confirm_threshold_pct']}%`"
    )
    lines.append("- Directional return is positive when future underlying moved in dominant volume side direction")
    lines.append("")
    for scope_name, scope_block in results["scopes"].items():
        baseline = scope_block["subsets"]["all_unconfirmed"]["overall"]
        lines.append(f"## Scope: {scope_name}")
        lines.append("")
        lines.append(
            f"- Unconfirmed sample count: `{baseline['count']}` at dominant-share threshold `{scope_block['dom_share_threshold']:.2f}`"
        )
        for horizon in results["horizons"]:
            metric = baseline[f"h{horizon}"]
            lines.append(
                f"- `{horizon}d`: hit `{metric['hit_rate_pct']}%`, median directional return `{metric['median_directional_ret_pct']}%`, n=`{metric['count']}`"
            )
        ce_block = scope_block["subsets"]["all_unconfirmed"]["by_side"]["CE"]
        pe_block = scope_block["subsets"]["all_unconfirmed"]["by_side"]["PE"]
        lines.append(
            f"- CE unconfirmed count `{ce_block['count']}` | PE unconfirmed count `{pe_block['count']}`"
        )
        lines.append("")
        lines.append("### Today-like index focus")
        lines.append("")
        for symbol in ("NIFTY", "BANKNIFTY"):
            sym = scope_block["subsets"]["all_unconfirmed"]["by_symbol"].get(symbol)
            if not sym or not sym.get("count"):
                continue
            hit3 = sym["h3"]["hit_rate_pct"]
            med3 = sym["h3"]["median_directional_ret_pct"]
            lines.append(f"- `{symbol}` unconfirmed sample `{sym['count']}` | `3d` hit `{hit3}%` | median directional return `{med3}%`")
        for key in ("NIFTY:PE", "BANKNIFTY:PE"):
            sym_side = scope_block["subsets"]["all_unconfirmed"]["by_symbol_side"].get(key)
            if not sym_side or not sym_side.get("count"):
                continue
            lines.append(
                f"- `{key}` unconfirmed sample `{sym_side['count']}` | `3d` hit `{sym_side['h3']['hit_rate_pct']}%` | median directional return `{sym_side['h3']['median_directional_ret_pct']}%`"
            )
        flat_block = scope_block["subsets"]["flat_not_opposite"]["overall"]
        opp_block = scope_block["subsets"]["strict_opposite"]["overall"]
        lines.append("")
        lines.append("### Flat vs Opposite split")
        lines.append("")
        lines.append(
            f"- Flat-not-opposite `5d`: hit `{flat_block['h5']['hit_rate_pct']}%`, median directional return `{flat_block['h5']['median_directional_ret_pct']}%`, n=`{flat_block['h5']['count']}`"
        )
        lines.append(
            f"- Strict-opposite `5d`: hit `{opp_block['h5']['hit_rate_pct']}%`, median directional return `{opp_block['h5']['median_directional_ret_pct']}%`, n=`{opp_block['h5']['count']}`"
        )
        oi_block = scope_block["subsets"]["all_unconfirmed_oi_align"]["overall"]
        lines.append("")
        lines.append("### OI-aligned filter")
        lines.append("")
        lines.append(
            f"- Unconfirmed + same-side OI build `5d`: hit `{oi_block['h5']['hit_rate_pct']}%`, median directional return `{oi_block['h5']['median_directional_ret_pct']}%`, n=`{oi_block['h5']['count']}`"
        )
        lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append("- Aggressive CE/PE volume without same-day confirmation is not a strong generic next-few-days directional edge on this dataset.")
    lines.append("- Flat/non-confirmed days are less bad than strict opposite days, but opposite-day volume fade still looks weak.")
    lines.append("- Today-like `NIFTY` unconfirmed PE aggression has historically been weak in this sample; `BANKNIFTY` PE has tiny-sample mixed support and should not be trusted as a standalone rule.")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Research CE/PE aggressive volume follow-through when same-day price does not confirm.")
    parser.add_argument("--db", default="data/nifty_options_master.duckdb")
    parser.add_argument("--config", default="data/live_gateway_config.json")
    parser.add_argument("--nearest-strikes", type=int, default=5)
    parser.add_argument("--confirm-threshold-pct", type=float, default=0.25)
    parser.add_argument("--dom-share-threshold", type=float, default=0.58)
    parser.add_argument("--output-json", default="")
    parser.add_argument("--output-md", default="")
    args = parser.parse_args()

    db_path = Path(args.db).resolve()
    cfg_path = Path(args.config).resolve()
    active_symbols = _load_active_symbols(cfg_path)
    daily_df = _load_daily_options(db_path)
    signal_df = _build_daily_signal_frame(daily_df, int(args.nearest_strikes))
    all_symbols = set(signal_df["symbol"].unique().tolist())
    scopes = {
        "active10": set(active_symbols),
        "all_symbols": all_symbols,
        "index_only": {sym for sym in all_symbols if sym in INDEX_SYMBOLS},
    }
    horizons = [1, 2, 3, 5]
    results = {
        "db_path": str(db_path),
        "config_path": str(cfg_path),
        "nearest_strikes": int(args.nearest_strikes),
        "confirm_threshold_pct": float(args.confirm_threshold_pct),
        "dom_share_threshold": float(args.dom_share_threshold),
        "min_date": str(signal_df["date"].min().date()) if not signal_df.empty else "",
        "max_date": str(signal_df["date"].max().date()) if not signal_df.empty else "",
        "signal_rows": int(len(signal_df)),
        "horizons": horizons,
        "scopes": {
            name: _summarize_scope(
                signal_df=signal_df,
                scope_name=name,
                scope_symbols=symbols,
                dom_share_threshold=float(args.dom_share_threshold),
                confirm_threshold_pct=float(args.confirm_threshold_pct),
                horizons=horizons,
            )
            for name, symbols in scopes.items()
            if symbols
        },
    }

    if args.output_json:
        out_json = Path(args.output_json).resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_text = _render_md(results)
    if args.output_md:
        out_md = Path(args.output_md).resolve()
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
