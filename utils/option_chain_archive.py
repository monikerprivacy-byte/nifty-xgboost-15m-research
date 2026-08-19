from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from utils.live_market import (
    DHAN_INDEX_ALIASES,
    dhan_fetch_instruments_master,
    dhan_resolve_underlying_security_id,
    fetch_dhan_option_chain,
)


MARKET_TZ = ZoneInfo("Asia/Kolkata")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "data" / "live_gateway_config.json"
DEFAULT_OUTPUT_BASE = ROOT / "data" / "option_chain_archive"


def _norm(value: Any) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())


def _symbol_aliases(symbol: str) -> set[str]:
    sym = str(symbol or "").upper().strip()
    aliases = {_norm(sym)}
    for alias in DHAN_INDEX_ALIASES.get(sym, []):
        aliases.add(_norm(alias))
    return {x for x in aliases if x}


def _row_underlying_pool(row: Dict[str, Any]) -> set[str]:
    keys = (
        "UNDERLYING_SYMBOL",
        "SYMBOL_NAME",
        "DISPLAY_NAME",
        "SEM_CUSTOM_SYMBOL",
        "SEM_SMST_SECURITY_ID",
        "SEM_TRADING_SYMBOL",
    )
    out = {_norm(row.get(key)) for key in keys if _norm(row.get(key))}
    return out


def _parse_expiry(value: Any) -> Optional[date]:
    raw = str(value or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%d-%b-%y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).date()
        except Exception:
            continue
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except Exception:
        return None


def _finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except Exception:
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return float(out)


def resolve_dhan_chain_expiries(
    *,
    client_id: str,
    access_token: str,
    symbol: str,
    api_base_url: str = "",
    max_expiries: int = 2,
    as_of_date: Optional[date] = None,
) -> Tuple[List[str], str]:
    sym = str(symbol or "").upper().strip()
    if not sym:
        return [], "Missing symbol"
    aliases = _symbol_aliases(sym)
    as_of = as_of_date or datetime.now(MARKET_TZ).date()
    segments: List[str] = ["NSE_FNO"]
    if sym in {"SENSEX", "BANKEX"}:
        segments = ["BSE_FNO", "NSE_FNO"]
    expiries: set[date] = set()
    errors: List[str] = []
    for segment in segments:
        rows, err = dhan_fetch_instruments_master(
            client_id=client_id,
            access_token=access_token,
            segment=segment,
            api_base_url=api_base_url,
        )
        if err or not rows:
            if err:
                errors.append(f"{segment}:{err}")
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if not _row_underlying_pool(row).intersection(aliases):
                continue
            exp = _parse_expiry(
                row.get("SM_EXPIRY_DATE")
                or row.get("EXPIRY_DATE")
                or row.get("expiryDate")
                or row.get("expiry_date")
            )
            if exp is None or exp < as_of:
                continue
            expiries.add(exp)
    ordered = sorted(expiries)
    if not ordered:
        return [], " | ".join(errors).strip() or "No expiries found"
    return [str(x) for x in ordered[: max(1, int(max_expiries or 1))]], ""


def _collect_leg_rows(
    *,
    symbol: str,
    expiry: str,
    chain_data: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Optional[float]]:
    oc = chain_data.get("oc")
    if not isinstance(oc, dict):
        return [], None
    underlying_price = _finite_float(chain_data.get("last_price"))
    legs: List[Dict[str, Any]] = []
    for strike_key, strike_row in oc.items():
        if not isinstance(strike_row, dict):
            continue
        strike = _finite_float(strike_key)
        if strike is None:
            continue
        for side_key, opt_side in (("ce", "CE"), ("pe", "PE")):
            leg = strike_row.get(side_key)
            if not isinstance(leg, dict):
                continue
            oi = _finite_float(leg.get("oi"))
            prev_oi = _finite_float(leg.get("previous_oi"))
            oi_change = _finite_float(leg.get("oi_change"))
            if oi_change is None and oi is not None and prev_oi is not None:
                oi_change = oi - prev_oi
            bid = _finite_float(leg.get("top_bid_price"))
            ask = _finite_float(leg.get("top_ask_price"))
            bid_qty = _finite_float(leg.get("top_bid_quantity"))
            ask_qty = _finite_float(leg.get("top_ask_quantity"))
            iv = _finite_float(leg.get("implied_volatility"))
            volume = _finite_float(leg.get("volume"))
            last_price = _finite_float(leg.get("last_price"))
            greeks = leg.get("greeks") if isinstance(leg.get("greeks"), dict) else {}
            row = {
                "symbol": symbol,
                "expiry": expiry,
                "strike": strike,
                "option_type": opt_side,
                "oi": oi,
                "previous_oi": prev_oi,
                "oi_change": oi_change,
                "bid": bid,
                "ask": ask,
                "bid_qty": bid_qty,
                "ask_qty": ask_qty,
                "iv": iv,
                "volume": volume,
                "last_price": last_price,
                "delta": _finite_float(greeks.get("delta")),
                "theta": _finite_float(greeks.get("theta")),
                "gamma": _finite_float(greeks.get("gamma")),
                "vega": _finite_float(greeks.get("vega")),
                "rho": _finite_float(greeks.get("rho")),
            }
            legs.append(row)
    return legs, underlying_price


def build_chain_snapshot_record(
    *,
    symbol: str,
    expiry: str,
    underlying_scrip: str,
    underlying_seg: str,
    chain_data: Dict[str, Any],
    captured_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    captured = captured_at.astimezone(MARKET_TZ) if isinstance(captured_at, datetime) else datetime.now(MARKET_TZ)
    legs, underlying_price = _collect_leg_rows(symbol=symbol, expiry=expiry, chain_data=chain_data)
    return {
        "captured_at": captured.isoformat(),
        "capture_date": str(captured.date()),
        "symbol": str(symbol or "").upper().strip(),
        "expiry": str(expiry or "").strip(),
        "underlying_scrip": str(underlying_scrip or "").strip(),
        "underlying_seg": str(underlying_seg or "").strip().upper(),
        "underlying_price": underlying_price,
        "strike_count": int(len({float(row["strike"]) for row in legs if row.get("strike") is not None})),
        "contract_count": int(len(legs)),
        "source": "DHAN_OPTION_CHAIN_ARCHIVE",
        "chain": dict(chain_data or {}),
    }


def derive_chain_precursor_features(
    *,
    symbol: str,
    expiry: str,
    chain_data: Dict[str, Any],
    captured_at: Optional[datetime] = None,
    near_atm_pct: float = 0.005,
    far_otm_pct: float = 0.01,
) -> Dict[str, Any]:
    captured = captured_at.astimezone(MARKET_TZ) if isinstance(captured_at, datetime) else datetime.now(MARKET_TZ)
    legs, underlying_price = _collect_leg_rows(symbol=symbol, expiry=expiry, chain_data=chain_data)
    expiry_date = _parse_expiry(expiry)
    dte = (expiry_date - captured.date()).days if expiry_date else None
    step_candidates = sorted(
        {
            round(abs(float(b["strike"]) - float(a["strike"])), 6)
            for a, b in zip(sorted(legs, key=lambda x: x["strike"]), sorted(legs, key=lambda x: x["strike"])[1:])
            if a.get("strike") is not None and b.get("strike") is not None and abs(float(b["strike"]) - float(a["strike"])) > 0
        }
    )
    strike_step = step_candidates[0] if step_candidates else None

    near_ce_pos = near_pe_pos = 0.0
    near_ce_abs = near_pe_abs = 0.0
    far_ce_pos = far_pe_pos = 0.0
    far_ce_abs = far_pe_abs = 0.0
    far_max_pos = 0.0
    near_lead_side = ""
    near_lead_strike = None
    near_lead_oi_change = None
    far_lead_side = ""
    far_lead_strike = None
    far_lead_oi_change = None
    near_avg_iv = []
    near_avg_spread = []
    total_contracts_with_iv = 0
    total_contracts_with_spread = 0

    if underlying_price is None or underlying_price <= 0:
        return {
            "captured_at": captured.isoformat(),
            "capture_date": str(captured.date()),
            "symbol": str(symbol or "").upper().strip(),
            "expiry": str(expiry or "").strip(),
            "underlying_price": underlying_price,
            "dte": dte,
            "strike_step": strike_step,
            "source": "DHAN_OPTION_CHAIN_ARCHIVE",
            "feature_state": "UNDERLYING_MISSING",
        }

    for leg in legs:
        strike = _finite_float(leg.get("strike"))
        if strike is None:
            continue
        side = str(leg.get("option_type") or "").upper().strip()
        oi_change = _finite_float(leg.get("oi_change")) or 0.0
        dist_pct = abs(strike - underlying_price) / underlying_price if underlying_price else None
        if dist_pct is None:
            continue
        is_otm = (side == "CE" and strike > underlying_price) or (side == "PE" and strike < underlying_price)
        bid = _finite_float(leg.get("bid"))
        ask = _finite_float(leg.get("ask"))
        iv = _finite_float(leg.get("iv"))
        if iv is not None:
            total_contracts_with_iv += 1
        if bid is not None and ask is not None and ask >= bid > 0:
            total_contracts_with_spread += 1
            mid = (bid + ask) / 2.0
            spread_pct = ((ask - bid) / mid) * 100.0 if mid > 0 else None
        else:
            spread_pct = None

        if dist_pct <= near_atm_pct:
            if side == "CE":
                near_ce_abs += abs(oi_change)
                if oi_change > 0:
                    near_ce_pos += oi_change
                    if near_lead_oi_change is None or oi_change > float(near_lead_oi_change):
                        near_lead_side = "CE"
                        near_lead_strike = strike
                        near_lead_oi_change = oi_change
            elif side == "PE":
                near_pe_abs += abs(oi_change)
                if oi_change > 0:
                    near_pe_pos += oi_change
                    if near_lead_oi_change is None or oi_change > float(near_lead_oi_change):
                        near_lead_side = "PE"
                        near_lead_strike = strike
                        near_lead_oi_change = oi_change
            if iv is not None:
                near_avg_iv.append(iv)
            if spread_pct is not None:
                near_avg_spread.append(spread_pct)
        if is_otm and dist_pct > far_otm_pct:
            if side == "CE":
                far_ce_abs += abs(oi_change)
                if oi_change > 0:
                    far_ce_pos += oi_change
                    far_max_pos = max(far_max_pos, oi_change)
                    if far_lead_oi_change is None or oi_change > float(far_lead_oi_change):
                        far_lead_side = "CE"
                        far_lead_strike = strike
                        far_lead_oi_change = oi_change
            elif side == "PE":
                far_pe_abs += abs(oi_change)
                if oi_change > 0:
                    far_pe_pos += oi_change
                    far_max_pos = max(far_max_pos, oi_change)
                    if far_lead_oi_change is None or oi_change > float(far_lead_oi_change):
                        far_lead_side = "PE"
                        far_lead_strike = strike
                        far_lead_oi_change = oi_change

    near_abs_oi_change = near_ce_abs + near_pe_abs
    near_pos_oi_change = near_ce_pos + near_pe_pos
    far_abs_oi_change = far_ce_abs + far_pe_abs
    far_pos_oi_change = far_ce_pos + far_pe_pos
    near_two_sided_balance = (
        min(near_ce_pos, near_pe_pos) / max(near_ce_pos, near_pe_pos)
        if max(near_ce_pos, near_pe_pos) > 0
        else 0.0
    )
    far_otm_concentration = (far_max_pos / far_pos_oi_change) if far_pos_oi_change > 0 else 0.0

    return {
        "captured_at": captured.isoformat(),
        "capture_date": str(captured.date()),
        "symbol": str(symbol or "").upper().strip(),
        "expiry": str(expiry or "").strip(),
        "source": "DHAN_OPTION_CHAIN_ARCHIVE",
        "underlying_price": round(float(underlying_price), 6),
        "dte": dte,
        "strike_step": strike_step,
        "strike_count": int(len({float(row['strike']) for row in legs if row.get('strike') is not None})),
        "contract_count": int(len(legs)),
        "contracts_with_iv": int(total_contracts_with_iv),
        "contracts_with_spread": int(total_contracts_with_spread),
        "near_atm_abs_oi_change": round(float(near_abs_oi_change), 6),
        "near_atm_pos_oi_change": round(float(near_pos_oi_change), 6),
        "near_atm_ce_pos_oi_change": round(float(near_ce_pos), 6),
        "near_atm_pe_pos_oi_change": round(float(near_pe_pos), 6),
        "near_atm_lead_side": near_lead_side,
        "near_atm_lead_strike": round(float(near_lead_strike), 6) if near_lead_strike is not None else None,
        "near_atm_lead_oi_change": round(float(near_lead_oi_change), 6) if near_lead_oi_change is not None else None,
        "near_atm_two_sided_balance": round(float(near_two_sided_balance), 6),
        "far_otm_abs_oi_change": round(float(far_abs_oi_change), 6),
        "far_otm_pos_oi_change": round(float(far_pos_oi_change), 6),
        "far_otm_ce_pos_oi_change": round(float(far_ce_pos), 6),
        "far_otm_pe_pos_oi_change": round(float(far_pe_pos), 6),
        "far_otm_lead_side": far_lead_side,
        "far_otm_lead_strike": round(float(far_lead_strike), 6) if far_lead_strike is not None else None,
        "far_otm_lead_oi_change": round(float(far_lead_oi_change), 6) if far_lead_oi_change is not None else None,
        "far_otm_concentration": round(float(far_otm_concentration), 6),
        "near_atm_avg_iv": round(sum(near_avg_iv) / len(near_avg_iv), 6) if near_avg_iv else None,
        "near_atm_avg_spread_pct": round(sum(near_avg_spread) / len(near_avg_spread), 6) if near_avg_spread else None,
        "expiry_nearness_bucket": (
            "dte_0_1" if dte is not None and dte <= 1 else
            "dte_2_3" if dte is not None and dte <= 3 else
            "dte_4_7" if dte is not None and dte <= 7 else
            "dte_8p"
        ),
        "precursor_state": (
            "NEAR_AND_FAR_BUILD"
            if near_pos_oi_change > 0 and far_pos_oi_change > 0
            else "NEAR_BUILD_ONLY"
            if near_pos_oi_change > 0
            else "FAR_BUILD_ONLY"
            if far_pos_oi_change > 0
            else "NO_POSITIVE_BUILD"
        ),
    }


def append_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, default=str))
            fh.write("\n")


def _load_config(path: Path) -> Dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Unable to load config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid config payload in {path}")
    return payload


def _resolve_symbols(config: Dict[str, Any], symbols_arg: Any) -> List[str]:
    if str(symbols_arg or "").strip():
        return [str(part).upper().strip() for part in str(symbols_arg).split(",") if str(part).strip()]
    symbols = config.get("symbols")
    if isinstance(symbols, list):
        out = [str(part).upper().strip() for part in symbols if str(part).strip()]
        if out:
            return out
    return ["NIFTY", "BANKNIFTY"]


def _output_paths(output_base: Path, capture_date: str) -> Tuple[Path, Path]:
    raw_path = output_base / "raw" / f"date={capture_date}" / "dhan_option_chain_raw.jsonl"
    derived_path = output_base / "derived" / f"date={capture_date}" / "dhan_option_chain_precursors.jsonl"
    return raw_path, derived_path


def run_archive_once(
    *,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    output_base: Path | str = DEFAULT_OUTPUT_BASE,
    symbols_arg: Any = "",
    max_expiries: int = 2,
    captured_at: Optional[datetime] = None,
    chain_sleep_sec: float = 0.0,
    retry_429_sec: float = 0.0,
) -> Dict[str, Any]:
    config_file = Path(config_path).expanduser()
    output_dir = Path(output_base).expanduser()
    config = _load_config(config_file)
    dhan_cfg = config.get("dhan") if isinstance(config.get("dhan"), dict) else {}
    client_id = str(dhan_cfg.get("client_id") or "").strip()
    access_token = str(dhan_cfg.get("access_token") or "").strip()
    api_base_url = str(dhan_cfg.get("api_base_url") or "").strip()
    if not client_id or not access_token:
        raise RuntimeError("Missing Dhan client_id/access_token in config")

    captured = captured_at.astimezone(MARKET_TZ) if isinstance(captured_at, datetime) else datetime.now(MARKET_TZ)
    capture_date = str(captured.date())
    raw_path, derived_path = _output_paths(output_dir, capture_date)
    symbols = _resolve_symbols(config, symbols_arg)

    raw_records: List[Dict[str, Any]] = []
    derived_records: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []
    symbols_processed = 0
    expiry_requests = 0

    for symbol in symbols:
        underlying_scrip, underlying_seg, underlying_err = dhan_resolve_underlying_security_id(
            client_id=client_id,
            access_token=access_token,
            symbol=symbol,
            api_base_url=api_base_url,
        )
        if underlying_err or not underlying_scrip or not underlying_seg:
            error_rows.append(
                {
                    "captured_at": captured.isoformat(),
                    "capture_date": capture_date,
                    "symbol": symbol,
                    "stage": "resolve_underlying",
                    "error": underlying_err or "Missing underlying_scrip/seg",
                }
            )
            continue
        expiries, expiry_err = resolve_dhan_chain_expiries(
            client_id=client_id,
            access_token=access_token,
            symbol=symbol,
            api_base_url=api_base_url,
            max_expiries=max_expiries,
            as_of_date=captured.date(),
        )
        if expiry_err or not expiries:
            error_rows.append(
                {
                    "captured_at": captured.isoformat(),
                    "capture_date": capture_date,
                    "symbol": symbol,
                    "stage": "resolve_expiry",
                    "error": expiry_err or "No expiries found",
                    "underlying_scrip": underlying_scrip,
                    "underlying_seg": underlying_seg,
                }
            )
            continue
        symbols_processed += 1
        for expiry in expiries:
            expiry_requests += 1
            chain_data, chain_err = fetch_dhan_option_chain(
                client_id=client_id,
                access_token=access_token,
                underlying_scrip=underlying_scrip,
                underlying_seg=underlying_seg,
                expiry=expiry,
                api_base_url=api_base_url,
            )
            retried_429 = False
            if chain_err == "HTTP 429" and float(retry_429_sec or 0.0) > 0.0:
                retried_429 = True
                time.sleep(max(1.0, float(retry_429_sec)))
                chain_data, chain_err = fetch_dhan_option_chain(
                    client_id=client_id,
                    access_token=access_token,
                    underlying_scrip=underlying_scrip,
                    underlying_seg=underlying_seg,
                    expiry=expiry,
                    api_base_url=api_base_url,
                )
            if chain_err or not isinstance(chain_data, dict):
                error_rows.append(
                    {
                        "captured_at": captured.isoformat(),
                        "capture_date": capture_date,
                        "symbol": symbol,
                        "expiry": expiry,
                        "stage": "fetch_chain",
                        "error": chain_err or "Missing chain payload",
                        "underlying_scrip": underlying_scrip,
                        "underlying_seg": underlying_seg,
                        "retried_429": retried_429,
                    }
                )
                if float(chain_sleep_sec or 0.0) > 0.0:
                    time.sleep(max(0.0, float(chain_sleep_sec)))
                continue
            raw_rec = build_chain_snapshot_record(
                symbol=symbol,
                expiry=expiry,
                underlying_scrip=underlying_scrip,
                underlying_seg=underlying_seg,
                chain_data=chain_data,
                captured_at=captured,
            )
            derived_rec = derive_chain_precursor_features(
                symbol=symbol,
                expiry=expiry,
                chain_data=chain_data,
                captured_at=captured,
            )
            derived_rec.update(
                {
                    "underlying_scrip": str(underlying_scrip),
                    "underlying_seg": str(underlying_seg).upper(),
                    "expiry_rank": expiries.index(expiry) + 1,
                }
            )
            raw_records.append(raw_rec)
            derived_records.append(derived_rec)
            if float(chain_sleep_sec or 0.0) > 0.0:
                time.sleep(max(0.0, float(chain_sleep_sec)))

    append_jsonl(raw_path, raw_records)
    append_jsonl(derived_path, derived_records)

    return {
        "captured_at": captured.isoformat(),
        "capture_date": capture_date,
        "config_path": str(config_file),
        "output_base": str(output_dir),
        "raw_output_path": str(raw_path),
        "derived_output_path": str(derived_path),
        "symbols_requested": symbols,
        "symbols_processed": int(symbols_processed),
        "expiry_requests": int(expiry_requests),
        "raw_records_written": int(len(raw_records)),
        "derived_records_written": int(len(derived_records)),
        "errors": error_rows,
        "error_count": int(len(error_rows)),
        "status": "ok" if raw_records or derived_records else "empty",
        "chain_sleep_sec": float(chain_sleep_sec or 0.0),
        "retry_429_sec": float(retry_429_sec or 0.0),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive Dhan option-chain snapshots and precursor features.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to live_gateway_config.json")
    parser.add_argument("--output-base", default=str(DEFAULT_OUTPUT_BASE), help="Base output directory")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbol override")
    parser.add_argument("--max-expiries", type=int, default=2, help="How many future expiries to archive per symbol")
    parser.add_argument("--watch-sec", type=float, default=0.0, help="If > 0, rerun continuously every N seconds")
    parser.add_argument("--chain-sleep-sec", type=float, default=0.5, help="Sleep between chain requests to reduce HTTP 429")
    parser.add_argument("--retry-429-sec", type=float, default=8.5, help="Wait and retry once after HTTP 429")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    while True:
        summary = run_archive_once(
            config_path=args.config,
            output_base=args.output_base,
            symbols_arg=args.symbols,
            max_expiries=max(1, int(args.max_expiries or 1)),
            chain_sleep_sec=max(0.0, float(args.chain_sleep_sec or 0.0)),
            retry_429_sec=max(0.0, float(args.retry_429_sec or 0.0)),
        )
        print(json.dumps(summary, ensure_ascii=False, default=str))
        if float(args.watch_sec or 0.0) <= 0.0:
            break
        time.sleep(max(1.0, float(args.watch_sec)))
    return 0
