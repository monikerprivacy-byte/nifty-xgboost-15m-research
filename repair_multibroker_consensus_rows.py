#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import requests

from cross_verify_duckdb_broker_historical import (
    BrokerCreds,
    ContractSample,
    _expected_provider_from_source,
    _load_cfg,
    _load_creds,
)
from utils.live_market import (
    fetch_upstox_historical_candles,
    fyers_candidate_matches_requested_expiry,
    fyers_option_symbol_candidates,
    mstock_resolve_exchange_token,
    upstox_resolve_option_instrument_key,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "data" / "nifty_options_master.duckdb"
DEFAULT_CFG_PATH = ROOT / "data" / "live_gateway_config.json"
DEFAULT_XVERIFY_PATH = ROOT / "logs" / "duckdb_broker_cross_verify_latest.json"
LOGS_DIR = ROOT / "logs"

BROKER_PRIORITY = {"upstox": 0, "fyers": 1, "mstock": 2}


@dataclass(frozen=True)
class ContractKey:
    source: str
    session_date: date
    symbol: str
    strike: float
    option_type: str
    expiry_date: date
    interval: str
    expected_provider: str


def _parse_date(raw: Any) -> date:
    if isinstance(raw, date):
        return raw
    return datetime.strptime(str(raw).strip(), "%Y-%m-%d").date()


def _parse_any_ts(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        return v.replace(tzinfo=None)
    if isinstance(v, (int, float)):
        fv = float(v)
        if fv > 1e12:
            fv /= 1000.0
        return datetime.fromtimestamp(fv)
    s = str(v or "").strip()
    if not s:
        return None
    if s.isdigit():
        return _parse_any_ts(float(s))
    s = s.replace("Z", "")
    if "+" in s:
        s = s.split("+", 1)[0].strip()
    if " IST" in s:
        s = s.replace(" IST", "")
    if len(s) == 16:
        s += ":00"
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def _session_window(sample_date: date) -> Tuple[datetime, datetime]:
    return (
        datetime.combine(sample_date, dtime(hour=9, minute=15)),
        datetime.combine(sample_date, dtime(hour=15, minute=30)),
    )


def _iter_chunks(from_dt: datetime, to_dt: datetime, days_per_chunk: int) -> Iterable[Tuple[datetime, datetime]]:
    cur = from_dt
    step = timedelta(days=max(1, int(days_per_chunk)))
    while cur <= to_dt:
        nxt = min(cur + step - timedelta(seconds=1), to_dt)
        yield cur, nxt
        cur = nxt + timedelta(seconds=1)


def _normalize_rows(rows: Iterable[Dict[str, Any]]) -> Dict[datetime, Dict[str, float]]:
    out: Dict[datetime, Dict[str, float]] = {}
    for r in rows:
        ts = _parse_any_ts(r.get("ts"))
        if ts is None:
            continue
        out[ts] = {
            "open": _safe_float(r.get("open")),
            "high": _safe_float(r.get("high")),
            "low": _safe_float(r.get("low")),
            "close": _safe_float(r.get("close")),
            "vol": _safe_float(r.get("vol")),
        }
    return out


def _fetch_upstox(sample: ContractSample, creds: BrokerCreds, from_dt: datetime, to_dt: datetime) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    key, err = upstox_resolve_option_instrument_key(
        symbol=sample.symbol,
        option_type=sample.option_type,
        expiry=sample.expiry_date,
        strike=sample.strike,
    )
    if not key:
        return {}, err or "upstox_instrument_key_not_found"
    rows, ferr = fetch_upstox_historical_candles(
        api_key=creds.upstox_api_key,
        access_token=creds.upstox_access_token,
        instrument_key=key,
        interval=sample.interval,
        from_dt=from_dt,
        to_dt=to_dt,
        max_retries=1,
    )
    if ferr:
        return {}, str(ferr)
    return _normalize_rows(rows or []), ""


def _fetch_fyers(sample: ContractSample, creds: BrokerCreds, from_dt: datetime, to_dt: datetime) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    try:
        from fyers_apiv3 import fyersModel  # type: ignore
    except Exception as e:
        return {}, f"fyers_import_failed:{type(e).__name__}:{e}"

    resolution = "1" if sample.interval == "1minute" else "15"
    fyers = fyersModel.FyersModel(
        token=creds.fyers_access_token,
        is_async=False,
        client_id=creds.fyers_client_id,
        log_path="",
    )
    cands = fyers_option_symbol_candidates(
        symbol=sample.symbol,
        option_type=sample.option_type,
        expiry=sample.expiry_date,
        strike=sample.strike,
    )
    cands = [s for s in cands if fyers_candidate_matches_requested_expiry(s, sample.expiry_date)]
    if not cands:
        return {}, f"fyers_expiry_guard_no_symbol_for_expiry:{sample.expiry_date}"

    last_err = "fyers_no_symbol"
    for fsym in cands[:10]:
        try:
            resp = fyers.history(
                data={
                    "symbol": fsym,
                    "resolution": resolution,
                    "date_format": "1",
                    "range_from": from_dt.strftime("%Y-%m-%d"),
                    "range_to": to_dt.strftime("%Y-%m-%d"),
                    "cont_flag": "1",
                }
            )
        except Exception as e:
            last_err = f"fyers_history_exc:{type(e).__name__}:{e}"
            continue
        if not isinstance(resp, dict):
            last_err = f"fyers_bad_resp:{type(resp).__name__}"
            continue
        if str(resp.get("s", "")).lower() != "ok":
            last_err = str(resp.get("message") or resp.get("code") or "fyers_no_data")
            continue
        candles = resp.get("candles")
        if not isinstance(candles, list) or not candles:
            last_err = "fyers_empty_candles"
            continue
        parsed: List[Dict[str, Any]] = []
        for row in candles:
            if not isinstance(row, list) or len(row) < 5:
                continue
            parsed.append(
                {
                    "ts": row[0],
                    "open": row[1],
                    "high": row[2],
                    "low": row[3],
                    "close": row[4],
                    "vol": row[5] if len(row) > 5 else 0.0,
                }
            )
        if parsed:
            return _normalize_rows(parsed), ""
    return {}, last_err


def _fetch_mstock(sample: ContractSample, creds: BrokerCreds, from_dt: datetime, to_dt: datetime) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    tok, terr = mstock_resolve_exchange_token(
        api_key=creds.mstock_api_key,
        access_token=creds.mstock_access_token,
        exchange_segment="NFO",
        symbol=sample.symbol,
        option_type=sample.option_type,
        strike=sample.strike,
        expiry_date=sample.expiry_date,
    )
    if not tok:
        return {}, terr or "mstock_token_resolve_failed"
    iv = "ONE_MINUTE" if sample.interval == "1minute" else "FIFTEEN_MINUTE"
    chunk_days = 2 if sample.interval == "1minute" else 30
    rows: List[Dict[str, Any]] = []
    last_err = ""
    headers = {
        "X-Mirae-Version": "1",
        "Authorization": f"Bearer {creds.mstock_access_token}",
        "X-PrivateKey": creds.mstock_api_key,
        "Content-Type": "application/json",
    }
    for cfrom, cto in _iter_chunks(from_dt, to_dt, chunk_days):
        try:
            resp = requests.get(
                "https://api.mstock.trade/openapi/typeb/instruments/historical",
                json={
                    "exchange": "NFO",
                    "symboltoken": str(tok),
                    "interval": iv,
                    "fromdate": cfrom.strftime("%Y-%m-%d %H:%M"),
                    "todate": cto.strftime("%Y-%m-%d %H:%M"),
                },
                headers=headers,
                timeout=20,
            )
            payload = resp.json() if resp.content else {}
        except Exception as e:
            last_err = f"mstock_req_exc:{type(e).__name__}:{e}"
            continue
        if int(getattr(resp, "status_code", 0)) != 200:
            last_err = f"mstock_http_{int(resp.status_code)}:{str(payload)[:120]}"
            continue
        candles: List[Any] = []
        if isinstance(payload, dict):
            data = payload.get("data")
            if isinstance(data, dict) and isinstance(data.get("candles"), list):
                candles = data.get("candles") or []
        if not candles:
            continue
        for row in candles:
            if not isinstance(row, list) or len(row) < 5:
                continue
            rows.append(
                {
                    "ts": row[0],
                    "open": row[1],
                    "high": row[2],
                    "low": row[3],
                    "close": row[4],
                    "vol": row[5] if len(row) > 5 else 0.0,
                }
            )
    if not rows:
        return {}, last_err or "mstock_no_data"
    return _normalize_rows(rows), ""


def _load_local_rows(conn: duckdb.DuckDBPyConnection, table: str, key: ContractKey) -> Dict[datetime, Dict[str, float]]:
    rows = conn.execute(
        f"""
        SELECT ts, open, high, low, close, coalesce(vol, 0)
        FROM {table}
        WHERE source = ?
          AND date = ?
          AND symbol = ?
          AND strike = ?
          AND option_type = ?
          AND expiry_date = ?
        ORDER BY ts
        """,
        [key.source, key.session_date, key.symbol, key.strike, key.option_type, key.expiry_date],
    ).fetchall()
    out: Dict[datetime, Dict[str, float]] = {}
    for ts, o, h, l, c, v in rows:
        if not isinstance(ts, datetime):
            continue
        out[ts] = {
            "open": _safe_float(o),
            "high": _safe_float(h),
            "low": _safe_float(l),
            "close": _safe_float(c),
            "vol": _safe_float(v),
        }
    return out


def _max_ohlc_diff(a: Dict[str, float], b: Dict[str, float]) -> float:
    return max(abs(a["open"] - b["open"]), abs(a["high"] - b["high"]), abs(a["low"] - b["low"]), abs(a["close"] - b["close"]))


def _vol_close(a: float, b: float, abs_tol: float, rel_tol: float) -> bool:
    ad = abs(a - b)
    if ad <= abs_tol:
        return True
    denom = max(1.0, abs(a), abs(b))
    return (ad / denom) <= rel_tol


def _pick_consensus_pair(
    provider_rows: Dict[str, Dict[str, float]],
    expected_provider: str,
    pair_price_tol: float,
    pair_vol_abs_tol: float,
    pair_vol_rel_tol: float,
) -> Optional[Tuple[str, str]]:
    pairs = []
    names = sorted(provider_rows.keys(), key=lambda x: BROKER_PRIORITY.get(x, 99))
    for a, b in combinations(names, 2):
        ra = provider_rows[a]
        rb = provider_rows[b]
        ohlc_diff = _max_ohlc_diff(ra, rb)
        if ohlc_diff > pair_price_tol:
            continue
        if not _vol_close(ra["vol"], rb["vol"], abs_tol=pair_vol_abs_tol, rel_tol=pair_vol_rel_tol):
            continue
        contains_expected = 1 if expected_provider in {a, b} else 0
        pairs.append((contains_expected, -ohlc_diff, -abs(ra["vol"] - rb["vol"]), a, b))
    if not pairs:
        return None
    pairs.sort(reverse=True)
    _, _, _, a, b = pairs[0]
    return (a, b)


def _to_contract_sample(k: ContractKey) -> ContractSample:
    dummy = datetime.combine(k.session_date, dtime(hour=9, minute=15))
    return ContractSample(
        source=k.source,
        interval=k.interval,
        expected_provider=k.expected_provider,
        session_date=k.session_date,
        symbol=k.symbol,
        strike=k.strike,
        option_type=k.option_type,
        expiry_date=k.expiry_date,
        local_rows=0,
        min_ts=dummy,
        max_ts=dummy,
    )


def _load_mismatch_contracts(xverify_path: Path, source_filter: str, min_mismatch_rows: int, max_contracts: int) -> List[ContractKey]:
    raw = json.loads(xverify_path.read_text(encoding="utf-8"))
    checks = raw.get("checks", [])
    out: List[ContractKey] = []
    for c in checks:
        src = str(c.get("source") or "")
        if source_filter and source_filter.lower() not in src.lower():
            continue
        expected = _expected_provider_from_source(src)
        providers = c.get("providers") if isinstance(c.get("providers"), dict) else {}
        ev = providers.get(expected) if isinstance(providers, dict) else {}
        cmp = ev.get("compare") if isinstance(ev, dict) and isinstance(ev.get("compare"), dict) else {}
        mism = int(cmp.get("ohlc_mismatch_rows", 0) or 0)
        if mism < max(1, min_mismatch_rows):
            continue
        try:
            out.append(
                ContractKey(
                    source=src,
                    session_date=_parse_date(c.get("session_date")),
                    symbol=str(c.get("symbol") or "").upper(),
                    strike=float(c.get("strike")),
                    option_type=str(c.get("option_type") or "").upper(),
                    expiry_date=_parse_date(c.get("expiry_date")),
                    interval=str(c.get("interval") or "15minute"),
                    expected_provider=expected,
                )
            )
        except Exception:
            continue
    out.sort(key=lambda x: (x.session_date, x.symbol, x.strike, x.option_type), reverse=True)
    return out[: max(1, int(max_contracts))]


def _run_repair(
    db_path: Path,
    cfg_path: Path,
    xverify_path: Path,
    source_filter: str,
    min_mismatch_rows: int,
    max_contracts: int,
    local_price_tol: float,
    local_vol_abs_tol: float,
    pair_price_tol: float,
    pair_vol_abs_tol: float,
    pair_vol_rel_tol: float,
    selection_table: str,
    target_tables: Sequence[str],
    apply: bool,
) -> Dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    creds = _load_creds(cfg)
    contracts = _load_mismatch_contracts(
        xverify_path=xverify_path,
        source_filter=source_filter,
        min_mismatch_rows=min_mismatch_rows,
        max_contracts=max_contracts,
    )
    conn = duckdb.connect(str(db_path))
    try:
        repair_rows: List[Tuple[Any, ...]] = []
        per_contract: List[Dict[str, Any]] = []
        for key in contracts:
            local_rows = _load_local_rows(conn, selection_table, key)
            sample = _to_contract_sample(key)
            from_dt, to_dt = _session_window(key.session_date)
            up, e_up = _fetch_upstox(sample, creds, from_dt, to_dt)
            fy, e_fy = _fetch_fyers(sample, creds, from_dt, to_dt)
            ms, e_ms = _fetch_mstock(sample, creds, from_dt, to_dt)
            broker_map = {"upstox": up, "fyers": fy, "mstock": ms}
            candidate_ts = sorted(set(local_rows.keys()) & (set(up.keys()) | set(fy.keys()) | set(ms.keys())))

            cons_cnt = 0
            upd_cnt = 0
            ts_preview: List[Dict[str, Any]] = []
            for ts in candidate_ts:
                provider_rows = {p: rows[ts] for p, rows in broker_map.items() if ts in rows}
                if len(provider_rows) < 2:
                    continue
                pair = _pick_consensus_pair(
                    provider_rows=provider_rows,
                    expected_provider=key.expected_provider,
                    pair_price_tol=pair_price_tol,
                    pair_vol_abs_tol=pair_vol_abs_tol,
                    pair_vol_rel_tol=pair_vol_rel_tol,
                )
                if pair is None:
                    continue
                cons_cnt += 1
                chosen_provider = key.expected_provider if key.expected_provider in pair else sorted(pair, key=lambda x: BROKER_PRIORITY.get(x, 99))[0]
                chosen = provider_rows[chosen_provider]
                local = local_rows[ts]
                local_ohlc_diff = _max_ohlc_diff(local, chosen)
                local_vol_diff = abs(local["vol"] - chosen["vol"])
                if local_ohlc_diff <= local_price_tol and local_vol_diff <= local_vol_abs_tol:
                    continue
                upd_cnt += 1
                repair_rows.append(
                    (
                        chosen["open"],
                        chosen["high"],
                        chosen["low"],
                        chosen["close"],
                        chosen["vol"],
                        key.source,
                        key.session_date,
                        key.symbol,
                        key.strike,
                        key.option_type,
                        key.expiry_date,
                        ts,
                    )
                )
                if len(ts_preview) < 10:
                    ts_preview.append(
                        {
                            "ts": str(ts),
                            "chosen_provider": chosen_provider,
                            "pair": list(pair),
                            "local_ohlc_diff": round(local_ohlc_diff, 6),
                            "local_vol_diff": round(local_vol_diff, 6),
                            "new_row": {k: round(v, 6) for k, v in chosen.items()},
                        }
                    )

            per_contract.append(
                {
                    "source": key.source,
                    "session_date": str(key.session_date),
                    "symbol": key.symbol,
                    "strike": key.strike,
                    "option_type": key.option_type,
                    "expiry_date": str(key.expiry_date),
                    "expected_provider": key.expected_provider,
                    "local_rows": len(local_rows),
                    "provider_rows": {"upstox": len(up), "fyers": len(fy), "mstock": len(ms)},
                    "provider_errors": {"upstox": e_up, "fyers": e_fy, "mstock": e_ms},
                    "consensus_timestamps": cons_cnt,
                    "rows_to_update": upd_cnt,
                    "sample_updates": ts_preview,
                }
            )

        updated = {tbl: 0 for tbl in target_tables}
        if apply and repair_rows:
            for table in target_tables:
                touched = 0
                for row in repair_rows:
                    touched += int(
                        conn.execute(
                            f"""
                            SELECT count(*)
                            FROM {table}
                            WHERE source = ?
                              AND date = ?
                              AND symbol = ?
                              AND strike = ?
                              AND option_type = ?
                              AND expiry_date = ?
                              AND ts = ?
                            """,
                            row[5:12],
                        ).fetchone()[0]
                        or 0
                    )
                    conn.execute(
                        f"""
                        UPDATE {table}
                        SET open = ?, high = ?, low = ?, close = ?, vol = ?
                        WHERE source = ?
                          AND date = ?
                          AND symbol = ?
                          AND strike = ?
                          AND option_type = ?
                          AND expiry_date = ?
                          AND ts = ?
                        """,
                        row,
                    )
                updated[table] = int(touched)
    finally:
        conn.close()

    return {
        "generated_at": datetime.now().isoformat(),
        "apply": bool(apply),
        "db_path": str(db_path),
        "cfg_path": str(cfg_path),
        "xverify_path": str(xverify_path),
        "source_filter": source_filter,
        "selection_table": selection_table,
        "target_tables": list(target_tables),
        "params": {
            "min_mismatch_rows": int(min_mismatch_rows),
            "max_contracts": int(max_contracts),
            "local_price_tol": float(local_price_tol),
            "local_vol_abs_tol": float(local_vol_abs_tol),
            "pair_price_tol": float(pair_price_tol),
            "pair_vol_abs_tol": float(pair_vol_abs_tol),
            "pair_vol_rel_tol": float(pair_vol_rel_tol),
        },
        "contracts_considered": len(contracts),
        "rows_selected_for_update": len(repair_rows),
        "rows_updated": updated,
        "contracts": per_contract,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Repair local rows using 2-of-3 multi-broker consensus (OHLC+volume).")
    ap.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    ap.add_argument("--cfg-path", default=str(DEFAULT_CFG_PATH))
    ap.add_argument("--xverify-json", default=str(DEFAULT_XVERIFY_PATH))
    ap.add_argument("--source-filter", default="upstox_api_15m")
    ap.add_argument("--min-mismatch-rows", type=int, default=1)
    ap.add_argument("--max-contracts", type=int, default=20)
    ap.add_argument("--local-price-tol", type=float, default=0.05)
    ap.add_argument("--local-vol-abs-tol", type=float, default=0.0)
    ap.add_argument("--pair-price-tol", type=float, default=0.50)
    ap.add_argument("--pair-vol-abs-tol", type=float, default=0.0)
    ap.add_argument("--pair-vol-rel-tol", type=float, default=0.0)
    ap.add_argument("--selection-table", default="intraday_options_data")
    ap.add_argument(
        "--target-tables",
        default="intraday_options_data,intraday_options_data_curated",
        help="Comma-separated target tables to update.",
    )
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    target_tables = [x.strip() for x in str(args.target_tables or "").split(",") if x.strip()]
    if not target_tables:
        target_tables = ["intraday_options_data", "intraday_options_data_curated"]

    report = _run_repair(
        db_path=Path(args.db_path),
        cfg_path=Path(args.cfg_path),
        xverify_path=Path(args.xverify_json),
        source_filter=str(args.source_filter or "").strip(),
        min_mismatch_rows=max(1, int(args.min_mismatch_rows)),
        max_contracts=max(1, int(args.max_contracts)),
        local_price_tol=max(0.0, float(args.local_price_tol)),
        local_vol_abs_tol=max(0.0, float(args.local_vol_abs_tol)),
        pair_price_tol=max(0.0, float(args.pair_price_tol)),
        pair_vol_abs_tol=max(0.0, float(args.pair_vol_abs_tol)),
        pair_vol_rel_tol=max(0.0, float(args.pair_vol_rel_tol)),
        selection_table=str(args.selection_table or "intraday_options_data").strip(),
        target_tables=target_tables,
        apply=bool(args.apply),
    )

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    js = LOGS_DIR / f"multibroker_consensus_row_repair_{stamp}.json"
    latest_js = LOGS_DIR / "multibroker_consensus_row_repair_latest.json"
    blob = json.dumps(report, indent=2, default=str)
    js.write_text(blob, encoding="utf-8")
    latest_js.write_text(blob, encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "apply": bool(args.apply),
                "json_report": str(js),
                "latest_json": str(latest_js),
                "contracts_considered": int(report.get("contracts_considered", 0)),
                "rows_selected_for_update": int(report.get("rows_selected_for_update", 0)),
                "rows_updated": report.get("rows_updated", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
