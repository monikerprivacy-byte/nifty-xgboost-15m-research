#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import duckdb
import requests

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
LOGS_DIR = ROOT / "logs"
IST = timezone(timedelta(hours=5, minutes=30))
FYERS_STRICT_EXPIRY_GUARD = str(os.getenv("FYERS_STRICT_EXPIRY_GUARD", "1")).strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}


@dataclass(frozen=True)
class ContractSample:
    source: str
    interval: str
    expected_provider: str
    session_date: date
    symbol: str
    strike: float
    option_type: str
    expiry_date: date
    local_rows: int
    min_ts: datetime
    max_ts: datetime


@dataclass(frozen=True)
class BrokerCreds:
    upstox_api_key: str
    upstox_access_token: str
    fyers_client_id: str
    fyers_access_token: str
    mstock_api_key: str
    mstock_access_token: str


def _load_cfg(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _load_creds(cfg: Dict[str, Any]) -> BrokerCreds:
    up = cfg.get("upstox") if isinstance(cfg.get("upstox"), dict) else {}
    fy = cfg.get("fyers") if isinstance(cfg.get("fyers"), dict) else {}
    ms = cfg.get("mstock_typea") if isinstance(cfg.get("mstock_typea"), dict) else {}
    return BrokerCreds(
        upstox_api_key=str(up.get("api_key", "") or "").strip(),
        upstox_access_token=str(up.get("access_token", "") or "").strip(),
        fyers_client_id=str(fy.get("client_id", "") or "").strip(),
        fyers_access_token=str(fy.get("access_token", "") or "").strip(),
        mstock_api_key=str(ms.get("api_key", "") or "").strip(),
        mstock_access_token=str(ms.get("access_token", "") or "").strip(),
    )


def _parse_date(raw: str) -> date:
    return datetime.strptime(str(raw).strip(), "%Y-%m-%d").date()


def _parse_interval_from_source(source: str) -> str:
    s = str(source or "").upper().strip()
    if s.endswith("_1M"):
        return "1minute"
    if s.endswith("_15M"):
        return "15minute"
    return "15minute"


def _expected_provider_from_source(source: str) -> str:
    s = str(source or "").upper().strip()
    if s.startswith("HYBRID_UPSTOX_"):
        return "upstox"
    if s.startswith("HYBRID_FYERS_"):
        return "fyers"
    if s.startswith("HYBRID_MSTOCK_"):
        return "mstock"
    if s.startswith("UPSTOX_API_") or s.startswith("UPSTOX_"):
        return "upstox"
    if s.startswith("FYERS_"):
        return "fyers"
    if s.startswith("MSTOCK_"):
        return "mstock"
    return "unknown"


def _session_window(sample_date: date) -> Tuple[datetime, datetime]:
    from_dt = datetime.combine(sample_date, dtime(hour=9, minute=15))
    to_dt = datetime.combine(sample_date, dtime(hour=15, minute=30))
    return from_dt, to_dt


def _parse_any_ts(v: Any) -> Optional[datetime]:
    if isinstance(v, datetime):
        if v.tzinfo is not None:
            return v.astimezone(IST).replace(tzinfo=None)
        return v
    if isinstance(v, date):
        return datetime.combine(v, dtime())
    if isinstance(v, (int, float)):
        fv = float(v)
        if fv > 1e12:
            fv = fv / 1000.0
        return datetime.fromtimestamp(fv, tz=timezone.utc).astimezone(IST).replace(tzinfo=None)
    s = str(v or "").strip()
    if not s:
        return None
    if s.isdigit():
        return _parse_any_ts(float(s))
    s2 = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is not None:
            return dt.astimezone(IST).replace(tzinfo=None)
        return dt
    except Exception:
        pass
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        return float(v)
    except Exception:
        return None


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
        o = _safe_float(r.get("open"))
        h = _safe_float(r.get("high"))
        l = _safe_float(r.get("low"))
        c = _safe_float(r.get("close"))
        if o is None or h is None or l is None or c is None:
            continue
        out[ts] = {"open": o, "high": h, "low": l, "close": c}
    return out


def _fetch_upstox(
    sample: ContractSample,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    if not creds.upstox_access_token:
        return {}, "missing_upstox_access_token"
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


def _fetch_fyers(
    sample: ContractSample,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    if not creds.fyers_client_id or not creds.fyers_access_token:
        return {}, "missing_fyers_credentials"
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
    if FYERS_STRICT_EXPIRY_GUARD:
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
                }
            )
        if parsed:
            return _normalize_rows(parsed), ""
    return {}, last_err


def _fetch_mstock(
    sample: ContractSample,
    creds: BrokerCreds,
    from_dt: datetime,
    to_dt: datetime,
) -> Tuple[Dict[datetime, Dict[str, float]], str]:
    if not creds.mstock_api_key or not creds.mstock_access_token:
        return {}, "missing_mstock_credentials"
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
                }
            )
    if not rows:
        return {}, last_err or "mstock_no_data"
    return _normalize_rows(rows), ""


def _compare_rows(
    local_rows: Dict[datetime, Dict[str, float]],
    remote_rows: Dict[datetime, Dict[str, float]],
    tol: float,
) -> Dict[str, Any]:
    local_ts = set(local_rows.keys())
    remote_ts = set(remote_rows.keys())
    overlap = sorted(local_ts & remote_ts)
    missing_remote = len(local_ts - remote_ts)
    extra_remote = len(remote_ts - local_ts)

    mismatch = 0
    max_abs = 0.0
    close_abs_sum = 0.0
    close_abs_max = 0.0
    for ts in overlap:
        l = local_rows[ts]
        r = remote_rows[ts]
        diffs = [abs(l["open"] - r["open"]), abs(l["high"] - r["high"]), abs(l["low"] - r["low"]), abs(l["close"] - r["close"])]
        if any(d > tol for d in diffs):
            mismatch += 1
        dclose = abs(l["close"] - r["close"])
        close_abs_sum += dclose
        close_abs_max = max(close_abs_max, dclose)
        max_abs = max(max_abs, max(diffs))

    local_cnt = len(local_rows)
    overlap_cnt = len(overlap)
    return {
        "local_rows": local_cnt,
        "remote_rows": len(remote_rows),
        "overlap_rows": overlap_cnt,
        "missing_remote_rows": missing_remote,
        "extra_remote_rows": extra_remote,
        "missing_remote_pct_of_local": round((100.0 * missing_remote / max(1, local_cnt)), 4),
        "overlap_pct_of_local": round((100.0 * overlap_cnt / max(1, local_cnt)), 4),
        "ohlc_mismatch_rows": mismatch,
        "ohlc_mismatch_pct_of_overlap": round((100.0 * mismatch / max(1, overlap_cnt)), 4),
        "ohlc_bad_pct_of_local": round((100.0 * (mismatch + missing_remote) / max(1, local_cnt)), 4),
        "close_mae_overlap": round((close_abs_sum / max(1, overlap_cnt)), 6),
        "close_max_abs_overlap": round(close_abs_max, 6),
        "max_abs_diff_overlap": round(max_abs, 6),
    }


def _select_samples(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    from_date: date,
    to_date: date,
    per_source: int,
    source_regex: str,
) -> List[ContractSample]:
    rows = conn.execute(
        f"""
        WITH daily AS (
            SELECT
                source,
                date,
                symbol,
                strike,
                option_type,
                expiry_date,
                COUNT(*) AS local_rows,
                MIN(ts) AS min_ts,
                MAX(ts) AS max_ts
            FROM {table_name}
            WHERE date BETWEEN ? AND ?
              AND regexp_matches(source, ?)
            GROUP BY 1,2,3,4,5,6
        ),
        ranked AS (
            SELECT
                *,
                row_number() OVER (
                    PARTITION BY source
                    ORDER BY date DESC, local_rows DESC, symbol, strike, option_type
                ) AS rn
            FROM daily
        )
        SELECT
            source, date, symbol, strike, option_type, expiry_date,
            local_rows, min_ts, max_ts
        FROM ranked
        WHERE rn <= ?
        ORDER BY source, rn
        """,
        [from_date, to_date, str(source_regex), int(max(1, per_source))],
    ).fetchall()

    out: List[ContractSample] = []
    for row in rows:
        src = str(row[0] or "").strip()
        session_date = row[1]
        symbol = str(row[2] or "").strip().upper()
        strike = float(row[3])
        side = str(row[4] or "").strip().upper()
        expiry = row[5]
        local_rows = int(row[6] or 0)
        min_ts = row[7]
        max_ts = row[8]
        if not src or not symbol or side not in {"CE", "PE"} or local_rows <= 0:
            continue
        if not isinstance(session_date, date) or not isinstance(expiry, date):
            continue
        if not isinstance(min_ts, datetime) or not isinstance(max_ts, datetime):
            continue
        out.append(
            ContractSample(
                source=src,
                interval=_parse_interval_from_source(src),
                expected_provider=_expected_provider_from_source(src),
                session_date=session_date,
                symbol=symbol,
                strike=strike,
                option_type=side,
                expiry_date=expiry,
                local_rows=local_rows,
                min_ts=min_ts,
                max_ts=max_ts,
            )
        )
    return out


def _load_local_rows(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    sample: ContractSample,
) -> Dict[datetime, Dict[str, float]]:
    rows = conn.execute(
        f"""
        SELECT ts, open, high, low, close
        FROM {table_name}
        WHERE source = ?
          AND date = ?
          AND symbol = ?
          AND strike = ?
          AND option_type = ?
          AND expiry_date = ?
        ORDER BY ts
        """,
        [
            sample.source,
            sample.session_date,
            sample.symbol,
            float(sample.strike),
            sample.option_type,
            sample.expiry_date,
        ],
    ).fetchall()
    parsed: Dict[datetime, Dict[str, float]] = {}
    for ts, o, h, l, c in rows:
        if not isinstance(ts, datetime):
            continue
        if o is None or h is None or l is None or c is None:
            continue
        parsed[ts] = {
            "open": float(o),
            "high": float(h),
            "low": float(l),
            "close": float(c),
        }
    return parsed


def _summarize(report: Dict[str, Any]) -> Dict[str, Any]:
    checks = report.get("checks", [])
    expected_total_local = 0
    expected_total_local_verified = 0
    expected_total_bad_verified = 0
    expected_fetch_fail = 0
    expected_fetch_fail_infra = 0
    expected_fetch_fail_other = 0
    by_provider: Dict[str, Dict[str, float]] = {}
    expected_by_source: Dict[str, Dict[str, float]] = {}
    expected_fetch_fail_reasons: Dict[str, int] = {}

    def _is_infra_fetch_error(err: str) -> bool:
        raw = str(err or "").lower()
        if not raw:
            return False
        needles = (
            "modulenotfounderror",
            "no module named",
            "nameresolutionerror",
            "failed to resolve",
            "nodename nor servname",
            "connectionpool",
            "max retries exceeded",
            "missing ",
            "missing_",
            "credentials unavailable",
            "import_failed",
        )
        return any(n in raw for n in needles)

    for chk in checks:
        expected = str(chk.get("expected_provider", "")).strip().lower()
        local_rows = int(chk.get("local_rows", 0) or 0)
        providers = chk.get("providers", {})
        if isinstance(providers, dict):
            for pname, pv in providers.items():
                if pname not in by_provider:
                    by_provider[pname] = {
                        "samples": 0.0,
                        "fetch_ok": 0.0,
                        "overlap_pct_sum": 0.0,
                        "bad_pct_sum": 0.0,
                    }
                by_provider[pname]["samples"] += 1
                if bool(pv.get("fetch_ok", False)):
                    by_provider[pname]["fetch_ok"] += 1
                    cmp = pv.get("compare", {}) if isinstance(pv.get("compare"), dict) else {}
                    by_provider[pname]["overlap_pct_sum"] += float(cmp.get("overlap_pct_of_local", 0.0) or 0.0)
                    by_provider[pname]["bad_pct_sum"] += float(cmp.get("ohlc_bad_pct_of_local", 0.0) or 0.0)

        if expected in {"upstox", "fyers", "mstock"}:
            expected_total_local += local_rows
            ev = providers.get(expected, {}) if isinstance(providers, dict) else {}
            src = str(chk.get("source", "") or "")
            if src and src not in expected_by_source:
                expected_by_source[src] = {
                    "samples": 0.0,
                    "local_rows": 0.0,
                    "bad_rows_est": 0.0,
                    "close_mae_sum": 0.0,
                    "close_max_abs": 0.0,
                }
            if src:
                expected_by_source[src]["samples"] += 1.0
                expected_by_source[src]["local_rows"] += float(local_rows)
            if not bool(ev.get("fetch_ok", False)):
                expected_fetch_fail += 1
                ferr = str(ev.get("fetch_err", "") or "").strip()
                if ferr:
                    expected_fetch_fail_reasons[ferr] = int(expected_fetch_fail_reasons.get(ferr, 0) + 1)
                if _is_infra_fetch_error(ferr):
                    expected_fetch_fail_infra += 1
                else:
                    expected_fetch_fail_other += 1
                if src:
                    # Do not treat fetch-fail as data mismatch; mark as unknown verification.
                    expected_by_source[src]["bad_rows_est"] += 0.0
            else:
                expected_total_local_verified += local_rows
                cmp = ev.get("compare", {}) if isinstance(ev.get("compare"), dict) else {}
                raw_bad = cmp.get("ohlc_bad_pct_of_local")
                bad_pct = 100.0 if raw_bad is None else float(raw_bad)
                bad_rows = float(local_rows * bad_pct / 100.0)
                expected_total_bad_verified += int(round(bad_rows))
                if src:
                    expected_by_source[src]["bad_rows_est"] += bad_rows
                    expected_by_source[src]["close_mae_sum"] += float(cmp.get("close_mae_overlap", 0.0) or 0.0)
                    expected_by_source[src]["close_max_abs"] = max(
                        float(expected_by_source[src]["close_max_abs"]),
                        float(cmp.get("close_max_abs_overlap", 0.0) or 0.0),
                    )

    provider_out: Dict[str, Any] = {}
    for pname, pv in by_provider.items():
        smp = max(1.0, pv["samples"])
        ok = max(1.0, pv["fetch_ok"])
        provider_out[pname] = {
            "samples": int(pv["samples"]),
            "fetch_success_rate": round(100.0 * pv["fetch_ok"] / smp, 2),
            "avg_overlap_pct_of_local": round(pv["overlap_pct_sum"] / ok, 4),
            "avg_ohlc_bad_pct_of_local": round(pv["bad_pct_sum"] / ok, 4),
        }

    expected_bad_pct_verified = round(100.0 * expected_total_bad_verified / max(1, expected_total_local_verified), 4)
    coverage_pct_local = round(100.0 * expected_total_local_verified / max(1, expected_total_local), 4)
    probable_data_issue = expected_total_local_verified > 0 and expected_bad_pct_verified > 8.0
    external_verification_blocked = expected_total_local_verified == 0 and expected_fetch_fail > 0
    if coverage_pct_local >= 60.0 and len(checks) >= 6:
        confidence = "high"
    elif coverage_pct_local >= 25.0:
        confidence = "medium"
    else:
        confidence = "low"

    expected_by_source_out: Dict[str, Any] = {}
    for src, v in sorted(expected_by_source.items()):
        rows = max(1.0, v["local_rows"])
        smp = max(1.0, v["samples"])
        expected_by_source_out[src] = {
            "samples": int(v["samples"]),
            "local_rows": int(round(v["local_rows"])),
            "bad_pct_est": round(100.0 * v["bad_rows_est"] / rows, 4),
            "close_mae_avg": round(v["close_mae_sum"] / smp, 6),
            "close_max_abs": round(v["close_max_abs"], 6),
        }

    return {
        "samples_checked": len(checks),
        "expected_provider_total_local_rows": expected_total_local,
        "expected_provider_verified_local_rows": expected_total_local_verified,
        "expected_provider_verification_coverage_pct_local": coverage_pct_local,
        "expected_provider_total_bad_rows_est": expected_total_bad_verified,
        "expected_provider_bad_pct_est": expected_bad_pct_verified,
        "expected_provider_fetch_fail_samples": expected_fetch_fail,
        "expected_provider_fetch_fail_infra_samples": expected_fetch_fail_infra,
        "expected_provider_fetch_fail_other_samples": expected_fetch_fail_other,
        "expected_provider_fetch_fail_reason_counts": dict(
            sorted(expected_fetch_fail_reasons.items(), key=lambda x: x[1], reverse=True)
        ),
        "expected_provider_by_source": expected_by_source_out,
        "provider_stats": provider_out,
        "probable_data_issue": probable_data_issue,
        "external_verification_blocked": external_verification_blocked,
        "diagnosis_confidence": confidence,
    }


def _render_md(report: Dict[str, Any]) -> str:
    summary = report.get("summary", {})
    lines: List[str] = []
    lines.append("# DuckDB Historical Cross-Verification")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at','')}`")
    lines.append(f"- DB: `{report.get('db_path','')}`")
    lines.append(f"- Table: `{report.get('table','intraday_options_data')}`")
    lines.append(f"- Date window: `{report.get('from_date','')} .. {report.get('to_date','')}`")
    lines.append(f"- Samples checked: `{summary.get('samples_checked', 0)}`")
    lines.append("")
    lines.append("## Expected Source Integrity")
    lines.append(f"- Expected-provider verified bad pct (missing + OHLC mismatch): `{summary.get('expected_provider_bad_pct_est', 0)}%`")
    lines.append(
        f"- Expected-provider verification coverage (local rows): "
        f"`{summary.get('expected_provider_verification_coverage_pct_local', 0)}%` "
        f"({summary.get('expected_provider_verified_local_rows', 0)}/{summary.get('expected_provider_total_local_rows', 0)})"
    )
    lines.append(f"- Expected-provider fetch-fail samples: `{summary.get('expected_provider_fetch_fail_samples', 0)}`")
    lines.append(f"- Fetch-fail infra samples: `{summary.get('expected_provider_fetch_fail_infra_samples', 0)}`")
    lines.append(f"- Fetch-fail non-infra samples: `{summary.get('expected_provider_fetch_fail_other_samples', 0)}`")
    lines.append(f"- Probable data issue behind failed research: `{summary.get('probable_data_issue', False)}`")
    lines.append(f"- External verification blocked: `{summary.get('external_verification_blocked', False)}`")
    lines.append(f"- Diagnosis confidence: `{summary.get('diagnosis_confidence', '')}`")
    lines.append("")
    lines.append("## Provider Stats")
    pstats = summary.get("provider_stats", {})
    if isinstance(pstats, dict):
        for pname in ("upstox", "fyers", "mstock"):
            row = pstats.get(pname)
            if not isinstance(row, dict):
                continue
            lines.append(
                f"- `{pname}` samples={row.get('samples',0)} "
                f"success={row.get('fetch_success_rate',0)}% "
                f"avg_overlap={row.get('avg_overlap_pct_of_local',0)}% "
                f"avg_bad={row.get('avg_ohlc_bad_pct_of_local',0)}%"
            )
    lines.append("")
    lines.append("## Expected Provider By Source")
    exp_by_src = summary.get("expected_provider_by_source", {})
    if isinstance(exp_by_src, dict):
        for src, row in exp_by_src.items():
            if not isinstance(row, dict):
                continue
            lines.append(
                f"- `{src}` samples={row.get('samples',0)} rows={row.get('local_rows',0)} "
                f"bad={row.get('bad_pct_est',0)}% close_mae={row.get('close_mae_avg',0)} "
                f"close_max_abs={row.get('close_max_abs',0)}"
            )
    lines.append("")
    lines.append("## Notes")
    lines.append("- `bad pct` includes missing timestamps + OHLC mismatch above tolerance.")
    lines.append("- If expected-provider bad pct is low, strategy underperformance is more likely model/noise/regime issue than raw-candle corruption.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-verify DuckDB HYBRID 1m/15m rows with 3 broker historical APIs.")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--table", default="intraday_options_data", help="Source intraday table")
    parser.add_argument("--cfg-path", default=str(DEFAULT_CFG_PATH))
    parser.add_argument("--from-date", default="", help="YYYY-MM-DD; default=max_date-3d")
    parser.add_argument("--to-date", default="", help="YYYY-MM-DD; default=max_date")
    parser.add_argument("--samples-per-source", type=int, default=2)
    parser.add_argument("--providers", default="upstox,fyers,mstock")
    parser.add_argument("--price-tol", type=float, default=0.05)
    parser.add_argument("--source-regex", default=r"^HYBRID_.*_(1M|15M)$")
    parser.add_argument("--expected-only", action="store_true", help="Fetch only expected provider for each sample.")
    args = parser.parse_args()

    db_path = Path(args.db_path).expanduser().resolve()
    table_name = str(args.table or "intraday_options_data").strip()
    cfg_path = Path(args.cfg_path).expanduser().resolve()
    providers = [x.strip().lower() for x in str(args.providers).split(",") if x.strip()]
    providers = [p for p in providers if p in {"upstox", "fyers", "mstock"}]
    if not providers:
        providers = ["upstox", "fyers", "mstock"]

    if not db_path.exists():
        raise SystemExit(f"DB not found: {db_path}")

    cfg = _load_cfg(cfg_path)
    creds = _load_creds(cfg)

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        max_date_row = conn.execute(f"SELECT max(date) FROM {table_name}").fetchone()
        max_date = max_date_row[0] if max_date_row else None
        if not isinstance(max_date, date):
            raise SystemExit(f"Could not resolve max(date) from {table_name}")
        to_date = _parse_date(args.to_date) if args.to_date else max_date
        from_date = _parse_date(args.from_date) if args.from_date else (to_date - timedelta(days=3))
        samples = _select_samples(
            conn=conn,
            table_name=table_name,
            from_date=from_date,
            to_date=to_date,
            per_source=max(1, int(args.samples_per_source)),
            source_regex=str(args.source_regex),
        )

        checks: List[Dict[str, Any]] = []
        for sample in samples:
            local_rows = _load_local_rows(conn, table_name=table_name, sample=sample)
            s_from, s_to = _session_window(sample.session_date)
            s_from = max(s_from, sample.min_ts)
            s_to = min(s_to, sample.max_ts)
            one: Dict[str, Any] = {
                "source": sample.source,
                "interval": sample.interval,
                "expected_provider": sample.expected_provider,
                "session_date": str(sample.session_date),
                "symbol": sample.symbol,
                "strike": float(sample.strike),
                "option_type": sample.option_type,
                "expiry_date": str(sample.expiry_date),
                "local_rows": len(local_rows),
                "window_from": str(s_from),
                "window_to": str(s_to),
                "providers": {},
            }
            active_providers = [sample.expected_provider] if bool(args.expected_only) else list(providers)
            for pname in active_providers:
                t0 = time.perf_counter()
                if pname == "upstox":
                    fetched, ferr = _fetch_upstox(sample, creds, s_from, s_to)
                elif pname == "fyers":
                    fetched, ferr = _fetch_fyers(sample, creds, s_from, s_to)
                else:
                    fetched, ferr = _fetch_mstock(sample, creds, s_from, s_to)
                elapsed = round(time.perf_counter() - t0, 4)
                ok = bool(fetched) and not ferr
                entry: Dict[str, Any] = {
                    "fetch_ok": ok,
                    "fetch_err": str(ferr or ""),
                    "fetch_rows": len(fetched),
                    "latency_sec": elapsed,
                }
                if ok:
                    entry["compare"] = _compare_rows(local_rows, fetched, tol=max(0.0, float(args.price_tol)))
                one["providers"][pname] = entry
            checks.append(one)
    finally:
        conn.close()

    report: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "db_path": str(db_path),
        "table": table_name,
        "cfg_path": str(cfg_path),
        "from_date": str(from_date),
        "to_date": str(to_date),
        "providers": providers,
        "price_tolerance": float(args.price_tol),
        "samples_per_source": int(args.samples_per_source),
        "sample_count": len(checks),
        "source_regex": str(args.source_regex),
        "expected_only": bool(args.expected_only),
        "checks": checks,
    }
    report["summary"] = _summarize(report)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = LOGS_DIR / f"duckdb_broker_cross_verify_{ts}.json"
    md_path = LOGS_DIR / f"duckdb_broker_cross_verify_{ts}.md"
    latest_json = LOGS_DIR / "duckdb_broker_cross_verify_latest.json"
    latest_md = LOGS_DIR / "duckdb_broker_cross_verify_latest.md"
    blob = json.dumps(report, indent=2, default=str)
    json_path.write_text(blob, encoding="utf-8")
    latest_json.write_text(blob, encoding="utf-8")
    md = _render_md(report)
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "json_report": str(json_path),
                "md_report": str(md_path),
                "summary": report.get("summary", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
