#!/usr/bin/env python3
"""
Auto-recalibrate source mismatch in live snapshot parquet files.

What it does:
1) Scans snapshot parquet files (default: data/live_snapshot_parquet/*/date=*.parquet).
2) Detects underlying vs contract source mismatches.
3) Chooses a canonical provider per row using reliability-weighted rules.
4) Rewrites calibrated source tags (or writes to a separate output directory).
5) Emits JSON + Markdown reports with before/after mismatch stats.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from glob import glob
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
DEFAULT_GLOB = "data/live_snapshot_parquet/*/date=*.parquet"
DEFAULT_OUT_DIR = "data/live_snapshot_parquet_recalibrated"
DEFAULT_BACKUP_DIR = "data/live_snapshot_parquet_backup_recal"


BASE_WEIGHTS: Dict[str, float] = {
    "UPSTOX": 1.00,
    "MSTOCK": 0.72,
    "FYERS": 0.35,
    "DB": 0.25,
    "STRICT": 0.10,
    "UNK": 0.05,
}


@dataclass
class RowRecalibration:
    under_new: str
    contract_new: str
    canonical_norm: str
    reason: str


def _norm_source(v: object) -> str:
    s = str(v or "").strip().upper()
    if "UPSTOX" in s:
        return "UPSTOX"
    if "MSTOCK" in s:
        return "MSTOCK"
    if "FYERS" in s:
        return "FYERS"
    if "DB" in s:
        return "DB"
    if "STRICT" in s:
        return "STRICT"
    return "UNK"


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _load_dynamic_weights() -> Dict[str, float]:
    weights = dict(BASE_WEIGHTS)
    rep = LOGS_DIR / "broker_reliability_calibration_latest.json"
    if not rep.exists():
        return weights

    try:
        data = json.loads(rep.read_text(encoding="utf-8"))
    except Exception:
        return weights

    large = data.get("large_hybrid_reference_run", {})
    for provider_key, norm_key in (("upstox", "UPSTOX"), ("mstock", "MSTOCK"), ("fyers", "FYERS")):
        entry = large.get(provider_key, {})
        attempts = float(entry.get("attempts") or 0.0)
        success = float(entry.get("success_rate") or 0.0)
        dns_rate = (float(entry.get("dns_errors") or 0.0) / attempts) if attempts > 0 else 1.0
        bad_rate = (float(entry.get("bad_request_errors") or 0.0) / attempts) if attempts > 0 else 1.0
        live_score = _clip(0.65 * success + 0.25 * (1.0 - dns_rate) + 0.10 * (1.0 - bad_rate), 0.0, 1.0)
        weights[norm_key] = _clip(0.5 * weights[norm_key] + 0.5 * live_score, 0.05, 1.0)

    ws = data.get("websocket_evidence", {})
    if bool(ws.get("upstox_probe_ok")):
        weights["UPSTOX"] = _clip(weights["UPSTOX"] + 0.08, 0.05, 1.0)
    if not bool(ws.get("fyers_probe_ok")):
        weights["FYERS"] = _clip(weights["FYERS"] - 0.08, 0.05, 1.0)

    return weights


def _pick_canonical_norm(u_norm: str, c_norm: str, weights: Dict[str, float]) -> Tuple[str, str]:
    if u_norm == c_norm and u_norm != "UNK":
        return u_norm, "already_match"

    good = {"UPSTOX", "MSTOCK", "FYERS"}
    weak = {"DB", "STRICT", "UNK"}
    if u_norm in weak and c_norm in good:
        return c_norm, "prefer_contract_live_source"
    if c_norm in weak and u_norm in good:
        return u_norm, "prefer_underlying_live_source"

    u_score = float(weights.get(u_norm, weights["UNK"]))
    c_score = float(weights.get(c_norm, weights["UNK"]))
    if u_score > c_score + 1e-9:
        return u_norm, "prefer_underlying_weight"
    if c_score > u_score + 1e-9:
        return c_norm, "prefer_contract_weight"

    order = ["UPSTOX", "MSTOCK", "FYERS", "DB", "STRICT", "UNK"]
    for k in order:
        if u_norm == k or c_norm == k:
            return k, "tie_break_priority"
    return "UNK", "fallback_unknown"


def _canonical_tags(canonical_norm: str, under_raw: str, contract_raw: str) -> Tuple[str, str]:
    u = str(under_raw or "").strip().upper()
    c = str(contract_raw or "").strip().upper()
    ws_hint = ("WS" in u) or ("WS" in c)

    if canonical_norm == "UPSTOX":
        under = "UPSTOX_WS_LIVE" if ws_hint else "UPSTOX_LIVE"
        return under, "UPSTOX_LIVE"
    if canonical_norm == "MSTOCK":
        return "MSTOCK_LIVE", "MSTOCK_LIVE"
    if canonical_norm == "FYERS":
        return "FYERS_LIVE", "FYERS_LIVE"
    if canonical_norm == "DB":
        return "DB_FALLBACK", "DB_FALLBACK"
    if canonical_norm == "STRICT":
        return "STRICT_NO_LIVE", "STRICT_NO_LIVE"

    fallback = str(contract_raw or under_raw or "").strip()
    return fallback, fallback


def _recalibrate_row(under_raw: str, contract_raw: str, weights: Dict[str, float]) -> RowRecalibration:
    u_norm = _norm_source(under_raw)
    c_norm = _norm_source(contract_raw)
    canonical_norm, reason = _pick_canonical_norm(u_norm, c_norm, weights)
    under_new, contract_new = _canonical_tags(canonical_norm, under_raw, contract_raw)
    return RowRecalibration(under_new=under_new, contract_new=contract_new, canonical_norm=canonical_norm, reason=reason)


def _file_interval(path: Path) -> str:
    p = path.as_posix()
    if "/1m/" in p:
        return "1m"
    if "/15m/" in p:
        return "15m"
    return "unknown"


def _process_file(
    path: Path,
    *,
    apply: bool,
    out_root: Path,
    backup_root: Path,
    weights: Dict[str, float],
    dry_run: bool,
) -> Dict[str, object]:
    df = pd.read_parquet(path)
    if "underlying_source_last" not in df.columns or "contract_source_last" not in df.columns:
        return {
            "file": str(path),
            "rows": int(len(df)),
            "skipped": True,
            "reason": "missing_required_columns",
        }

    under_raw = df["underlying_source_last"].astype(str).fillna("")
    contract_raw = df["contract_source_last"].astype(str).fillna("")

    under_norm_before = under_raw.map(_norm_source)
    contract_norm_before = contract_raw.map(_norm_source)
    mismatch_before = (under_norm_before != contract_norm_before)

    under_new: List[str] = []
    contract_new: List[str] = []
    canonical_norm: List[str] = []
    reasons: List[str] = []
    for u, c in zip(under_raw.tolist(), contract_raw.tolist()):
        rr = _recalibrate_row(u, c, weights)
        under_new.append(rr.under_new)
        contract_new.append(rr.contract_new)
        canonical_norm.append(rr.canonical_norm)
        reasons.append(rr.reason)

    under_new_s = pd.Series(under_new, index=df.index, dtype="object")
    contract_new_s = pd.Series(contract_new, index=df.index, dtype="object")
    mismatch_after = under_new_s.map(_norm_source) != contract_new_s.map(_norm_source)

    changed = (under_raw != under_new_s) | (contract_raw != contract_new_s)

    df["source_canonical_norm"] = canonical_norm
    df["source_recalibration_reason"] = reasons
    df["source_match_before"] = ~(mismatch_before)
    df["source_match_after"] = ~(mismatch_after)
    df["source_recalibrated"] = changed
    df["underlying_source_last_recal"] = under_new_s
    df["contract_source_last_recal"] = contract_new_s

    if apply:
        if "underlying_source_last_raw" not in df.columns:
            df["underlying_source_last_raw"] = under_raw
        if "contract_source_last_raw" not in df.columns:
            df["contract_source_last_raw"] = contract_raw
        df["underlying_source_last"] = under_new_s
        df["contract_source_last"] = contract_new_s

    if not dry_run:
        if apply:
            rel = path.relative_to(ROOT)
            backup_path = backup_root / rel
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            if not backup_path.exists():
                shutil.copy2(path, backup_path)
            df.to_parquet(path, index=False)
            write_path = path
        else:
            rel = path.relative_to(ROOT)
            write_path = out_root / rel
            write_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(write_path, index=False)
    else:
        write_path = path if apply else (out_root / path.relative_to(ROOT))

    return {
        "file": str(path),
        "written_to": str(write_path),
        "rows": int(len(df)),
        "interval": _file_interval(path),
        "mismatch_before_rows": int(mismatch_before.sum()),
        "mismatch_after_rows": int(mismatch_after.sum()),
        "recalibrated_rows": int(changed.sum()),
        "reason_counts": dict(Counter(reasons)),
        "skipped": False,
    }


def _to_md(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# Source Mismatch Recalibration")
    lines.append("")
    lines.append(f"- Generated: `{report.get('generated_at')}`")
    lines.append(f"- Apply mode: `{report.get('apply_mode')}`")
    lines.append(f"- Dry run: `{report.get('dry_run')}`")
    lines.append(f"- Files processed: `{report.get('files_processed')}`")
    lines.append(f"- Rows processed: `{report.get('rows_processed')}`")
    lines.append(f"- Mismatch before: `{report.get('mismatch_before_rows')}` ({report.get('mismatch_before_pct')}%)")
    lines.append(f"- Mismatch after: `{report.get('mismatch_after_rows')}` ({report.get('mismatch_after_pct')}%)")
    lines.append("")
    lines.append("## Weights")
    for k, v in sorted((report.get("weights") or {}).items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Interval Summary")
    for k, v in sorted((report.get("by_interval") or {}).items()):
        lines.append(
            f"- `{k}` rows=`{v.get('rows')}` mismatch_before=`{v.get('mismatch_before_rows')}` "
            f"mismatch_after=`{v.get('mismatch_after_rows')}`"
        )
    lines.append("")
    lines.append("## Top Reasons")
    reason_counts = report.get("reason_counts") or {}
    for reason, cnt in sorted(reason_counts.items(), key=lambda kv: kv[1], reverse=True)[:12]:
        lines.append(f"- `{reason}`: `{cnt}`")
    lines.append("")
    return "\n".join(lines).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-recalibrate snapshot source mismatches.")
    parser.add_argument("--glob", default=DEFAULT_GLOB, help="Input glob relative to repo root.")
    parser.add_argument("--apply", action="store_true", help="Apply recalibration in-place to source files.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output dir for non-apply mode.")
    parser.add_argument("--backup-dir", default=DEFAULT_BACKUP_DIR, help="Backup dir for apply mode.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and report only; do not write files.")
    args = parser.parse_args()

    paths = [Path(p).resolve() for p in sorted(glob(str(ROOT / args.glob)))]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        print(json.dumps({"ok": False, "error": "no_files_matched", "glob": str(args.glob)}, indent=2))
        return 1

    weights = _load_dynamic_weights()
    out_root = (ROOT / args.out_dir).resolve()
    backup_root = (ROOT / args.backup_dir).resolve()
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    file_results: List[Dict[str, object]] = []
    for p in paths:
        file_results.append(
            _process_file(
                p,
                apply=bool(args.apply),
                out_root=out_root,
                backup_root=backup_root,
                weights=weights,
                dry_run=bool(args.dry_run),
            )
        )

    valid = [r for r in file_results if not bool(r.get("skipped"))]
    rows_total = int(sum(int(r.get("rows", 0) or 0) for r in valid))
    mismatch_before = int(sum(int(r.get("mismatch_before_rows", 0) or 0) for r in valid))
    mismatch_after = int(sum(int(r.get("mismatch_after_rows", 0) or 0) for r in valid))
    recal_rows = int(sum(int(r.get("recalibrated_rows", 0) or 0) for r in valid))

    reason_counts: Counter = Counter()
    by_interval: Dict[str, Dict[str, int]] = {}
    for r in valid:
        for k, v in (r.get("reason_counts") or {}).items():
            reason_counts[str(k)] += int(v)
        iv = str(r.get("interval") or "unknown")
        slot = by_interval.setdefault(iv, {"rows": 0, "mismatch_before_rows": 0, "mismatch_after_rows": 0})
        slot["rows"] += int(r.get("rows", 0) or 0)
        slot["mismatch_before_rows"] += int(r.get("mismatch_before_rows", 0) or 0)
        slot["mismatch_after_rows"] += int(r.get("mismatch_after_rows", 0) or 0)

    report: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(),
        "apply_mode": bool(args.apply),
        "dry_run": bool(args.dry_run),
        "input_glob": str(args.glob),
        "weights": {k: round(float(v), 4) for k, v in sorted(weights.items())},
        "files_total_matched": int(len(paths)),
        "files_processed": int(len(valid)),
        "rows_processed": rows_total,
        "mismatch_before_rows": mismatch_before,
        "mismatch_after_rows": mismatch_after,
        "mismatch_before_pct": round((100.0 * mismatch_before / rows_total), 4) if rows_total else 0.0,
        "mismatch_after_pct": round((100.0 * mismatch_after / rows_total), 4) if rows_total else 0.0,
        "recalibrated_rows": recal_rows,
        "reason_counts": dict(reason_counts),
        "by_interval": by_interval,
        "backup_dir": str(backup_root) if args.apply else "",
        "output_dir": str(out_root) if not args.apply else "",
        "files": file_results,
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_json = LOGS_DIR / f"source_mismatch_recalibration_{ts}.json"
    out_md = LOGS_DIR / f"source_mismatch_recalibration_{ts}.md"
    latest_json = LOGS_DIR / "source_mismatch_recalibration_latest.json"
    latest_md = LOGS_DIR / "source_mismatch_recalibration_latest.md"

    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _to_md(report)
    out_md.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": True,
                "report_json": str(out_json),
                "report_md": str(out_md),
                "latest_json": str(latest_json),
                "latest_md": str(latest_md),
                "mismatch_before_pct": report["mismatch_before_pct"],
                "mismatch_after_pct": report["mismatch_after_pct"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
