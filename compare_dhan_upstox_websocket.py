#!/usr/bin/env python3
"""
Run Upstox and Dhan websocket probes and generate a side-by-side comparison report.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict


def _run_probe(script_path: str, timeout_sec: float) -> dict[str, Any]:
    """Run one probe script and parse the last JSON object from stdout."""
    p = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    out = {
        "ok": False,
        "exit_code": int(p.returncode),
        "script": str(script_path),
        "stdout_preview": str((p.stdout or "")[-1200:]),
        "stderr": str((p.stderr or "")[:1200]),
        "parsed": {},
    }
    parsed = _extract_last_json(p.stdout)
    if isinstance(parsed, dict):
        out["parsed"] = parsed
        out["ok"] = bool(parsed.get("ok", False))
    return out


def _extract_last_json(text: str) -> dict[str, Any]:
    if not text:
        return {}
    parsed: dict[str, Any] = {}
    for line in reversed(text.splitlines()):
        t = str(line or "").strip()
        if not (t.startswith("{") and t.endswith("}")):
            continue
        try:
            obj = json.loads(t)
            if isinstance(obj, dict):
                parsed = obj
                break
        except Exception:
            continue
    return parsed


def _provider_metrics(label: str, raw: dict[str, Any], run_meta: dict[str, Any]) -> dict[str, Any]:
    probe = raw.get("probe", {})
    if not isinstance(probe, dict):
        probe = {}
    session = {
        "script": run_meta.get("script"),
        "exit_code": run_meta.get("exit_code", 0),
        "connected": bool(probe.get("connected", False)),
        "messages": int(probe.get("messages", 0) or 0),
        "decoded_packets": int(probe.get("decoded_packets", 0) or 0),
        "binary_messages": int(probe.get("binary_messages", 0) or 0),
        "text_messages": int(probe.get("text_messages", 0) or 0),
        "decode_errors": int(probe.get("decode_errors", 0) or 0),
        "message_rate_per_sec": float(probe.get("message_rate_per_sec", 0.0) or 0.0),
        "ltp_count": len(probe.get("decoded_ltps", {}) or {}),
        "has_instruments": int(len(raw.get("resolved_instruments", raw.get("instruments", [])) or [])),
        "events": probe.get("events", []) if isinstance(probe.get("events", []), list) else [],
        "stdout_preview": run_meta.get("stdout_preview", ""),
        "stderr": run_meta.get("stderr", ""),
        "raw_ok": bool(raw.get("ok", False)),
    }

    score = 0
    if session["connected"]:
        score += 40
    if session["decoded_packets"] > 0:
        score += 40
    if session["decode_errors"] == 0:
        score += 10
    score += min(10, session["has_instruments"])
    session["score"] = score
    session["provider"] = label

    # Dhan/Upstox specific useful bits.
    if label == "dhan":
        session["active_token"] = raw.get("active_token")
        session["active_client"] = raw.get("active_client")
        session["ws_url_prefix"] = raw.get("ws_url_prefix")
    elif label == "upstox":
        session["ws_url"] = (raw.get("probe", {}) or {}).get("ws_url_prefix", "")
    return session


def _pick_winner(a: dict[str, Any], b: dict[str, Any]) -> str:
    if int(a.get("score", 0)) > int(b.get("score", 0)):
        return str(a.get("provider", ""))
    if int(b.get("score", 0)) > int(a.get("score", 0)):
        return str(b.get("provider", ""))

    # Tie-breakers.
    if float(a.get("message_rate_per_sec", 0.0)) > float(b.get("message_rate_per_sec", 0.0)):
        return str(a.get("provider", ""))
    if float(b.get("message_rate_per_sec", 0.0)) > float(a.get("message_rate_per_sec", 0.0)):
        return str(b.get("provider", ""))
    if int(a.get("decode_errors", 0)) < int(b.get("decode_errors", 0)):
        return str(a.get("provider", ""))
    if int(b.get("decode_errors", 0)) < int(a.get("decode_errors", 0)):
        return str(b.get("provider", ""))
    return "tie"


def _recommendation(up: dict[str, Any], dh: dict[str, Any]) -> str:
    if not up["connected"] and not dh["connected"]:
        return "both_fail_transport_layer"
    if up["connected"] and not dh["connected"]:
        return "prefer_upstox_for_now"
    if dh["connected"] and not up["connected"]:
        return "prefer_dhan_for_now"
    if up["connected"] and dh["connected"]:
        if dh["score"] > up["score"]:
            return "dhan_better_transport_signal"
        if up["score"] > dh["score"]:
            return "upstox_better_transport_signal"
        return "tie_on_transport_health"
    return "unknown"


def _safe_path(p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Dhan and Upstox websocket probes.")
    parser.add_argument("--upstox-script", default="probe_upstox_websocket.py", help="Path to upstox probe script")
    parser.add_argument("--dhan-script", default="probe_dhan_websocket.py", help="Path to dhan probe script")
    parser.add_argument("--timeout", type=float, default=35.0, help="Seconds per probe")
    parser.add_argument("--out", default="logs/websocket_dhan_upstox_compare_latest.json", help="Output JSON path")
    parser.add_argument("--print-json", action="store_true", help="Force print JSON result only")
    args = parser.parse_args()

    started_at = time.strftime("%Y-%m-%dT%H:%M:%S")
    up = _run_probe(_safe_path(args.upstox_script), float(args.timeout))
    dh = _run_probe(_safe_path(args.dhan_script), float(args.timeout))

    up_parsed = up.get("parsed", {})
    dh_parsed = dh.get("parsed", {})
    up_m = _provider_metrics("upstox", up_parsed, up)
    dh_m = _provider_metrics("dhan", dh_parsed, dh)

    compare = {
        "providers": {
            "upstox": up_m,
            "dhan": dh_m,
        },
        "both_connected": bool(up_m["connected"] and dh_m["connected"]),
        "connected_only_one": (
            str(
                "upstox"
                if up_m["connected"] and not dh_m["connected"]
                else "dhan"
                if dh_m["connected"] and not up_m["connected"]
                else ""
            )
        ),
        "winner": _pick_winner(up_m, dh_m),
        "recommendation": _recommendation(up_m, dh_m),
        "probe_runs": {
            "upstox": up,
            "dhan": dh,
        },
    }

    out = {
        "started_at": started_at,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "compare": compare,
    }

    out_path = Path(args.out)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    except Exception as exc:
        out["write_error"] = f"{type(exc).__name__}:{exc}"

    if args.print_json:
        print(json.dumps(out, indent=2, default=str))
        return 0

    print(f"Started: {out['started_at']}")
    print(f"Dhan Connected: {dh_m['connected']} | Upstox Connected: {up_m['connected']}")
    print(f"Winner: {compare['winner']} | Recommendation: {compare['recommendation']}")
    print(f"Upstox decoded={up_m['decoded_packets']} rate={up_m['message_rate_per_sec']} msg={up_m['messages']}")
    print(f"Dhan decoded={dh_m['decoded_packets']} rate={dh_m['message_rate_per_sec']} msg={dh_m['messages']}")
    print(f"Report: {out_path}")
    if up_m.get("events"):
        print(f"Upstox events: {up_m['events'][-3:]}")
    if dh_m.get("events"):
        print(f"Dhan events: {dh_m['events'][-3:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
