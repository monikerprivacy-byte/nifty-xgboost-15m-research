#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "research_output"
DB_PATH = PROJECT_ROOT / "data" / "nifty_options_master.duckdb"
REPORT_JSON = OUTPUT_DIR / "apple_silicon_ops_latest.json"
REPORT_MD = OUTPUT_DIR / "apple_silicon_ops_latest.md"
API_BASE = os.environ.get("SHAKTI_LIVE_API", "http://127.0.0.1:8900").rstrip("/")


def apply_process_defaults() -> Dict[str, Any]:
    """Set conservative Apple Silicon defaults before heavy ML imports."""
    defaults = {
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "NUMEXPR_NUM_THREADS": "2",
        "SHAKTI_DUCKDB_MEMORY_LIMIT": "3GB",
        "SHAKTI_LOOP_MAX_RAM_GB": "10.0",
        "SHAKTI_SKILL_FACTORY_MAX_LOAD": "4.0",
    }
    applied: Dict[str, str] = {}
    if platform.machine().lower() == "arm64":
        for key, value in defaults.items():
            if not os.environ.get(key):
                os.environ[key] = value
                applied[key] = value
    return {"applied": applied, "machine": platform.machine()}


def _run_text(cmd: List[str], timeout: int = 5) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _api_health() -> Dict[str, Any]:
    try:
        req = urllib.request.Request(f"{API_BASE}/api/health", method="GET")
        with urllib.request.urlopen(req, timeout=4) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _runtime_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else [],
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        snap["memory"] = {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "percent": vm.percent,
        }
    except Exception as exc:
        # Python 3.11 on this Mac may not have psutil; keep pressure guards real.
        vm_stat = _run_text(["vm_stat"])
        page_size_raw = _run_text(["pagesize"])
        try:
            page_size = int(page_size_raw or "4096")
            values: Dict[str, int] = {}
            for line in vm_stat.splitlines():
                if ":" not in line:
                    continue
                label, raw = line.split(":", 1)
                digits = "".join(ch for ch in raw if ch.isdigit())
                if digits:
                    values[label.strip()] = int(digits)
            available_pages = sum(values.get(name, 0) for name in (
                "Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"
            ))
            snap["memory"] = {
                "available_gb": round((available_pages * page_size) / (1024 ** 3), 2),
                "source": "vm_stat_fallback",
            }
        except Exception as fallback_exc:
            snap["memory_error"] = f"{type(exc).__name__}:{type(fallback_exc).__name__}"
    return snap


def collect_capabilities() -> Dict[str, Any]:
    caps: Dict[str, Any] = {
        "generated_at": datetime.now().isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "hardware": {
            "chip": _run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or "Apple Silicon",
            "memsize_bytes": _run_text(["sysctl", "-n", "hw.memsize"]),
            "perf_cores": _run_text(["sysctl", "-n", "hw.perflevel0.logicalcpu"]),
            "efficiency_cores": _run_text(["sysctl", "-n", "hw.perflevel1.logicalcpu"]),
        },
        "packages": {},
        "accelerators": {},
        "xgboost": {},
        "runtime": _runtime_snapshot(),
        "api_health": _api_health(),
    }
    for name in ("duckdb", "xgboost", "numpy", "pandas", "psutil", "torch", "mlx", "coremltools", "onnx", "onnxmltools", "sklearn"):
        caps["packages"][name] = _module_available(name)

    if caps["packages"].get("torch"):
        try:
            import torch

            caps["accelerators"]["torch_mps_built"] = bool(torch.backends.mps.is_built())
            caps["accelerators"]["torch_mps_available"] = bool(torch.backends.mps.is_available())
        except Exception as exc:
            caps["accelerators"]["torch_mps_error"] = str(exc)[:160]

    if caps["packages"].get("xgboost"):
        try:
            import xgboost as xgb

            info = xgb.build_info()
            caps["xgboost"] = {
                "version": getattr(xgb, "__version__", ""),
                "use_cuda": bool(info.get("USE_CUDA", False)),
                "use_openmp": bool(info.get("USE_OPENMP", False)),
                "libxgboost": str(info.get("libxgboost", "")),
            }
        except Exception as exc:
            caps["xgboost"] = {"error": str(exc)[:160]}

    caps["accelerators"]["neural_engine_access"] = (
        "coreml_optional"
        if caps["packages"].get("coremltools")
        else "not_available_coremltools_missing"
    )
    caps["accelerators"]["mlx_metal"] = (
        "available"
        if caps["packages"].get("mlx")
        else "not_available_mlx_missing"
    )
    return caps


def recommend_policy(caps: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    caps = caps or collect_capabilities()
    health = caps.get("api_health", {}) if isinstance(caps, dict) else {}
    runtime = caps.get("runtime", {}) if isinstance(caps, dict) else {}
    market_open = bool(health.get("market_open_now", False))
    phase = str(health.get("market_session_phase", "") or "").upper()
    load_1m = 0.0
    loads = runtime.get("loadavg") or []
    if loads:
        try:
            load_1m = float(loads[0])
        except Exception:
            load_1m = 0.0
    mem_avail = 0.0
    mem = runtime.get("memory") or {}
    try:
        mem_avail = float(mem.get("available_gb", 0.0))
    except Exception:
        mem_avail = 0.0

    if market_open or phase == "OPEN":
        mode = "live_safe"
        duckdb_threads = 1
        reason = "market_open"
    elif load_1m >= 5.0 or mem_avail < 3.0:
        mode = "cooldown"
        duckdb_threads = 1
        reason = f"load_or_memory_guard load_1m={load_1m:.2f} mem_avail_gb={mem_avail:.2f}"
    elif mem_avail <= 0.0:
        mode = "cooldown"
        duckdb_threads = 1
        reason = f"memory_unknown_fail_closed load_1m={load_1m:.2f}"
    else:
        mode = "offmarket_balanced"
        duckdb_threads = 2
        reason = f"market_closed_low_load load_1m={load_1m:.2f} mem_avail_gb={mem_avail:.2f}"

    return {
        "mode": mode,
        "reason": reason,
        "duckdb_threads": duckdb_threads,
        "duckdb_memory_limit": os.environ.get("SHAKTI_DUCKDB_MEMORY_LIMIT", "3GB"),
        "blas_threads": int(os.environ.get("VECLIB_MAXIMUM_THREADS", "2") or 2),
        "skip_deep_research": mode == "cooldown",
        "use_neural_engine_for_xgboost": False,
        "use_mps_for_xgboost": False,
        "accelerator_truth": {
            "xgboost": "CPU/OpenMP on this Mac build",
            "duckdb": "CPU with capped threads",
            "torch": "MPS available for optional neural guards only" if caps.get("accelerators", {}).get("torch_mps_available") else "MPS unavailable",
            "coreml_neural_engine": caps.get("accelerators", {}).get("neural_engine_access"),
        },
    }


def apply_cycle_policy(cycle: int = 0, write_report: bool = False) -> Dict[str, Any]:
    if os.environ.get("SHAKTI_APPLE_POLICY_ENABLED", "1") == "0":
        return {"enabled": False}
    apply_process_defaults()
    caps = collect_capabilities()
    policy = recommend_policy(caps)
    if os.environ.get("SHAKTI_DUCKDB_THREADS_LOCKED", "0") != "1":
        os.environ["SHAKTI_DUCKDB_THREADS"] = str(policy["duckdb_threads"])
    payload = {
        "generated_at": datetime.now().isoformat(),
        "cycle": cycle,
        "enabled": True,
        "policy": policy,
        "capabilities": caps,
        "env_effective": {
            "SHAKTI_DUCKDB_THREADS": os.environ.get("SHAKTI_DUCKDB_THREADS"),
            "SHAKTI_DUCKDB_MEMORY_LIMIT": os.environ.get("SHAKTI_DUCKDB_MEMORY_LIMIT"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
        },
    }
    if write_report:
        _write_reports(payload)
    return payload


def _benchmark_query(thread_count: int) -> Dict[str, Any]:
    import duckdb

    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute(f"SET threads TO {max(1, min(4, int(thread_count)))}")
    con.execute(f"SET memory_limit = '{os.environ.get('SHAKTI_DUCKDB_MEMORY_LIMIT', '3GB')}'")
    query = """
    SELECT symbol, option_type, EXTRACT(hour FROM ts) AS hour,
           COUNT(*) AS row_count, AVG(close) AS avg_close, SUM(vol) AS total_vol
    FROM intraday_options_data
    WHERE ts >= (SELECT max(ts) - INTERVAL 5 DAY FROM intraday_options_data)
    GROUP BY symbol, option_type, hour
    ORDER BY row_count DESC
    LIMIT 50
    """
    started = time.perf_counter()
    rows = con.execute(query).fetchall()
    elapsed = time.perf_counter() - started
    con.close()
    return {
        "threads": thread_count,
        "seconds": round(elapsed, 4),
        "rows_returned": len(rows),
    }


def run_benchmarks(thread_counts: Iterable[int] = (1, 2)) -> Dict[str, Any]:
    results = []
    for count in thread_counts:
        try:
            results.append(_benchmark_query(int(count)))
        except Exception as exc:
            results.append({"threads": int(count), "error": str(exc)[:160]})
    usable = [r for r in results if "seconds" in r]
    improvement = None
    if len(usable) >= 2:
        base = usable[0]["seconds"]
        best = min(usable, key=lambda r: r["seconds"])
        if base:
            improvement = {
                "baseline_threads": usable[0]["threads"],
                "best_threads": best["threads"],
                "speedup_vs_baseline": round(base / best["seconds"], 3) if best["seconds"] else None,
                "seconds_saved": round(base - best["seconds"], 4),
            }
    return {"duckdb_recent_intraday_aggregation": results, "improvement": improvement}


def build_report(run_benchmark: bool = False) -> Dict[str, Any]:
    payload = apply_cycle_policy(write_report=False)
    if run_benchmark:
        payload["benchmarks"] = run_benchmarks()
    _write_reports(payload)
    return payload


def _write_reports(payload: Dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    policy = payload.get("policy", {}) or {}
    caps = payload.get("capabilities", {}) or {}
    accel = caps.get("accelerators", {}) or {}
    bench = payload.get("benchmarks", {}) or {}
    lines = [
        "# Apple Silicon Ops",
        "",
        f"Generated: `{payload.get('generated_at')}`",
        f"Policy: `{policy.get('mode')}`",
        f"Reason: `{policy.get('reason')}`",
        f"DuckDB threads: `{policy.get('duckdb_threads')}`",
        f"DuckDB memory: `{policy.get('duckdb_memory_limit')}`",
        "",
        "## Accelerator Truth",
        f"- XGBoost: `{(caps.get('xgboost') or {}).get('version', 'unknown')}`, CUDA=`{(caps.get('xgboost') or {}).get('use_cuda')}`",
        f"- Torch MPS: `{accel.get('torch_mps_available')}`",
        f"- MLX Metal: `{accel.get('mlx_metal')}`",
        f"- Core ML / Neural Engine: `{accel.get('neural_engine_access')}`",
    ]
    if bench:
        lines.extend(["", "## Benchmark"])
        for row in bench.get("duckdb_recent_intraday_aggregation", []) or []:
            lines.append(f"- threads `{row.get('threads')}`: `{row.get('seconds', row.get('error'))}` sec")
        if bench.get("improvement"):
            imp = bench["improvement"]
            lines.append(
                f"- best: threads `{imp.get('best_threads')}`, speedup `{imp.get('speedup_vs_baseline')}`x, saved `{imp.get('seconds_saved')}` sec"
            )
    REPORT_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and apply SHAKTI Apple Silicon runtime policy.")
    parser.add_argument("--benchmark", action="store_true", help="Run light DuckDB thread benchmark.")
    args = parser.parse_args()
    print(json.dumps(build_report(run_benchmark=args.benchmark), indent=2, default=str))


if __name__ == "__main__":
    main()
