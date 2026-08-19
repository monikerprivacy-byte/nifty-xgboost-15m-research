#!/usr/bin/env python3
import json
import os
import subprocess
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROJECT = Path(__file__).resolve().parent
BRAIN = Path.home() / ".hermes" / "brain_details"
API_BASE = os.environ.get("SHAKTI_LIVE_API", "http://127.0.0.1:8900").rstrip("/")
BRAIN.mkdir(parents=True, exist_ok=True)


def load_json(*parts: str) -> Dict[str, Any]:
    path = PROJECT.joinpath(*parts)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return {}
    return {}


def run_cmd(cmd: list[str]) -> str:
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=20,
            cwd=str(PROJECT),
        )
        return result.stdout.strip()
    except Exception:
        return ""


def api_json(route: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{API_BASE}{route}", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError, json.JSONDecodeError):
        return {}


def fmt_num(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return "?"


def fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return "?"


def write_text(name: str, lines: list[str]) -> None:
    BRAIN.joinpath(name).write_text("\n".join(lines).strip() + "\n")


def load_duckdb_summary() -> Dict[str, Any]:
    summary_out = run_cmd(["python3", "duckdb_chunk_query.py", "summary"])
    if summary_out:
        try:
            return json.loads(summary_out)
        except Exception:
            pass
    return load_json("brain_details", "_CHUNK_MANIFEST.json")


def metric_scope_and_values(dna: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metrics = mh.get("metrics", {}) if isinstance(mh, dict) else {}
    if not isinstance(metrics, dict):
        return "UNKNOWN", {}
    intraday = metrics.get("intraday", {})
    eod = metrics.get("eod", {})
    if isinstance(intraday, dict) and intraday:
        return "INTRADAY", intraday
    if isinstance(eod, dict) and eod:
        return "EOD", eod
    flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    return str(mh.get("data_source_used", "AGGREGATE") or "AGGREGATE").upper(), flat


def runtime_root_from_state(state: Dict[str, Any]) -> Optional[Path]:
    learning = state.get("learning", {}) if isinstance(state.get("learning"), dict) else {}
    candidates = [
        learning.get("live_intraday_snapshot_path"),
        learning.get("live_adaptive_model_path"),
        state.get("live_intraday_snapshot_path"),
        state.get("live_adaptive_model_path"),
    ]
    for raw in candidates:
        if not raw:
            continue
        try:
            path = Path(str(raw)).expanduser().resolve()
            return path.parent.parent
        except Exception:
            continue
    return None


def detect_split_brain(state: Dict[str, Any]) -> tuple[bool, str]:
    runtime_root = runtime_root_from_state(state)
    if runtime_root is None:
        return False, ""
    project_root = PROJECT.resolve()
    if runtime_root != project_root:
        return True, f"API/runtime root {runtime_root} != project root {project_root}"
    return False, ""


def generate_summary(dq: Dict[str, Any], dna: Dict[str, Any], health: Dict[str, Any], state: Dict[str, Any]) -> None:
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metric_scope, metrics = metric_scope_and_values(dna)
    features = set(str(x) for x in (dna.get("features_list", []) or []))
    rolling_windows = list(mh.get("rolling_windows", []) or [])
    split_brain, split_reason = detect_split_brain(state)

    lines = [
        "# DuckDB Analysis Report",
        f"*Generated: {datetime.now().isoformat()}*",
        "",
        f"- Project root: `{PROJECT.resolve()}`",
    ]
    if split_brain:
        lines.append(f"- Split-brain warning: {split_reason}")

    eod_info = dq.get("eod", {}) if isinstance(dq.get("eod"), dict) else {}
    intraday_info = dq.get("intraday", {}) if isinstance(dq.get("intraday"), dict) else {}
    if eod_info or intraday_info:
        lines.extend(
            [
                "",
                "## Database",
                f"- EOD rows: {fmt_int(eod_info.get('rows'))} | symbols: {eod_info.get('symbols', '?')} | range: {eod_info.get('min_date', '?')} -> {eod_info.get('max_date', '?')}",
                f"- Intraday rows: {fmt_int(intraday_info.get('rows'))} | range: {intraday_info.get('min_ts', '?')} -> {intraday_info.get('max_ts', '?')}",
            ]
        )

    lines.extend(
        [
            "",
            f"## Model Metrics ({metric_scope})",
            f"- Direction: bal_acc={fmt_num(metrics.get('direction_balanced_accuracy'))}, acc={fmt_num(metrics.get('direction_accuracy'))}, f1={fmt_num(metrics.get('direction_f1'))}",
            f"- Spike: bal_acc={fmt_num(metrics.get('spike_balanced_accuracy'))}, f1={fmt_num(metrics.get('spike_f1'))}",
            f"- Gain: RMSE={fmt_num(metrics.get('gain_rmse'), 2)}, MAE={fmt_num(metrics.get('gain_mae'), 2)}",
            f"- Stop: RMSE={fmt_num(metrics.get('stop_rmse'), 2)}, MAE={fmt_num(metrics.get('stop_mae'), 2)}",
            f"- TTM_2 F1: {fmt_num(metrics.get('ttm_2_f1'))}",
            "",
            "## Feature Truth",
            f"- n_de_features: {mh.get('n_de_features', '?')} | seq_len: {mh.get('seq_len', '?')} | forward_window: {mh.get('forward_window', '?')}",
            f"- rolling_windows: {rolling_windows or ['?']}",
            f"- RSI present: {'yes' if 'rsi_14' in features else 'no'}",
            f"- MACD present: {'yes' if 'macd_hist' in features else 'no'}",
            f"- IV change present: {'yes' if 'iv_change_1d' in features else 'no'}",
        ]
    )

    if health:
        lines.extend(
            [
                "",
                "## Runtime Freshness",
                f"- Gateway checked_at: {health.get('checked_at', '?')}",
                f"- Session phase: {health.get('market_session_phase', '?')}",
                f"- Errors: {health.get('errors_count', '?')}",
                f"- Intraday max_ts: {health.get('intraday_max_ts', '?')}",
            ]
        )

    write_text("duckdb_analysis_report.md", lines)


def generate_health(dna: Dict[str, Any], health: Dict[str, Any], state: Dict[str, Any]) -> None:
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metric_scope, metrics = metric_scope_and_values(dna)
    learning = state.get("learning", {}) if isinstance(state.get("learning"), dict) else {}
    split_brain, split_reason = detect_split_brain(state)

    lines = [
        "# SHAKTI Health Report",
        f"*Generated: {datetime.now().isoformat()}*",
        "",
        "## Gateway",
        f"- checked_at: {health.get('checked_at', '?')}",
        f"- session phase: {health.get('market_session_phase', '?')}",
        f"- errors_count: {health.get('errors_count', '?')}",
        f"- prediction_loop_mode: {learning.get('prediction_loop_mode', state.get('prediction_loop_mode', '?'))}",
        f"- off_market_state_frozen: {learning.get('off_market_state_frozen', state.get('off_market_state_frozen', '?'))}",
        "",
        "## Models",
        f"- metric scope: {metric_scope}",
        f"- direction bal_acc: {fmt_num(metrics.get('direction_balanced_accuracy'))}",
        f"- spike bal_acc: {fmt_num(metrics.get('spike_balanced_accuracy'))}",
        f"- gain RMSE: {fmt_num(metrics.get('gain_rmse'), 2)}",
        f"- stop RMSE: {fmt_num(metrics.get('stop_rmse'), 2)}",
        f"- ttm_2 F1: {fmt_num(metrics.get('ttm_2_f1'))}",
        "",
        "## Learning",
        f"- base training timestamp: {mh.get('training_timestamp', '?')}",
        f"- live_last_trained_at: {learning.get('live_last_trained_at', '?')}",
        f"- live_last_training_status: {learning.get('live_last_training_status', '?')}",
        f"- live_model_loaded: {learning.get('live_model_loaded', '?')}",
        f"- live_model_version: {learning.get('live_model_version', '?')}",
    ]
    if split_brain:
        lines.extend(["", "## Warning", f"- split-brain: {split_reason}"])

    write_text("health_report.md", lines)


def generate_active_context(dna: Dict[str, Any], health: Dict[str, Any], state: Dict[str, Any]) -> None:
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    metric_scope, metrics = metric_scope_and_values(dna)
    learning = state.get("learning", {}) if isinstance(state.get("learning"), dict) else {}
    split_brain, split_reason = detect_split_brain(state)
    runtime_root = runtime_root_from_state(state)

    lines = [
        "# Active Context",
        f"*Generated: {datetime.now().isoformat()}*",
        "",
        "## Current State",
        f"- Project root: {PROJECT.resolve()}",
        f"- Runtime root: {runtime_root or 'unknown'}",
        f"- Split brain: {'YES' if split_brain else 'no'}",
        f"- Gateway checked_at: {health.get('checked_at', '?')}",
        f"- Session phase: {health.get('market_session_phase', '?')}",
        f"- Errors: {health.get('errors_count', '?')}",
        f"- Metric scope: {metric_scope}",
        f"- Direction bal_acc: {fmt_num(metrics.get('direction_balanced_accuracy'))}",
        f"- Spike bal_acc: {fmt_num(metrics.get('spike_balanced_accuracy'))}",
        f"- Gain RMSE: {fmt_num(metrics.get('gain_rmse'), 2)}",
        f"- Stop RMSE: {fmt_num(metrics.get('stop_rmse'), 2)}",
        f"- Seq len: {mh.get('seq_len', '?')} | forward_window: {mh.get('forward_window', '?')} | n_de_features: {mh.get('n_de_features', '?')}",
        f"- live_model_loaded: {learning.get('live_model_loaded', '?')} | live_last_training_status: {learning.get('live_last_training_status', '?')}",
        f"- live snapshot path: {learning.get('live_intraday_snapshot_path', state.get('live_intraday_snapshot_path', '?'))}",
    ]
    if split_brain:
        lines.append(f"- Split-brain reason: {split_reason}")

    write_text("07_ACTIVE_CONTEXT.md", lines)


def generate_feature_list(dna: Dict[str, Any]) -> None:
    mh = dna.get("model_health", {}) if isinstance(dna, dict) else {}
    fi = mh.get("feature_importances", {}) if isinstance(mh.get("feature_importances"), dict) else {}
    lines = ["# Feature Importances by Model", ""]
    for model_name in ["gain", "stop", "direction", "spike", "ttm_2"]:
        weights = fi.get(model_name, {})
        if not isinstance(weights, dict) or not weights:
            continue
        lines.append(f"## {model_name}")
        for fname, imp in list(weights.items())[:10]:
            lines.append(f"- {fname}: {fmt_num(imp)}")
        lines.append("")
    write_text("feature_importances.md", lines)


def generate_all() -> None:
    dna = load_json("system_dna.json")
    dq = load_duckdb_summary()
    health = api_json("/api/health") or load_json("logs", "live_health.json")
    state = api_json("/api/state")

    if dq:
        BRAIN.joinpath("duckdb_chunk_manifest.json").write_text(json.dumps(dq, indent=2) + "\n")
    if state:
        BRAIN.joinpath("runtime_state.json").write_text(json.dumps(state, indent=2) + "\n")
    if health:
        BRAIN.joinpath("runtime_health.json").write_text(json.dumps(health, indent=2) + "\n")

    generate_summary(dq, dna, health, state)
    generate_health(dna, health, state)
    generate_active_context(dna, health, state)
    generate_feature_list(dna)
    print(f"Brain details refreshed at {datetime.now().isoformat()}")


if __name__ == "__main__":
    generate_all()
