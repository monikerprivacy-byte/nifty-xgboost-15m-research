from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from operator_clean.feature_contract_resolver import resolve_feature_contract
from utils.contract_scanner import compare_multiple_targets, scan_contract
from utils.operator_contract import GATE_ALLOW, clamp


def _float(payload: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    try:
        value = payload.get(key, default)
        if value is None:
            return float(default)
        out = float(value)
    except Exception:
        return float(default)
    if math.isnan(out) or math.isinf(out):
        return float(default)
    return float(out)


def _round_or_none(value: Any, digits: int = 4) -> float | None:
    try:
        if value is None:
            return None
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return round(float(out), int(digits))


_SIGNAL_FEATURE_KEYS: tuple[str, ...] = (
    "htf_ce_core", "htf_pe_core", "htf_gap_signed",
    "ltf_ce_core", "ltf_pe_core", "ltf_gap_signed",
    "ce_trade_score_raw", "pe_trade_score_raw",
    "ce_trade_score_final", "pe_trade_score_final",
    "ce_confidence_selection", "pe_confidence_selection",
    "contract_tradeability_score",
    "delta_live", "gamma_live", "theta_per_min",
    "underlying_price", "oi", "spread_pct",
    "contract_quality_score", "quote_age_sec",
    "dte_days", "mid_price", "live_option_last",
    "prev_close", "open", "high", "low",
    "close", "volume", "option_type",
    "anchor_15m_setup_label", "setup_label",
    "entry_mode",
)


def _features_from_signal(signal: Mapping[str, Any]) -> dict[str, float]:
    keys = _SIGNAL_FEATURE_KEYS
    out: dict[str, float] = {}
    for k in keys:
        out[k] = _float(signal, k, 0.0)
    underlying = _float(signal, "underlying_price", _float(signal, "underlying", 0.0))
    out["underlying_price"] = underlying
    out["mid_price"] = _float(signal, "mid_price", _float(signal, "contract_ltp", 0.0))
    return out


def _predict_proba(
    model_dir: Path,
    feature_frame: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    import xgboost as xgb

    cols = [str(c) for c in feature_columns]
    for col in cols:
        if col not in feature_frame.columns:
            feature_frame[col] = 0.0
    X = feature_frame[cols]

    ce_model = xgb.XGBClassifier()
    pe_model = xgb.XGBClassifier()
    ce_model.load_model(str(model_dir / "ce_1p5x_model.json"))
    pe_model.load_model(str(model_dir / "pe_1p5x_model.json"))

    ce_prob = ce_model.predict_proba(X)[:, 1]
    pe_prob = pe_model.predict_proba(X)[:, 1]
    side = np.where(ce_prob >= pe_prob, "CE", "PE")

    return {
        "ce_prob_class1": float(ce_prob[0]) if len(ce_prob) == 1 else ce_prob.tolist(),
        "pe_prob_class1": float(pe_prob[0]) if len(pe_prob) == 1 else pe_prob.tolist(),
        "side": str(side[0]) if len(side) == 1 else side.tolist(),
    }


def build_underlying_prediction_contract(
    signal: Mapping[str, Any],
    model_dir: str | Path,
    *,
    live_contract: Mapping[str, Any] | None = None,
    run_scanner: bool = True,
    run_registry_validation: bool = True,
) -> dict[str, Any]:
    sig = signal if isinstance(signal, Mapping) else {}
    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(f"model_dir not found: {model_path}")

    manifest_path = model_path / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {model_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    contract_name = manifest.get("feature_contract", "underlying_v1")
    contract_spec = resolve_feature_contract(contract_name)
    manifest_cols: list[str] = manifest.get("feature_columns") or contract_spec.feature_columns

    features = _features_from_signal(sig)
    row = {**sig, **features}
    feature_frame = contract_spec.build_frame([row])

    prediction = _predict_proba(model_path, feature_frame, manifest_cols)
    chosen_side = str(prediction["side"])
    ce_prob = float(prediction["ce_prob_class1"])
    pe_prob = float(prediction["pe_prob_class1"])

    contract_feature_cols = contract_spec.feature_columns
    registry_validation: dict[str, Any] = {"ok": True, "errors": [], "warnings": []}
    if run_registry_validation:
        try:
            registry = contract_spec.registry_builder()
            if registry:
                reg_keys = set(registry.keys())
                for col in contract_feature_cols:
                    if col not in reg_keys:
                        registry_validation["errors"].append(f"{col} not in registry")
                extra_in_manifest = set(manifest_cols) - reg_keys
                if extra_in_manifest:
                    registry_validation["warnings"].append(
                        f"{len(extra_in_manifest)} manifest columns not in contract spec registry"
                    )
                if registry_validation["errors"]:
                    registry_validation["ok"] = False
        except Exception as exc:
            registry_validation = {"ok": False, "errors": [str(exc)]}

    scanner_result: dict[str, Any] = {}
    if run_scanner:
        scanner_payload: dict[str, Any] = {
            "underlying_price": _float(sig, "underlying_price", _float(sig, "underlying", 0.0)),
            "forecast_underlying_move_pct": _float(sig, "forecast_underlying_move_pct", 0.3),
            "eta_minutes": _float(sig, "eta_minutes", 15.0),
            "delta_live": _float(sig, "delta_live", 0.35),
            "gamma_live": _float(sig, "gamma_live", 0.0),
            "theta_per_min": abs(_float(sig, "theta_per_min", 0.0)),
            "mid_price": _float(sig, "mid_price", _float(sig, "live_option_last", _float(sig, "contract_ltp", 0.0))),
            "spread_pct": _float(sig, "spread_pct", 0.01),
            "oi": _float(sig, "oi", 0.0),
            "contract_quality_score": _float(sig, "contract_quality_score", 50.0),
            "quote_age_sec": _float(sig, "quote_age_sec", 0.0),
            "dte_days": _float(sig, "dte_days", 3.0),
        }
        scanner_result = compare_multiple_targets(scanner_payload)
        scanner_result["direction"] = chosen_side
        if scanner_result.get("feasible") and chosen_side == "CE":
            scanner_result["direction_feasible"] = scanner_result.get("hits_1p5x", False)
        elif scanner_result.get("feasible") and chosen_side == "PE":
            scanner_result["direction_feasible"] = scanner_result.get("hits_1p5x", False)
        else:
            scanner_result["direction_feasible"] = False

    live_agreement: dict[str, Any] = {}
    if live_contract is not None and isinstance(live_contract, Mapping):
        live_side = str(live_contract.get("side") or "")
        live_grade = str(live_contract.get("publish_grade") or "")
        live_score = _float(live_contract, "publish_score_pct", 0.0)
        live_gate = str(live_contract.get("gate_state") or "UNKNOWN")
        live_barrier = (
            live_contract.get("barrier_probabilities_pct") if isinstance(live_contract.get("barrier_probabilities_pct"), Mapping) else {}
        )
        live_1p5x = _float(live_barrier, "p_hit_1p5x", 0.0)
        live_conf = (
            live_contract.get("confidence_vector") if isinstance(live_contract.get("confidence_vector"), Mapping) else {}
        )
        live_side_conf = _float(live_conf, "side_confidence_pct", 0.0)

        live_agreement = {
            "side_agreement": bool(chosen_side == live_side) if live_side else None,
            "live_side": live_side,
            "model_side": chosen_side,
            "grade_agreement": None,
            "live_grade": live_grade,
            "model_grade": "SHADOW",
            "prob_delta_ce_pct": round((ce_prob - live_side_conf / 100.0) * 100.0, 2) if chosen_side == "CE" else None,
            "prob_delta_pe_pct": round((pe_prob - live_side_conf / 100.0) * 100.0, 2) if chosen_side == "PE" else None,
            "live_p_hit_1p5x_pct": round(live_1p5x, 2),
            "model_p_hit_1p5x_pct": round(max(ce_prob, pe_prob) * 100.0, 2),
            "live_gate_state": live_gate,
        }

    return {
        "protocol_version": "underlying_v1_shadow",
        "generated_at": datetime.utcnow().isoformat(),
        "signal_timestamp": str(sig.get("timestamp") or sig.get("event_time") or ""),
        "model_family": manifest.get("family", "unknown"),
        "model_dir": str(model_path),
        "feature_contract": contract_name,
        "feature_count": len(manifest_cols),
        "features_used": list(manifest_cols),
        "prediction": {
            "side": chosen_side,
            "ce_prob_class1": round(ce_prob, 6),
            "pe_prob_class1": round(pe_prob, 6),
            "ce_prob_pct": round(ce_prob * 100.0, 2),
            "pe_prob_pct": round(pe_prob * 100.0, 2),
            "confidence_margin_pct": round(abs(ce_prob - pe_prob) * 100.0, 2),
        },
        "contract_scanner": scanner_result,
        "registry_validation": registry_validation,
        "live_comparison": live_agreement if live_agreement else None,
    }


def compare_live_vs_underlying(
    signal: Mapping[str, Any],
    live_contract: Mapping[str, Any],
    model_dir: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    shadow = build_underlying_prediction_contract(
        signal, model_dir, live_contract=live_contract, **kwargs
    )
    pred = shadow.get("prediction", {})
    live_comp = shadow.get("live_comparison") or {}

    side_agree = live_comp.get("side_agreement")
    agree_str: str
    if side_agree is True:
        agree_str = "AGREE"
    elif side_agree is False:
        agree_str = "DISAGREE"
    else:
        agree_str = "UNKNOWN"

    shadow["comparison_summary"] = {
        "agreement": agree_str,
        "publish_grade_summary": (
            f"live={live_comp.get('live_grade')} vs model="
            f"{pred.get('side')}:{pred.get('confidence_margin_pct', 0):.1f}%"
        ),
        "scanner_feasible": bool(
            shadow.get("contract_scanner", {}).get("feasible", False)
        ),
        "slow_multiple": shadow.get("contract_scanner", {}).get("slow_multiple", 0.0),
        "direction_feasible": bool(
            shadow.get("contract_scanner", {}).get("direction_feasible", False)
        ),
    }
    return shadow


def run_batch_compare(
    signals: list[Mapping[str, Any]],
    model_dir: str | Path,
    *,
    live_contracts: list[Mapping[str, Any] | None] | None = None,
    output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for i, sig in enumerate(signals):
        lc = live_contracts[i] if live_contracts and i < len(live_contracts) else None
        try:
            result = compare_live_vs_underlying(sig, lc, model_dir) if lc else build_underlying_prediction_contract(sig, model_dir)
        except Exception as exc:
            result = {
                "protocol_version": "underlying_v1_shadow",
                "generated_at": datetime.utcnow().isoformat(),
                "error": f"prediction_failed:{exc}",
                "index": i,
            }
        results.append(result)

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            "\n".join(json.dumps(r, default=str) for r in results),
            encoding="utf-8",
        )
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Underlying predictor — shadow deploy")
    parser.add_argument("--model-dir", required=True, help="Path to trained model directory")
    parser.add_argument("--signal-json", help="Single signal as JSON string")
    parser.add_argument("--signal-file", help="Path to JSON file with one signal dict")
    parser.add_argument("--live-contract-json", help="Live prediction contract as JSON string")
    parser.add_argument("--output", default=None, help="Output path for results JSON")
    parser.add_argument("--no-scanner", action="store_true", help="Skip contract scanner")
    parser.add_argument("--no-registry", action="store_true", help="Skip registry validation")
    args = parser.parse_args()

    if args.signal_json:
        signal = json.loads(args.signal_json)
    elif args.signal_file:
        raw = Path(args.signal_file).read_text(encoding="utf-8")
        signal = json.loads(raw)
    else:
        parser.error("either --signal-json or --signal-file is required")

    live_contract = json.loads(args.live_contract_json) if args.live_contract_json else None

    if live_contract is not None:
        result = compare_live_vs_underlying(
            signal,
            live_contract,
            args.model_dir,
            run_scanner=not args.no_scanner,
            run_registry_validation=not args.no_registry,
        )
    else:
        result = build_underlying_prediction_contract(
            signal,
            args.model_dir,
            live_contract=None,
            run_scanner=not args.no_scanner,
            run_registry_validation=not args.no_registry,
        )
    output = json.dumps(result, default=str, indent=2)
    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
        print(f"written to {args.output}")
    else:
        print(output)
