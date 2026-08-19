from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd


TOP_PCTS = (0.01, 0.02, 0.05, 0.10)


def roundish(v: Any, d: int = 4) -> Any:
    if v is None:
        return None
    if isinstance(v, (float, np.floating)):
        if np.isnan(v) or np.isinf(v):
            return None
        return round(float(v), d)
    return v


def jsonify(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonify(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [jsonify(v) for v in obj]
    if isinstance(obj, tuple):
        return [jsonify(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return roundish(float(obj), 6)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if pd.isna(obj):
        return None
    return obj


def safe_mean(values: Iterable[Any]) -> Optional[float]:
    arr = [float(v) for v in values if v is not None and pd.notna(v)]
    if not arr:
        return None
    return float(np.mean(np.asarray(arr, dtype=np.float64)))


def _hit_col(side: str, tag: str) -> str:
    return f"{str(side).lower()}_hit_{tag}"


def _minutes_col(side: str, tag: str) -> str:
    return f"{str(side).lower()}_minutes_to_{tag}"


def _mae_col(side: str) -> str:
    return f"{str(side).lower()}_mae_before_1p5x_pct"


def summarize_side_truth(
    df: pd.DataFrame,
    *,
    side: str,
    tags: Sequence[str],
    minutes_tag: Optional[str] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {"samples": int(len(df))}
    side = str(side).upper()
    for tag in tags:
        col = _hit_col(side, tag)
        if col in df.columns:
            out[f"hit_rate_{tag}"] = safe_mean(pd.to_numeric(df[col], errors="coerce"))
    if minutes_tag is not None:
        min_col = _minutes_col(side, minutes_tag)
        if min_col in df.columns:
            t = pd.to_numeric(df[min_col], errors="coerce").dropna()
            out[f"median_minutes_to_{minutes_tag}"] = float(t.median()) if not t.empty else None
    mae_col = _mae_col(side)
    if mae_col in df.columns:
        mae = pd.to_numeric(df[mae_col], errors="coerce").dropna()
        out["mae_before_1p5x_median_pct"] = float(mae.median()) if not mae.empty else None
    return jsonify(out)


def summarize_predicted_side_trades(
    df: pd.DataFrame,
    pred_labels: Sequence[str],
    *,
    tags: Sequence[str],
    minutes_tag: Optional[str] = None,
) -> Dict[str, Any]:
    pred = np.asarray([str(x).upper() for x in pred_labels], dtype=object)
    frame = df.reset_index(drop=True).copy()
    if len(frame) != len(pred):
        raise ValueError("pred_labels length must match dataframe length")

    out: Dict[str, Any] = {
        "samples": int(len(frame)),
        "selected_counts": {str(k): int(v) for k, v in pd.Series(pred).value_counts().to_dict().items()},
        "per_side": {},
    }
    if "label" in frame.columns:
        out["overall_accuracy"] = safe_mean((frame["label"].astype(str).str.upper().to_numpy() == pred).astype(float))

    for side in ("CE", "PE"):
        mask = pred == side
        sub = frame.loc[mask].copy().reset_index(drop=True)
        side_out: Dict[str, Any] = {"selected": int(len(sub))}
        if sub.empty:
            out["per_side"][side] = side_out
            continue
        if "label" in sub.columns:
            side_out["accuracy"] = safe_mean((sub["label"].astype(str).str.upper() == side).astype(float))
        for tag in tags:
            col = _hit_col(side, tag)
            if col in sub.columns:
                side_out[f"hit_rate_{tag}"] = safe_mean(pd.to_numeric(sub[col], errors="coerce"))
        if minutes_tag is not None:
            min_col = _minutes_col(side, minutes_tag)
            if min_col in sub.columns:
                t = pd.to_numeric(sub[min_col], errors="coerce").dropna()
                side_out[f"median_minutes_to_{minutes_tag}"] = float(t.median()) if not t.empty else None
        mae_col = _mae_col(side)
        if mae_col in sub.columns:
            mae = pd.to_numeric(sub[mae_col], errors="coerce").dropna()
            side_out["mae_before_1p5x_median_pct"] = float(mae.median()) if not mae.empty else None
        out["per_side"][side] = jsonify(side_out)
    return jsonify(out)


def top_pct_hit_rates(scores: Sequence[float], labels: Sequence[Optional[float]]) -> Dict[str, Any]:
    pairs = [(float(s), float(l)) for s, l in zip(scores, labels) if l is not None]
    if not pairs:
        return {"samples": 0}
    arr = np.asarray(pairs, dtype=np.float64)
    s = arr[:, 0]
    y = arr[:, 1]
    order = np.argsort(-s)
    out: Dict[str, Any] = {
        "samples": int(len(arr)),
        "overall_hit_rate": roundish(float(np.mean(y))),
    }
    allow = y[s >= 0.55]
    out["threshold_055"] = {
        "selected": int(np.sum(s >= 0.55)),
        "hit_rate": roundish(float(np.mean(allow))) if len(allow) else None,
    }
    out["top"] = {}
    for pct in TOP_PCTS:
        k = max(1, int(len(s) * float(pct)))
        idx = order[:k]
        out["top"][f"{int(pct * 100)}pct"] = {
            "selected": int(k),
            "hit_rate": roundish(float(np.mean(y[idx]))),
        }
    return jsonify(out)
