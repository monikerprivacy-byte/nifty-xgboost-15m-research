#!/usr/bin/env python3
"""
Populate training_context metadata for already-trained ultra-hybrid artifacts.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict

from ultra_model_context import (
    attach_manifest_run_log,
    attach_training_context,
    build_training_context_from_bounds,
)


ROOT = Path(__file__).resolve().parent
ULTRA_DIR = ROOT / "models" / "ultra_hybrid"
MANIFEST_PATH = ULTRA_DIR / "ultra_hybrid_manifest.json"


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _plus_one_second(ts_text: str) -> str:
    raw = str(ts_text or "").strip()
    if not raw:
        return ""
    try:
        dt = datetime.fromisoformat(raw)
    except Exception:
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
        except Exception:
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d")
            except Exception:
                return raw
    return (dt + timedelta(seconds=1)).isoformat(sep=" ", timespec="seconds")


def _is_metadata_backfill_ctx(ctx: Dict[str, Any]) -> bool:
    run_type = str((ctx or {}).get("run_type", "")).strip().lower()
    return run_type == "metadata_backfill"


def _pick_best_existing_context(meta: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prefer an existing non-metadata context (usually from real training run)
    over synthetic metadata backfill context, to avoid stale false-positives.
    """
    current = dict(meta.get("training_context") or {})
    if current and not _is_metadata_backfill_ctx(current):
        return current

    history = list(meta.get("training_context_history") or [])
    for item in reversed(history):
        ctx = dict(item or {})
        if ctx and not _is_metadata_backfill_ctx(ctx):
            return ctx
    return {}


def main() -> None:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")

    run_id = f"metadata_backfill_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_type = "metadata_backfill"
    manifest = _read_json(MANIFEST_PATH)
    segments = dict(manifest.get("segments") or {})
    segment_contexts: Dict[str, Dict[str, Any]] = {}
    touched = 0

    for seg_key, seg_cfg_raw in segments.items():
        seg_cfg = dict(seg_cfg_raw or {})
        meta_rel = str(seg_cfg.get("meta", "")).strip()
        if not meta_rel:
            continue
        meta_path = (ROOT / meta_rel).resolve()
        if not meta_path.exists():
            continue

        meta = _read_json(meta_path)
        best_existing_ctx = _pick_best_existing_context(meta)
        if best_existing_ctx:
            # Keep high-fidelity context generated during actual training.
            best_existing_ctx["updated_at"] = datetime.now().isoformat(timespec="seconds")
            meta["training_context"] = best_existing_ctx
            _write_json(meta_path, meta)
            seg_cfg["training_context"] = dict(best_existing_ctx)
            segments[str(seg_key)] = seg_cfg
            segment_contexts[str(seg_key)] = dict(best_existing_ctx)
            touched += 1
            continue

        split = dict(meta.get("split") or {})
        rows = dict(meta.get("rows") or {})
        source = str(meta.get("source", "") or "")
        feature_mode = str((meta.get("training_context", {}) or {}).get("feature_mode", "full") or "full")
        feature_count = int(seg_cfg.get("feature_kept", 0) or 0)
        time_col = "ts" if str(seg_key).upper().startswith("INTRADAY") else "date"

        train_end = str(split.get("train_end", "") or "")
        val_end = str(split.get("val_end", "") or "")
        # Existing legacy meta does not always include starts; keep blank when missing.
        train_start = ""
        val_start = _plus_one_second(train_end)
        test_start = _plus_one_second(val_end)
        test_end = val_end

        ctx = build_training_context_from_bounds(
            run_id=run_id,
            run_type=run_type,
            segment_key=str(seg_key),
            source=source,
            feature_mode=feature_mode,
            feature_count=feature_count,
            time_col=time_col,
            raw_start="",
            raw_end=val_end,
            pair_start="",
            pair_end=val_end,
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
            rows=rows,
            notes=["context_backfilled_from_existing_meta"],
        )

        meta = attach_training_context(meta, ctx, keep_history=20)
        _write_json(meta_path, meta)
        seg_cfg["training_context"] = dict(meta.get("training_context") or {})
        segments[str(seg_key)] = seg_cfg
        segment_contexts[str(seg_key)] = dict(seg_cfg["training_context"])
        touched += 1

    manifest["segments"] = segments
    manifest = attach_manifest_run_log(
        manifest,
        run_id=run_id,
        run_type=run_type,
        segment_contexts=segment_contexts,
        keep_history=40,
    )
    manifest["updated_at"] = datetime.now().isoformat()
    _write_json(MANIFEST_PATH, manifest)
    print(f"updated_segments={touched}")
    print(f"manifest={MANIFEST_PATH}")


if __name__ == "__main__":
    main()
