from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

TARGET_LADDER: tuple[tuple[str, float], ...] = (
    ("1p2x", 1.2),
    ("1p3x", 1.3),
    ("1p5x", 1.5),
    ("1p7x", 1.7),
    ("2p0x", 2.0),
)
TARGET_LADDER_TAGS: tuple[str, ...] = tuple(tag for tag, _ in TARGET_LADDER)


def target_label_col(side: str, tag: str) -> str:
    return f"y_{str(side).lower()}_{tag}"


def target_minutes_col(side: str, tag: str) -> str:
    return f"{str(side).lower()}_minutes_to_{tag}"


def target_mae_col(side: str, tag: str) -> str:
    return f"{str(side).lower()}_mae_before_{tag}_pct"


def target_first_touch_col(side: str, tag: str) -> str:
    return f"{str(side).lower()}_first_touch_{tag.replace('x', '')}_ts"


def normalize_target_ladder(tags: Iterable[str] | None = None) -> tuple[tuple[str, float], ...]:
    if tags is None:
        return TARGET_LADDER
    wanted = {str(tag).lower().strip() for tag in tags}
    return tuple((tag, multiple) for tag, multiple in TARGET_LADDER if tag in wanted)


def _numeric(frame: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in frame.columns:
        return pd.Series(np.full(len(frame), default), index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce")


def ensure_ladder_outcome_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add missing target-ladder hit labels from entry price and max future price.

    Existing replay exports have exact path labels for 1.5x/2.0x and carry
    `*_option_max_next_n`; this derives additional hit labels without touching
    feature columns. Time-to-hit/MAE for added targets remain null unless the
    upstream builder has materialized exact first-touch path columns.
    """
    out = frame.copy()
    for side in ("ce", "pe"):
        entry = _numeric(out, f"{side}_option_close")
        max_next = _numeric(out, f"{side}_option_max_next_n")
        for tag, multiple in TARGET_LADDER:
            label_col = target_label_col(side, tag)
            if label_col not in out.columns:
                out[label_col] = ((entry > 0) & (max_next >= entry * float(multiple))).fillna(False).astype(int)
            minutes_col = target_minutes_col(side, tag)
            if minutes_col not in out.columns:
                out[minutes_col] = pd.Series(np.nan, index=out.index, dtype=float)
            mae_col = target_mae_col(side, tag)
            if mae_col not in out.columns:
                out[mae_col] = pd.Series(np.nan, index=out.index, dtype=float)
        # Enforce monotonic ladder labels. If a higher target is known to hit,
        # all lower targets were necessarily hit even when the raw entry/max
        # fields are absent in a unit frame or older export.
        labels = [target_label_col(side, tag) for tag, _ in TARGET_LADDER]
        running_higher = pd.Series(0, index=out.index, dtype=int)
        for label_col in reversed(labels):
            current = pd.to_numeric(out[label_col], errors="coerce").fillna(0).astype(int)
            current = ((current > 0) | (running_higher > 0)).astype(int)
            out[label_col] = current
            running_higher = current
    return out
