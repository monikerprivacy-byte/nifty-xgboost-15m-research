from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

STRONG_PE = -2
LEAN_PE = -1
NEUTRAL = 0
LEAN_CE = 1
STRONG_CE = 2

SIDE_STATE_LABELS = {
    STRONG_PE: "STRONG_PE",
    LEAN_PE: "LEAN_PE",
    NEUTRAL: "NEUTRAL",
    LEAN_CE: "LEAN_CE",
    STRONG_CE: "STRONG_CE",
}

QUALITY_BAND_RULES: tuple[tuple[float, float, str], ...] = (
    (0.0, 24.9999, "BAD"),
    (25.0, 44.9999, "WEAK"),
    (45.0, 59.9999, "MIXED"),
    (60.0, 74.9999, "GOOD"),
    (75.0, 100.0, "STRONG"),
)

GATE_ALLOW = "ALLOW"
GATE_WATCH = "WATCH"
GATE_COOL_OFF = "COOL_OFF"
GATE_BLOCK = "BLOCK"
GATE_STATES = (GATE_ALLOW, GATE_WATCH, GATE_COOL_OFF, GATE_BLOCK)

ACTIVE_SIDE_MIN_SCORE = 60.0
ACTIVE_SIDE_MIN_GAP = 12.0


@dataclass(frozen=True)
class SideScoreWeights:
    regime_4h: float = 20.0
    sponsor_1h: float = 20.0
    anchor_15m: float = 25.0
    trigger_1m: float = 15.0
    liquidity: float = 10.0
    contract_quality: float = 10.0


DEFAULT_SIDE_SCORE_WEIGHTS = SideScoreWeights()


def clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return float(low)
    if value > high:
        return float(high)
    return float(value)


def normalize_score(value: float) -> float:
    try:
        out = float(value)
    except Exception:
        out = 0.0
    return clamp(out, 0.0, 100.0)


def state_label(code: int) -> str:
    return SIDE_STATE_LABELS.get(int(code), "NEUTRAL")


def score_band(score: float) -> str:
    s = normalize_score(score)
    for low, high, label in QUALITY_BAND_RULES:
        if low <= s <= high:
            return label
    return "STRONG"


def state_code_from_signal(signal: float, lean_threshold: float = 0.25, strong_threshold: float = 0.75) -> int:
    try:
        s = float(signal)
    except Exception:
        return NEUTRAL
    if s <= -abs(float(strong_threshold)):
        return STRONG_PE
    if s <= -abs(float(lean_threshold)):
        return LEAN_PE
    if s < abs(float(lean_threshold)):
        return NEUTRAL
    if s < abs(float(strong_threshold)):
        return LEAN_CE
    return STRONG_CE


def state_code_to_side_score(code: int, side: str) -> float:
    c = int(code)
    side_txt = str(side or "").upper().strip()
    if side_txt == "PE":
        c = -c
    return normalize_score((c + 2) * 25.0)


def state_strength_score(code: int) -> float:
    return normalize_score(abs(int(code)) * 50.0)


def average_score(values: Sequence[float]) -> float:
    vals = [normalize_score(float(v)) for v in values if v is not None]
    if not vals:
        return 0.0
    return normalize_score(sum(vals) / float(len(vals)))


def choose_active_side(
    *,
    ce_score: float,
    pe_score: float,
    ce_gate_state: str,
    pe_gate_state: str,
    min_score: float = ACTIVE_SIDE_MIN_SCORE,
    min_gap: float = ACTIVE_SIDE_MIN_GAP,
) -> dict[str, float | str]:
    ce = normalize_score(ce_score)
    pe = normalize_score(pe_score)
    gap = abs(ce - pe)
    ce_gate = str(ce_gate_state or GATE_BLOCK).upper().strip()
    pe_gate = str(pe_gate_state or GATE_BLOCK).upper().strip()
    active = "NONE"
    reason = "side_not_clean_enough"
    if ce >= min_score and (ce - pe) >= min_gap and ce_gate == GATE_ALLOW:
        active = "CE"
        reason = ""
    elif pe >= min_score and (pe - ce) >= min_gap and pe_gate == GATE_ALLOW:
        active = "PE"
        reason = ""
    elif ce_gate != GATE_ALLOW and pe_gate != GATE_ALLOW:
        reason = "both_sides_blocked"
    elif gap < min_gap:
        reason = "side_gap_too_small"
    return {
        "active_side": active,
        "active_side_gap": round(gap, 4),
        "no_trade_reason": reason,
    }
