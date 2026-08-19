"""
Phase 2: Triple Barrier Labeling with DTE-dependent barriers.

Replaces fixed forward-window labels with path-dependent first-touch labels.

For each row:
  - Upper barrier = close * (1 + upper_pct/100)
  - Lower barrier = close * (1 - lower_pct/100)
  - Vertical barrier = max bars to scan forward

Label:
  1 = upper barrier hit first (profit target reached)
  0 = lower barrier hit first (stop loss hit)
  NaN = neither barrier hit within vertical barrier (timeout)

DTE-dependent barriers (configurable via settings):
  DTE bucket    | Vertical (15m bars) | Upper % | Lower %
  --------------|--------------------|---------|--------
  0DTE          | 3  (45 min)       | 1.5%    | 1.0%
  1-3DTE        | 6  (90 min)       | 2.0%    | 1.5%
  4-7DTE        | 12 (3 hr)         | 3.0%    | 2.0%
  8-15DTE       | 24 (6 hr)         | 4.0%    | 3.0%
  16+DTE        | 96 (24 hr)        | 6.0%    | 4.0%
"""

import numpy as np


# DTE bucket definitions: (max_minutes, vertical_bars, upper_pct, lower_pct)
DTE_BUCKETS = [
    ("0dte",    1440,    3,   1.5,  1.0),
    ("1-3dte",  4320,    6,   2.0,  1.5),
    ("4-7dte",  10080,   12,  3.0,  2.0),
    ("8-15dte", 21600,   24,  4.0,  3.0),
    ("16+dte",  999999,  96,  6.0,  4.0),
]


def get_dte_bucket(minutes_to_expiry: float) -> tuple:
    """Return (bucket_name, vertical_bars, upper_pct, lower_pct) for given DTE."""
    for name, max_min, vbars, upct, lpct in DTE_BUCKETS:
        if minutes_to_expiry <= max_min:
            return (name, vbars, upct, lpct)
    return DTE_BUCKETS[-1]


def compute_triple_barrier_labels(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    minutes_to_expiry: np.ndarray | None = None,
    default_vertical_bars: int = 6,
    default_upper_pct: float = 2.0,
    default_lower_pct: float = 1.5,
) -> dict:
    """
    Compute triple barrier labels for a single partition.

    Returns dict with keys:
      - direction (int32): 1 (upper hit), 0 (lower hit), -1 (timeout/neither)
      - gain (float64): % return at first touch (or max return if timeout)
      - stop (float64): % drawdown at first touch (or max drawdown if timeout)
      - time_to_hit (int32): bars until first touch (-1 if timeout)
      - barrier_hit (int32): 1 (upper), 0 (lower), -1 (timeout)
    """
    n = len(close)
    direction = np.full(n, -1, dtype=np.int32)
    gain = np.full(n, np.nan, dtype=np.float64)
    stop = np.full(n, np.nan, dtype=np.float64)
    time_to_hit = np.full(n, -1, dtype=np.int32)
    barrier_hit = np.full(n, -1, dtype=np.int32)

    for i in range(n):
        if minutes_to_expiry is not None and np.isfinite(minutes_to_expiry[i]):
            _, vbars, upct, lpct = get_dte_bucket(float(minutes_to_expiry[i]))
        else:
            vbars, upct, lpct = default_vertical_bars, default_upper_pct, default_lower_pct

        upper = close[i] * (1.0 + upct / 100.0)
        lower = close[i] * (1.0 - lpct / 100.0)
        max_bars = min(vbars, n - i - 1)

        if max_bars < 1:
            continue

        hit_upper = False
        hit_lower = False
        first_hit_bar = -1

        for j in range(1, max_bars + 1):
            if high[i + j] >= upper:
                hit_upper = True
                if not hit_lower:
                    first_hit_bar = j
                break
            if low[i + j] <= lower:
                hit_lower = True
                if not hit_upper:
                    first_hit_bar = j
                break

        if not hit_upper and not hit_lower:
            direction[i] = -1
            barrier_hit[i] = -1
            fwd_highs = high[i + 1 : i + max_bars + 1]
            fwd_lows = low[i + 1 : i + max_bars + 1]
            gain[i] = (np.max(fwd_highs) / close[i] - 1.0) * 100.0 if len(fwd_highs) > 0 else 0.0
            stop[i] = (np.min(fwd_lows) / close[i] - 1.0) * 100.0 if len(fwd_lows) > 0 else 0.0
        elif hit_upper:
            direction[i] = 1
            barrier_hit[i] = 1
            time_to_hit[i] = first_hit_bar
            gain[i] = (high[i + first_hit_bar] / close[i] - 1.0) * 100.0
            stop[i] = (np.min(low[i + 1 : i + first_hit_bar + 1]) / close[i] - 1.0) * 100.0 if first_hit_bar > 0 else 0.0
        else:
            direction[i] = 0
            barrier_hit[i] = 0
            time_to_hit[i] = first_hit_bar
            stop[i] = (low[i + first_hit_bar] / close[i] - 1.0) * 100.0
            gain[i] = (np.max(high[i + 1 : i + first_hit_bar + 1]) / close[i] - 1.0) * 100.0 if first_hit_bar > 0 else 0.0

    return {
        "direction": direction,
        "gain": gain,
        "stop": stop,
        "time_to_hit": time_to_hit,
        "barrier_hit": barrier_hit,
    }
