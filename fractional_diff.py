"""
fractional_diff.py — Fractional Differentiation (Lopez de Prado Ch 5)

Preserves memory while making time series stationary.
d≈0.35 recommended (stationarity + memory retention).
NOT for Greeks (Delta, Gamma, Theta, Vega).
"""

import numpy as np
from typing import Optional, Tuple
from loguru import logger


def get_frac_diff_weights(d: float, window: int) -> np.ndarray:
    w = np.zeros(window)
    w[0] = 1.0
    for k in range(1, window):
        w[k] = -w[k - 1] * (d - k + 1) / k
    return w


def apply_frac_diff(
    series: np.ndarray,
    d: float = 0.35,
    window: Optional[int] = None,
    threshold: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray]:
    series = np.asarray(series, dtype=np.float64)
    n = len(series)

    if window is None:
        w = get_frac_diff_weights(d, n)
        cutoff = np.where(np.abs(w) > threshold)[0]
        window = int(cutoff[-1] + 1) if len(cutoff) > 0 else n
    else:
        window = min(window, n)

    weights = get_frac_diff_weights(d, window)
    result = np.full(n, np.nan, dtype=np.float64)

    for i in range(window - 1, n):
        chunk = series[i - window + 1 : i + 1]
        if np.any(np.isnan(chunk)):
            continue
        result[i] = float(np.dot(weights[::-1], chunk))

    return result, weights


def find_optimal_d(
    series: np.ndarray,
    d_values: Optional[list] = None,
    adf_threshold: float = 0.05,
    min_window: int = 20,
) -> Tuple[float, float]:
    try:
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        logger.warning("statsmodels not available, using default d=0.35")
        return 0.35, 1.0

    if d_values is None:
        d_values = [round(i * 0.05, 2) for i in range(2, 19)]

    series = np.asarray(series, dtype=np.float64)
    series = series[~np.isnan(series)]

    if len(series) < min_window * 2:
        return 0.35, 1.0

    best_d = 1.0
    best_pvalue = 1.0

    for d in d_values:
        diffed, _ = apply_frac_diff(series, d=d, window=min_window)
        diffed = diffed[~np.isnan(diffed)]
        if len(diffed) < min_window:
            continue
        try:
            pvalue = float(adfuller(diffed, maxlag=min(10, len(diffed) // 4))[1])
            if pvalue < adf_threshold and d < best_d:
                best_d = d
                best_pvalue = pvalue
        except Exception:
            continue

    return best_d, best_pvalue
