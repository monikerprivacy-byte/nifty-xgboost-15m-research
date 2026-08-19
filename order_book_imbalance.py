"""
Phase 1b: Order Book Imbalance (OBI)

Two OBI computations:
1. `obi_dhan` — from Dhan total_buy_qty / total_sell_qty (when available in data)
2. `obi_proxy` — volume-weighted price direction proxy (always computable from OHLCV)

Dhan OBI formula:
  OBI_dhan = (total_buy_qty - total_sell_qty) / (total_buy_qty + total_sell_qty)
  Range: [-1, 1], positive = buy pressure, negative = sell pressure

Volume proxy OBI (tick-rule within rolling window):
  OBI_proxy = sum(sign(close_i - close_{i-1}) * vol_i) / sum(vol_i)
  Range: [-1, 1], positive = up-on-volume, negative = down-on-volume
"""

import numpy as np


def compute_dhan_obi(
    total_buy_qty: np.ndarray,
    total_sell_qty: np.ndarray,
) -> np.ndarray:
    """
    Compute OBI from Dhan total_buy_qty / total_sell_qty.
    
    Returns array in [-1, 1], NaN where both are zero or either is NaN.
    """
    result = np.full(len(total_buy_qty), np.nan, dtype=np.float64)
    denom = total_buy_qty + total_sell_qty
    mask = (denom > 1e-8) & np.isfinite(total_buy_qty) & np.isfinite(total_sell_qty)
    result[mask] = (total_buy_qty[mask] - total_sell_qty[mask]) / denom[mask]
    return result


def compute_obi_volume_proxy(
    close: np.ndarray,
    vol: np.ndarray,
    window: int = 5,
) -> np.ndarray:
    """
    Volume-weighted price direction proxy OBI.
    
    For each point i, looks back `window` candles and computes:
      OBI = sum(sign(close_j - close_{j-1}) * vol_j) / sum(vol_j)
    
    Positive = price rising on volume (buy pressure proxy)
    Negative = price falling on volume (sell pressure proxy)
    Range: [-1, 1], padded with NaN for first `window` points.
    """
    n = len(close)
    result = np.full(n, np.nan, dtype=np.float64)
    if n < window + 1:
        return result
    
    price_dir = np.sign(np.diff(close))  # n-1 elements
    weighted = price_dir * vol[1:]        # n-1 elements
    
    for i in range(window, n):
        chunk_w = weighted[i - window : i]
        chunk_v = vol[i - window + 1 : i + 1]
        total_v = np.sum(chunk_v)
        if total_v > 1e-8:
            result[i] = np.sum(chunk_w) / total_v
    
    return result
