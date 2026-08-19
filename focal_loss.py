"""
focal_loss.py - Focal Loss custom objective for XGBoost

Based on Lin et al. (2017) "Focal Loss for Dense Object Detection".
Alpha balances class importance, gamma down-weights easy examples.

Supported in XGBoost via custom objective (works with XGBClassifier).
"""

import numpy as np
from typing import Callable, Optional


def focal_loss_objective(
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> Callable:
    """
    Create a focal loss custom objective for XGBoost.

    Parameters
    ----------
    alpha : float
        Class balancing factor (0.75 = weight positives 3x more than negatives).
        Higher = more focus on positive class.
    gamma : float
        Focusing parameter (>= 0). Higher = more down-weight of easy examples.
        gamma=0 is equivalent to cross-entropy.

    Returns
    -------
    Callable
        Objective function compatible with xgboost (returns gradient, hessian).
    """
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    def _objective(y_true: np.ndarray, y_pred: np.ndarray, sample_weight: Optional[np.ndarray] = None, **kwargs) -> tuple:
        p = 1.0 / (1.0 + np.exp(-y_pred))
        p = np.clip(p, 1e-7, 1 - 1e-7)

        log_p = np.log(p)
        log_1mp = np.log(1.0 - p)

        grad_pos = alpha * (1.0 - p) ** gamma * (gamma * p * log_p + p - 1.0)

        grad_neg = (1.0 - alpha) * p ** gamma * (p - gamma * (1.0 - p) * log_1mp)

        grad = np.where(y_true == 1, grad_pos, grad_neg)

        hess = p * (1.0 - p) + 1e-8

        return grad, hess

    return _objective


def focal_loss_metric(
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> Callable:
    """
    Focal loss evaluation metric for XGBoost.
    Reports the average focal loss value on evaluation sets.
    """
    if gamma < 0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    if alpha <= 0 or alpha >= 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    def _metric(y_pred: np.ndarray, dtrain) -> tuple:
        y_true = dtrain.get_label()
        p = 1.0 / (1.0 + np.exp(-y_pred))
        p = np.clip(p, 1e-7, 1 - 1e-7)

        pt = np.where(y_true == 1, p, 1.0 - p)
        alpha_t = np.where(y_true == 1, alpha, 1.0 - alpha)

        log_pt = np.log(pt)
        loss = -alpha_t * (1.0 - pt) ** gamma * log_pt
        avg_loss = float(np.mean(loss))

        return "focal_loss", avg_loss

    return _metric
