"""
purged_cv.py - Purged K-Fold Cross-Validation for time series
============================================================
Based on Lopez de Prado (2018) "Advances in Financial ML", Ch 7.

Features:
- Walk-forward expanding windows
- Purge: remove train samples whose label horizon overlaps test set
- Embargo: temporal gap between train and test
- Leakage audit: compare single-split vs CV metrics
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class PurgedFold:
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: np.datetime64
    train_end: np.datetime64
    test_start: np.datetime64
    test_end: np.datetime64
    n_purged: int = 0


class PurgedKFold:
    def __init__(
        self,
        n_splits: int = 3,
        embargo_minutes: int = 30,
        purge_label_horizon: int = 2,
        bar_minutes: int = 15,
    ):
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2, got {n_splits}")
        self.n_splits = n_splits
        self.embargo_minutes = max(0, embargo_minutes)
        self.purge_label_horizon = max(0, purge_label_horizon)
        self.bar_minutes = max(1, bar_minutes)

    def _compute_t1(self, timestamps: np.ndarray) -> np.ndarray:
        horizon = self.purge_label_horizon * self.bar_minutes
        return timestamps + np.timedelta64(horizon, "m")

    def split(
        self,
        timestamps: np.ndarray,
    ) -> List[PurgedFold]:
        order = np.argsort(timestamps)
        ts_sorted = timestamps[order]
        n = len(ts_sorted)

        unique_times = np.unique(ts_sorted)
        n_unique = len(unique_times)

        if n_unique < self.n_splits + 1:
            logger.warning(
                f"PurgedKFold: {n_unique} unique timestamps for {self.n_splits} folds "
                f"(need {self.n_splits + 1}+). Reducing n_splits."
            )
            self.n_splits = max(2, n_unique - 1)

        block_size = n_unique // (self.n_splits + 1)
        if block_size < 1:
            raise ValueError(
                f"Too few unique timestamps ({n_unique}) for {self.n_splits} folds"
            )

        embargo_td = np.timedelta64(self.embargo_minutes, "m")

        folds = []
        for i in range(1, self.n_splits + 1):
            test_start_idx = i * block_size
            test_end_idx = (i + 1) * block_size
            if i == self.n_splits:
                test_end_idx = n_unique

            test_start_date = unique_times[test_start_idx]
            test_end_date = unique_times[min(test_end_idx, n_unique) - 1]

            train_end_date = test_start_date - embargo_td

            train_mask = ts_sorted <= train_end_date
            test_mask = (ts_sorted >= test_start_date) & (
                ts_sorted <= test_end_date
            )

            train_idx_raw = order[train_mask]
            test_idx = order[test_mask]

            if len(test_idx) == 0:
                continue

            n_purged = 0
            if self.purge_label_horizon > 0 and np.any(train_mask):
                train_t1 = self._compute_t1(ts_sorted[train_mask])
                purge_mask = train_t1 < test_start_date
                train_idx = train_idx_raw[purge_mask]
                n_purged = len(train_idx_raw) - len(train_idx)
            else:
                train_idx = train_idx_raw

            if len(train_idx) == 0:
                logger.warning(
                    f"Fold {i}: ALL train samples purged. "
                    f"Skipping this fold."
                )
                continue

            folds.append(
                PurgedFold(
                    train_idx=train_idx,
                    test_idx=test_idx,
                    train_start=ts_sorted[train_mask][0]
                    if np.any(train_mask)
                    else test_start_date,
                    train_end=train_end_date,
                    test_start=test_start_date,
                    test_end=test_end_date,
                    n_purged=n_purged,
                )
            )

        if len(folds) == 0:
            raise RuntimeError(
                "PurgedKFold: all folds were empty after purging. "
                "Reduce n_splits or increase data."
            )

        return folds

    def to_indices(self, timestamps: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
        return [(f.train_idx, f.test_idx) for f in self.split(timestamps)]


class LeakageAudit:
    _LOWER_IS_BETTER_SUBSTRINGS = ("rmse", "mae", "logloss", "error")

    @staticmethod
    def _is_lower_better(key: str) -> bool:
        kl = str(key).strip().lower()
        return any(sub in kl for sub in LeakageAudit._LOWER_IS_BETTER_SUBSTRINGS)

    @staticmethod
    def compare(
        old_metrics: Dict[str, float],
        cv_metrics: Dict[str, Dict[str, float]],
    ) -> Dict[str, Any]:
        audit = {}
        for key in old_metrics:
            if key in cv_metrics:
                old_val = old_metrics[key]
                cv_val = cv_metrics[key]["mean"]
                diff = cv_val - old_val
                pct_change = diff / abs(old_val) * 100 if abs(old_val) > 1e-9 else 0.0
                lower_better = LeakageAudit._is_lower_better(key)
                # Test is "inflated" when it's better than CV.
                # For higher-is-better: test > CV → diff < 0 → inflated.
                # For lower-is-better:  test < CV → diff > 0 → inflated.
                inflated = (pct_change < -1.0) if not lower_better else (pct_change > 1.0)
                audit[key] = {
                    "old": old_val,
                    "cv_mean": cv_val,
                    "cv_std": cv_metrics[key]["std"],
                    "cv_folds": cv_metrics[key]["folds"],
                    "diff": diff,
                    "pct_change": pct_change,
                    "inflated": inflated,
                }
        return audit

    @staticmethod
    def report(audit: Dict[str, Any], threshold_pct: float = -1.0) -> str:
        lines = []
        lines.append("=" * 70)
        lines.append("LEAKAGE AUDIT REPORT — Old Single-Split vs Purged K-Fold CV")
        lines.append("=" * 70)
        lines.append(
            f"{'Metric':25s} {'Old':>8s} {'CV Mean':>8s} {'CV Std':>8s} {'Diff':>8s} {'Chg%':>7s} {'Inflated?':>10s}"
        )
        lines.append("-" * 70)
        n_inflated = 0
        for key, vals in sorted(audit.items()):
            inflated = bool(vals.get("inflated", False))
            if inflated:
                n_inflated += 1
            tag = "⚠️ INFLATED" if inflated else "✅ OK"
            lines.append(
                f"{key:25s} {vals['old']:>8.4f} {vals['cv_mean']:>8.4f} "
                f"{vals['cv_std']:>8.4f} {vals['diff']:>+8.4f} "
                f"{vals['pct_change']:>+6.1f}% {tag:>10s}"
            )
        lines.append("-" * 70)
        lines.append(f"Total inflated metrics: {n_inflated}/{len(audit)}")
        lines.append("=" * 70)
        return "\n".join(lines)
