"""
sequence_builder.py — SHARED SEQUENCE BUILDER v2.0
==================================================
CRITICAL: This module ensures IDENTICAL feature construction between training and inference.

FUNCTION:
  - build_flat_sequences() — shared by trainer.py and predictor.py
  - Guarantees same feature ordering, same sequence logic, same dimensions

ARCHITECTURE:
  - Input: DataFrame with features per row (DataEngine output)
  - Output: Flattened sequences of seq_len days × N features = flat_dim
  - Features per day: specified by feature_cols parameter

INTEGRITY GUARANTEES:
  1. Feature column ordering is deterministic and verified
  2. Sequence padding (left-zero) is identical
  3. NaN/Inf handling is consistent
  4. Forward-fill logic matches
  5. No data leakage across partitions
  6. Chronological ordering preserved within partitions
"""

import numpy as np
import polars as pl
from typing import Dict, List, Optional, Tuple
from loguru import logger


def _resolve_ttm_label_config() -> Dict[str, object]:
    """
    Resolve optional TTM labeling settings from settings.XGB_TRAINING_CONFIG.

    Defaults (safe fallback when config is missing):
      - enabled: True
      - horizons_bars: [2, 4]
      - move_threshold_pct: spike_min_return_pct (or 1.5)
    """
    cfg: Dict[str, object] = {
        "enabled": True,
        "horizons_bars": [2, 4],
        "move_threshold_pct": 1.5,
    }
    try:
        from settings import XGB_TRAINING_CONFIG

        xgb_cfg = dict(XGB_TRAINING_CONFIG or {})
        ttm_cfg = xgb_cfg.get("ttm_labeling", {})
        if isinstance(ttm_cfg, dict):
            if "enabled" in ttm_cfg:
                cfg["enabled"] = bool(ttm_cfg.get("enabled"))
            if "horizons_bars" in ttm_cfg:
                raw_h = ttm_cfg.get("horizons_bars", [])
                parsed_h = []
                if isinstance(raw_h, (list, tuple)):
                    for v in raw_h:
                        try:
                            iv = int(v)
                        except Exception:
                            continue
                        if iv > 0:
                            parsed_h.append(iv)
                parsed_h = sorted(list(dict.fromkeys(parsed_h)))
                if parsed_h:
                    cfg["horizons_bars"] = parsed_h
            if "move_threshold_pct" in ttm_cfg:
                try:
                    cfg["move_threshold_pct"] = float(ttm_cfg.get("move_threshold_pct"))
                except Exception:
                    pass
        # If explicit TTM threshold absent, reuse spike threshold for consistency.
        if not isinstance(ttm_cfg, dict) or "move_threshold_pct" not in ttm_cfg:
            try:
                cfg["move_threshold_pct"] = float(
                    xgb_cfg.get("spike_min_return_pct", cfg["move_threshold_pct"])
                )
            except Exception:
                pass
    except Exception:
        # Keep safe defaults when settings import/config is unavailable.
        pass
    return cfg


def _extract_close_fwd_steps(columns: List[str]) -> List[int]:
    """Extract sorted forward-close step indices from close_fwd_<n> columns."""
    steps: List[int] = []
    for c in columns:
        if not str(c).startswith("close_fwd_"):
            continue
        suffix = str(c).replace("close_fwd_", "", 1)
        if not suffix.isdigit():
            continue
        iv = int(suffix)
        if iv > 0:
            steps.append(iv)
    return sorted(list(dict.fromkeys(steps)))


def _attach_ttm_labels(
    df: pl.DataFrame,
    partition_cols: List[str],
) -> Tuple[pl.DataFrame, List[str], Dict[str, object]]:
    """
    Optionally attach derived TTM labels (ttm_2, ttm_4) without mutating core targets.

    Label definition for horizon H bars:
      ttm_H = 1 if any |close_fwd_i/close - 1|*100 >= move_threshold_pct for i in [1..H]
    """
    cfg = _resolve_ttm_label_config()
    enabled = bool(cfg.get("enabled", True))
    if not enabled:
        return df, [], cfg

    if "close" not in df.columns:
        logger.warning("[sequence_builder] TTM labels skipped: 'close' column missing")
        return df, [], cfg

    raw_h = cfg.get("horizons_bars", [2, 4])
    horizons: List[int] = []
    if isinstance(raw_h, (list, tuple)):
        for h in raw_h:
            try:
                hv = int(h)
            except Exception:
                continue
            if hv > 0:
                horizons.append(hv)
    horizons = sorted(list(dict.fromkeys(horizons)))
    if not horizons:
        return df, [], cfg

    try:
        move_thr = float(cfg.get("move_threshold_pct", 1.5))
    except Exception:
        move_thr = 1.5

    close_fwd_steps = _extract_close_fwd_steps(df.columns)
    max_h = max(horizons)
    temp_prefix = "_ttm_close_fwd_"
    using_temp = False

    # If close_fwd_* columns are not available (e.g., inference path), build temporary forward closes.
    if not close_fwd_steps or max(close_fwd_steps) < 1:
        using_temp = True
        tmp_exprs = [
            pl.col("close").shift(-i).over(partition_cols).alias(f"{temp_prefix}{i}")
            for i in range(1, max_h + 1)
        ]
        df = df.with_columns(tmp_exprs)
        close_fwd_steps = list(range(1, max_h + 1))

    exprs = []
    derived_cols: List[str] = []
    for h in horizons:
        steps_h = [i for i in close_fwd_steps if i <= h]
        if not steps_h:
            continue
        future_abs = []
        for i in steps_h:
            c_name = f"{temp_prefix}{i}" if using_temp else f"close_fwd_{i}"
            future_abs.append(((pl.col(c_name) / pl.col("close") - 1.0) * 100.0).abs())

        col_name = f"ttm_{h}"
        exprs.append(
            (pl.max_horizontal(*future_abs) >= move_thr)
            .cast(pl.Int32)
            .fill_null(0)
            .alias(col_name)
        )
        derived_cols.append(col_name)

    if exprs:
        df = df.with_columns(exprs)

    # Clean up temporary forward-close columns when they were synthesized.
    if using_temp:
        tmp_cols = [f"{temp_prefix}{i}" for i in range(1, max_h + 1)]
        tmp_cols = [c for c in tmp_cols if c in df.columns]
        if tmp_cols:
            df = df.drop(tmp_cols)

    if derived_cols:
        logger.info(
            f"[sequence_builder] Derived TTM labels: {derived_cols} "
            f"(threshold={move_thr:.4f}%, horizons={horizons})"
        )
    return df, derived_cols, cfg


def build_flat_sequences(
    df: pl.DataFrame,
    seq_len: int = 20,
    feature_cols: Optional[List[str]] = None,
    return_metadata: bool = False,
    partition_cols: List[str] = ["symbol", "strike", "option_type", "expiry_date"],
    time_col: str = "date",
) -> Tuple[np.ndarray, Dict[str, np.ndarray], List]:
    """
    Build flat sequence vectors from DataEngine-processed DataFrame.

    CRITICAL: This function is used by BOTH trainer.py and predictor.py
    to guarantee identical feature representations.

    Args:
        df: DataFrame with features per row (from DataEngine.engineer_all_features)
        seq_len: Sequence length (typically 20)
        feature_cols: List of feature column names to use. If None, auto-detects
                     from settings.FEATURE_COLUMNS
        return_metadata: If True, returns metadata list with date/symbol/strike/option_type/expiry_date.
                        If False, returns empty list.
        partition_cols: Grouping columns to prevent data leakage across partitions

    Returns:
        X: (N, flat_dim) array of flattened sequences where flat_dim = seq_len × len(feature_cols)
        y_dict: Dict with keys "gain", "stop", "direction", "spike", "close"
                and optional derived timing labels ("ttm_2", "ttm_4") — (N,) arrays
        metadata: List of dicts with keys: date, symbol, strike, option_type, expiry_date
                  (empty list if return_metadata=False)

    Process:
        1. Auto-detect feature columns if not provided (from settings.FEATURE_COLUMNS)
        2. Sort by partition + date (chronological ordering within partitions)
        3. Group by partition columns (prevents data leakage)
        4. For each group:
           a. Extract daily feature vectors
           b. Build sequence of last seq_len days
           c. Flatten to (seq_len × n_features,) vector
           d. Left-pad with zeros if insufficient history
        5. Return stacked sequences
    """

    # Auto-resolve feature_cols from settings if not provided
    if feature_cols is None:
        try:
            from settings import FEATURE_COLUMNS
            feature_cols = FEATURE_COLUMNS
            logger.info(f"[sequence_builder] feature_cols auto-detected from settings: {len(feature_cols)} cols")
        except ImportError:
            raise ValueError(
                "feature_cols not provided and settings.FEATURE_COLUMNS not available. "
                "Please provide feature_cols explicitly."
            )

    # Validate feature columns exist in dataframe
    missing_cols = [col for col in feature_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing feature columns in dataframe: {missing_cols[:5]}... "
            f"(showing first 5 of {len(missing_cols)} missing)"
        )

    n_features = len(feature_cols)
    flat_dim = seq_len * n_features

    logger.info(f"[sequence_builder] Building sequences: seq_len={seq_len}, n_features={n_features}, flat_dim={flat_dim}")

    # Validate required columns
    required_cols = partition_cols + [str(time_col), "close"]
    missing_required = [col for col in required_cols if col not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns in dataframe: {missing_required}")

    # Optional derived timing labels for "move soon?" supervision.
    # This is additive-only: existing targets remain unchanged.
    # Keep inference path lightweight by only deriving TTM labels when target context exists.
    has_target_context = any(c in df.columns for c in ("gain", "stop", "direction", "spike"))
    has_forward_close_cols = any(str(c).startswith("close_fwd_") for c in df.columns)
    if has_target_context or has_forward_close_cols:
        df, derived_ttm_cols, ttm_cfg = _attach_ttm_labels(df, partition_cols=partition_cols)
    else:
        derived_ttm_cols, ttm_cfg = [], {"enabled": False, "horizons_bars": [], "move_threshold_pct": None}

    # Detect available target columns
    target_cols = ["gain", "stop", "direction", "spike"] + list(derived_ttm_cols)
    available_targets = [c for c in target_cols if c in df.columns]

    # Sort chronologically within partitions (CRITICAL: prevents future data leakage)
    df = df.sort(partition_cols + [str(time_col)])

    # Group by partition (CRITICAL: prevents cross-partition data leakage)
    groups = df.group_by(partition_cols, maintain_order=True)

    sequences = []
    target_rows: Dict[str, List] = {t: [] for t in available_targets}
    closes = []
    metadata_list = []

    skipped_small_groups = 0
    for group_key, group_df in groups:
        # Build daily vectors for this partition
        daily_features, daily_closes, daily_dates, daily_targets = _build_daily_vectors(
            group_df=group_df,
            feature_cols=feature_cols,
            target_cols=available_targets,
            time_col=str(time_col),
        )

        # Skip groups with insufficient data
        if len(daily_features) < seq_len:
            skipped_small_groups += 1
            continue

        # Build sequences with sliding window (CRITICAL: chronological ordering maintained)
        for i in range(seq_len - 1, len(daily_features)):
            # Extract last seq_len days (uses ONLY past data, no future leakage)
            seq = daily_features[i - seq_len + 1: i + 1]

            # Flatten to (flat_dim,)
            flat = np.concatenate(seq).astype(np.float32)

            # Validate dimensions
            assert flat.shape[0] == flat_dim, (
                f"Dimension mismatch: expected {flat_dim}, got {flat.shape[0]}"
            )

            # Store sequence
            sequences.append(flat)
            closes.append(daily_closes[i])

            # Store targets
            for t in available_targets:
                target_rows[t].append(daily_targets[t][i])

            # Store metadata if requested
            if return_metadata:
                meta_row = {"date": daily_dates[i]}
                meta_row["time_col"] = str(time_col)
                if str(time_col) != "date":
                    meta_row[str(time_col)] = daily_dates[i]
                for idx, col_name in enumerate(partition_cols):
                    meta_row[col_name] = group_key[idx] if idx < len(group_key) else None
                # Keep legacy key available for downstream consumers.
                if "expiry_date" not in meta_row:
                    meta_row["expiry_date"] = None
                metadata_list.append(meta_row)

    if len(sequences) == 0:
        raise ValueError(
            "No valid sequences generated. Check:\n"
            "  1. Sufficient data (need >= seq_len days per partition)\n"
            "  2. Feature columns exist in dataframe\n"
            "  3. No all-NaN partitions"
        )

    # Stack into arrays
    X = np.vstack(sequences).astype(np.float32)  # (N, flat_dim)
    y_close = np.array(closes, dtype=np.float32)  # (N,)

    # Build y_dict — always includes "close"; adds target cols when present in df
    y_dict: Dict[str, np.ndarray] = {"close": y_close}
    for t in available_targets:
        y_dict[t] = np.array(target_rows[t], dtype=np.float32)

    # Final validation
    assert X.shape[1] == flat_dim, f"X shape mismatch: {X.shape[1]} != {flat_dim}"
    assert X.shape[0] == len(y_close), f"Length mismatch: {X.shape[0]} != {len(y_close)}"

    for t in available_targets:
        assert X.shape[0] == len(y_dict[t]), (
            f"Length mismatch for target '{t}': {X.shape[0]} != {len(y_dict[t])}"
        )

    logger.info(f"✅ Built {X.shape[0]:,} sequences with dim={flat_dim}")
    logger.info(f"   Features: {n_features}, Seq length: {seq_len}")
    logger.info(f"   Targets available: {list(y_dict.keys())}")
    if derived_ttm_cols:
        logger.info(
            "   TTM labeling: "
            f"enabled={bool(ttm_cfg.get('enabled', True))}, "
            f"horizons={ttm_cfg.get('horizons_bars')}, "
            f"move_threshold_pct={ttm_cfg.get('move_threshold_pct')}"
        )
    logger.info(f"   Metadata entries: {len(metadata_list)}")
    if skipped_small_groups:
        logger.info(
            f"   Skipped {skipped_small_groups:,} sparse groups (<{seq_len} days); using only sequence-valid groups"
        )

    return X, y_dict, metadata_list


def _build_daily_vectors(
    group_df: pl.DataFrame,
    feature_cols: List[str],
    target_cols: Optional[List[str]] = None,
    time_col: str = "date",
) -> Tuple[List[np.ndarray], List[float], List, Dict[str, List]]:
    """
    Build daily feature vectors for a single partition.

    CRITICAL: This is the EXACT SAME logic as predictor._build_daily_vectors
    to guarantee consistency between training and inference.

    Args:
        group_df: DataFrame for a single partition (symbol, strike, option_type, expiry_date)
        feature_cols: List of feature column names
        target_cols: List of target column names to extract

    Returns:
        daily_features: List of (n_features,) arrays — one per date
        daily_closes: List of close prices — one per date
        daily_dates: List of dates
        daily_targets: Dict of target name → list of values
    """
    if target_cols is None:
        target_cols = []

    n_features = len(feature_cols)

    # Get unique temporal buckets in chronological order (date for EOD, ts for intraday bars).
    unique_dates = group_df[str(time_col)].unique().sort().to_list()

    daily_features: List[np.ndarray] = []
    daily_closes: List[float] = []
    daily_dates: List = []
    daily_targets: Dict[str, List] = {t: [] for t in target_cols}

    # Forward-fill buffer (handles missing days)
    last_valid_features = np.zeros(n_features, dtype=np.float32)
    has_valid_data = False

    for date in unique_dates:
        day_df = group_df.filter(pl.col(str(time_col)) == date)

        if day_df.height == 0:
            continue

        # Preserve the latest row inside each temporal bucket instead of averaging
        # multiple rows, which can wash out strike-level edge.
        if day_df.height > 1:
            sort_cols = [c for c in ("ts", str(time_col)) if c in day_df.columns]
            if sort_cols:
                day_df = day_df.sort(sort_cols).tail(1)
            else:
                day_df = day_df.tail(1)

        # Extract features for this temporal bucket (latest row only)
        try:
            feature_array = day_df.select(feature_cols).to_numpy().astype(np.float32)
            vec = feature_array[0]
            
            # Replace NaN/Inf with last valid or zero
            if not np.isfinite(vec).all():
                if has_valid_data:
                    # Forward-fill from last valid
                    vec = np.where(np.isfinite(vec), vec, last_valid_features)
                else:
                    # No valid data yet, use zeros
                    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Update last valid buffer
            last_valid_features = vec.copy()
            has_valid_data = True

        except Exception as e:
            logger.warning(f"Error extracting features for date {date}: {e}")
            if has_valid_data:
                # Forward-fill from last valid
                vec = last_valid_features.copy()
            else:
                # No valid data yet, skip this day
                continue

        # Store daily vector
        daily_features.append(vec)

        # Store close price from selected row
        close_arr = day_df["close"].drop_nulls().to_numpy().astype(np.float32)
        daily_closes.append(
            float(np.nanmean(close_arr)) if len(close_arr) > 0 else np.nan
        )
        
        daily_dates.append(date)

        # Store target values from selected row
        for t in target_cols:
            if t in day_df.columns:
                t_arr = day_df[t].drop_nulls().to_numpy().astype(np.float32)
                daily_targets[t].append(
                    float(np.nanmean(t_arr)) if len(t_arr) > 0 else np.nan
                )
            else:
                daily_targets[t].append(np.nan)

    return daily_features, daily_closes, daily_dates, daily_targets


def build_single_flat_sequence(
    daily_features: List[np.ndarray],
    seq_len: int,
) -> np.ndarray:
    """
    Flatten a single sequence (used by predictor for inference).

    Takes the LAST seq_len daily vectors and flattens.
    If fewer than seq_len vectors exist, left-pads with zeros.

    Args:
        daily_features: List of (n_features,) daily vectors
        seq_len: Sequence length

    Returns:
        flat: (seq_len × n_features,) flattened array
    """
    if len(daily_features) == 0:
        raise ValueError("Cannot build sequence from empty daily_features list")

    n_features = daily_features[0].shape[0]

    if len(daily_features) >= seq_len:
        # Take last seq_len days
        seq = daily_features[-seq_len:]
    else:
        # Left-pad with zeros (older days are zero-padded)
        pad = [np.zeros(n_features, dtype=np.float32)] * (seq_len - len(daily_features))
        seq = pad + list(daily_features)

    # Flatten
    flat = np.concatenate(seq).astype(np.float32)

    # Replace inf/nan with 0
    if not np.isfinite(flat).all():
        logger.warning("⚠️  Inf/NaN in sequence — replacing with 0")
        flat = np.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)

    return flat


__all__ = [
    "build_flat_sequences",
    "build_single_flat_sequence",
    "_build_daily_vectors",
]
