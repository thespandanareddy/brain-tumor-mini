"""Phase 2: Statistical rigor utilities (patient-clustered bootstrap CIs and exact McNemar test)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute a percentile confidence interval via patient-clustered bootstrap resampling.

    - Patient-level inputs (1 observation per unique group): resamples patients with replacement.
    - Slice-level inputs (multiple observations per group): resamples patients with replacement,
      then resamples slices with replacement within each sampled patient.

    Args:
        metric_fn: Callable taking (y_true, y_pred) and returning a scalar float.
        y_true: 1-D array of ground-truth targets.
        y_pred: 1-D array of predicted targets.
        groups: 1-D array of patient IDs aligned with y_true and y_pred.
        n_boot: Number of bootstrap replicates.
        seed: Random seed for reproducible resampling.
        alpha: Significance level (0.05 for 95% CI).

    Returns:
        Dict containing point estimate, lower bound, upper bound, and metadata.
    """
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    grp = np.asarray([str(g) for g in groups])

    if not (len(yt) == len(yp) == len(grp)):
        raise ValueError("y_true, y_pred, and groups must have identical lengths.")
    if len(yt) == 0:
        raise ValueError("Cannot compute bootstrap CI on empty inputs.")

    point = float(metric_fn(yt, yp))

    group_to_indices: dict[str, np.ndarray] = {}
    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(grp):
        buckets[g].append(idx)
    unique_groups = sorted(buckets.keys())
    for g in unique_groups:
        group_to_indices[g] = np.asarray(buckets[g], dtype=np.int64)

    n_groups = len(unique_groups)
    group_arrays = [group_to_indices[g] for g in unique_groups]
    is_patient_level = all(len(arr) == 1 for arr in group_arrays)

    rng = np.random.default_rng(int(seed))
    boot_scores = np.empty(int(n_boot), dtype=np.float64)

    if is_patient_level:
        flat_indices = np.array([arr[0] for arr in group_arrays], dtype=np.int64)
        for b in range(int(n_boot)):
            sampled_g = rng.integers(0, n_groups, size=n_groups)
            sel = flat_indices[sampled_g]
            boot_scores[b] = float(metric_fn(yt[sel], yp[sel]))
    else:
        for b in range(int(n_boot)):
            sampled_g = rng.integers(0, n_groups, size=n_groups)
            parts = []
            for gi in sampled_g:
                g_idx = group_arrays[gi]
                k = len(g_idx)
                if k == 1:
                    parts.append(g_idx)
                else:
                    parts.append(g_idx[rng.integers(0, k, size=k)])
            sel = np.concatenate(parts, axis=0)
            boot_scores[b] = float(metric_fn(yt[sel], yp[sel]))

    lower = float(np.quantile(boot_scores, alpha / 2.0))
    upper = float(np.quantile(boot_scores, 1.0 - alpha / 2.0))
    return {
        "point": round(point, 4),
        "lower": round(lower, 4),
        "upper": round(upper, 4),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "n_groups": int(n_groups),
        "n_samples": int(len(yt)),
        "resampling_level": "patient" if is_patient_level else "patient_then_slice",
    }


def bootstrap_patient_statistic(
    stat_fn: Callable[[np.ndarray], float | None],
    groups: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Generic patient-clustered bootstrap CI for any statistic computed over sample indices.

    stat_fn receives an integer index array into the original samples and returns a float
    (or None if undefined for a degenerate replicate, which is skipped).
    """
    grp = np.asarray([str(g) for g in groups])
    if len(grp) == 0:
        raise ValueError("Cannot bootstrap empty group array.")

    all_idx = np.arange(len(grp), dtype=np.int64)
    point = stat_fn(all_idx)

    buckets: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(grp):
        buckets[g].append(idx)
    unique_groups = sorted(buckets.keys())
    group_arrays = [np.asarray(buckets[g], dtype=np.int64) for g in unique_groups]
    n_groups = len(group_arrays)

    rng = np.random.default_rng(int(seed))
    vals: list[float] = []
    for _ in range(int(n_boot)):
        sampled_g = rng.integers(0, n_groups, size=n_groups)
        parts = []
        for gi in sampled_g:
            g_idx = group_arrays[gi]
            k = len(g_idx)
            parts.append(g_idx if k == 1 else g_idx[rng.integers(0, k, size=k)])
        sel = np.concatenate(parts, axis=0)
        v = stat_fn(sel)
        if v is not None and np.isfinite(v):
            vals.append(float(v))

    if point is None or not vals:
        return {
            "point": None if point is None else round(float(point), 4),
            "lower": None,
            "upper": None,
            "valid_replicates": len(vals),
            "n_boot": int(n_boot),
            "alpha": float(alpha),
            "n_groups": int(n_groups),
        }

    arr = np.asarray(vals, dtype=np.float64)
    return {
        "point": round(float(point), 4),
        "lower": round(float(np.quantile(arr, alpha / 2.0)), 4),
        "upper": round(float(np.quantile(arr, 1.0 - alpha / 2.0)), 4),
        "valid_replicates": len(vals),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "n_groups": int(n_groups),
    }


def mcnemar_test(
    correct_a: np.ndarray | list[bool],
    correct_b: np.ndarray | list[bool],
) -> dict[str, Any]:
    """Compute exact two-sided McNemar test comparing two paired classifiers.

    Args:
        correct_a: Boolean array indicating whether model A was correct on each item.
        correct_b: Boolean array indicating whether model B was correct on each item.

    Returns:
        Dict with 2x2 contingency table [[both_ok, a_only], [b_only, both_wrong]],
        continuity-corrected chi-square statistic, and exact binomial p-value.
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("correct_a and correct_b must be 1-D arrays of equal length.")

    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n00 = int(np.sum(~a & ~b))
    discordant = n10 + n01

    if discordant == 0:
        stat = 0.0
        p_val = 1.0
    else:
        diff = abs(n10 - n01)
        stat = float((max(0.0, diff - 1.0) ** 2) / discordant)
        p_val = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)

    return {
        "n_samples": int(len(a)),
        "table": [[n11, n10], [n01, n00]],
        "table_labels": {
            "rows": ["model_a_correct", "model_a_wrong"],
            "cols": ["model_b_correct", "model_b_wrong"],
        },
        "both_correct": n11,
        "a_only_correct": n10,
        "b_only_correct": n01,
        "both_wrong": n00,
        "discordant": discordant,
        "statistic": round(stat, 4),
        "p_value": round(p_val, 6),
        "method": "exact_binomial",
    }
