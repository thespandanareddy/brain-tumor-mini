"""Phase 2 tests: patient-clustered bootstrap CIs, exact McNemar test, and CV fold disjointness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cross_validate import is_patient_disjoint_folds, load_cv_folds
from data_prep import build_or_load_dataset, load_config
from stats_utils import bootstrap_ci, mcnemar_test


def test_bootstrap_ci_perfect_classifier_is_one() -> None:
    y = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0])
    groups = np.array([f"P{i}" for i in range(len(y))])
    res = bootstrap_ci(accuracy_score, y, y, groups=groups, n_boot=500, seed=42)
    assert res["point"] == 1.0
    assert res["lower"] == 1.0
    assert res["upper"] == 1.0


def test_bootstrap_ci_contains_point_estimate() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 0, 1, 0, 2, 2, 0, 1, 1, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    groups = np.array([f"P{i // 2}" for i in range(len(y_true))])
    res = bootstrap_ci(accuracy_score, y_true, y_pred, groups=groups, n_boot=1000, seed=42)
    assert res["lower"] <= res["point"] <= res["upper"]
    assert res["n_groups"] == 9
    assert res["resampling_level"] == "patient_then_slice"


def test_bootstrap_resampling_is_patient_clustered() -> None:
    """Patient-clustered bootstrap has noticeably wider CI than slice-level when errors cluster by patient."""
    # 10 patients x 10 slices each: 8 patients 100% right, 2 patients 100% wrong (acc=0.80)
    y_true = np.zeros(100, dtype=np.int64)
    y_pred = np.zeros(100, dtype=np.int64)
    y_pred[80:] = 1
    patient_groups = np.repeat([f"P{i}" for i in range(10)], 10)
    independent_groups = np.array([f"S{i}" for i in range(100)])

    ci_clustered = bootstrap_ci(accuracy_score, y_true, y_pred, groups=patient_groups, n_boot=1000, seed=7)
    ci_indep = bootstrap_ci(accuracy_score, y_true, y_pred, groups=independent_groups, n_boot=1000, seed=7)

    width_clustered = ci_clustered["upper"] - ci_clustered["lower"]
    width_indep = ci_indep["upper"] - ci_indep["lower"]
    assert width_clustered > width_indep * 1.8


def test_mcnemar_identical_and_asymmetric() -> None:
    same = np.array([True, False, True, True, False, True])
    res_same = mcnemar_test(same, same)
    assert res_same["p_value"] == 1.0
    assert res_same["discordant"] == 0
    assert res_same["statistic"] == 0.0

    # 12 items where A is right and B is wrong, 0 vice versa -> exact p = 2 * 0.5^12 = 0.000488
    a = np.array([True] * 15)
    b = np.array([True] * 3 + [False] * 12)
    res_diff = mcnemar_test(a, b)
    assert res_diff["a_only_correct"] == 12
    assert res_diff["b_only_correct"] == 0
    assert res_diff["p_value"] < 0.001


def test_cv_folds_are_patient_disjoint() -> None:
    cfg = load_config()
    ds = build_or_load_dataset(cfg)
    fold_ids, source, _ = load_cv_folds(ds, cfg)
    assert len(fold_ids) == len(ds["pids"])
    assert is_patient_disjoint_folds(ds["pids"], fold_ids)
    assert len(np.unique(fold_ids)) == 5
    assert isinstance(source, str) and len(source) > 0
