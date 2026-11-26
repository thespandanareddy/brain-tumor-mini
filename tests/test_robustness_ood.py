"""Phase 6 tests: perturbation invariants, input quality checks, OOD gate acceptance, and no test-label leakage."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ood_gate import (
    check_image_quality,
    fit_mahalanobis_params,
    mahalanobis_scores,
    select_ood_threshold_on_validation,
)
from robustness import apply_perturbation


def test_perturbations_preserve_shape_and_range() -> None:
    rng = np.random.default_rng(42)
    img = rng.uniform(0.0, 1.0, size=(128, 128)).astype(np.float32)
    cases = [
        ("gaussian_noise", 0.10),
        ("gaussian_blur", 1.5),
        ("brightness_shift", 0.20),
        ("brightness_shift", -0.25),
        ("contrast_scale", 1.4),
        ("rotation", 15.0),
        ("jpeg_compression", 30.0),
    ]
    for kind, sev in cases:
        out = apply_perturbation(img, kind, sev, rng=np.random.default_rng(7))
        assert out.shape == (128, 128)
        assert out.dtype == np.float32
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_quality_checks_reject_constant_and_low_res() -> None:
    blank = np.full((128, 128), 120.0, dtype=np.float32)
    r_blank = check_image_quality(blank)
    assert r_blank["accepted"] is False
    assert r_blank["reason"] == "constant_image"

    tiny = np.random.default_rng(1).uniform(0, 255, size=(32, 32)).astype(np.float32)
    r_tiny = check_image_quality(tiny)
    assert r_tiny["accepted"] is False
    assert r_tiny["reason"] == "low_resolution"

    wide = np.random.default_rng(1).uniform(0, 255, size=(64, 256)).astype(np.float32)
    r_wide = check_image_quality(wide)
    assert r_wide["accepted"] is False
    assert r_wide["reason"] == "extreme_aspect_ratio"

    valid = np.random.default_rng(1).uniform(0, 255, size=(128, 128)).astype(np.float32)
    assert check_image_quality(valid)["accepted"] is True


def test_mahalanobis_gate_fits_train_selects_on_val_without_test_labels() -> None:
    # Verify threshold selector never takes labels or test data
    sig = list(inspect.signature(select_ood_threshold_on_validation).parameters.keys())
    assert all("label" not in p.lower() and "test" not in p.lower() for p in sig)

    rng = np.random.default_rng(123)
    tr_z = np.vstack([
        rng.normal(loc=0.0, scale=1.0, size=(80, 16)),
        rng.normal(loc=4.0, scale=1.0, size=(80, 16)),
        rng.normal(loc=-4.0, scale=1.0, size=(80, 16)),
    ])
    tr_y = np.array([0] * 80 + [1] * 80 + [2] * 80, dtype=np.int64)
    val_z = rng.normal(loc=0.0, scale=1.0, size=(100, 16))
    ood_z = rng.normal(loc=25.0, scale=1.0, size=(50, 16))

    params = fit_mahalanobis_params(tr_z, tr_y, num_classes=3, shrinkage=0.10)
    val_s = mahalanobis_scores(val_z, params["class_means"], params["precision"])
    ood_s = mahalanobis_scores(ood_z, params["class_means"], params["precision"])

    thresh = select_ood_threshold_on_validation(val_s, max_val_rejection_rate=0.05)
    assert float((val_s <= thresh).mean()) >= 0.94
    assert float((ood_s > thresh).mean()) == 1.0
