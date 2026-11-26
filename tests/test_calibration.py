"""Phase 3 tests: calibration metrics, temperature scaling, MC-Dropout, and no-test-leakage thresholds."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibrate import (
    compute_calibration_metrics,
    compute_risk_coverage,
    enable_mc_dropout_only,
    fit_temperature_scaling,
    predict_mc_dropout,
    select_signal_threshold_on_validation,
    softmax_np,
)
from confidence import select_threshold_on_validation
from models import CustomCNN


def test_ece_perfectly_calibrated_is_near_zero() -> None:
    # 100 predictions at p=0.80 where exactly 80 are right and 20 are wrong -> ECE == 0
    probs = np.tile(np.array([[0.80, 0.15, 0.05]]), (100, 1))
    labels = np.array([0] * 80 + [1] * 20, dtype=np.int64)
    metrics = compute_calibration_metrics(probs, labels, n_bins=15)
    assert metrics["ece"] < 1e-4


def test_temperature_scaling_never_worsens_val_nll() -> None:
    rng = np.random.default_rng(7)
    # Overconfident logits (scale=5.0)
    labels = rng.integers(0, 3, size=300)
    logits = rng.normal(0.0, 2.0, size=(300, 3))
    logits[np.arange(300), labels] += 3.5
    fit = fit_temperature_scaling(logits, labels)
    assert fit["val_nll_after"] <= fit["val_nll_before"] + 1e-7
    assert fit["temperature"] > 0.0


def test_threshold_selection_does_not_touch_test_labels() -> None:
    # Verify by function signature that neither selector accepts test labels
    sig1 = list(inspect.signature(select_threshold_on_validation).parameters.keys())
    sig2 = list(inspect.signature(select_signal_threshold_on_validation).parameters.keys())
    assert all("test" not in p.lower() for p in sig1)
    assert all("test" not in p.lower() for p in sig2)

    rng = np.random.default_rng(11)
    val_logits = rng.normal(size=(200, 3))
    val_labels = rng.integers(0, 3, size=200)
    val_probs = softmax_np(val_logits, 1.0)
    tau_a, _ = select_threshold_on_validation(val_probs, val_labels, min_coverage=0.70, step=0.02)
    tau_b, _ = select_threshold_on_validation(val_probs, val_labels, min_coverage=0.70, step=0.02)
    assert tau_a == tau_b


def test_mc_dropout_keeps_batchnorm_eval_and_is_stochastic() -> None:
    model = CustomCNN(num_classes=3, in_channels=1, dropout=0.4)
    enable_mc_dropout_only(model)
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            assert not m.training
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            assert m.training

    x = torch.randn(3, 1, 128, 128)
    out = predict_mc_dropout(model, x, n_passes=10, seed=42)
    assert out["mean_probs"].shape == (3, 3)
    assert np.allclose(out["mean_probs"].sum(axis=1), 1.0, atol=1e-4)
    assert float(out["std_probs"].max()) > 0.0
    assert (out["mutual_information"] >= 0.0).all()

    rc = compute_risk_coverage(np.array([0.95, 0.85, 0.60, 0.40]), np.array([True, True, False, False]))
    assert 0.0 <= rc["aurc"] <= 1.0
