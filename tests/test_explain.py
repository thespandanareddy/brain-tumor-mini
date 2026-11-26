"""Phase 4 tests: CAM registry shapes/ranges, energy-in-mask, pointing game, and faithfulness sanity."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explain import (
    CAM_REGISTRY,
    compute_deletion_insertion_curves,
    compute_energy_in_mask,
    compute_pointing_game,
    create_cam,
)
from models import CustomCNN


def test_all_cam_methods_range_and_shape() -> None:
    model = CustomCNN(num_classes=3, in_channels=1).eval()
    x = torch.randn(1, 1, 128, 128)
    for method in ("gradcam", "gradcam_pp", "eigencam", "hirescam"):
        assert method in CAM_REGISTRY
        cam = create_cam(method, model)
        try:
            hm, pred_cls, probs = cam.generate(x, out_size=(128, 128))
            assert hm.shape == (128, 128)
            assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
            assert pred_cls in (0, 1, 2)
            assert np.isclose(float(probs.sum()), 1.0, atol=1e-4)
        finally:
            cam.remove_hooks()


def test_energy_in_mask_and_pointing_game() -> None:
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[40:60, 50:70] = 1

    inside_cam = np.zeros((128, 128), dtype=np.float32)
    inside_cam[45:55, 55:65] = 1.0
    assert compute_energy_in_mask(inside_cam, mask) > 0.999
    assert compute_pointing_game(inside_cam, mask) == 1.0

    outside_cam = np.zeros((128, 128), dtype=np.float32)
    outside_cam[0:10, 0:10] = 1.0
    assert compute_energy_in_mask(outside_cam, mask) == 0.0
    assert compute_pointing_game(outside_cam, mask) == 0.0


def test_deletion_auc_perfect_map_beats_random_on_toy_model() -> None:
    """On a toy model that classifies strictly from a bright patch in [20:44, 20:44],
    deleting the true salient patch must drop probability faster (lower Deletion AUC) than random."""

    class PatchDetector(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            patch_mean = x[:, 0, 20:44, 20:44].mean(dim=(1, 2))
            score = (patch_mean - 0.5) * 14.0
            return torch.stack([-score, score, torch.zeros_like(score)], dim=1)

    model = PatchDetector().eval()
    img = np.full((128, 128), 0.1, dtype=np.float32)
    img[20:44, 20:44] = 1.0

    perfect_map = np.zeros((128, 128), dtype=np.float32)
    perfect_map[20:44, 20:44] = 1.0
    random_map = np.random.default_rng(42).random((128, 128)).astype(np.float32)

    perf = compute_deletion_insertion_curves(model, img, perfect_map, target_class=1, in_channels=1, device=torch.device("cpu"), n_steps=10)
    rand = compute_deletion_insertion_curves(model, img, random_map, target_class=1, in_channels=1, device=torch.device("cpu"), n_steps=10)

    # Lower deletion AUC is strictly better (fast drop when removing truly causal pixels)
    assert perf["deletion_auc"] < rand["deletion_auc"]
    assert perf["faithfulness_margin"] > rand["faithfulness_margin"]
