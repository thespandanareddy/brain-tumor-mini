"""Phase 5 tests: segmentation architectures, HD95, empty-mask Dice, and tumor quantification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import AttentionUNet, EncoderUNet, LightUNet
from quantify import quantify_tumor_mask
from train_unet import compute_binary_dice_iou, compute_hd95


def test_hd95_identical_and_shifted_masks() -> None:
    m = np.zeros((128, 128), dtype=np.uint8)
    m[40:60, 40:60] = 1
    assert compute_hd95(m, m) == 0.0

    empty = np.zeros((128, 128), dtype=np.uint8)
    assert compute_hd95(empty, empty) == 0.0

    shifted = np.zeros((128, 128), dtype=np.uint8)
    shifted[40:60, 45:65] = 1
    hd = compute_hd95(m, shifted)
    assert hd is not None and 4.0 <= hd <= 6.0


def test_dice_empty_vs_empty_handled() -> None:
    empty = np.zeros((128, 128), dtype=np.uint8)
    d, iou = compute_binary_dice_iou(empty, empty)
    assert d == 1.0 and iou == 1.0

    one = np.zeros((128, 128), dtype=np.uint8)
    one[10:20, 10:20] = 1
    d2, iou2 = compute_binary_dice_iou(empty, one)
    assert d2 == 0.0 and iou2 == 0.0


def test_quantify_known_10x10_square_and_empty() -> None:
    empty = np.zeros((128, 128), dtype=np.uint8)
    assert quantify_tumor_mask(empty) is None

    sq = np.zeros((128, 128), dtype=np.uint8)
    sq[10:20, 20:30] = 1  # 10 x 10 = 100 pixels in upper-left
    q = quantify_tumor_mask(sq)
    assert q is not None
    assert q["area_px"] == 100
    assert np.isclose(q["area_mm2_approx"], 100.0 * (1.96 ** 2), atol=0.2)
    assert q["is_approximate"] is True
    assert "README 2024.txt" in q["spacing_source"]
    assert q["centroid_px"] == {"x": 24.5, "y": 14.5}
    assert q["bbox_px"] == {"x_min": 20, "y_min": 10, "x_max": 29, "y_max": 19, "width": 10, "height": 10}
    assert q["coarse_location"] == "upper-left"


def test_all_segmentation_variants_output_shape() -> None:
    x = torch.randn(2, 1, 128, 128)
    for model in (
        LightUNet(in_channels=1, out_channels=1, base_channels=12),
        AttentionUNet(in_channels=1, out_channels=1, base_channels=12),
        EncoderUNet(out_channels=1, pretrained=False, freeze_until_block=10),
    ):
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert tuple(out.shape) == (2, 1, 128, 128)
