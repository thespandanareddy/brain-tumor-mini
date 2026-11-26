"""Stage 5: Explainable AI using Grad-CAM and Tumor Mask Overlap Analysis.

Generates visual explanations for the selected best classification model and
quantitatively compares Grad-CAM attention against ground-truth tumor masks on
unseen test slices.

IMPORTANT NOTE: Grad-CAM visualizes approximate regions influencing the classifier's
decision. It is NOT a clinically verified tumor boundary or segmentation mask.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data_prep import (
    build_or_load_dataset,
    configure_cpu,
    load_config,
    prepare_classifier_tensor,
    resolve_path,
    save_or_load_splits,
)
from evaluate import load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


class GradCAM:
    """Pure-PyTorch Grad-CAM implementation for CustomCNN and MobileNetV2Classifier."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[Any] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inputs: Any, output: torch.Tensor) -> None:
            self._activations = output.detach()

        def backward_hook(_module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
        out_size: tuple[int, int] = (128, 128),
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Compute Grad-CAM heatmap in [0, 1], predicted class index, and softmax probabilities.

        Args:
            input_tensor: Tensor of shape (1, C, H, W).
            target_class: Class index to explain; defaults to model's predicted class.
            out_size: Spatial size (H, W) to upsample heatmap to.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Temporarily ensure target layer gradients flow even if earlier backbone layers are frozen
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

        pred_class = int(logits.argmax(dim=1).item())
        cls_idx = pred_class if target_class is None else int(target_class)

        score = logits[0, cls_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks failed to capture activations/gradients.")

        # Global average pooling of gradients over spatial dimensions (H, W)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy().astype(np.float32)

        mx = float(cam_np.max())
        mn = float(cam_np.min())
        if mx - mn > 1e-8:
            cam_np = (cam_np - mn) / (mx - mn)
        else:
            cam_np = np.zeros(out_size, dtype=np.float32)

        return cam_np, pred_class, probs


def render_heatmap_rgb(heatmap_01: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
    """Convert normalized [0, 1] heatmap to uint8 RGB image (H, W, 3)."""
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(heatmap_01, 0.0, 1.0))
    return np.clip(np.round(rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)


def render_heatmap_rgba(heatmap_01: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
    """Convert normalized [0, 1] heatmap to uint8 RGBA image with intensity-modulated alpha."""
    cmap = matplotlib.colormaps[cmap_name]
    hm = np.clip(heatmap_01, 0.0, 1.0)
    rgba = cmap(hm)
    # Suppress near-zero background activation so MRI anatomy remains crisp
    alpha = np.where(hm < 0.12, 0.0, np.clip(hm * 0.95, 0.0, 0.95))
    rgba[:, :, 3] = alpha
    return np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)


def render_gradcam_overlay(
    img_01: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
    cmap_name: str = "jet",
) -> np.ndarray:
    """Blend grayscale [0, 1] MRI with colored Grad-CAM heatmap into uint8 RGB."""
    base_rgb = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    heat_rgb = render_heatmap_rgb(heatmap_01, cmap_name=cmap_name).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * base_rgb + alpha * heat_rgb
    return np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)


def compute_mask_overlap_metrics(
    heatmap_01: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute IoU between thresholded Grad-CAM and GT tumor mask, plus % intensity inside mask."""
    hm_bin = (heatmap_01 >= threshold).astype(np.uint8)
    gt_bin = (gt_mask > 0).astype(np.uint8)

    intersection = int(np.logical_and(hm_bin == 1, gt_bin == 1).sum())
    union = int(np.logical_or(hm_bin == 1, gt_bin == 1).sum())
    iou = float(intersection / union) if union > 0 else 0.0

    total_intensity = float(heatmap_01.sum())
    inside_intensity = float((heatmap_01 * gt_bin).sum())
    intensity_inside_pct = (100.0 * inside_intensity / total_intensity) if total_intensity > 1e-8 else 0.0

    return {
        "iou": iou,
        "intensity_inside_tumor_pct": intensity_inside_pct,
    }


def save_class_gradcam_figure(
    samples: list[dict[str, Any]],
    class_name: str,
    out_path: Path,
) -> None:
    if not samples:
        return
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3.0 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, s in enumerate(samples):
        axes[row, 0].imshow(s["img_01"], cmap="gray")
        axes[row, 0].set_title(
            f"Original MRI\nPID {s['pid']} | True: {s['true_cls']}", fontsize=8.5
        )
        axes[row, 0].axis("off")

        axes[row, 1].imshow(s["heatmap_01"], cmap="jet", vmin=0.0, vmax=1.0)
        axes[row, 1].set_title("Grad-CAM Heatmap", fontsize=8.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(s["overlay_rgb"])
        axes[row, 2].set_title(
            f"Overlay | Pred: {s['pred_cls']} ({s['conf']*100:.1f}%)", fontsize=8.5
        )
        axes[row, 2].axis("off")

        axes[row, 3].imshow(s["img_01"], cmap="gray")
        axes[row, 3].contour(s["gt_mask"], levels=[0.5], colors=["#00E676"], linewidths=1.3)
        axes[row, 3].contour(
            (s["heatmap_01"] >= s["threshold"]).astype(np.uint8),
            levels=[0.5],
            colors=["#FF5252"],
            linewidths=1.2,
        )
        axes[row, 3].set_title(
            f"GT (green) vs CAM≥{s['threshold']} (red)\nIoU={s['iou']:.3f} | In={s['in_pct']:.1f}%",
            fontsize=8.5,
        )
        axes[row, 3].axis("off")

    fig.suptitle(
        f"Grad-CAM Explanations — {class_name.capitalize()} (Unseen Test Patients)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])

    best_ckpt_path = models_dir / "best_classifier.pt"
    if not best_ckpt_path.exists():
        raise FileNotFoundError(
            f"Best classifier not found at {best_ckpt_path}. Run train_classifier.py first."
        )

    model, ckpt = load_trained_classifier(best_ckpt_path, cfg, device)
    model_name = ckpt["model_name"]
    in_channels = int(ckpt["model_meta"]["in_channels"])
    image_size = int(cfg["dataset"]["image_size"])
    class_names = list(cfg["dataset"]["class_names"])
    cam_thresh = float(cfg["explainability"]["gradcam_threshold"])
    samples_per_class = int(cfg["explainability"]["samples_per_class"])

    print(f"Generating Grad-CAM explanations using best model: {model_name} (threshold={cam_thresh})")
    gradcam = GradCAM(model, model.get_gradcam_target_layer())

    test_indices = np.asarray(patient_splits["test_idx"], dtype=np.int64)
    ious_all: list[float] = []
    in_pcts_all: list[float] = []
    ious_by_class: dict[str, list[float]] = defaultdict(list)
    in_pcts_by_class: dict[str, list[float]] = defaultdict(list)
    vis_samples_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_vis_pids: dict[str, set[str]] = defaultdict(set)

    try:
        for idx in tqdm(test_indices, desc="Grad-CAM on unseen test slices"):
            img_01 = dataset["images"][idx].astype(np.float32) / 255.0
            gt_mask = dataset["masks"][idx]
            has_mask = bool(dataset["has_mask"][idx])
            true_label = int(dataset["labels"][idx])
            true_cls = class_names[true_label]
            pid = str(dataset["pids"][idx])

            inp = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
            heatmap_01, pred_class, probs = gradcam.generate(
                inp, target_class=None, out_size=(image_size, image_size)
            )

            if has_mask:
                m = compute_mask_overlap_metrics(heatmap_01, gt_mask, threshold=cam_thresh)
                ious_all.append(m["iou"])
                in_pcts_all.append(m["intensity_inside_tumor_pct"])
                ious_by_class[true_cls].append(m["iou"])
                in_pcts_by_class[true_cls].append(m["intensity_inside_tumor_pct"])

                if len(vis_samples_by_class[true_cls]) < samples_per_class and pid not in seen_vis_pids[true_cls]:
                    seen_vis_pids[true_cls].add(pid)
                    vis_samples_by_class[true_cls].append(
                        {
                            "img_01": img_01,
                            "heatmap_01": heatmap_01,
                            "overlay_rgb": render_gradcam_overlay(img_01, heatmap_01),
                            "gt_mask": gt_mask,
                            "pid": pid,
                            "true_cls": true_cls,
                            "pred_cls": class_names[pred_class],
                            "conf": float(probs[pred_class]),
                            "iou": m["iou"],
                            "in_pct": m["intensity_inside_tumor_pct"],
                            "threshold": cam_thresh,
                        }
                    )
    finally:
        gradcam.remove_hooks()

    # Save per-class Grad-CAM sample figures
    for cls_name in class_names:
        save_class_gradcam_figure(
            vis_samples_by_class[cls_name],
            class_name=cls_name,
            out_path=vis_dir / f"gradcam_{cls_name}_samples.png",
        )

    per_class_summary = {}
    for cls_name in class_names:
        c_ious = ious_by_class[cls_name]
        c_ins = in_pcts_by_class[cls_name]
        per_class_summary[cls_name] = {
            "num_slices_with_mask": len(c_ious),
            "mean_iou": round(float(np.mean(c_ious)), 4) if c_ious else 0.0,
            "median_iou": round(float(np.median(c_ious)), 4) if c_ious else 0.0,
            "mean_intensity_inside_tumor_pct": round(float(np.mean(c_ins)), 2) if c_ins else 0.0,
        }

    gradcam_metrics = {
        "model_used": model_name,
        "thresholding_method": (
            f"Min-max normalize Grad-CAM map to [0, 1] and binarize pixels with value >= {cam_thresh}."
        ),
        "gradcam_threshold": cam_thresh,
        "num_test_slices_evaluated": len(ious_all),
        "overall": {
            "mean_iou": round(float(np.mean(ious_all)), 4) if ious_all else 0.0,
            "median_iou": round(float(np.median(ious_all)), 4) if ious_all else 0.0,
            "mean_intensity_inside_tumor_pct": round(float(np.mean(in_pcts_all)), 2) if in_pcts_all else 0.0,
        },
        "per_class": per_class_summary,
        "clinical_disclaimer": (
            "Grad-CAM highlights coarse spatial regions that influenced the classifier's "
            "output logits (at low convolutional feature map resolution). It provides "
            "approximate model attention, NOT a clinically verified tumor boundary. "
            "Moderate or low IoU against fine-grained tumor masks is expected because "
            "classifiers also use surrounding anatomical context (e.g., pituitary region, "
            "ventricles, or meningeal border)."
        ),
    }

    write_metrics_json(metrics_dir / "gradcam_metrics.json", gradcam_metrics, config=cfg, script="explain.py")

    # Save Grad-CAM overlap summary chart
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    labels = [c.capitalize() for c in class_names]
    mean_ious = [per_class_summary[c]["mean_iou"] for c in class_names]
    mean_ins = [per_class_summary[c]["mean_intensity_inside_tumor_pct"] for c in class_names]
    colors = ["#0E7C86", "#2B5B84", "#4A90A4"]

    b1 = axes[0].bar(labels, mean_ious, color=colors, edgecolor="#12263A")
    axes[0].set_title(f"Grad-CAM (≥{cam_thresh}) vs GT Mask Mean IoU", fontweight="bold")
    axes[0].set_ylabel("Mean IoU")
    axes[0].set_ylim(0, max(0.5, max(mean_ious) * 1.25))
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(b1, mean_ious):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    b2 = axes[1].bar(labels, mean_ins, color=colors, edgecolor="#12263A")
    axes[1].set_title("Grad-CAM Intensity Inside GT Tumor Mask (%)", fontweight="bold")
    axes[1].set_ylabel("Intensity Inside Tumor (%)")
    axes[1].set_ylim(0, max(50.0, max(mean_ins) * 1.25))
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    for bar, v in zip(b2, mean_ins):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9)

    fig.suptitle(f"Grad-CAM Spatial Attention vs Ground-Truth Tumor Masks ({model_name})", fontweight="bold")
    plt.tight_layout()
    fig.savefig(charts_dir / "gradcam_overlap_by_class.png", bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 72)
    print(f"GRAD-CAM OVERLAP RESULTS ({model_name}, n={len(ious_all)} test slices)")
    print("=" * 72)
    print(
        f"Overall Mean IoU: {gradcam_metrics['overall']['mean_iou']:.4f} | "
        f"Median IoU: {gradcam_metrics['overall']['median_iou']:.4f} | "
        f"Intensity inside tumor: {gradcam_metrics['overall']['mean_intensity_inside_tumor_pct']:.2f}%"
    )
    for c in class_names:
        pc = per_class_summary[c]
        print(
            f"  - {c.capitalize():11s}: Mean IoU={pc['mean_iou']:.4f} | "
            f"Intensity inside={pc['mean_intensity_inside_tumor_pct']:.2f}% (n={pc['num_slices_with_mask']})"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
