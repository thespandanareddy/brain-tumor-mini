"""Stage 5 & Phase 4: Explainable AI (Grad-CAM, Grad-CAM++, Eigen-CAM, HiResCAM) and Faithfulness Audit.

Implements pure-PyTorch CAM methods selectable by registry name, evaluates localization
(IoU, pointing game, energy-in-mask) on all 480 unseen test slices and faithfulness
(20-step deletion/insertion AUC) against a random-map baseline across both models,
and selects the best explanation configuration strictly on validation slices.

IMPORTANT NOTE: CAM visualizations highlight approximate spatial regions influencing
classifier logits. They are NOT clinically verified tumor boundaries.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from data_prep import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_or_load_dataset,
    configure_cpu,
    load_config,
    prepare_classifier_tensor,
    resolve_path,
    save_or_load_splits,
)
from evaluate import load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


def _normalize_cam(cam_2d: np.ndarray, out_size: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(cam_2d, dtype=np.float32)
    if arr.shape != out_size:
        t = torch.from_numpy(arr[None, None, :, :])
        t = F.interpolate(t, size=out_size, mode="bilinear", align_corners=False)
        arr = t[0, 0].numpy().astype(np.float32)
    mx = float(arr.max())
    mn = float(arr.min())
    if mx - mn > 1e-8:
        arr = (arr - mn) / (mx - mn)
    else:
        arr = np.zeros(out_size, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


class BaseCAM:
    """Base hook manager for pure-PyTorch CAM methods."""

    method_name: str = "base"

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
            if output.requires_grad:
                def _grad_hook(grad: torch.Tensor) -> None:
                    self._gradients = grad.detach()
                output.register_hook(_grad_hook)

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _compute_raw_cam(self, activations: torch.Tensor, gradients: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
        out_size: tuple[int, int] = (128, 128),
    ) -> tuple[np.ndarray, int, np.ndarray]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        needs_grad = self.method_name != "eigencam"
        if needs_grad:
            x = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            pred_class = int(logits.argmax(dim=1).item())
            cls_idx = pred_class if target_class is None else int(target_class)
            score = logits[0, cls_idx]
            score.backward()
            if self._activations is None or self._gradients is None:
                raise RuntimeError(f"{self.method_name} hooks failed to capture activations/gradients.")
            cam = self._compute_raw_cam(self._activations, self._gradients)
        else:
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
                pred_class = int(logits.argmax(dim=1).item())
            if self._activations is None:
                raise RuntimeError("EigenCAM hook failed to capture activations.")
            cam = self._compute_raw_cam(self._activations, None)

        cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)
        cam_np = _normalize_cam(cam[0, 0].cpu().numpy(), out_size=out_size)
        return cam_np, pred_class, probs


class GradCAM(BaseCAM):
    """Standard Selvaraju et al. (2017) Grad-CAM."""

    method_name = "gradcam"

    def _compute_raw_cam(self, activations: torch.Tensor, gradients: torch.Tensor | None) -> torch.Tensor:
        assert gradients is not None
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        return F.relu((weights * activations).sum(dim=1, keepdim=True))


class GradCAMPlusPlus(BaseCAM):
    """Chattopadhay et al. (2018) Grad-CAM++ using closed-form pixelwise gradient weighting."""

    method_name = "gradcam_pp"

    def _compute_raw_cam(self, activations: torch.Tensor, gradients: torch.Tensor | None) -> torch.Tensor:
        assert gradients is not None
        grads_sq = gradients.pow(2)
        grads_cu = grads_sq * gradients
        sum_act_grads_cu = (activations * grads_cu).sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grads_sq + sum_act_grads_cu + 1e-8
        alpha = torch.where(gradients != 0, grads_sq / denom, torch.zeros_like(gradients))
        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
        return F.relu((weights * activations).sum(dim=1, keepdim=True))


class HiResCAM(BaseCAM):
    """Draelos & Carin (2021) HiResCAM: elementwise gradient * activation (faithful for Flatten+FC heads)."""

    method_name = "hirescam"

    def _compute_raw_cam(self, activations: torch.Tensor, gradients: torch.Tensor | None) -> torch.Tensor:
        assert gradients is not None
        return F.relu((gradients * activations).sum(dim=1, keepdim=True))


class EigenCAM(BaseCAM):
    """Muhammad & Yeasin (2020) Eigen-CAM: gradient-free first principal component of last conv activations."""

    method_name = "eigencam"

    def _compute_raw_cam(self, activations: torch.Tensor, gradients: torch.Tensor | None) -> torch.Tensor:
        act = activations[0].detach().cpu().float()
        c, h, w = act.shape
        mat = act.reshape(c, h * w)
        centered = mat - mat.mean(dim=1, keepdim=True)
        try:
            u, _s, _vh = torch.linalg.svd(centered, full_matrices=False)
            pc1 = u[:, 0:1].T @ mat
        except RuntimeError:
            pc1 = mat.mean(dim=0, keepdim=True)
        proj = pc1.reshape(1, 1, h, w)
        mean_act = act.mean(dim=0, keepdim=True).unsqueeze(0)
        if float((proj * mean_act).sum().item()) < 0:
            proj = -proj
        return F.relu(proj).to(activations.device)


CAM_REGISTRY: dict[str, type[BaseCAM]] = {
    "gradcam": GradCAM,
    "gradcam_pp": GradCAMPlusPlus,
    "eigencam": EigenCAM,
    "hirescam": HiResCAM,
}


def create_cam(method_name: str, model: nn.Module, target_layer: nn.Module | None = None) -> BaseCAM:
    key = str(method_name).lower().strip()
    if key not in CAM_REGISTRY:
        raise ValueError(f"Unknown CAM method '{method_name}'. Available: {sorted(CAM_REGISTRY.keys())}")
    layer = target_layer if target_layer is not None else model.get_gradcam_target_layer()
    return CAM_REGISTRY[key](model, layer)


def render_heatmap_rgb(heatmap_01: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """Convert normalized [0, 1] heatmap to uint8 RGB image (H, W, 3) using perceptual colormap."""
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(heatmap_01, 0.0, 1.0))
    return np.clip(np.round(rgba[:, :, :3] * 255.0), 0, 255).astype(np.uint8)


def render_heatmap_rgba(heatmap_01: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """Convert normalized [0, 1] heatmap to uint8 RGBA image with clean intensity-modulated alpha."""
    cmap = matplotlib.colormaps[cmap_name]
    hm = np.clip(heatmap_01, 0.0, 1.0)
    rgba = cmap(hm)
    floor = 0.18
    norm = np.clip((hm - floor) / (1.0 - floor), 0.0, 1.0)
    alpha = np.where(hm < floor, 0.0, np.clip((norm ** 1.1) * 0.88, 0.0, 0.88))
    rgba[:, :, 3] = alpha
    return np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8)


def render_gradcam_overlay(
    img_01: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
    cmap_name: str = "inferno",
) -> np.ndarray:
    """Blend grayscale [0, 1] MRI with perceptual CAM heatmap into uint8 RGB."""
    base_rgb = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    heat_rgb = render_heatmap_rgb(heatmap_01, cmap_name=cmap_name).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * base_rgb + alpha * heat_rgb
    return np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)


def compute_energy_in_mask(heatmap_01: np.ndarray, mask: np.ndarray) -> float:
    """Return fraction in [0, 1] of total CAM intensity falling inside binary mask."""
    hm = np.clip(np.asarray(heatmap_01, dtype=np.float64), 0.0, None)
    m = (np.asarray(mask) > 0).astype(np.float64)
    total = float(hm.sum())
    if total <= 1e-12:
        return 0.0
    return float(np.clip((hm * m).sum() / total, 0.0, 1.0))


def compute_pointing_game(heatmap_01: np.ndarray, gt_mask: np.ndarray) -> float:
    """Return 1.0 if peak CAM pixel lies inside gt_mask, else 0.0."""
    hm = np.asarray(heatmap_01, dtype=np.float64)
    if float(hm.max()) <= 1e-12:
        return 0.0
    peak_y, peak_x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    return 1.0 if int(gt_mask[peak_y, peak_x] > 0) else 0.0


def compute_mask_overlap_metrics(
    heatmap_01: np.ndarray,
    gt_mask: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute IoU at threshold, pointing game hit, and energy-in-mask (fraction & %)."""
    hm_bin = (heatmap_01 >= threshold).astype(np.uint8)
    gt_bin = (gt_mask > 0).astype(np.uint8)

    intersection = int(np.logical_and(hm_bin == 1, gt_bin == 1).sum())
    union = int(np.logical_or(hm_bin == 1, gt_bin == 1).sum())
    iou = float(intersection / union) if union > 0 else 0.0

    energy = compute_energy_in_mask(heatmap_01, gt_bin)
    pg = compute_pointing_game(heatmap_01, gt_bin)
    return {
        "iou": iou,
        "energy_in_mask": energy,
        "intensity_inside_tumor_pct": energy * 100.0,
        "pointing_game": pg,
    }


def _batch_gray_to_tensor(batch_hw: np.ndarray, in_channels: int) -> torch.Tensor:
    """Vectorized conversion of (B, H, W) float32 [0,1] images into classifier batch tensor."""
    if in_channels == 1:
        return torch.from_numpy(batch_hw[:, None, :, :].astype(np.float32))
    rgb = np.repeat(batch_hw[:, None, :, :], 3, axis=1).astype(np.float32)
    rgb = (rgb - IMAGENET_MEAN[None, :, :, :]) / IMAGENET_STD[None, :, :, :]
    return torch.from_numpy(rgb.astype(np.float32))


def compute_deletion_insertion_curves(
    model: nn.Module,
    img_01: np.ndarray,
    heatmap_01: np.ndarray,
    target_class: int,
    in_channels: int,
    device: torch.device,
    n_steps: int = 20,
    blur_sigma: float = 5.0,
    blur_baseline: np.ndarray | None = None,
) -> dict[str, Any]:
    """Vectorized deletion and insertion curves + normalized AUCs in a single batched forward pass."""
    h, w = img_01.shape
    n_pix = h * w
    order = np.argsort(-heatmap_01.ravel(), kind="mergesort")
    mean_val = float(img_01.mean())
    blur_img = (
        blur_baseline
        if blur_baseline is not None
        else gaussian_filter(img_01.astype(np.float32), sigma=blur_sigma).astype(np.float32)
    )

    fracs = np.linspace(0.0, 1.0, int(n_steps) + 1)
    m = len(fracs)
    img_flat = img_01.ravel().astype(np.float32)
    blur_flat = blur_img.ravel().astype(np.float32)

    del_flat = np.tile(img_flat, (m, 1))
    ins_flat = np.tile(blur_flat, (m, 1))
    for s_idx, frac in enumerate(fracs):
        k = int(round(float(frac) * n_pix))
        if k > 0:
            top = order[:k]
            del_flat[s_idx, top] = mean_val
            ins_flat[s_idx, top] = img_flat[top]

    combined = np.concatenate([del_flat.reshape(m, h, w), ins_flat.reshape(m, h, w)], axis=0)
    batch_t = _batch_gray_to_tensor(combined, in_channels=in_channels).to(device)

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(batch_t), dim=1)[:, target_class].cpu().numpy()

    del_probs = probs[:m].astype(np.float64)
    ins_probs = probs[m:].astype(np.float64)
    del_auc = float(np.trapezoid(del_probs, fracs))
    ins_auc = float(np.trapezoid(ins_probs, fracs))
    return {
        "fractions": fracs.tolist(),
        "deletion_curve": del_probs,
        "insertion_curve": ins_probs,
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "faithfulness_margin": ins_auc - del_auc,
    }


def _select_patient_stratified_subset(
    indices: np.ndarray,
    pids: np.ndarray,
    limit: int,
    seed: int,
) -> set[int]:
    """Deterministically pick up to `limit` indices spanning EVERY unique patient in `indices`."""
    if limit <= 0 or len(indices) <= limit:
        return set(int(i) for i in indices)

    rng = np.random.default_rng(seed)
    by_pid: dict[str, list[int]] = defaultdict(list)
    for idx in indices:
        by_pid[str(pids[idx])].append(int(idx))

    picked: list[int] = []
    pid_keys = sorted(by_pid.keys())
    for p in pid_keys:
        rng.shuffle(by_pid[p])

    round_i = 0
    while len(picked) < limit:
        added_any = False
        for p in pid_keys:
            if round_i < len(by_pid[p]):
                picked.append(by_pid[p][round_i])
                added_any = True
                if len(picked) >= limit:
                    break
        if not added_any:
            break
        round_i += 1
    return set(picked)


def evaluate_model_methods(
    model_name: str,
    model: nn.Module,
    in_channels: int,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray,
    methods: list[str],
    image_size: int,
    cam_thresh: float,
    n_steps: int,
    blur_sigma: float,
    device: torch.device,
    seed: int = 42,
    split_tag: str = "test",
    faithfulness_limit: int = 120,
) -> dict[str, Any]:
    """Evaluate localization on ALL `indices` and 20-step faithfulness on patient-stratified subset."""
    faith_set = _select_patient_stratified_subset(indices, dataset["pids"], faithfulness_limit, seed=seed)
    blur_cache: dict[int, np.ndarray] = {}
    for idx in faith_set:
        img_01 = dataset["images"][idx].astype(np.float32) / 255.0
        blur_cache[idx] = gaussian_filter(img_01, sigma=blur_sigma).astype(np.float32)

    results: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    fracs = np.linspace(0.0, 1.0, int(n_steps) + 1)

    for method in methods + ["random_baseline"]:
        cam_obj = create_cam(method, model) if method != "random_baseline" else None
        ious, pgs, energies, del_aucs, ins_aucs = [], [], [], [], []
        del_curves, ins_curves = [], []
        try:
            for idx in tqdm(indices, desc=f"{model_name}/{method} ({split_tag})", leave=False):
                i_int = int(idx)
                img_01 = dataset["images"][i_int].astype(np.float32) / 255.0
                gt_mask = dataset["masks"][i_int]
                inp = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)

                if cam_obj is not None:
                    hm, pred_cls, _ = cam_obj.generate(inp, target_class=None, out_size=(image_size, image_size))
                else:
                    with torch.no_grad():
                        pred_cls = int(model(inp).argmax(dim=1).item())
                    coarse = rng.random((8, 8)).astype(np.float32)
                    hm = _normalize_cam(coarse, out_size=(image_size, image_size))

                ov = compute_mask_overlap_metrics(hm, gt_mask, threshold=cam_thresh)
                ious.append(ov["iou"])
                pgs.append(ov["pointing_game"])
                energies.append(ov["energy_in_mask"])

                if i_int in faith_set:
                    faith = compute_deletion_insertion_curves(
                        model,
                        img_01,
                        hm,
                        pred_cls,
                        in_channels,
                        device,
                        n_steps=n_steps,
                        blur_sigma=blur_sigma,
                        blur_baseline=blur_cache[i_int],
                    )
                    del_aucs.append(faith["deletion_auc"])
                    ins_aucs.append(faith["insertion_auc"])
                    del_curves.append(faith["deletion_curve"])
                    ins_curves.append(faith["insertion_curve"])
        finally:
            if cam_obj is not None:
                cam_obj.remove_hooks()

        mean_del = float(np.mean(del_aucs)) if del_aucs else 0.0
        mean_ins = float(np.mean(ins_aucs)) if ins_aucs else 0.0
        results[method] = {
            "n_slices": len(ious),
            "n_faithfulness_slices": len(del_aucs),
            "mean_iou": round(float(np.mean(ious)), 4),
            "median_iou": round(float(np.median(ious)), 4),
            "pointing_game_hit_rate": round(float(np.mean(pgs)), 4),
            "energy_in_mask": round(float(np.mean(energies)), 4),
            "energy_in_mask_pct": round(float(np.mean(energies) * 100.0), 2),
            "deletion_auc": round(mean_del, 4),
            "insertion_auc": round(mean_ins, 4),
            "faithfulness_score": round(mean_ins - mean_del, 4),
            "fractions": [round(float(f), 3) for f in fracs],
            "mean_deletion_curve": [round(float(x), 4) for x in np.mean(del_curves, axis=0)] if del_curves else [],
            "mean_insertion_curve": [round(float(x), 4) for x in np.mean(ins_curves, axis=0)] if ins_curves else [],
        }
    return results


def save_method_comparison_chart(test_results: dict[str, Any], out_path: Path) -> None:
    models = list(test_results.keys())
    methods = ["gradcam", "gradcam_pp", "eigencam", "hirescam", "random_baseline"]
    method_labels = ["Grad-CAM", "Grad-CAM++", "Eigen-CAM", "HiResCAM", "Random"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=150)
    metrics_spec = [
        ("pointing_game_hit_rate", "Pointing Game Hit Rate"),
        ("energy_in_mask", "Energy Inside GT Mask"),
        ("faithfulness_score", "Faithfulness (Ins - Del AUC)"),
    ]
    x = np.arange(len(methods))
    width = 0.36
    colors = {"custom_cnn": "#0F5C7A", "mobilenet_v2": "#16202A"}

    for ax, (m_key, title) in zip(axes, metrics_spec):
        for idx_m, m_name in enumerate(models):
            vals = [test_results[m_name][meth][m_key] for meth in methods]
            offset = (-width / 2) if idx_m == 0 and len(models) > 1 else (width / 2 if len(models) > 1 else 0.0)
            bars = ax.bar(x + offset, vals, width, label=m_name, color=colors.get(m_name, "#5B7083"), alpha=0.88)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + (0.012 if v >= 0 else -0.03),
                    f"{v:.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.2,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(method_labels, rotation=20, ha="right", fontsize=8.5)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.axhline(0.0, color="#8C98A4", linewidth=0.8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.suptitle("Explainability Method Comparison vs Random Baseline (Unseen Test Set)", fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_faithfulness_curves_chart(test_results: dict[str, Any], out_path: Path) -> None:
    models = list(test_results.keys())
    fig, axes = plt.subplots(len(models), 2, figsize=(11.2, 4.1 * len(models)), dpi=150, squeeze=False)
    styles = {
        "gradcam": ("#0F5C7A", "-"),
        "gradcam_pp": ("#1E7B4F", "--"),
        "eigencam": ("#A15C07", "-."),
        "hirescam": ("#16202A", "-"),
        "random_baseline": ("#A32A2A", ":"),
    }
    for row, m_name in enumerate(models):
        for meth, (col, ls) in styles.items():
            if meth not in test_results[m_name]:
                continue
            r = test_results[m_name][meth]
            fracs = [f * 100.0 for f in r["fractions"]]
            axes[row, 0].plot(fracs, r["mean_deletion_curve"], color=col, linestyle=ls, linewidth=1.8, label=f"{meth} (AUC={r['deletion_auc']:.3f})")
            axes[row, 1].plot(fracs, r["mean_insertion_curve"], color=col, linestyle=ls, linewidth=1.8, label=f"{meth} (AUC={r['insertion_auc']:.3f})")

        axes[row, 0].set_title(f"{m_name} — Deletion Curve (lower AUC is better)", fontweight="bold", fontsize=10)
        axes[row, 0].set_xlabel("Pixels Masked to Mean Grey (%)")
        axes[row, 0].set_ylabel("Predicted Class Probability")
        axes[row, 0].set_ylim(0, 1.05)
        axes[row, 0].grid(True, linestyle="--", alpha=0.35)
        axes[row, 0].legend(fontsize=7.8)

        axes[row, 1].set_title(f"{m_name} — Insertion Curve (higher AUC is better)", fontweight="bold", fontsize=10)
        axes[row, 1].set_xlabel("Pixels Revealed from Blurred Baseline (%)")
        axes[row, 1].set_ylabel("Predicted Class Probability")
        axes[row, 1].set_ylim(0, 1.05)
        axes[row, 1].grid(True, linestyle="--", alpha=0.35)
        axes[row, 1].legend(fontsize=7.8)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_methods_example_grid(
    model: nn.Module,
    model_name: str,
    in_channels: int,
    dataset: dict[str, np.ndarray],
    test_indices: np.ndarray,
    class_names: list[str],
    methods: list[str],
    image_size: int,
    device: torch.device,
    out_path: Path,
    cmap_name: str = "inferno",
) -> None:
    chosen: list[int] = []
    for cls_idx in range(len(class_names)):
        seen_pids: set[str] = set()
        candidates = []
        for idx in test_indices:
            if int(dataset["labels"][idx]) == cls_idx and bool(dataset["has_mask"][idx]):
                area = int((dataset["masks"][idx] > 0).sum())
                candidates.append((area, int(idx), str(dataset["pids"][idx])))
        candidates.sort(reverse=True)
        picked = 0
        for _, idx, pid in candidates:
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            chosen.append(idx)
            picked += 1
            if picked >= 2:
                break

    if not chosen:
        return

    cams = {m: create_cam(m, model) for m in methods}
    try:
        cols = 1 + len(methods)
        fig, axes = plt.subplots(len(chosen), cols, figsize=(2.7 * cols, 2.6 * len(chosen)), dpi=150)
        if len(chosen) == 1:
            axes = np.expand_dims(axes, axis=0)

        for row, idx in enumerate(chosen):
            img_01 = dataset["images"][idx].astype(np.float32) / 255.0
            gt = dataset["masks"][idx]
            cls_name = class_names[int(dataset["labels"][idx])]
            inp = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)

            axes[row, 0].imshow(img_01, cmap="gray")
            axes[row, 0].contour(gt, levels=[0.5], colors=["#3DDC84"], linewidths=1.3)
            axes[row, 0].set_title(f"{cls_name.capitalize()} (GT)", fontsize=8.5, fontweight="bold")
            axes[row, 0].axis("off")

            for c_idx, meth in enumerate(methods, start=1):
                hm, _, _ = cams[meth].generate(inp, target_class=None, out_size=(image_size, image_size))
                ov = render_gradcam_overlay(img_01, hm, alpha=0.48, cmap_name=cmap_name)
                en = compute_energy_in_mask(hm, gt) * 100.0
                axes[row, c_idx].imshow(ov)
                axes[row, c_idx].contour(gt, levels=[0.5], colors=["#3DDC84"], linewidths=1.0)
                title = f"{meth}\nE={en:.1f}%" if row == 0 else f"E={en:.1f}%"
                axes[row, c_idx].set_title(title, fontsize=8.2)
                axes[row, c_idx].axis("off")

        fig.suptitle(f"Explanation Method Comparison ({model_name}, perceptual '{cmap_name}', GT in green)", fontweight="bold")
        plt.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
    finally:
        for cam in cams.values():
            cam.remove_hooks()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CAM explainability methods and faithfulness.")
    parser.add_argument("--full-faithfulness", action="store_true", help="Run deletion/insertion on all 480 test slices.")
    parser.add_argument("--faithfulness-slices", type=int, default=120, help="Patient-stratified slices for deletion/insertion (default 120; 0=all).")
    parser.add_argument("--val-slices", type=int, default=70, help="Patient-stratified validation slices for method selection.")
    parser.add_argument("--quick", action="store_true", help="Quick test writing ONLY under results/quick_test/.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_all_seeds(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    if args.quick:
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        metrics_dir = base_out / "metrics"
        charts_dir = base_out / "charts"
        vis_dir = base_out / "visualizations"
        out_models_dir = base_out / "models"
        val_limit, test_faith_limit = 15, 15
    else:
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])
        out_models_dir = models_dir
        val_limit = int(args.val_slices)
        test_faith_limit = 0 if args.full_faithfulness else int(args.faithfulness_slices)

    for d in (metrics_dir, charts_dir, vis_dir, out_models_dir):
        d.mkdir(parents=True, exist_ok=True)

    ex_cfg = cfg.get("explain_methods", {})
    methods = list(ex_cfg.get("methods", ["gradcam", "gradcam_pp", "eigencam", "hirescam"]))
    cmap_name = str(ex_cfg.get("default_colormap", "inferno"))
    n_steps = int(ex_cfg.get("faithfulness_steps", 20))
    blur_sigma = float(ex_cfg.get("blur_sigma", 5.0))
    image_size = int(cfg["dataset"]["image_size"])
    class_names = list(cfg["dataset"]["class_names"])
    cam_thresh = float(cfg["explainability"]["gradcam_threshold"])

    val_indices_all = np.asarray(patient_splits["val_idx"], dtype=np.int64)
    val_subset = sorted(_select_patient_stratified_subset(val_indices_all, dataset["pids"], val_limit, seed=seed))
    val_indices = np.asarray(val_subset, dtype=np.int64)
    test_indices = np.asarray(patient_splits["test_idx"], dtype=np.int64)
    if args.quick:
        test_indices = test_indices[:20]

    best_clf_meta_path = models_dir / "best_classifier_meta.json"
    active_clf_name = "custom_cnn"
    if best_clf_meta_path.exists():
        active_clf_name = str(json.loads(best_clf_meta_path.read_text(encoding="utf-8")).get("selected_model", "custom_cnn"))

    val_results: dict[str, Any] = {}
    test_results: dict[str, Any] = {}
    loaded_models: dict[str, tuple[nn.Module, int]] = {}

    for m_name in ("custom_cnn", "mobilenet_v2"):
        ckpt_path = models_dir / f"{m_name}_patient_best.pt"
        if not ckpt_path.exists():
            continue
        model, ckpt = load_trained_classifier(ckpt_path, cfg, device)
        in_ch = int(ckpt["model_meta"]["in_channels"])
        loaded_models[m_name] = (model, in_ch)

        print(f"\nEvaluating explainability methods on VALIDATION ({len(val_indices)} slices) for {m_name}...")
        val_results[m_name] = evaluate_model_methods(
            m_name, model, in_ch, dataset, val_indices, methods, image_size, cam_thresh, n_steps, blur_sigma,
            device, seed=seed, split_tag="val", faithfulness_limit=len(val_indices),
        )
        print(f"Evaluating explainability methods on TEST (loc={len(test_indices)}, faith={test_faith_limit or len(test_indices)}) for {m_name}...")
        test_results[m_name] = evaluate_model_methods(
            m_name, model, in_ch, dataset, test_indices, methods, image_size, cam_thresh, n_steps, blur_sigma,
            device, seed=seed + 10, split_tag="test", faithfulness_limit=test_faith_limit,
        )

    best_pair = ("custom_cnn", "gradcam")
    best_val_faith = -1e9
    for m_name, m_res in val_results.items():
        for meth in methods:
            score = float(m_res[meth]["faithfulness_score"])
            if score > best_val_faith:
                best_val_faith = score
                best_pair = (m_name, meth)

    active_best_method = "gradcam"
    if active_clf_name in val_results:
        active_best_method = max(methods, key=lambda m: val_results[active_clf_name][m]["faithfulness_score"])

    explain_choice = {
        "selection_split": "validation_only",
        "selection_criterion": "Highest validation faithfulness_score (insertion_auc - deletion_auc)",
        "selected_model": best_pair[0],
        "selected_method": best_pair[1],
        "selected_val_faithfulness_score": round(best_val_faith, 4),
        "active_classifier": active_clf_name,
        "active_classifier_best_method": active_best_method,
        "active_classifier_val_faithfulness_score": round(
            float(val_results[active_clf_name][active_best_method]["faithfulness_score"]), 4
        )
        if active_clf_name in val_results
        else None,
        "default_colormap": cmap_name,
        "available_methods": methods,
    }
    write_metrics_json(out_models_dir / "explain_choice.json", explain_choice, config=cfg, seed=seed, script="explain.py")

    if active_clf_name in loaded_models:
        m_obj, m_ch = loaded_models[active_clf_name]
        save_methods_example_grid(
            m_obj, active_clf_name, m_ch, dataset, test_indices, class_names, methods, image_size,
            device, vis_dir / "explainability_methods_grid.png", cmap_name=cmap_name,
        )

    save_method_comparison_chart(test_results, charts_dir / "explainability_method_comparison.png")
    save_faithfulness_curves_chart(test_results, charts_dir / "explainability_faithfulness_curves.png")

    beats_random_summary: dict[str, dict[str, bool]] = {}
    for m_name, m_res in test_results.items():
        rand = m_res["random_baseline"]
        beats_random_summary[m_name] = {}
        for meth in methods:
            r = m_res[meth]
            beats_random_summary[m_name][meth] = bool(
                r["faithfulness_score"] > rand["faithfulness_score"]
                and r["energy_in_mask"] > rand["energy_in_mask"]
            )

    comparison_payload = {
        "methods": methods,
        "baseline_method": "random_baseline",
        "cam_threshold_for_iou": cam_thresh,
        "faithfulness_steps": n_steps,
        "insertion_baseline": f"Gaussian blur (sigma={blur_sigma})",
        "deletion_baseline": "Per-slice mean grey",
        "localization_slices_evaluated": int(len(test_indices)),
        "faithfulness_slices_evaluated": int(test_faith_limit if test_faith_limit > 0 else len(test_indices)),
        "colormap": cmap_name,
        "validation_selection": explain_choice,
        "validation_metrics": val_results,
        "test_metrics": test_results,
        "beats_random_on_faithfulness_and_energy": beats_random_summary,
    }
    write_metrics_json(
        metrics_dir / "explainability_comparison.json",
        comparison_payload,
        config=cfg,
        seed=seed,
        script="explain.py",
    )

    print("\n" + "=" * 96)
    print(f"EXPLAINABILITY COMPARISON (Unseen Test: loc n={len(test_indices)}, faith n={comparison_payload['faithfulness_slices_evaluated']})")
    print("=" * 96)
    print(f"{'Model':13s} | {'Method':15s} | {'IoU':6s} | {'PtGame':6s} | {'Energy%':7s} | {'DelAUC':6s} | {'InsAUC':6s} | {'Faith':6s}")
    print("-" * 96)
    for m_name, m_res in test_results.items():
        for meth in methods + ["random_baseline"]:
            r = m_res[meth]
            print(
                f"{m_name:13s} | {meth:15s} | {r['mean_iou']:6.4f} | {r['pointing_game_hit_rate']:6.4f} | "
                f"{r['energy_in_mask_pct']:6.2f}% | {r['deletion_auc']:6.4f} | {r['insertion_auc']:6.4f} | "
                f"{r['faithfulness_score']:+6.4f}"
            )
    print("=" * 96)
    print(
        f"Validation winner (overall): {explain_choice['selected_model']} + {explain_choice['selected_method']} "
        f"(val faithfulness={explain_choice['selected_val_faithfulness_score']:+.4f})"
    )
    print(
        f"Validation winner (active classifier {active_clf_name}): {active_clf_name} + "
        f"{explain_choice['active_classifier_best_method']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
