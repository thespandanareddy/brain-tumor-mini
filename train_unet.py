"""Stage 7 & Phase 5: Brain Tumor Segmentation (LightUNet, AttentionUNet, EncoderUNet) & Evaluation.

Trains and compares CPU-friendly U-Net variants on the EXACT same patient-wise split:
- LightUNet (existing baseline, 271,693 params)
- AttentionUNet (attention gates on skip connections)
- EncoderUNet (pretrained MobileNetV2 encoder + lightweight multi-scale decoder)

Evaluates Dice, IoU, and HD95 (95th percentile Hausdorff distance in pixels) overall,
per tumor class, and by ground-truth tumor-size tertiles on both validation and unseen test sets.
Selects final model strictly by VALIDATION Dice.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_prep import (
    BrainTumorSegmentationDataset,
    build_or_load_dataset,
    configure_cpu,
    create_quick_patient_subset,
    load_config,
    resolve_path,
    save_or_load_splits,
    set_seed,
    verify_patient_split,
)
from models import DiceBCELoss, LightUNet, count_parameters, create_segmentation_model
from utils.repro import write_metrics_json


def compute_binary_dice_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)
    inter = int(np.logical_and(pred == 1, gt == 1).sum())
    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    union = int(np.logical_or(pred == 1, gt == 1).sum())
    dice = (2.0 * inter) / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    return float(dice), float(iou)


def compute_hd95(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float | None:
    """Compute symmetric 95th-percentile Hausdorff distance (HD95) in pixels.

    Returns:
      - 0.0 if masks are identical (including both empty)
      - None if exactly one mask is empty (undefined boundary distance)
      - float >= 0.0 otherwise
    """
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    p_any = bool(pred.any())
    g_any = bool(gt.any())
    if not p_any and not g_any:
        return 0.0
    if p_any != g_any:
        return None
    if np.array_equal(pred, gt):
        return 0.0

    pred_surf = np.logical_xor(pred, binary_erosion(pred, border_value=0))
    gt_surf = np.logical_xor(gt, binary_erosion(gt, border_value=0))
    if not pred_surf.any():
        pred_surf = pred
    if not gt_surf.any():
        gt_surf = gt

    dt_gt = distance_transform_edt(~gt_surf)
    dt_pred = distance_transform_edt(~pred_surf)

    d_p2g = dt_gt[pred_surf]
    d_g2p = dt_pred[gt_surf]
    all_dists = np.concatenate([d_p2g, d_g2p], axis=0)
    return float(np.percentile(all_dists, 95))


def load_trained_unet(
    ckpt_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load any supported segmentation checkpoint (LightUNet, AttentionUNet, EncoderUNet)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    variant = str(ckpt.get("model_name", "light_unet")).lower()
    if variant == "light_unet":
        base_channels = int(ckpt.get("base_channels", cfg["segmentation"]["base_channels"]))
        model: nn.Module = LightUNet(in_channels=1, out_channels=1, base_channels=base_channels)
    else:
        model, _ = create_segmentation_model(variant, cfg, load_pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def _compute_contour_border(mask_bool: np.ndarray) -> np.ndarray:
    """Compute a crisp, resolution-scaled contour ring around a binary tumor mask."""
    h, w = mask_bool.shape
    side = max(h, w)
    if side >= 700:
        erode_iters, dilate_iters = 2, 2
    elif side >= 384:
        erode_iters, dilate_iters = 1, 2
    else:
        erode_iters, dilate_iters = 1, 1
    eroded = binary_erosion(mask_bool, iterations=erode_iters)
    dilated = binary_dilation(mask_bool, iterations=dilate_iters)
    return np.logical_xor(dilated, eroded)


def render_outline_overlay(
    img_01: np.ndarray,
    pred_mask: np.ndarray,
    fill_alpha: float = 0.12,
    outline_rgb: tuple[float, float, float] = (0.961, 0.722, 0.239),  # #F5B83D
) -> np.ndarray:
    """Draw a thin high-contrast tumor boundary outline over grayscale MRI."""
    base = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    mask_bool = pred_mask > 0
    if mask_bool.any():
        col = np.array(outline_rgb, dtype=np.float32)
        base[mask_bool] = (1.0 - fill_alpha) * base[mask_bool] + fill_alpha * col
        border = _compute_contour_border(mask_bool)
        base[border] = col
    return np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8)


def render_outline_rgba(
    pred_mask: np.ndarray,
    outline_rgba_color: tuple[int, int, int] = (245, 184, 61),  # #F5B83D
) -> np.ndarray:
    """Return RGBA layer containing subtle fill + crisp outline for opacity blending."""
    h, w = pred_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_bool = pred_mask > 0
    if mask_bool.any():
        r, g, b = outline_rgba_color
        rgba[mask_bool] = [r, g, b, 34]
        border = _compute_contour_border(mask_bool)
        rgba[border] = [r, g, b, 255]
    return rgba


def evaluate_unet_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    dices: list[float] = []
    ious: list[float] = []

    with torch.no_grad():
        for images, masks, _, _, _ in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += float(loss.item()) * images.size(0)
            total_n += images.size(0)

            probs = torch.sigmoid(logits).cpu().numpy()
            gt_np = masks.cpu().numpy()
            for p, g in zip(probs, gt_np):
                d, iou = compute_binary_dice_iou((p[0] >= threshold).astype(np.uint8), g[0])
                dices.append(d)
                ious.append(iou)

    avg_loss = total_loss / max(total_n, 1)
    return avg_loss, float(np.mean(dices)) if dices else 0.0, float(np.mean(ious)) if ious else 0.0


def evaluate_unet_detailed(
    model: nn.Module,
    loader: DataLoader,
    class_names: list[str],
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute overall, per-class, and GT tumor-size tertile Dice, IoU, and HD95."""
    model.eval()
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for images, masks, labels, pids, ds_indices in loader:
            logits = model(images.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            gt_np = masks.numpy()
            for prob_c, gt_c, lbl, pid, ds_idx in zip(probs, gt_np, labels.tolist(), pids, ds_indices.tolist()):
                pred_bin = (prob_c[0] >= threshold).astype(np.uint8)
                gt_bin = (gt_c[0] > 0.5).astype(np.uint8)
                d, iou = compute_binary_dice_iou(pred_bin, gt_bin)
                hd = compute_hd95(pred_bin, gt_bin)
                records.append(
                    {
                        "idx": int(ds_idx),
                        "pid": str(pid),
                        "cls_name": class_names[int(lbl)],
                        "gt_area_px": int(gt_bin.sum()),
                        "pred_area_px": int(pred_bin.sum()),
                        "dice": float(d),
                        "iou": float(iou),
                        "hd95_px": float(hd) if hd is not None else None,
                    }
                )

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        dices = [r["dice"] for r in sub]
        ious = [r["iou"] for r in sub]
        hds = [r["hd95_px"] for r in sub if r["hd95_px"] is not None]
        empty_preds = sum(1 for r in sub if r["pred_area_px"] == 0)
        return {
            "num_slices": len(sub),
            "mean_dice": round(float(np.mean(dices)), 4) if dices else 0.0,
            "median_dice": round(float(np.median(dices)), 4) if dices else 0.0,
            "mean_iou": round(float(np.mean(ious)), 4) if ious else 0.0,
            "median_iou": round(float(np.median(ious)), 4) if ious else 0.0,
            "mean_hd95_px": round(float(np.mean(hds)), 2) if hds else None,
            "median_hd95_px": round(float(np.median(hds)), 2) if hds else None,
            "hd95_valid_count": len(hds),
            "empty_prediction_count": int(empty_preds),
        }

    per_class = {c: _agg([r for r in records if r["cls_name"] == c]) for c in class_names}

    # Tumor-size tertiles from GT area
    areas = np.array([r["gt_area_px"] for r in records], dtype=np.float64)
    q1, q2 = np.quantile(areas, [1.0 / 3.0, 2.0 / 3.0]) if len(areas) >= 3 else (0.0, 0.0)
    by_size = {
        "small": {
            "gt_area_px_range": f"<= {int(round(q1))}",
            **_agg([r for r in records if r["gt_area_px"] <= q1]),
        },
        "medium": {
            "gt_area_px_range": f"{int(round(q1)) + 1}..{int(round(q2))}",
            **_agg([r for r in records if q1 < r["gt_area_px"] <= q2]),
        },
        "large": {
            "gt_area_px_range": f"> {int(round(q2))}",
            **_agg([r for r in records if r["gt_area_px"] > q2]),
        },
    }

    return {
        "overall": _agg(records),
        "per_class": per_class,
        "by_tumor_size_tertile": by_size,
    }


def save_gt_vs_pred_overlays(
    model: nn.Module,
    model_label: str,
    dataset: dict[str, np.ndarray],
    test_idx: np.ndarray,
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    threshold: float = 0.5,
) -> None:
    """Save 6 unseen test slices (2 per class) comparing GT (#3DDC84) vs Predicted (#F5B83D) outlines."""
    chosen: list[int] = []
    for cls_idx in range(len(class_names)):
        seen_pids: set[str] = set()
        cands = []
        for idx in test_idx:
            if int(dataset["labels"][idx]) == cls_idx and bool(dataset["has_mask"][idx]):
                cands.append((int((dataset["masks"][idx] > 0).sum()), int(idx), str(dataset["pids"][idx])))
        cands.sort(reverse=True)
        picked = 0
        for _, idx, pid in cands:
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            chosen.append(idx)
            picked += 1
            if picked >= 2:
                break

    if not chosen:
        return

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), dpi=150)
    axes_flat = axes.ravel()
    model.eval()
    with torch.no_grad():
        for ax, idx in zip(axes_flat, chosen):
            img_01 = dataset["images"][idx].astype(np.float32) / 255.0
            gt = (dataset["masks"][idx] > 0).astype(np.uint8)
            cls_name = class_names[int(dataset["labels"][idx])]
            inp = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
            pred = (torch.sigmoid(model(inp))[0, 0].cpu().numpy() >= threshold).astype(np.uint8)
            d, iou = compute_binary_dice_iou(pred, gt)
            hd = compute_hd95(pred, gt)
            hd_str = f"{hd:.1f}px" if hd is not None else "N/A"

            ax.imshow(img_01, cmap="gray")
            if gt.any():
                ax.contour(gt, levels=[0.5], colors=["#3DDC84"], linewidths=1.5)
            if pred.any():
                ax.contour(pred, levels=[0.5], colors=["#F5B83D"], linewidths=1.5)
            ax.set_title(f"{cls_name.capitalize()} | Dice={d:.3f}, HD95={hd_str}", fontsize=9, fontweight="bold")
            ax.axis("off")

    fig.suptitle(f"Segmentation Outlines ({model_label}) — GT: Green (#3DDC84) | Pred: Gold (#F5B83D)", fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_variant(
    variant: str,
    cfg: dict[str, Any],
    dataset: dict[str, np.ndarray],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    device: torch.device,
    *,
    quick: bool = False,
    resume: bool = False,
    epochs_override: int | None = None,
    use_focal_tversky: bool = False,
) -> dict[str, Any]:
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    verify_patient_split(dataset["pids"], train_idx, val_idx, test_idx, verbose=False)

    seg_cfg = cfg["segmentation"]
    uv_cfg = cfg.get("unet_variants", {})
    class_names = list(cfg["dataset"]["class_names"])

    if quick:
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        models_dir = base_out / "models"
        metrics_dir = base_out / "metrics"
        charts_dir = base_out / "charts"
        logs_dir = base_out / "logs"
        batch_size = int(cfg["training"]["quick_mode"]["batch_size"])
        max_epochs = int(epochs_override or uv_cfg.get("quick_epochs", seg_cfg["quick_epochs"]))
    else:
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        logs_dir = resolve_path(cfg["paths"]["logs_dir"])
        batch_size = int(seg_cfg["batch_size"])
        max_epochs = int(epochs_override or uv_cfg.get("epochs", seg_cfg["epochs"]))

    for d in (models_dir, metrics_dir, charts_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    lr = float(uv_cfg.get("learning_rate", seg_cfg["learning_rate"]))
    patience = int(seg_cfg["early_stopping_patience"])
    mask_thresh = float(seg_cfg["mask_threshold"])
    grad_clip = float(uv_cfg.get("grad_clip_norm", 1.0))
    ft_weight = float(uv_cfg.get("focal_tversky_weight", 0.25)) if use_focal_tversky else 0.0

    train_ds = BrainTumorSegmentationDataset(
        dataset["images"], dataset["masks"], dataset["labels"], dataset["pids"],
        train_idx, is_train=True, aug_cfg=cfg["augmentation"], seed=seed,
    )
    val_ds = BrainTumorSegmentationDataset(
        dataset["images"], dataset["masks"], dataset["labels"], dataset["pids"],
        val_idx, is_train=False, aug_cfg={"enabled": False}, seed=seed,
    )
    test_ds = BrainTumorSegmentationDataset(
        dataset["images"], dataset["masks"], dataset["labels"], dataset["pids"],
        test_idx, is_train=False, aug_cfg={"enabled": False}, seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model, meta = create_segmentation_model(variant, cfg, load_pretrained=True)
    model = model.to(device)
    params = count_parameters(model)
    criterion = DiceBCELoss(bce_weight=0.5, focal_tversky_weight=ft_weight)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_ckpt = models_dir / f"{variant}_best.pt"
    last_ckpt = models_dir / f"{variant}_last.pt"

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_dice": [], "val_iou": [], "epoch_seconds": []}
    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    no_improve = 0

    if resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        history = ck.get("history", history)
        start_epoch = int(ck.get("epoch", 0)) + 1
        best_val_dice = float(ck.get("best_val_dice", -1.0))
        best_epoch = int(ck.get("best_epoch", 0))

    print(
        f"\nTraining {variant} | params total={params['total']:,} trainable={params['trainable']:,} | "
        f"Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)} | Epochs={max_epochs} | FT={ft_weight}"
    )
    t0 = time.perf_counter()
    for epoch in range(start_epoch, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        run_loss, run_n = 0.0, 0
        for images, masks, _, _, _ in tqdm(train_loader, desc=f"{variant} Ep {epoch}/{max_epochs}", leave=False):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            run_loss += float(loss.item()) * images.size(0)
            run_n += images.size(0)

        tr_loss = run_loss / max(run_n, 1)
        val_loss, val_dice, val_iou = evaluate_unet_epoch(model, val_loader, criterion, device, mask_thresh)
        scheduler.step(val_dice)
        ep_sec = time.perf_counter() - ep_t0

        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_dice"].append(round(val_dice, 5))
        history["val_iou"].append(round(val_iou, 5))
        history["epoch_seconds"].append(round(ep_sec, 2))

        if val_dice > best_val_dice + 1e-4:
            best_val_dice = val_dice
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_name": variant,
                    "model_meta": meta,
                    "base_channels": meta.get("base_channels", cfg["segmentation"]["base_channels"]),
                    "image_size": int(cfg["dataset"]["image_size"]),
                    "mask_threshold": mask_thresh,
                    "epoch": epoch,
                    "best_val_dice": best_val_dice,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt,
            )
            marker = " *BEST*"
        else:
            no_improve += 1
            marker = ""

        torch.save(
            {
                "model_name": variant,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
            },
            last_ckpt,
        )
        print(
            f"  [{variant}] Ep {epoch:02d}/{max_epochs:02d} ({ep_sec:5.1f}s) | "
            f"train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | val_dice={val_dice:.4f} val_iou={val_iou:.4f}{marker}"
        )
        if not quick and no_improve >= patience:
            print(f"  Early stopping {variant} at epoch {epoch}.")
            break

    total_sec = time.perf_counter() - t0
    best_model, _ = load_trained_unet(best_ckpt, cfg, device)
    val_det = evaluate_unet_detailed(best_model, val_loader, class_names, device, mask_thresh)
    test_det = evaluate_unet_detailed(best_model, test_loader, class_names, device, mask_thresh)

    return {
        "variant": variant,
        "parameters": params,
        "model_meta": meta,
        "checkpoint": str(best_ckpt),
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "total_training_seconds": round(total_sec, 2),
        "validation": val_det,
        "test": test_det,
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and compare brain tumor segmentation U-Net variants.")
    parser.add_argument(
        "--variant",
        choices=["light_unet", "attention_unet", "encoder_unet", "all"],
        default="light_unet",
        help="Variant to train (or 'all' for attention_unet + encoder_unet alongside existing light_unet).",
    )
    parser.add_argument("--quick", action="store_true", help="Quick test (2 epochs, writes ONLY under results/quick_test/).")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument("--focal-tversky", action="store_true", help="Add Focal-Tversky loss term.")
    parser.add_argument("--compare-only", action="store_true", help="Evaluate existing checkpoints and build segmentation_comparison.json.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    class_names = list(cfg["dataset"]["class_names"])
    mask_thresh = float(cfg["segmentation"]["mask_threshold"])

    if args.quick:
        splits = create_quick_patient_subset(
            dataset,
            max_patients=int(cfg["training"]["quick_mode"]["max_patients"]),
            random_seed=seed,
            class_names=class_names,
        )
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        models_dir = base_out / "models"
        metrics_dir = base_out / "metrics"
        vis_dir = base_out / "visualizations"
    else:
        splits, _ = save_or_load_splits(cfg, dataset)
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])

    has_mask = dataset["has_mask"]
    train_idx = np.asarray([i for i in splits["train_idx"] if has_mask[i]], dtype=np.int64)
    val_idx = np.asarray([i for i in splits["val_idx"] if has_mask[i]], dtype=np.int64)
    test_idx = np.asarray([i for i in splits["test_idx"] if has_mask[i]], dtype=np.int64)
    verify_patient_split(dataset["pids"], train_idx, val_idx, test_idx, verbose=True)

    val_ds = BrainTumorSegmentationDataset(dataset["images"], dataset["masks"], dataset["labels"], dataset["pids"], val_idx, is_train=False)
    test_ds = BrainTumorSegmentationDataset(dataset["images"], dataset["masks"], dataset["labels"], dataset["pids"], test_idx, is_train=False)
    batch_size = int(cfg["training"]["quick_mode"]["batch_size"] if args.quick else cfg["segmentation"]["batch_size"])
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    variants_results: dict[str, Any] = {}

    if not args.compare_only:
        to_train = ["attention_unet", "encoder_unet"] if args.variant == "all" else [args.variant]
        for v in to_train:
            variants_results[v] = train_variant(
                v, cfg, dataset, train_idx, val_idx, test_idx, device,
                quick=args.quick, resume=args.resume, epochs_override=args.epochs,
                use_focal_tversky=args.focal_tversky,
            )

    if args.quick:
        # Preserve quick_test/metrics/unet_metrics.json compatibility for run_all.ps1 -Quick
        first_v = next(iter(variants_results.values()))
        quick_payload = {
            "model": first_v["variant"],
            "quick_mode": True,
            "parameters": first_v["parameters"],
            "test_overall": first_v["test"]["overall"],
            "test_per_class": first_v["test"]["per_class"],
        }
        write_metrics_json(metrics_dir / "unet_metrics.json", quick_payload, config=cfg, seed=seed, script="train_unet.py")
        return 0

    # Evaluate any already-saved checkpoints (baseline light_unet, attention_unet, encoder_unet)
    ckpt_map = {
        "light_unet": [models_dir / "light_unet_best.pt", resolve_path("archive/unet_light_v1.pt"), models_dir / "unet_best.pt"],
        "attention_unet": [models_dir / "attention_unet_best.pt"],
        "encoder_unet": [models_dir / "encoder_unet_best.pt"],
    }
    for v_name, paths in ckpt_map.items():
        if v_name in variants_results:
            continue
        found_path = None
        for p in paths:
            if p.exists():
                ck = torch.load(p, map_location="cpu", weights_only=False)
                if str(ck.get("model_name", "light_unet")).lower() == v_name:
                    found_path = p
                    break
        if found_path is not None:
            m_obj, m_ck = load_trained_unet(found_path, cfg, device)
            params = count_parameters(m_obj)
            print(f"Evaluating saved {v_name} ({found_path.name}, params={params['total']:,}) on val & test...")
            variants_results[v_name] = {
                "variant": v_name,
                "parameters": params,
                "checkpoint": str(found_path),
                "epochs_completed": int(m_ck.get("epoch", 0)),
                "best_epoch": int(m_ck.get("epoch", 0)),
                "validation": evaluate_unet_detailed(m_obj, val_loader, class_names, device, mask_thresh),
                "test": evaluate_unet_detailed(m_obj, test_loader, class_names, device, mask_thresh),
            }

    if not variants_results:
        print("No segmentation variants found to compare.")
        return 1

    # Select winner strictly by VALIDATION mean Dice
    winner_name = max(variants_results.keys(), key=lambda k: variants_results[k]["validation"]["overall"]["mean_dice"])
    winner = variants_results[winner_name]
    winner_ckpt = Path(winner["checkpoint"])
    active_unet_path = models_dir / "unet_best.pt"

    # Safely archive old unet_best.pt if a new variant strictly beats it on validation Dice
    if winner_ckpt.resolve() != active_unet_path.resolve():
        archive_light = resolve_path("archive/unet_light_v1.pt")
        if active_unet_path.exists() and not archive_light.exists():
            archive_light.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(active_unet_path, archive_light)
        shutil.copy2(winner_ckpt, active_unet_path)
        print(f"Promoted {winner_name} to {active_unet_path} (archived baseline LightUNet to {archive_light}).")

    # Save visual overlay comparison for the selected winner
    win_model, _ = load_trained_unet(active_unet_path, cfg, device)
    save_gt_vs_pred_overlays(
        win_model, winner_name, dataset, test_idx, class_names, device,
        vis_dir / "segmentation_gt_vs_pred.png", threshold=mask_thresh,
    )

    comparison_payload = {
        "selection_split": "validation_only",
        "selection_criterion": "Highest validation overall mean Dice",
        "selected_variant": winner_name,
        "selected_val_dice": winner["validation"]["overall"]["mean_dice"],
        "selected_test_dice": winner["test"]["overall"]["mean_dice"],
        "selected_test_iou": winner["test"]["overall"]["mean_iou"],
        "selected_test_hd95_px": winner["test"]["overall"]["mean_hd95_px"],
        "variants": {
            k: {
                "variant": v["variant"],
                "parameters": v["parameters"],
                "epochs_completed": v.get("epochs_completed"),
                "best_epoch": v.get("best_epoch"),
                "total_training_seconds": v.get("total_training_seconds"),
                "validation": v["validation"],
                "test": v["test"],
            }
            for k, v in variants_results.items()
        },
    }
    write_metrics_json(metrics_dir / "segmentation_comparison.json", comparison_payload, config=cfg, seed=seed, script="train_unet.py")

    # Update unet_metrics.json with winner while preserving exact schema
    unet_metrics_compat = {
        "model": winner_name,
        "quick_mode": False,
        "base_channels": int(cfg["segmentation"]["base_channels"]),
        "parameters": winner["parameters"],
        "mask_threshold": mask_thresh,
        "epochs_completed": winner.get("epochs_completed", 10),
        "best_epoch": winner.get("best_epoch", 9),
        "best_val_dice": winner["validation"]["overall"]["mean_dice"],
        "total_training_seconds": winner.get("total_training_seconds"),
        "test_overall": winner["test"]["overall"],
        "test_per_class": winner["test"]["per_class"],
        "test_by_tumor_size_tertile": winner["test"]["by_tumor_size_tertile"],
    }
    write_metrics_json(metrics_dir / "unet_metrics.json", unet_metrics_compat, config=cfg, seed=seed, script="train_unet.py")

    print("\n" + "=" * 92)
    print("SEGMENTATION VARIANT COMPARISON (Validation & Unseen Test)")
    print("=" * 92)
    print(f"{'Variant':16s} | {'Params':10s} | {'Val Dice':8s} | {'Test Dice':9s} | {'Test IoU':8s} | {'Test HD95':9s}")
    print("-" * 92)
    for k, v in variants_results.items():
        tag = " *SELECTED*" if k == winner_name else ""
        hd = v["test"]["overall"]["mean_hd95_px"]
        hd_s = f"{hd:6.2f} px" if hd is not None else "   N/A"
        print(
            f"{k:16s} | {v['parameters']['total']:10,d} | {v['validation']['overall']['mean_dice']:8.4f} | "
            f"{v['test']['overall']['mean_dice']:9.4f} | {v['test']['overall']['mean_iou']:8.4f} | {hd_s}{tag}"
        )
    print("=" * 92)
    return 0


if __name__ == "__main__":
    sys.exit(main())
