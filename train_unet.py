"""Stage 7 (Optional Extension): Lightweight U-Net for Brain Tumor Segmentation.

Trains a CPU-friendly U-Net using the EXACT same patient-wise split and only
slices with valid ground-truth tumor segmentation masks. Evaluates Dice
coefficient and Intersection over Union (IoU) on unseen test patients.
"""

from __future__ import annotations

import argparse
import json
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
from scipy.ndimage import binary_dilation, binary_erosion
import torch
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
from models import DiceBCELoss, LightUNet, count_parameters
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


def load_trained_unet(
    ckpt_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[LightUNet, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    base_channels = int(ckpt.get("base_channels", cfg["segmentation"]["base_channels"]))
    model = LightUNet(in_channels=1, out_channels=1, base_channels=base_channels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def render_outline_overlay(
    img_01: np.ndarray,
    pred_mask: np.ndarray,
    fill_alpha: float = 0.22,
) -> np.ndarray:
    """Draw a crisp clinical-teal tumor boundary outline and subtle fill over grayscale MRI."""
    base = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    mask_bool = pred_mask > 0

    if mask_bool.any():
        # Subtle teal tint inside predicted region
        fill_color = np.array([0.055, 0.72, 0.78], dtype=np.float32)
        base[mask_bool] = (1.0 - fill_alpha) * base[mask_bool] + fill_alpha * fill_color

        # 2-pixel crisp boundary contour
        eroded = binary_erosion(mask_bool, iterations=1)
        dilated = binary_dilation(mask_bool, iterations=1)
        border = np.logical_xor(dilated, eroded)
        base[border] = np.array([0.08, 0.90, 0.85], dtype=np.float32)

    return np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8)


def render_outline_rgba(pred_mask: np.ndarray) -> np.ndarray:
    """Return RGBA image containing only the U-Net tumor fill + crisp outline for opacity blending."""
    h, w = pred_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_bool = pred_mask > 0
    if mask_bool.any():
        rgba[mask_bool] = [14, 184, 199, 75]
        eroded = binary_erosion(mask_bool, iterations=1)
        dilated = binary_dilation(mask_bool, iterations=1)
        border = np.logical_xor(dilated, eroded)
        rgba[border] = [20, 235, 220, 255]
    return rgba


def evaluate_unet(
    model: LightUNet,
    loader: DataLoader,
    criterion: DiceBCELoss,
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


def save_unet_curves(history: dict[str, list[float]], title: str, out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#0E7C86")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#C0392B")
    axes[0].set_title("Dice + BCE Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history["val_dice"], marker="o", label="Val Dice", color="#0E7C86")
    axes[1].plot(epochs, history["val_iou"], marker="s", label="Val IoU", color="#12263A")
    axes[1].set_title("Validation Segmentation Quality", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_segmentation_samples(samples: list[dict[str, Any]], out_path: Path) -> None:
    if not samples:
        return
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(12, 2.9 * n), dpi=150)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, s in enumerate(samples):
        axes[row, 0].imshow(s["img_01"], cmap="gray")
        axes[row, 0].set_title(f"Original MRI\n{s['cls_name'].capitalize()} (PID {s['pid']})", fontsize=8.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(s["gt_mask"], cmap="gray")
        axes[row, 1].set_title("Ground-Truth Mask", fontsize=8.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(s["pred_mask"], cmap="gray")
        axes[row, 2].set_title(f"Predicted Mask\nDice={s['dice']:.3f} | IoU={s['iou']:.3f}", fontsize=8.5)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(s["overlay_rgb"])
        axes[row, 3].contour(s["gt_mask"], levels=[0.5], colors=["#FFD54F"], linewidths=1.1)
        axes[row, 3].set_title("Overlay (Pred: teal, GT: gold)", fontsize=8.5)
        axes[row, 3].axis("off")

    fig.suptitle("Lightweight U-Net Tumor Segmentation (Unseen Test Patients)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train lightweight U-Net for brain tumor segmentation.")
    parser.add_argument("--quick", action="store_true", help="Quick pipeline test (small subset, 2 epochs).")
    parser.add_argument("--resume", action="store_true", help="Resume from last U-Net checkpoint.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch count override.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)

    if args.quick:
        splits = create_quick_patient_subset(
            dataset,
            max_patients=int(cfg["training"]["quick_mode"]["max_patients"]),
            random_seed=seed,
            class_names=cfg["dataset"]["class_names"],
        )
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        models_dir = base_out / "models"
        metrics_dir = base_out / "metrics"
        charts_dir = base_out / "charts"
        vis_dir = base_out / "visualizations"
        logs_dir = base_out / "logs"
    else:
        splits, _ = save_or_load_splits(cfg, dataset)
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])
        logs_dir = resolve_path(cfg["paths"]["logs_dir"])

    for d in (models_dir, metrics_dir, charts_dir, vis_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Filter strictly to slices with valid segmentation masks while preserving patient-wise split
    has_mask = dataset["has_mask"]
    train_idx = np.asarray([i for i in splits["train_idx"] if has_mask[i]], dtype=np.int64)
    val_idx = np.asarray([i for i in splits["val_idx"] if has_mask[i]], dtype=np.int64)
    test_idx = np.asarray([i for i in splits["test_idx"] if has_mask[i]], dtype=np.int64)

    verify_patient_split(dataset["pids"], train_idx, val_idx, test_idx, verbose=True)

    seg_cfg = cfg["segmentation"]
    batch_size = int(cfg["training"]["quick_mode"]["batch_size"] if args.quick else seg_cfg["batch_size"])
    max_epochs = int(
        args.epochs
        if args.epochs is not None
        else (seg_cfg["quick_epochs"] if args.quick else seg_cfg["epochs"])
    )
    lr = float(seg_cfg["learning_rate"])
    base_channels = int(seg_cfg["base_channels"])
    patience = int(seg_cfg["early_stopping_patience"])
    mask_thresh = float(seg_cfg["mask_threshold"])

    train_ds = BrainTumorSegmentationDataset(
        dataset["images"],
        dataset["masks"],
        dataset["labels"],
        dataset["pids"],
        train_idx,
        is_train=True,
        aug_cfg=cfg["augmentation"],
        seed=seed,
    )
    val_ds = BrainTumorSegmentationDataset(
        dataset["images"],
        dataset["masks"],
        dataset["labels"],
        dataset["pids"],
        val_idx,
        is_train=False,
        aug_cfg={"enabled": False},
        seed=seed,
    )
    test_ds = BrainTumorSegmentationDataset(
        dataset["images"],
        dataset["masks"],
        dataset["labels"],
        dataset["pids"],
        test_idx,
        is_train=False,
        aug_cfg={"enabled": False},
        seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = LightUNet(in_channels=1, out_channels=1, base_channels=base_channels).to(device)
    params = count_parameters(model)
    criterion = DiceBCELoss(bce_weight=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_ckpt_path = models_dir / "unet_best.pt"
    last_ckpt_path = models_dir / "unet_last.pt"

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_dice": [],
        "val_iou": [],
        "epoch_seconds": [],
    }
    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = 0
    no_improve = 0

    if args.resume and last_ckpt_path.exists():
        print(f"Resuming U-Net from {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        history = ckpt.get("history", history)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))

    print(
        f"\nTraining LightUNet (base_channels={base_channels}, params={params['total']:,}) | "
        f"Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)} | Epochs={max_epochs}"
    )

    log_lines = [f"[{datetime.now().isoformat()}] Starting LightUNet training (quick={args.quick})"]
    t_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_n = 0

        pbar = tqdm(train_loader, desc=f"UNet Ep {epoch}/{max_epochs}", leave=False)
        for images, masks, _, _, _ in pbar:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * images.size(0)
            running_n += images.size(0)
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(running_n, 1)
        val_loss, val_dice, val_iou = evaluate_unet(model, val_loader, criterion, device, mask_thresh)
        scheduler.step(val_dice)
        ep_sec = time.perf_counter() - ep_t0

        history["train_loss"].append(round(train_loss, 5))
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
                    "model_name": "light_unet",
                    "base_channels": base_channels,
                    "image_size": int(cfg["dataset"]["image_size"]),
                    "mask_threshold": mask_thresh,
                    "epoch": epoch,
                    "best_val_dice": best_val_dice,
                    "model_state_dict": model.state_dict(),
                },
                best_ckpt_path,
            )
            marker = " *BEST*"
        else:
            no_improve += 1
            marker = ""

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
            },
            last_ckpt_path,
        )

        msg = (
            f"Epoch {epoch:02d}/{max_epochs:02d} ({ep_sec:5.1f}s) | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f} val_iou={val_iou:.4f}{marker}"
        )
        print(msg)
        log_lines.append(msg)

        if not args.quick and no_improve >= patience:
            print(f"Early stopping U-Net at epoch {epoch} (no Dice improvement for {patience} epochs).")
            break

    total_sec = time.perf_counter() - t_start

    # Evaluate best checkpoint on unseen test patients
    best_model, _ = load_trained_unet(best_ckpt_path, cfg, device)
    class_names = list(cfg["dataset"]["class_names"])
    all_dices: list[float] = []
    all_ious: list[float] = []
    dice_by_class: dict[str, list[float]] = defaultdict(list)
    iou_by_class: dict[str, list[float]] = defaultdict(list)
    vis_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_class_quota = max(1, int(seg_cfg["samples_to_save"]) // len(class_names))

    best_model.eval()
    with torch.no_grad():
        for images, masks, labels, pids, _ in test_loader:
            logits = best_model(images.to(device))
            probs = torch.sigmoid(logits).cpu().numpy()
            imgs_np = images.numpy()
            gt_np = masks.numpy()
            for img_c, gt_c, prob_c, lbl, pid in zip(imgs_np, gt_np, probs, labels.tolist(), pids):
                pred_bin = (prob_c[0] >= mask_thresh).astype(np.uint8)
                gt_bin = (gt_c[0] > 0.5).astype(np.uint8)
                d, iou = compute_binary_dice_iou(pred_bin, gt_bin)
                cls_name = class_names[int(lbl)]

                all_dices.append(d)
                all_ious.append(iou)
                dice_by_class[cls_name].append(d)
                iou_by_class[cls_name].append(iou)

                if len(vis_by_class[cls_name]) < per_class_quota:
                    vis_by_class[cls_name].append(
                        {
                            "img_01": img_c[0],
                            "gt_mask": gt_bin,
                            "pred_mask": pred_bin,
                            "overlay_rgb": render_outline_overlay(img_c[0], pred_bin),
                            "dice": d,
                            "iou": iou,
                            "cls_name": cls_name,
                            "pid": str(pid),
                        }
                    )

    vis_samples = [item for c in class_names for item in vis_by_class[c]]
    save_segmentation_samples(vis_samples, vis_dir / "unet_segmentation_samples.png")
    save_unet_curves(
        history,
        title=f"Light U-Net Training ({'QUICK TEST' if args.quick else 'Patient-Wise Split'})",
        out_path=charts_dir / "unet_curves.png",
    )

    unet_metrics = {
        "model": "LightUNet",
        "quick_mode": args.quick,
        "base_channels": base_channels,
        "parameters": params,
        "mask_threshold": mask_thresh,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_dice": round(best_val_dice, 4),
        "total_training_seconds": round(total_sec, 2),
        "test_overall": {
            "num_test_slices": len(all_dices),
            "mean_dice": round(float(np.mean(all_dices)), 4) if all_dices else 0.0,
            "median_dice": round(float(np.median(all_dices)), 4) if all_dices else 0.0,
            "mean_iou": round(float(np.mean(all_ious)), 4) if all_ious else 0.0,
            "median_iou": round(float(np.median(all_ious)), 4) if all_ious else 0.0,
        },
        "test_per_class": {
            c: {
                "num_slices": len(dice_by_class[c]),
                "mean_dice": round(float(np.mean(dice_by_class[c])), 4) if dice_by_class[c] else 0.0,
                "mean_iou": round(float(np.mean(iou_by_class[c])), 4) if iou_by_class[c] else 0.0,
            }
            for c in class_names
        },
        "history": history,
    }

    write_metrics_json(metrics_dir / "unet_metrics.json", unet_metrics, config=cfg, seed=seed, script="train_unet.py")

    with open(logs_dir / "unet_train.log", "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    print("\n" + "=" * 72)
    print(f"U-NET SEGMENTATION TEST RESULTS (n={len(all_dices)} unseen test slices)")
    print("=" * 72)
    print(
        f"Overall Mean Dice: {unet_metrics['test_overall']['mean_dice']:.4f} | "
        f"Mean IoU: {unet_metrics['test_overall']['mean_iou']:.4f} | "
        f"Time: {total_sec:.1f}s"
    )
    for c in class_names:
        pc = unet_metrics["test_per_class"][c]
        print(
            f"  - {c.capitalize():11s}: Dice={pc['mean_dice']:.4f} | "
            f"IoU={pc['mean_iou']:.4f} (n={pc['num_slices']})"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
