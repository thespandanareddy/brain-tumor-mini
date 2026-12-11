"""Stage 4: Train brain tumor classification models (Custom CNN and MobileNetV2).

Supports:
- Patient-wise split (primary, scientifically valid evaluation)
- Random slice-wise split (leakage comparison demonstration ONLY)
- --quick mode (small patient subset, 2 epochs, saved strictly in results/quick_test/)
- --resume mode (resumes from per-epoch checkpoint if training was interrupted)
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_prep import (
    BrainTumorClassificationDataset,
    build_or_load_dataset,
    compute_balanced_class_weights,
    configure_cpu,
    create_quick_patient_subset,
    load_config,
    resolve_path,
    save_or_load_splits,
    set_seed,
    verify_patient_split,
)
from models import count_parameters, create_classifier
from utils.repro import write_metrics_json


def save_training_curves(
    history: dict[str, list[float]],
    title: str,
    out_path: Path,
) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)

    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", color="#0E7C86")
    axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss", color="#C0392B")
    axes[0].set_title("Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], marker="o", label="Train Acc", color="#0E7C86")
    axes[1].plot(epochs, history["val_acc"], marker="s", label="Val Acc", color="#12263A")
    axes[1].set_title("Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, labels, _, _ in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            total_samples += labels.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets))) if all_targets else 0.0
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0)) if all_targets else 0.0
    return avg_loss, acc, macro_f1


def train_single_run(
    model_name: str,
    split_mode: str,
    cfg: dict[str, Any],
    dataset: dict[str, np.ndarray],
    split_dict: dict[str, Any],
    device: torch.device,
    quick: bool = False,
    resume: bool = False,
    epochs_override: int | None = None,
) -> dict[str, Any] | None:
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)

    if split_mode == "patient":
        verify_patient_split(
            dataset["pids"],
            np.asarray(split_dict["train_idx"], dtype=np.int64),
            np.asarray(split_dict["val_idx"], dtype=np.int64),
            np.asarray(split_dict["test_idx"], dtype=np.int64),
            verbose=True,
        )

    m_cfg = cfg["training"][model_name]
    batch_size = int(
        cfg["training"]["quick_mode"]["batch_size"] if quick else cfg["training"]["batch_size"]
    )
    max_epochs = int(
        epochs_override
        if epochs_override is not None
        else (cfg["training"]["quick_mode"]["epochs"] if quick else m_cfg["epochs"])
    )
    lr = float(m_cfg["learning_rate"])
    weight_decay = float(m_cfg.get("weight_decay", 1e-4))
    patience = int(m_cfg.get("early_stopping_patience", 5))
    num_workers = int(cfg["cpu"].get("num_workers", 0))

    # Create model (with honest fallback check for pretrained MobileNetV2)
    model, model_meta = create_classifier(model_name, cfg, load_pretrained=True)
    if model_name == "mobilenet_v2" and not model_meta["pretrained_loaded"]:
        print("\n" + "!" * 72)
        print("WARNING: Pretrained ImageNet weights for MobileNetV2 could not be loaded.")
        print(f"Error: {model_meta.get('pretrained_error')}")
        print("Per project policy, we will NOT pretend transfer learning occurred.")
        print("Skipping MobileNetV2 training and falling back to Custom CNN as the reliable model.")
        print("!" * 72 + "\n")
        return None

    model = model.to(device)
    params = count_parameters(model)
    in_channels = int(model_meta["in_channels"])

    # Output directories (quick mode NEVER overwrites final results)
    if quick:
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        models_dir = base_out / "models"
        metrics_dir = base_out / "metrics"
        charts_dir = base_out / "charts"
        logs_dir = base_out / "logs"
    else:
        models_dir = resolve_path(cfg["paths"]["models_dir"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        logs_dir = resolve_path(cfg["paths"]["logs_dir"])

    for d in (models_dir, metrics_dir, charts_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    run_tag = f"{model_name}_{split_mode}"
    best_ckpt_path = models_dir / f"{run_tag}_best.pt"
    last_ckpt_path = models_dir / f"{run_tag}_last.pt"
    history_path = metrics_dir / f"{run_tag}_history.json"
    curve_path = charts_dir / f"{run_tag}_curves.png"
    log_path = logs_dir / f"{run_tag}_train.log"

    train_idx = np.asarray(split_dict["train_idx"], dtype=np.int64)
    val_idx = np.asarray(split_dict["val_idx"], dtype=np.int64)

    train_ds = BrainTumorClassificationDataset(
        images_u8=dataset["images"],
        labels=dataset["labels"],
        pids=dataset["pids"],
        indices=train_idx,
        in_channels=in_channels,
        is_train=True,
        aug_cfg=cfg["augmentation"],
        seed=seed,
    )
    val_ds = BrainTumorClassificationDataset(
        images_u8=dataset["images"],
        labels=dataset["labels"],
        pids=dataset["pids"],
        indices=val_idx,
        in_channels=in_channels,
        is_train=False,
        aug_cfg={"enabled": False},
        seed=seed,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_weights = compute_balanced_class_weights(
        dataset["labels"][train_idx], num_classes=len(cfg["dataset"]["class_names"])
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "epoch_seconds": [],
    }
    start_epoch = 1
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    if resume and last_ckpt_path.exists():
        print(f"Resuming from checkpoint: {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        history = ckpt.get("history", history)
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_f1 = float(ckpt.get("best_val_f1", -1.0))
        best_val_acc = float(ckpt.get("best_val_acc", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))

    aug_cfg = dict(cfg.get("augmentation", {}))
    header = (
        f"\n{'=' * 72}\n"
        f"Training {model_name} | Split: {split_mode} | Quick: {quick}\n"
        f"Params: total={params['total']:,}, trainable={params['trainable']:,} | "
        f"Train slices={len(train_ds)}, Val slices={len(val_ds)} | Batch={batch_size} | Epochs={max_epochs}\n"
        f"Train Augmentation: enabled={aug_cfg.get('enabled', False)} | flip={aug_cfg.get('horizontal_flip_prob', 0)} | "
        f"rot=±{aug_cfg.get('max_rotation_deg', 0)}deg | shift=±{aug_cfg.get('max_translate_frac', 0)} | "
        f"scale=±{aug_cfg.get('scale_range', 0)} | bright=±{aug_cfg.get('brightness_range', 0)} | "
        f"contrast=±{aug_cfg.get('contrast_range', 0)} | gamma=±{aug_cfg.get('gamma_range', 0)} | "
        f"noise={aug_cfg.get('gaussian_noise_prob', 0)}@{aug_cfg.get('gaussian_noise_std', 0)} | "
        f"blur={aug_cfg.get('gaussian_blur_prob', 0)}@{aug_cfg.get('gaussian_blur_sigma', 0)} | Val/Test: OFF\n"
        f"Class weights: {[round(float(w), 3) for w in class_weights.cpu().tolist()]}\n"
        f"{'=' * 72}"
    )
    print(header)

    log_lines = [f"[{datetime.now().isoformat()}] {header}"]
    total_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        pbar = tqdm(train_loader, desc=f"{run_tag} Ep {epoch}/{max_epochs}", leave=False)
        for images, labels, _, _ in pbar:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_n = labels.size(0)
            running_loss += float(loss.item()) * batch_n
            running_correct += int((logits.argmax(dim=1) == labels).sum().item())
            running_total += batch_n
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / max(running_total, 1)
        train_acc = running_correct / max(running_total, 1)
        val_loss, val_acc, val_macro_f1 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_macro_f1)

        ep_sec = time.perf_counter() - ep_start
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_macro_f1, 5))
        history["epoch_seconds"].append(round(ep_sec, 2))

        improved = (val_macro_f1 > best_val_f1 + 1e-4) or (
            abs(val_macro_f1 - best_val_f1) <= 1e-4 and val_acc > best_val_acc
        )
        if improved:
            best_val_f1 = val_macro_f1
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_name": model_name,
                    "split_mode": split_mode,
                    "quick": quick,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "model_meta": model_meta,
                    "class_names": cfg["dataset"]["class_names"],
                    "image_size": int(cfg["dataset"]["image_size"]),
                    "augmentation_cfg": aug_cfg,
                    "best_val_macro_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                },
                best_ckpt_path,
            )
            marker = " *BEST*"
        else:
            epochs_without_improvement += 1
            marker = ""

        # Save per-epoch checkpoint for resume support
        torch.save(
            {
                "model_name": model_name,
                "split_mode": split_mode,
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
                "best_val_f1": best_val_f1,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
            },
            last_ckpt_path,
        )

        msg = (
            f"Epoch {epoch:02d}/{max_epochs:02d} ({ep_sec:5.1f}s) | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_macro_f1:.4f}{marker}"
        )
        print(msg)
        log_lines.append(msg)

        if not quick and epochs_without_improvement >= patience:
            stop_msg = f"Early stopping triggered at epoch {epoch} (no val F1 gain for {patience} epochs)."
            print(stop_msg)
            log_lines.append(stop_msg)
            break

    total_sec = time.perf_counter() - total_start
    summary = {
        "model_name": model_name,
        "split_mode": split_mode,
        "quick_mode": quick,
        "parameters": params,
        "model_meta": model_meta,
        "augmentation_cfg": aug_cfg,
        "epochs_completed": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 5),
        "best_val_acc": round(best_val_acc, 5),
        "total_training_seconds": round(total_sec, 2),
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }

    write_metrics_json(history_path, summary, config=cfg, seed=seed, script="train_classifier.py")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    save_training_curves(
        history,
        title=f"{model_name} ({split_mode} split{' - QUICK TEST' if quick else ''})",
        out_path=curve_path,
    )
    print(f"Finished {run_tag} in {total_sec:.1f}s | Best val macro-F1={best_val_f1:.4f} (epoch {best_epoch})")
    return summary


def select_and_export_best_patient_model(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Select the best patient-wise classifier by validation macro-F1 and copy to best_classifier.pt."""
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])

    candidates: list[dict[str, Any]] = []
    for model_name in ("custom_cnn", "mobilenet_v2"):
        hist_path = metrics_dir / f"{model_name}_patient_history.json"
        ckpt_path = models_dir / f"{model_name}_patient_best.pt"
        if hist_path.exists() and ckpt_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                hist = json.load(f)
            candidates.append(
                {
                    "model_name": model_name,
                    "val_macro_f1": float(hist["best_val_macro_f1"]),
                    "val_acc": float(hist["best_val_acc"]),
                    "ckpt_path": ckpt_path,
                    "model_meta": hist["model_meta"],
                }
            )

    if not candidates:
        return None

    candidates.sort(key=lambda x: (x["val_macro_f1"], x["val_acc"]), reverse=True)
    winner = candidates[0]

    best_path = models_dir / "best_classifier.pt"
    shutil.copy2(winner["ckpt_path"], best_path)

    meta = {
        "selected_model": winner["model_name"],
        "selection_criterion": "Highest validation macro F1 on patient-wise split",
        "val_macro_f1": winner["val_macro_f1"],
        "val_acc": winner["val_acc"],
        "model_meta": winner["model_meta"],
        "checkpoint_path": str(best_path),
    }
    meta_path = models_dir / "best_classifier_meta.json"
    write_metrics_json(meta_path, meta, config=cfg, script="train_classifier.py")

    print(
        f"\nSelected best patient-wise classifier: {winner['model_name']} "
        f"(val macro-F1={winner['val_macro_f1']:.4f}, val acc={winner['val_acc']:.4f})"
    )
    print(f"Saved best model to: {best_path}")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Train brain tumor MRI classification models.")
    parser.add_argument(
        "--model",
        choices=["custom_cnn", "mobilenet_v2", "all"],
        default="all",
        help="Model architecture to train.",
    )
    parser.add_argument(
        "--split",
        choices=["patient", "random_slice", "all"],
        default="patient",
        help="Split scheme: patient (valid), random_slice (leakage demo), or all.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a quick pipeline check (small patient subset, 2 epochs, separate output folder).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest per-epoch checkpoint if available.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional override for number of epochs.",
    )
    args = parser.parse_args()

    cfg = load_config()
    set_seed(int(cfg["project"]["random_seed"]))
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)

    models_to_run = ["custom_cnn", "mobilenet_v2"] if args.model == "all" else [args.model]
    splits_to_run = ["patient", "random_slice"] if args.split == "all" else [args.split]

    if args.quick:
        quick_split = create_quick_patient_subset(
            dataset,
            max_patients=int(cfg["training"]["quick_mode"]["max_patients"]),
            random_seed=int(cfg["project"]["random_seed"]),
            class_names=cfg["dataset"]["class_names"],
        )
        for m in models_to_run:
            train_single_run(
                model_name=m,
                split_mode="patient",
                cfg=cfg,
                dataset=dataset,
                split_dict=quick_split,
                device=device,
                quick=True,
                resume=False,
                epochs_override=args.epochs,
            )
        print("\nQuick-test training complete. Final experimental results were NOT modified.")
        return 0

    patient_splits, slice_splits = save_or_load_splits(cfg, dataset)
    split_map = {"patient": patient_splits, "random_slice": slice_splits}

    for sp in splits_to_run:
        for m in models_to_run:
            train_single_run(
                model_name=m,
                split_mode=sp,
                cfg=cfg,
                dataset=dataset,
                split_dict=split_map[sp],
                device=device,
                quick=False,
                resume=args.resume,
                epochs_override=args.epochs,
            )

    if "patient" in splits_to_run:
        select_and_export_best_patient_model(cfg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
