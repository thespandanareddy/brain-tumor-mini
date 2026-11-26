"""Stage 8 (Optional Extension): Grad-CAM and U-Net Model Agreement Analysis.

Compares spatial overlap (IoU) between the classifier's thresholded Grad-CAM
heatmap and the U-Net's predicted tumor segmentation mask.

- Disagreement threshold is selected STRICTLY on validation data.
- Evaluates on unseen test patients whether disagreement is associated with
  classification errors.
- Gracefully skips if no trained U-Net model is present.

IMPORTANT NOTE: Spatial agreement between Grad-CAM and U-Net does NOT prove
that a prediction is correct or clinically reliable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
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
from explain import GradCAM, render_gradcam_overlay
from train_unet import compute_binary_dice_iou, load_trained_unet, render_outline_overlay
from utils.repro import write_metrics_json


def compute_agreement_on_indices(
    clf_model: torch.nn.Module,
    gradcam: GradCAM,
    unet_model: torch.nn.Module,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray,
    in_channels: int,
    image_size: int,
    cam_thresh: float,
    unet_thresh: float,
    device: torch.device,
    desc: str = "Computing agreement",
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx in tqdm(indices, desc=desc):
        img_01 = dataset["images"][idx].astype(np.float32) / 255.0
        true_lbl = int(dataset["labels"][idx])
        pid = str(dataset["pids"][idx])

        clf_in = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
        heatmap_01, pred_lbl, probs = gradcam.generate(
            clf_in, target_class=None, out_size=(image_size, image_size)
        )

        unet_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
        with torch.no_grad():
            seg_prob = torch.sigmoid(unet_model(unet_in))[0, 0].cpu().numpy()

        cam_bin = (heatmap_01 >= cam_thresh).astype(np.uint8)
        unet_bin = (seg_prob >= unet_thresh).astype(np.uint8)
        _, iou = compute_binary_dice_iou(cam_bin, unet_bin)

        records.append(
            {
                "idx": int(idx),
                "pid": pid,
                "true_label": true_lbl,
                "pred_label": int(pred_lbl),
                "correct": bool(pred_lbl == true_lbl),
                "confidence": float(probs[pred_lbl]),
                "agreement_iou": float(iou),
                "unet_mask_pixels": int(unet_bin.sum()),
                "cam_mask_pixels": int(cam_bin.sum()),
            }
        )
    return records


def select_disagreement_threshold_on_validation(
    val_records: list[dict[str, Any]],
) -> tuple[float, str]:
    """Select IoU disagreement threshold strictly on validation data.

    Flags a slice as 'disagreeing' when agreement_iou < tau.
    Evaluates positive candidate thresholds (always >= 1e-4 so zero-overlap slices
    can be flagged) to maximize Youden's J (sensitivity + specificity - 1) for
    detecting misclassified validation slices while avoiding degenerate 0%/100% splits.
    """
    ious = np.array([r["agreement_iou"] for r in val_records], dtype=np.float64)
    errors = np.array([not r["correct"] for r in val_records], dtype=bool)

    positive_ious = ious[ious > 0.0]
    if len(positive_ious) == 0:
        return 0.01, "Fallback tau=0.01 (no positive validation IoU overlaps observed)"

    raw_candidates = np.concatenate(
        [
            np.array([1e-4]),
            np.quantile(positive_ious, np.linspace(0.05, 0.90, 35)),
        ]
    )
    candidates = np.unique(raw_candidates)

    if errors.sum() == 0 or (~errors).sum() == 0:
        tau = float(max(1e-4, np.quantile(positive_ious, 0.25)))
        return round(tau, 4), "25th percentile of positive validation IoUs (fallback)"

    best_tau = 1e-4
    best_j = -2.0
    found_non_degenerate = False

    for cand in candidates:
        flagged = ious < cand
        flag_rate = float(flagged.mean())
        if flag_rate < 0.05 or flag_rate > 0.95:
            continue
        found_non_degenerate = True
        tpr = float((flagged & errors).sum() / max(errors.sum(), 1))
        tnr = float(((~flagged) & (~errors)).sum() / max((~errors).sum(), 1))
        j_stat = tpr + tnr - 1.0
        if j_stat > best_j:
            best_j = j_stat
            best_tau = float(cand)

    if not found_non_degenerate:
        best_tau = 1e-4
        best_j = 0.0
        return (
            round(best_tau, 4),
            "Non-zero overlap rule (tau=0.0001: zero IoU flagged as disagreement)",
        )

    return (
        round(best_tau, 4),
        f"Maximized Youden's J ({best_j:.3f}) on validation errors over positive IoU thresholds",
    )


def summarize_agreement(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    ious = np.array([r["agreement_iou"] for r in records], dtype=np.float64)
    correct = np.array([r["correct"] for r in records], dtype=bool)
    agree = ious >= threshold
    disagree = ~agree

    acc_agree = float(correct[agree].mean()) if agree.any() else None
    acc_disagree = float(correct[disagree].mean()) if disagree.any() else None
    err_rate_agree = (1.0 - acc_agree) if acc_agree is not None else None
    err_rate_disagree = (1.0 - acc_disagree) if acc_disagree is not None else None

    iou_correct = float(ious[correct].mean()) if correct.any() else 0.0
    iou_incorrect = float(ious[~correct].mean()) if (~correct).any() else 0.0

    return {
        "num_slices": len(records),
        "disagreement_threshold_iou": threshold,
        "overall_mean_iou": round(float(ious.mean()), 4) if len(ious) else 0.0,
        "overall_median_iou": round(float(np.median(ious)), 4) if len(ious) else 0.0,
        "agree_count": int(agree.sum()),
        "agree_percent": round(100.0 * float(agree.mean()), 2) if len(ious) else 0.0,
        "disagree_count": int(disagree.sum()),
        "disagree_percent": round(100.0 * float(disagree.mean()), 2) if len(ious) else 0.0,
        "accuracy_when_agree": round(acc_agree, 4) if acc_agree is not None else None,
        "accuracy_when_disagree": round(acc_disagree, 4) if acc_disagree is not None else None,
        "error_rate_when_agree": round(err_rate_agree, 4) if err_rate_agree is not None else None,
        "error_rate_when_disagree": round(err_rate_disagree, 4) if err_rate_disagree is not None else None,
        "mean_iou_correct_predictions": round(iou_correct, 4),
        "mean_iou_incorrect_predictions": round(iou_incorrect, 4),
    }


def save_agreement_visualizations(
    clf_model: torch.nn.Module,
    gradcam: GradCAM,
    unet_model: torch.nn.Module,
    dataset: dict[str, np.ndarray],
    test_records: list[dict[str, Any]],
    threshold: float,
    in_channels: int,
    image_size: int,
    cam_thresh: float,
    unet_thresh: float,
    class_names: list[str],
    device: torch.device,
    out_path: Path,
    n_samples: int = 6,
) -> None:
    # Pick a balanced mix of high-agreement and low-agreement test slices
    sorted_recs = sorted(test_records, key=lambda r: r["agreement_iou"])
    half = max(1, n_samples // 2)
    chosen = sorted_recs[:half] + sorted_recs[-half:]
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 4, figsize=(12, 2.9 * len(chosen)), dpi=150)
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, rec in enumerate(chosen):
        idx = rec["idx"]
        img_01 = dataset["images"][idx].astype(np.float32) / 255.0
        clf_in = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
        hm_01, _, _ = gradcam.generate(clf_in, target_class=None, out_size=(image_size, image_size))

        unet_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
        with torch.no_grad():
            seg_bin = (torch.sigmoid(unet_model(unet_in))[0, 0].cpu().numpy() >= unet_thresh).astype(np.uint8)

        cam_bin = (hm_01 >= cam_thresh).astype(np.uint8)
        status = "AGREE" if rec["agreement_iou"] >= threshold else "DISAGREE"
        true_c = class_names[rec["true_label"]]
        pred_c = class_names[rec["pred_label"]]

        axes[row, 0].imshow(img_01, cmap="gray")
        axes[row, 0].set_title(f"Original (PID {rec['pid']})\nTrue: {true_c} | Pred: {pred_c}", fontsize=8.5)
        axes[row, 0].axis("off")

        axes[row, 1].imshow(render_gradcam_overlay(img_01, hm_01))
        axes[row, 1].set_title("Grad-CAM Overlay", fontsize=8.5)
        axes[row, 1].axis("off")

        axes[row, 2].imshow(render_outline_overlay(img_01, seg_bin))
        axes[row, 2].set_title("U-Net Predicted Outline", fontsize=8.5)
        axes[row, 2].axis("off")

        axes[row, 3].imshow(img_01, cmap="gray")
        if seg_bin.any():
            axes[row, 3].contour(seg_bin, levels=[0.5], colors=["#00E5FF"], linewidths=1.3)
        if cam_bin.any():
            axes[row, 3].contour(cam_bin, levels=[0.5], colors=["#FF5252"], linewidths=1.2)
        axes[row, 3].set_title(
            f"{status} | IoU={rec['agreement_iou']:.3f}\n(U-Net: cyan, CAM: red)", fontsize=8.5
        )
        axes[row, 3].axis("off")

    fig.suptitle("Grad-CAM vs U-Net Spatial Agreement Examples (Unseen Test Patients)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])

    best_clf_path = models_dir / "best_classifier.pt"
    unet_path = models_dir / "unet_best.pt"

    if not unet_path.exists():
        print(
            f"U-Net model not found at {unet_path}. "
            "Skipping optional Stage 8 (Model Agreement Analysis) gracefully."
        )
        return 0

    if not best_clf_path.exists():
        raise FileNotFoundError(
            f"Best classifier not found at {best_clf_path}. Run train_classifier.py first."
        )

    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    clf_model, clf_ckpt = load_trained_classifier(best_clf_path, cfg, device)
    unet_model, _ = load_trained_unet(unet_path, cfg, device)

    in_channels = int(clf_ckpt["model_meta"]["in_channels"])
    image_size = int(cfg["dataset"]["image_size"])
    class_names = list(cfg["dataset"]["class_names"])
    cam_thresh = float(cfg["agreement"]["gradcam_threshold"])
    unet_thresh = float(cfg["agreement"]["unet_threshold"])

    gradcam = GradCAM(clf_model, clf_model.get_gradcam_target_layer())
    try:
        # 1. Select disagreement threshold STRICTLY on validation set
        val_idx = np.asarray(patient_splits["val_idx"], dtype=np.int64)
        val_records = compute_agreement_on_indices(
            clf_model,
            gradcam,
            unet_model,
            dataset,
            val_idx,
            in_channels,
            image_size,
            cam_thresh,
            unet_thresh,
            device,
            desc="Validation agreement",
        )
        threshold, selection_note = select_disagreement_threshold_on_validation(val_records)
        val_summary = summarize_agreement(val_records, threshold)

        # 2. Evaluate on unseen test patients
        test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)
        test_records = compute_agreement_on_indices(
            clf_model,
            gradcam,
            unet_model,
            dataset,
            test_idx,
            in_channels,
            image_size,
            cam_thresh,
            unet_thresh,
            device,
            desc="Test agreement",
        )
        test_summary = summarize_agreement(test_records, threshold)

        save_agreement_visualizations(
            clf_model=clf_model,
            gradcam=gradcam,
            unet_model=unet_model,
            dataset=dataset,
            test_records=test_records,
            threshold=threshold,
            in_channels=in_channels,
            image_size=image_size,
            cam_thresh=cam_thresh,
            unet_thresh=unet_thresh,
            class_names=class_names,
            device=device,
            out_path=vis_dir / "agreement_samples.png",
            n_samples=int(cfg["agreement"]["samples_to_save"]),
        )
    finally:
        gradcam.remove_hooks()

    # Honest interpretation
    er_dis = test_summary["error_rate_when_disagree"]
    er_agr = test_summary["error_rate_when_agree"]
    if er_dis is None or er_agr is None:
        finding = (
            "All test slices fell on one side of the validation-selected IoU threshold; "
            "spatial agreement between coarse Grad-CAM and fine-grained U-Net masks did not "
            "separate correct from incorrect predictions."
        )
    else:
        err_diff = er_dis - er_agr
        if err_diff > 0.03:
            finding = (
                f"On unseen test slices, disagreeing predictions had a higher classification error rate "
                f"({er_dis*100:.1f}%) than agreeing predictions ({er_agr*100:.1f}%), suggesting spatial "
                "disagreement can serve as an auxiliary warning signal—though it is neither necessary "
                "nor sufficient for correctness."
            )
        elif err_diff < -0.03:
            finding = (
                f"On unseen test slices, disagreeing predictions had a lower error rate "
                f"({er_dis*100:.1f}%) than agreeing predictions ({er_agr*100:.1f}%). This highlights that "
                "coarse Grad-CAM attention often uses surrounding anatomical landmarks rather than "
                "strictly the segmented tumor core."
            )
        else:
            finding = (
                f"On unseen test slices, error rates were similar for agreeing ({er_agr*100:.1f}%) "
                f"and disagreeing ({er_dis*100:.1f}%) predictions. Agreement between Grad-CAM and U-Net "
                "therefore provides limited error-detection power on its own."
            )

    agreement_threshold_payload = {
        "classifier_model": clf_ckpt["model_name"],
        "disagreement_threshold_iou": threshold,
        "gradcam_threshold": cam_thresh,
        "unet_threshold": unet_thresh,
        "selection_split": "validation_only",
        "selection_method": selection_note,
        "disclaimer": (
            "Agreement between Grad-CAM and U-Net does NOT prove that a classification "
            "prediction is correct or clinically reliable."
        ),
    }
    write_metrics_json(models_dir / "agreement_threshold.json", agreement_threshold_payload, config=cfg, script="agreement.py")

    full_report = {
        **agreement_threshold_payload,
        "validation_summary": val_summary,
        "test_summary": test_summary,
        "honest_finding": finding,
    }
    write_metrics_json(metrics_dir / "agreement_analysis.json", full_report, config=cfg, script="agreement.py")

    acc_a_str = f"{test_summary['accuracy_when_agree']:.4f}" if test_summary["accuracy_when_agree"] is not None else "N/A"
    acc_d_str = f"{test_summary['accuracy_when_disagree']:.4f}" if test_summary["accuracy_when_disagree"] is not None else "N/A"
    print("\n" + "=" * 72)
    print("GRAD-CAM VS U-NET AGREEMENT ANALYSIS")
    print("=" * 72)
    print(f"Validation-selected disagreement threshold (IoU < tau): tau = {threshold:.4f}")
    print(
        f"Test overall mean IoU: {test_summary['overall_mean_iou']:.4f} | "
        f"Agree: {test_summary['agree_percent']:.1f}% (n={test_summary['agree_count']}, Acc={acc_a_str}) | "
        f"Disagree: {test_summary['disagree_percent']:.1f}% (n={test_summary['disagree_count']}, Acc={acc_d_str})"
    )
    print(f"Finding: {finding}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
