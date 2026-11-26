"""Stage 8 & Phase 4: Interpretable CAM-to-U-Net Agreement Analysis (Energy-in-Mask + IoU).

Computes:
1. Interpretable agreement score = share of CAM energy falling inside the U-Net predicted tumor region.
2. Legacy binary IoU agreement (preserved for backwards compatibility).
3. Validation-only threshold selection (Youden's J) for both scores.
4. Unseen test evaluation with agreeing vs disagreeing accuracy, error-rate ratio, and
   95% patient-clustered bootstrap confidence intervals.

IMPORTANT NOTE: Spatial agreement between CAM attention and U-Net does NOT prove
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
from explain import BaseCAM, GradCAM, compute_energy_in_mask, create_cam, render_gradcam_overlay
from stats_utils import bootstrap_patient_statistic
from train_unet import compute_binary_dice_iou, load_trained_unet, render_outline_overlay
from utils.repro import set_all_seeds, write_metrics_json


def compute_agreement_on_indices(
    clf_model: torch.nn.Module,
    cam_obj: BaseCAM,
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
    for idx in tqdm(indices, desc=desc, leave=False):
        img_01 = dataset["images"][idx].astype(np.float32) / 255.0
        true_lbl = int(dataset["labels"][idx])
        pid = str(dataset["pids"][idx])

        clf_in = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
        heatmap_01, pred_lbl, probs = cam_obj.generate(
            clf_in, target_class=None, out_size=(image_size, image_size)
        )

        unet_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
        with torch.no_grad():
            seg_prob = torch.sigmoid(unet_model(unet_in))[0, 0].cpu().numpy()

        cam_bin = (heatmap_01 >= cam_thresh).astype(np.uint8)
        unet_bin = (seg_prob >= unet_thresh).astype(np.uint8)
        _, iou = compute_binary_dice_iou(cam_bin, unet_bin)
        energy_in_unet = compute_energy_in_mask(heatmap_01, unet_bin)

        records.append(
            {
                "idx": int(idx),
                "pid": pid,
                "true_label": true_lbl,
                "pred_label": int(pred_lbl),
                "correct": bool(pred_lbl == true_lbl),
                "confidence": float(probs[pred_lbl]),
                "agreement_iou": float(iou),
                "agreement_energy": float(energy_in_unet),
                "unet_mask_pixels": int(unet_bin.sum()),
                "cam_mask_pixels": int(cam_bin.sum()),
            }
        )
    return records


def select_threshold_youden_on_validation(
    val_records: list[dict[str, Any]],
    score_key: str = "agreement_energy",
) -> tuple[float, str]:
    """Select disagreement threshold (score < tau -> disagree) strictly on validation data via Youden's J."""
    scores = np.array([r[score_key] for r in val_records], dtype=np.float64)
    errors = np.array([not r["correct"] for r in val_records], dtype=bool)

    positive_scores = scores[scores > 0.0]
    if len(positive_scores) == 0:
        return 0.01, f"Fallback tau=0.01 (no positive validation {score_key} values observed)"

    raw_candidates = np.concatenate(
        [
            np.array([1e-4]),
            np.quantile(positive_scores, np.linspace(0.05, 0.90, 40)),
        ]
    )
    candidates = np.unique(raw_candidates)

    if errors.sum() == 0 or (~errors).sum() == 0:
        tau = float(max(1e-4, np.quantile(positive_scores, 0.25)))
        return round(tau, 4), f"25th percentile of positive validation {score_key} (fallback)"

    best_tau = 1e-4
    best_j = -2.0
    found = False
    for cand in candidates:
        flagged = scores < cand
        flag_rate = float(flagged.mean())
        if flag_rate < 0.10 or flag_rate > 0.90:
            continue
        found = True
        tpr = float((flagged & errors).sum() / max(errors.sum(), 1))
        tnr = float(((~flagged) & (~errors)).sum() / max((~errors).sum(), 1))
        j_stat = tpr + tnr - 1.0
        if j_stat > best_j:
            best_j = j_stat
            best_tau = float(cand)

    if not found:
        best_tau = float(np.median(positive_scores))
        return round(best_tau, 4), f"Median positive validation {score_key} (fallback)"

    return (
        round(best_tau, 4),
        f"Maximized Youden's J ({best_j:.3f}) on validation errors over {score_key}",
    )


def summarize_agreement_with_ci(
    records: list[dict[str, Any]],
    threshold: float,
    score_key: str = "agreement_energy",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    scores = np.array([r[score_key] for r in records], dtype=np.float64)
    correct = np.array([r["correct"] for r in records], dtype=bool)
    pids = np.array([r["pid"] for r in records], dtype=str)

    agree = scores >= threshold
    disagree = ~agree

    acc_agree = float(correct[agree].mean()) if agree.any() else None
    acc_disagree = float(correct[disagree].mean()) if disagree.any() else None
    err_agree = (1.0 - acc_agree) if acc_agree is not None else None
    err_disagree = (1.0 - acc_disagree) if acc_disagree is not None else None

    if err_agree is not None and err_disagree is not None and err_agree > 1e-9:
        err_ratio: float | None = float(err_disagree / err_agree)
    else:
        err_ratio = None

    def _acc_agree_fn(idx: np.ndarray) -> float | None:
        m = agree[idx]
        return float(correct[idx][m].mean()) if m.any() else None

    def _acc_disagree_fn(idx: np.ndarray) -> float | None:
        m = disagree[idx]
        return float(correct[idx][m].mean()) if m.any() else None

    def _err_ratio_fn(idx: np.ndarray) -> float | None:
        ma = agree[idx]
        md = disagree[idx]
        if not ma.any() or not md.any():
            return None
        ea = 1.0 - float(correct[idx][ma].mean())
        ed = 1.0 - float(correct[idx][md].mean())
        if ea <= 1e-9:
            return None
        return float(ed / ea)

    ci_acc_agree = bootstrap_patient_statistic(_acc_agree_fn, pids, n_boot=n_boot, seed=seed, alpha=alpha)
    ci_acc_disagree = bootstrap_patient_statistic(_acc_disagree_fn, pids, n_boot=n_boot, seed=seed + 1, alpha=alpha)
    ci_err_ratio = bootstrap_patient_statistic(_err_ratio_fn, pids, n_boot=n_boot, seed=seed + 2, alpha=alpha)

    return {
        "score_key": score_key,
        "num_slices": len(records),
        "threshold": round(float(threshold), 4),
        "overall_mean_score": round(float(scores.mean()), 4) if len(scores) else 0.0,
        "overall_median_score": round(float(np.median(scores)), 4) if len(scores) else 0.0,
        "agree_count": int(agree.sum()),
        "agree_percent": round(100.0 * float(agree.mean()), 2) if len(scores) else 0.0,
        "disagree_count": int(disagree.sum()),
        "disagree_percent": round(100.0 * float(disagree.mean()), 2) if len(scores) else 0.0,
        "accuracy_when_agree": round(acc_agree, 4) if acc_agree is not None else None,
        "accuracy_when_agree_ci": ci_acc_agree,
        "accuracy_when_disagree": round(acc_disagree, 4) if acc_disagree is not None else None,
        "accuracy_when_disagree_ci": ci_acc_disagree,
        "error_rate_when_agree": round(err_agree, 4) if err_agree is not None else None,
        "error_rate_when_disagree": round(err_disagree, 4) if err_disagree is not None else None,
        "error_rate_ratio": round(err_ratio, 3) if err_ratio is not None else None,
        "error_rate_ratio_ci": ci_err_ratio,
        "mean_score_correct": round(float(scores[correct].mean()), 4) if correct.any() else 0.0,
        "mean_score_incorrect": round(float(scores[~correct].mean()), 4) if (~correct).any() else 0.0,
    }


def main() -> int:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_all_seeds(seed)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])

    best_clf_path = models_dir / "best_classifier.pt"
    unet_path = models_dir / "unet_best.pt"
    if not unet_path.exists():
        print(f"U-Net model not found at {unet_path}. Skipping agreement analysis.")
        return 0
    if not best_clf_path.exists():
        raise FileNotFoundError(f"Best classifier not found at {best_clf_path}.")

    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    clf_model, clf_ckpt = load_trained_classifier(best_clf_path, cfg, device)
    unet_model, _ = load_trained_unet(unet_path, cfg, device)

    in_channels = int(clf_ckpt["model_meta"]["in_channels"])
    image_size = int(cfg["dataset"]["image_size"])
    cam_thresh = float(cfg["agreement"]["gradcam_threshold"])
    unet_thresh = float(cfg["agreement"]["unet_threshold"])
    boot_cfg = cfg.get("bootstrap", {})
    n_boot = int(boot_cfg.get("n_boot", 2000))
    alpha = float(boot_cfg.get("alpha", 0.05))

    # Use validation-selected method for active classifier (fall back to hirescam/gradcam)
    cam_method = "gradcam"
    explain_choice_path = models_dir / "explain_choice.json"
    if explain_choice_path.exists():
        ec = json.loads(explain_choice_path.read_text(encoding="utf-8"))
        cam_method = str(ec.get("active_classifier_best_method") or ec.get("selected_method") or "gradcam")

    val_idx = np.asarray(patient_splits["val_idx"], dtype=np.int64)
    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)

    cam_obj = create_cam(cam_method, clf_model)
    try:
        val_recs = compute_agreement_on_indices(
            clf_model, cam_obj, unet_model, dataset, val_idx, in_channels, image_size, cam_thresh, unet_thresh, device,
            desc=f"Val agreement ({cam_method})",
        )
        test_recs = compute_agreement_on_indices(
            clf_model, cam_obj, unet_model, dataset, test_idx, in_channels, image_size, cam_thresh, unet_thresh, device,
            desc=f"Test agreement ({cam_method})",
        )
    finally:
        cam_obj.remove_hooks()

    # 1. New interpretable score: CAM energy inside U-Net mask
    tau_energy, energy_note = select_threshold_youden_on_validation(val_recs, score_key="agreement_energy")
    val_energy_sum = summarize_agreement_with_ci(val_recs, tau_energy, "agreement_energy", n_boot=n_boot, seed=seed, alpha=alpha)
    test_energy_sum = summarize_agreement_with_ci(test_recs, tau_energy, "agreement_energy", n_boot=n_boot, seed=seed + 10, alpha=alpha)

    # 2. Legacy IoU score (with same CAM method)
    tau_iou, iou_note = select_threshold_youden_on_validation(val_recs, score_key="agreement_iou")
    test_iou_sum = summarize_agreement_with_ci(test_recs, tau_iou, "agreement_iou", n_boot=n_boot, seed=seed + 20, alpha=alpha)

    # Explicit comparison with baseline Grad-CAM 4.2x finding
    err_ratio = test_energy_sum["error_rate_ratio"]
    ratio_ci = test_energy_sum["error_rate_ratio_ci"]
    ci_lo = ratio_ci.get("lower")
    ci_hi = ratio_ci.get("upper")
    if err_ratio is None:
        holds_note = (
            "Error-rate ratio was undefined (zero errors in one group); the earlier 4.2x finding "
            "cannot be confirmed with the new energy-in-mask score."
        )
    elif ci_lo is not None and ci_lo > 1.0:
        holds_note = (
            f"With the interpretable energy-in-mask score ({cam_method}, tau={tau_energy:.4f}), disagreeing slices "
            f"showed a {err_ratio:.2f}x higher error rate (95% patient-bootstrap CI: {ci_lo:.2f}x–{ci_hi:.2f}x) "
            "than agreeing slices. The directional effect holds (CI > 1.0), though magnitude differs from the legacy 4.2x IoU split."
        )
    else:
        holds_note = (
            f"With the interpretable energy-in-mask score ({cam_method}, tau={tau_energy:.4f}), the test error-rate ratio "
            f"is {err_ratio:.2f}x (95% patient-bootstrap CI: {ci_lo}–{ci_hi}), which includes 1.0 (or is weaker than 4.2x). "
            "Thus the earlier 4.2x IoU finding does NOT hold robustly as a strong standalone predictor once measured with energy-in-mask and patient-clustered CIs."
        )

    agreement_v2 = {
        "classifier_model": clf_ckpt["model_name"],
        "cam_method_used": cam_method,
        "primary_score": "cam_energy_in_unet_mask",
        "energy_threshold": tau_energy,
        "energy_threshold_selection": energy_note,
        "legacy_iou_threshold": tau_iou,
        "legacy_iou_selection": iou_note,
        "selection_split": "validation_only",
        "validation_energy_summary": val_energy_sum,
        "test_energy_summary": test_energy_sum,
        "test_iou_summary": test_iou_sum,
        "earlier_4_2x_finding_check": holds_note,
        "disclaimer": (
            "Spatial agreement between CAM attention and U-Net segmentation does NOT prove "
            "a classification prediction is correct or clinically reliable."
        ),
    }
    write_metrics_json(metrics_dir / "agreement_v2.json", agreement_v2, config=cfg, seed=seed, script="agreement.py")

    # Update agreement_threshold.json preserving old keys (disagreement_threshold_iou) AND adding new energy keys
    thresh_path = models_dir / "agreement_threshold.json"
    prev_iou_tau = 0.002
    if thresh_path.exists():
        try:
            prev_iou_tau = float(json.loads(thresh_path.read_text(encoding="utf-8")).get("disagreement_threshold_iou", 0.002))
        except Exception:
            pass

    thresh_payload = {
        "classifier_model": clf_ckpt["model_name"],
        "cam_method": cam_method,
        "disagreement_threshold_iou": prev_iou_tau,
        "disagreement_threshold_energy": tau_energy,
        "gradcam_threshold": cam_thresh,
        "unet_threshold": unet_thresh,
        "selection_split": "validation_only",
        "selection_method": energy_note,
        "disclaimer": agreement_v2["disclaimer"],
    }
    write_metrics_json(thresh_path, thresh_payload, config=cfg, seed=seed, script="agreement.py")

    print("\n" + "=" * 82)
    print(f"AGREEMENT V2 (Energy-in-U-Net-Mask, method={cam_method}, tau={tau_energy:.4f})")
    print("=" * 82)
    print(
        f"Test Agree:    {test_energy_sum['agree_percent']:5.2f}% (n={test_energy_sum['agree_count']}) | "
        f"Acc={test_energy_sum['accuracy_when_agree']} "
        f"(95% CI {test_energy_sum['accuracy_when_agree_ci']['lower']}–{test_energy_sum['accuracy_when_agree_ci']['upper']})"
    )
    print(
        f"Test Disagree: {test_energy_sum['disagree_percent']:5.2f}% (n={test_energy_sum['disagree_count']}) | "
        f"Acc={test_energy_sum['accuracy_when_disagree']} "
        f"(95% CI {test_energy_sum['accuracy_when_disagree_ci']['lower']}–{test_energy_sum['accuracy_when_disagree_ci']['upper']})"
    )
    print(f"Error-rate ratio: {err_ratio} (95% CI {ci_lo}–{ci_hi})")
    print(f"Finding: {holds_note}")
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
