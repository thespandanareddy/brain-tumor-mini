"""Phase 7A: Systematic Error Analysis on Unseen Test Patients and Slices.

Produces:
- Slice-level and patient-level confusion matrices (counts and row-normalised) + top confused pairs.
- Per-patient correctness table (n=35 unseen test patients, opaque case IDs).
- Full list of every misclassified patient and every misclassified slice with opaque IDs,
  raw & calibrated confidence, Unsure flag, tumor area %, CAM-U-Net agreement score, and
  purely data-derived factual notes (no medical speculation).
- Subgroup accuracy by GT tumor-size tertile and source image size (512x512 vs 256x256).
- Saved 4-panel failure figures under results/visualizations/failures/{case_id}.png.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import torch

from calibrate import collect_logits_on_indices, softmax_np
from data_prep import (
    build_or_load_dataset,
    configure_cpu,
    load_config,
    prepare_classifier_tensor,
    resolve_path,
    save_or_load_splits,
)
from evaluate import aggregate_patient_predictions, load_trained_classifier
from explain import compute_energy_in_mask, create_cam, render_gradcam_overlay
from train_unet import load_trained_unet
from utils.repro import set_all_seeds, write_metrics_json


def _row_normalize(cm: np.ndarray) -> list[list[float]]:
    out = []
    for row in cm:
        s = int(row.sum())
        out.append([round(float(v) / s, 4) if s > 0 else 0.0 for v in row])
    return out


def _top_confused_pairs(cm: np.ndarray, class_names: list[str]) -> list[dict[str, Any]]:
    pairs = []
    for i, true_c in enumerate(class_names):
        for j, pred_c in enumerate(class_names):
            if i == j:
                continue
            cnt = int(cm[i, j])
            if cnt > 0:
                pairs.append({"true_class": true_c, "predicted_class": pred_c, "count": cnt})
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs


def _build_factual_note(
    confidence: float,
    tau: float,
    tumor_area_pct: float,
    agreement_score: float | None,
    agree_tau: float | None,
    small_cutoff_pct: float,
    large_cutoff_pct: float,
) -> str:
    tags: list[str] = []
    if confidence < tau:
        tags.append(f"unsure (confidence {confidence*100:.1f}% < {tau*100:.0f}%)")
    else:
        tags.append(f"high-confidence error (confidence {confidence*100:.1f}%)")

    if tumor_area_pct <= small_cutoff_pct:
        tags.append(f"small tumor ({tumor_area_pct:.2f}% of slice)")
    elif tumor_area_pct >= large_cutoff_pct:
        tags.append(f"large tumor ({tumor_area_pct:.2f}% of slice)")
    else:
        tags.append(f"medium tumor ({tumor_area_pct:.2f}% of slice)")

    if agreement_score is not None and agree_tau is not None:
        if agreement_score < agree_tau:
            tags.append(f"low CAM-U-Net energy agreement ({agreement_score*100:.1f}%)")
        else:
            tags.append(f"CAM-U-Net energy agreement {agreement_score*100:.1f}%")

    return "; ".join(tags)


def _save_failure_figure(
    img_01: np.ndarray,
    cam_01: np.ndarray,
    pred_mask: np.ndarray | None,
    gt_mask: np.ndarray,
    title_text: str,
    cam_method: str,
    cmap_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 3.0), dpi=140)
    axes[0].imshow(img_01, cmap="gray")
    axes[0].set_title("MRI Slice", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(render_gradcam_overlay(img_01, cam_01, alpha=0.48, cmap_name=cmap_name))
    axes[1].set_title(f"Explanation ({cam_method})", fontsize=9, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(img_01, cmap="gray")
    if pred_mask is not None and pred_mask.any():
        axes[2].contour(pred_mask, levels=[0.5], colors=["#F5B83D"], linewidths=1.6)
        axes[2].set_title("U-Net Predicted Outline", fontsize=9, fontweight="bold")
    else:
        axes[2].set_title("U-Net Outline (empty)", fontsize=9, fontweight="bold")
    axes[2].axis("off")

    axes[3].imshow(img_01, cmap="gray")
    if gt_mask.any():
        axes[3].contour(gt_mask, levels=[0.5], colors=["#3DDC84"], linewidths=1.6)
    axes[3].set_title("Ground-Truth Outline", fontsize=9, fontweight="bold")
    axes[3].axis("off")

    fig.suptitle(title_text, fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_all_seeds(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])
    failures_vis_dir = vis_dir / "failures"
    failures_vis_dir.mkdir(parents=True, exist_ok=True)

    class_names = list(cfg["dataset"]["class_names"])
    batch_size = int(cfg["training"]["batch_size"])
    image_size = int(cfg["dataset"]["image_size"])
    unet_thresh = float(cfg["segmentation"]["mask_threshold"])

    # Load active classifier + optional temperature, CAM choice, U-Net, agreement threshold
    clf_model, clf_ckpt = load_trained_classifier(models_dir / "best_classifier.pt", cfg, device)
    model_name = str(clf_ckpt["model_name"])
    in_channels = int(clf_ckpt["model_meta"]["in_channels"])

    tau = 0.92
    if (models_dir / "confidence_threshold.json").exists():
        tau = float(json.loads((models_dir / "confidence_threshold.json").read_text(encoding="utf-8")).get("confidence_threshold", 0.92))

    temperature = 1.0
    if (models_dir / "temperature.json").exists():
        temperature = float(json.loads((models_dir / "temperature.json").read_text(encoding="utf-8")).get("temperature", 1.0))

    cam_method = "gradcam"
    cmap_name = str(cfg.get("explain_methods", {}).get("default_colormap", "inferno"))
    if (models_dir / "explain_choice.json").exists():
        ec = json.loads((models_dir / "explain_choice.json").read_text(encoding="utf-8"))
        cam_method = str(ec.get("active_classifier_best_method") or ec.get("selected_method") or "gradcam")

    agree_tau: float | None = None
    if (models_dir / "agreement_threshold.json").exists():
        at = json.loads((models_dir / "agreement_threshold.json").read_text(encoding="utf-8"))
        if "disagreement_threshold_energy" in at:
            agree_tau = float(at["disagreement_threshold_energy"])

    unet_model: torch.nn.Module | None = None
    if (models_dir / "unet_best.pt").exists():
        unet_model, _ = load_trained_unet(models_dir / "unet_best.pt", cfg, device)

    # Load original image shapes from metadata.json (for 512x512 vs 256x256 subgrouping)
    file_to_shape: dict[str, str] = {}
    meta_path = resolve_path(cfg["dataset"]["metadata_file"])
    if meta_path.exists():
        for rec in json.loads(meta_path.read_text(encoding="utf-8")):
            sh = rec.get("shape", [512, 512])
            file_to_shape[str(rec["file"])] = f"{sh[0]}x{sh[1]}"

    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)
    raw_out = collect_logits_on_indices(clf_model, dataset, test_idx, in_channels, batch_size, device)
    cal_probs = softmax_np(raw_out["logits"], temperature=temperature)

    slice_cm = confusion_matrix(raw_out["labels"], raw_out["preds"], labels=list(range(len(class_names))))
    pat_agg = aggregate_patient_predictions(raw_out["probs"], raw_out["labels"], raw_out["pids"])
    pat_agg_cal = aggregate_patient_predictions(cal_probs, raw_out["labels"], raw_out["pids"])
    pat_cm = confusion_matrix(pat_agg["labels"], pat_agg["preds"], labels=list(range(len(class_names))))

    # Compute GT tumor areas across all 480 test slices for tertile cutoffs
    gt_areas_pct = np.array([100.0 * float((dataset["masks"][i] > 0).mean()) for i in test_idx], dtype=np.float64)
    q1_pct, q2_pct = np.quantile(gt_areas_pct, [1.0 / 3.0, 2.0 / 3.0])

    # Map each unique test PID deterministically to an opaque patient case ID (TP-01..TP-35)
    pid_to_opaque = {pid: f"TP-{i + 1:02d}" for i, pid in enumerate(pat_agg["pids"])}

    # Build subgroup accuracies
    size_buckets: dict[str, list[bool]] = {"small": [], "medium": [], "large": []}
    res_buckets: dict[str, list[bool]] = defaultdict(list)
    pid_to_slice_positions: dict[str, list[int]] = defaultdict(list)

    for pos, ds_i in enumerate(test_idx):
        corr = bool(raw_out["preds"][pos] == raw_out["labels"][pos])
        ap = float(gt_areas_pct[pos])
        if ap <= q1_pct:
            size_buckets["small"].append(corr)
        elif ap <= q2_pct:
            size_buckets["medium"].append(corr)
        else:
            size_buckets["large"].append(corr)

        fname = str(dataset["files"][ds_i])
        res_key = file_to_shape.get(fname, "unknown")
        res_buckets[res_key].append(corr)
        pid_to_slice_positions[str(raw_out["pids"][pos])].append(pos)

    subgroups = {
        "by_tumor_size_tertile": {
            k: {
                "n_slices": len(v),
                "accuracy": round(float(np.mean(v)), 4) if v else None,
            }
            for k, v in size_buckets.items()
        },
        "tumor_size_tertile_cutoffs_pct": {
            "small_max": round(float(q1_pct), 2),
            "medium_max": round(float(q2_pct), 2),
        },
        "by_source_image_size": {
            k: {
                "n_slices": len(v),
                "accuracy": round(float(np.mean(v)), 4) if v else None,
            }
            for k, v in sorted(res_buckets.items())
        },
        "slice_orientation_note": (
            "Slice acquisition plane (axial/coronal/sagittal) is not recorded in the Figshare "
            "cjdata MATLAB fields and cannot be derived reliably without guessing; orientation "
            "subgrouping is therefore intentionally omitted."
        ),
    }

    # Pre-instantiate CAM for computing agreement + figures on misclassified cases
    cam_obj = create_cam(cam_method, clf_model)
    misclassified_slices: list[dict[str, Any]] = []
    misclassified_patients: list[dict[str, Any]] = []
    per_patient_table: list[dict[str, Any]] = []

    try:
        # 1. Per-slice errors (save figures for all misclassified slices so UI Failures page can display any case)
        fail_slice_counter = 0
        for pos, ds_i in enumerate(test_idx):
            true_i = int(raw_out["labels"][pos])
            pred_i = int(raw_out["preds"][pos])
            if pred_i == true_i:
                continue
            fail_slice_counter += 1
            case_id = f"fail_slice_{fail_slice_counter:03d}"
            pid = str(raw_out["pids"][pos])
            img_01 = dataset["images"][ds_i].astype(np.float32) / 255.0
            gt_mask = (dataset["masks"][ds_i] > 0).astype(np.uint8)
            area_pct = float(gt_areas_pct[pos])
            raw_conf = float(raw_out["probs"][pos, pred_i])
            cal_conf = float(cal_probs[pos, pred_i])
            unsure = bool(raw_conf < tau)

            inp = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
            hm_01, _, _ = cam_obj.generate(inp, target_class=pred_i, out_size=(image_size, image_size))

            pred_mask = None
            agree_score = None
            if unet_model is not None:
                u_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
                with torch.no_grad():
                    pred_mask = (torch.sigmoid(unet_model(u_in))[0, 0].cpu().numpy() >= unet_thresh).astype(np.uint8)
                agree_score = round(compute_energy_in_mask(hm_01, pred_mask), 4)

            note = _build_factual_note(raw_conf, tau, area_pct, agree_score, agree_tau, float(q1_pct), float(q2_pct))
            fig_rel = f"failures/{case_id}.png"
            _save_failure_figure(
                img_01,
                hm_01,
                pred_mask,
                gt_mask,
                title_text=(
                    f"{case_id} ({pid_to_opaque[pid]}) | True: {class_names[true_i]} | "
                    f"Pred: {class_names[pred_i]} ({raw_conf*100:.1f}%, cal {cal_conf*100:.1f}%)"
                ),
                cam_method=cam_method,
                cmap_name=cmap_name,
                out_path=failures_vis_dir / f"{case_id}.png",
            )

            misclassified_slices.append(
                {
                    "case_id": case_id,
                    "patient_case_id": pid_to_opaque[pid],
                    "level": "slice",
                    "true_class": class_names[true_i],
                    "predicted_class": class_names[pred_i],
                    "confidence": round(raw_conf, 4),
                    "calibrated_confidence": round(cal_conf, 4),
                    "unsure": unsure,
                    "tumor_area_percent": round(area_pct, 2),
                    "agreement_score": agree_score,
                    "source_image_size": file_to_shape.get(str(dataset["files"][ds_i]), "unknown"),
                    "factual_note": note,
                    "figure_file": fig_rel,
                }
            )

        # 2. Per-patient table + misclassified patients with representative slice figures
        fail_pat_counter = 0
        for p_idx, pid in enumerate(pat_agg["pids"]):
            opaque_pid = pid_to_opaque[pid]
            true_i = int(pat_agg["labels"][p_idx])
            pred_i = int(pat_agg["preds"][p_idx])
            raw_conf = float(pat_agg["probs"][p_idx, pred_i])
            cal_conf = float(pat_agg_cal["probs"][p_idx, pred_i])
            unsure = bool(raw_conf < tau)
            positions = pid_to_slice_positions[pid]
            n_sl = len(positions)
            n_sl_correct = sum(1 for pos in positions if int(raw_out["preds"][pos]) == int(raw_out["labels"][pos]))
            mean_area_pct = float(np.mean([gt_areas_pct[pos] for pos in positions]))

            per_patient_table.append(
                {
                    "patient_case_id": opaque_pid,
                    "n_slices": n_sl,
                    "slices_correct": n_sl_correct,
                    "slice_accuracy": round(n_sl_correct / max(n_sl, 1), 4),
                    "true_class": class_names[true_i],
                    "predicted_class": class_names[pred_i],
                    "correct": bool(pred_i == true_i),
                    "confidence": round(raw_conf, 4),
                    "calibrated_confidence": round(cal_conf, 4),
                    "unsure": unsure,
                    "mean_tumor_area_percent": round(mean_area_pct, 2),
                }
            )

            if pred_i == true_i:
                continue

            fail_pat_counter += 1
            case_id = f"fail_patient_{fail_pat_counter:02d}"
            # Choose representative slice with highest wrong-class confidence for this patient
            rep_pos = max(positions, key=lambda pos: float(raw_out["probs"][pos, pred_i]))
            rep_ds_i = int(test_idx[rep_pos])
            img_01 = dataset["images"][rep_ds_i].astype(np.float32) / 255.0
            gt_mask = (dataset["masks"][rep_ds_i] > 0).astype(np.uint8)

            inp = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
            hm_01, _, _ = cam_obj.generate(inp, target_class=pred_i, out_size=(image_size, image_size))

            pred_mask = None
            agree_score = None
            if unet_model is not None:
                u_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(device)
                with torch.no_grad():
                    pred_mask = (torch.sigmoid(unet_model(u_in))[0, 0].cpu().numpy() >= unet_thresh).astype(np.uint8)
                agree_score = round(compute_energy_in_mask(hm_01, pred_mask), 4)

            note = (
                f"{n_sl_correct}/{n_sl} slices correct; "
                + _build_factual_note(raw_conf, tau, mean_area_pct, agree_score, agree_tau, float(q1_pct), float(q2_pct))
            )
            fig_rel = f"failures/{case_id}.png"
            _save_failure_figure(
                img_01,
                hm_01,
                pred_mask,
                gt_mask,
                title_text=(
                    f"{case_id} ({opaque_pid}, {n_sl} slices) | True: {class_names[true_i]} | "
                    f"Pred: {class_names[pred_i]} ({raw_conf*100:.1f}%, cal {cal_conf*100:.1f}%)"
                ),
                cam_method=cam_method,
                cmap_name=cmap_name,
                out_path=failures_vis_dir / f"{case_id}.png",
            )

            misclassified_patients.append(
                {
                    "case_id": case_id,
                    "patient_case_id": opaque_pid,
                    "level": "patient",
                    "n_slices": n_sl,
                    "slices_correct": n_sl_correct,
                    "true_class": class_names[true_i],
                    "predicted_class": class_names[pred_i],
                    "confidence": round(raw_conf, 4),
                    "calibrated_confidence": round(cal_conf, 4),
                    "unsure": unsure,
                    "tumor_area_percent": round(mean_area_pct, 2),
                    "agreement_score": agree_score,
                    "factual_note": note,
                    "figure_file": fig_rel,
                }
            )
    finally:
        cam_obj.remove_hooks()

    payload = {
        "model_name": model_name,
        "cam_method_used": cam_method,
        "temperature_used": temperature,
        "confidence_threshold": tau,
        "class_names": class_names,
        "summary": {
            "total_test_slices": int(len(test_idx)),
            "misclassified_slice_count": len(misclassified_slices),
            "slice_accuracy": round(1.0 - len(misclassified_slices) / max(len(test_idx), 1), 4),
            "total_test_patients": int(len(pat_agg["pids"])),
            "misclassified_patient_count": len(misclassified_patients),
            "patient_accuracy": round(1.0 - len(misclassified_patients) / max(len(pat_agg["pids"]), 1), 4),
            "top_confused_pairs_slice": _top_confused_pairs(slice_cm, class_names),
            "top_confused_pairs_patient": _top_confused_pairs(pat_cm, class_names),
        },
        "confusion_matrices": {
            "slice_counts": slice_cm.tolist(),
            "slice_row_normalized": _row_normalize(slice_cm),
            "patient_counts": pat_cm.tolist(),
            "patient_row_normalized": _row_normalize(pat_cm),
        },
        "subgroups": subgroups,
        "per_patient_table": per_patient_table,
        "misclassified_patients": misclassified_patients,
        "misclassified_slices": misclassified_slices,
    }
    write_metrics_json(metrics_dir / "failure_cases.json", payload, config=cfg, seed=seed, script="error_analysis.py")

    print("\n" + "=" * 86)
    print(f"ERROR ANALYSIS SUMMARY ({model_name}, unseen test set)")
    print("=" * 86)
    print(
        f"Misclassified Patients: {len(misclassified_patients)} / {len(pat_agg['pids'])} | "
        f"Misclassified Slices: {len(misclassified_slices)} / {len(test_idx)}"
    )
    print("Misclassified Patients:")
    for mp in misclassified_patients:
        print(
            f"  - {mp['case_id']} ({mp['patient_case_id']}): true={mp['true_class']}, pred={mp['predicted_class']}, "
            f"conf={mp['confidence']:.4f}, cal={mp['calibrated_confidence']:.4f}, unsure={mp['unsure']} | {mp['factual_note']}"
        )
    print(f"Top confused slice pairs: {payload['summary']['top_confused_pairs_slice'][:3]}")
    print(f"Subgroups (size tertiles): {subgroups['by_tumor_size_tertile']}")
    print(f"Subgroups (source size):   {subgroups['by_source_image_size']}")
    print("=" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
