"""Part 6: Local PDF Analysis Report Generator using Matplotlib PdfPages.

Generates a clean, single-page PDF report containing:
1. Project name & report metadata
2. Uploaded preprocessed MRI slice
3. Predicted tumor category & Confident/Unsure status
4. Exact softmax confidence score (with calibration note)
5. Class probability distribution for Meningioma, Glioma, and Pituitary tumor
6. Grad-CAM attention overlay visualization
7. U-Net predicted tumor segmentation outline (when available) & spatial agreement
8. Active model & evaluation methodology summary
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.gridspec import GridSpec
import numpy as np

CLASS_DISPLAY = {
    "meningioma": "Meningioma",
    "glioma": "Glioma",
    "pituitary": "Pituitary Tumor",
}


def format_confidence_pct(prob: float) -> str:
    """Format softmax probability cleanly without misleadingly rounding to 100%."""
    p = float(prob)
    if p >= 0.99995:
        return ">99.99%"
    return f"{p * 100.0:.2f}%"


def compute_verdict_text(unsure: bool, agreement: dict[str, Any] | None) -> tuple[str, str, str, str]:
    """Compute single overall verdict message and badge colors (text, bg, fg, edge)."""
    if unsure:
        return (
            "Unsure. Please review this image with an expert.",
            "#FEF6E7",
            "#92580E",
            "#E9A23B",
        )
    if isinstance(agreement, dict):
        if agreement.get("disagree"):
            return (
                "Confident prediction, but the model's focus does not match the predicted tumor outline. Review recommended.",
                "#FDF0F0",
                "#9B2C2C",
                "#D96C6C",
            )
        return (
            "Confident prediction. Model focus and outline agree.",
            "#E6F6F1",
            "#0E624F",
            "#168B72",
        )
    return (
        "Confident prediction. Spatial agreement could not be assessed (optional U-Net unavailable).",
        "#E6F7F6",
        "#0E625F",
        "#16A6A1",
    )


def build_analysis_pdf_bytes(
    analysis: dict[str, Any],
    project_name: str,
    disclaimer: str = "Educational project. Not for medical diagnosis.",
) -> bytes:
    """Render an actual MRI prediction snapshot into a local PDF document (bytes)."""
    buf = io.BytesIO()

    label_key = str(analysis["label"]).lower()
    display_label = CLASS_DISPLAY.get(label_key, label_key.capitalize())
    confidence = float(analysis["confidence"])
    threshold = float(analysis["confidence_threshold"])
    unsure = bool(analysis["unsure"])
    probs: dict[str, float] = analysis["probabilities"]
    model_name = str(analysis.get("model_name") or "Trained Classifier")
    filename = str(analysis.get("filename") or "uploaded_mri")
    timestamp = str(analysis.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    agreement = analysis.get("agreement")

    orig_u8: np.ndarray = analysis["orig_u8"]
    gradcam_rgb: np.ndarray = analysis["gradcam_rgb"]
    outline_rgb: np.ndarray | None = analysis.get("outline_rgb")

    fig = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")  # A4 portrait
    gs = GridSpec(
        5,
        3,
        figure=fig,
        height_ratios=[0.82, 1.12, 1.55, 1.05, 0.86],
        hspace=0.40,
        wspace=0.34,
        left=0.06,
        right=0.94,
        top=0.95,
        bottom=0.05,
    )

    # --- 1. Header, Disclaimer & Overall Verdict ---
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.axis("off")
    ax_hdr.text(
        0.0,
        0.96,
        project_name,
        fontsize=15.5,
        fontweight="bold",
        color="#17263B",
        va="top",
    )
    ax_hdr.text(
        0.0,
        0.65,
        f"MRI Analysis Report   |   Input: {filename}   |   Generated: {timestamp}   |   {disclaimer}",
        fontsize=8.2,
        color="#718096",
        va="top",
    )
    verdict_msg, v_bg, v_fg, v_ec = compute_verdict_text(unsure, agreement)
    ax_hdr.text(
        0.0,
        0.20,
        f"OVERALL VERDICT: {verdict_msg}",
        fontsize=8.3,
        fontweight="bold",
        color=v_fg,
        va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=v_bg, edgecolor=v_ec, linewidth=0.9),
    )

    # --- 2. Prediction Summary Card (Left 2 cols) + Probability Bars (Right 1 col) ---
    ax_pred = fig.add_subplot(gs[1, :2])
    ax_pred.axis("off")

    status_text = "UNSURE (Below Threshold)" if unsure else "CONFIDENT (Above Threshold)"
    status_bg = "#FEF3C7" if unsure else "#D1FAE5"
    status_fg = "#92400E" if unsure else "#065F46"
    status_ec = "#F59E0B" if unsure else "#10B981"

    ax_pred.add_patch(
        plt.Rectangle(
            (0.0, 0.02),
            0.94,
            0.96,
            facecolor="#F7F9FC",
            edgecolor="#D5DFE9",
            linewidth=1.0,
            transform=ax_pred.transAxes,
        )
    )
    ax_pred.text(0.035, 0.88, "PREDICTED TUMOR CATEGORY (3-CLASS MODEL)", fontsize=7.8, fontweight="bold", color="#4A6074")
    ax_pred.text(
        0.035,
        0.69,
        f"{display_label}{' (Unsure)' if unsure else ''}",
        fontsize=15.5,
        fontweight="bold",
        color="#12263A",
    )
    ax_pred.text(
        0.035,
        0.49,
        f"Status: {status_text}",
        fontsize=8.0,
        fontweight="bold",
        color=status_fg,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=status_bg, edgecolor=status_ec, linewidth=0.8),
    )
    ax_pred.text(
        0.035,
        0.31,
        f"Max Softmax: {format_confidence_pct(confidence)} (raw {confidence:.4f})  |  Threshold: {threshold*100:.0f}%",
        fontsize=8.2,
        fontweight="bold",
        color="#12263A",
    )
    ax_pred.text(
        0.035,
        0.09,
        "Note: Softmax confidence is not a calibrated probability of correctness.\n"
        "Predicts only among meningioma, glioma, and pituitary tumor (no healthy class).",
        fontsize=7.1,
        color="#4A6074",
    )

    ax_prob = fig.add_subplot(gs[1, 2])
    cls_keys = ["meningioma", "glioma", "pituitary"]
    cls_labels = ["Meningioma", "Glioma", "Pituitary"]
    cls_vals = [float(probs.get(k, 0.0)) * 100.0 for k in cls_keys]
    y_pos = np.arange(len(cls_labels))
    bar_colors = ["#0E7C86" if k == label_key else "#8BA3B5" for k in cls_keys]

    bars = ax_prob.barh(y_pos, cls_vals, color=bar_colors, height=0.52, edgecolor="#12263A", linewidth=0.5)
    ax_prob.set_yticks(y_pos)
    ax_prob.set_yticklabels(cls_labels, fontsize=8.0, color="#12263A")
    ax_prob.invert_yaxis()
    ax_prob.set_xlim(0, 138)
    ax_prob.set_xticks([0, 25, 50, 75, 100])
    ax_prob.tick_params(axis="x", labelsize=7.5)
    ax_prob.set_xlabel("Softmax (%)", fontsize=7.8, color="#4A6074")
    ax_prob.set_title("Class Probabilities", fontsize=9.2, fontweight="bold", color="#12263A", pad=6)
    ax_prob.grid(axis="x", linestyle="--", alpha=0.35)
    ax_prob.spines["top"].set_visible(False)
    ax_prob.spines["right"].set_visible(False)
    for bar, k in zip(bars, cls_keys):
        p = float(probs.get(k, 0.0))
        ax_prob.text(
            bar.get_width() + 2.5,
            bar.get_y() + bar.get_height() / 2.0,
            format_confidence_pct(p),
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="#12263A",
        )

    # --- 3. Three-Panel MRI Visualizations ---
    ax_img1 = fig.add_subplot(gs[2, 0])
    ax_img1.imshow(orig_u8, cmap="gray")
    ax_img1.set_title("1. Uploaded MRI (128x128)", fontsize=9.5, fontweight="bold", color="#12263A", pad=6)
    ax_img1.set_xticks([])
    ax_img1.set_yticks([])

    ax_img2 = fig.add_subplot(gs[2, 1])
    ax_img2.imshow(gradcam_rgb)
    ax_img2.set_title("2. Grad-CAM Attention", fontsize=9.5, fontweight="bold", color="#12263A", pad=6)
    ax_img2.set_xticks([])
    ax_img2.set_yticks([])

    ax_img3 = fig.add_subplot(gs[2, 2])
    if outline_rgb is not None:
        ax_img3.imshow(outline_rgb)
        ax_img3.set_title("3. U-Net Predicted Outline", fontsize=9.5, fontweight="bold", color="#12263A", pad=6)
    else:
        ax_img3.set_facecolor("#0D1519")
        ax_img3.text(
            0.5,
            0.5,
            "U-Net Segmentation\nNot Available",
            ha="center",
            va="center",
            color="#9CB2BE",
            fontsize=9.5,
            fontweight="bold",
            transform=ax_img3.transAxes,
        )
        ax_img3.set_title("3. U-Net Segmentation", fontsize=9.5, fontweight="bold", color="#12263A", pad=6)
    ax_img3.set_xticks([])
    ax_img3.set_yticks([])

    # --- 4. Spatial Agreement & Explainability Notes ---
    ax_agr = fig.add_subplot(gs[3, :])
    ax_agr.axis("off")
    ax_agr.add_patch(
        plt.Rectangle(
            (0.0, 0.04),
            1.0,
            0.92,
            facecolor="#F7F9FC",
            edgecolor="#D5DFE9",
            linewidth=1.0,
            transform=ax_agr.transAxes,
        )
    )
    ax_agr.text(0.025, 0.84, "EXPLAINABILITY & SEGMENTATION AGREEMENT SUMMARY", fontsize=8.5, fontweight="bold", color="#12263A")

    if isinstance(agreement, dict):
        agr_status = "DISAGREEMENT WARNING" if agreement.get("disagree") else "SPATIAL AGREEMENT"
        agr_color = "#991B1B" if agreement.get("disagree") else "#065F46"
        ax_agr.text(
            0.025,
            0.66,
            f"Grad-CAM vs. U-Net Status: {agr_status}   |   Overlap IoU: {float(agreement.get('iou', 0.0)):.4f} "
            f"(Threshold: {float(agreement.get('threshold', 0.0)):.4f})",
            fontsize=8.2,
            fontweight="bold",
            color=agr_color,
        )
        ax_agr.text(
            0.025,
            0.50,
            f"U-Net Predicted Tumor Area: {float(agreement.get('tumor_area_percent', 0.0)):.2f}% of slice",
            fontsize=8.0,
            color="#12263A",
        )
    else:
        ax_agr.text(
            0.025,
            0.62,
            "Optional U-Net segmentation model was not loaded; agreement analysis is unavailable for this run.",
            fontsize=8.3,
            color="#4A6074",
        )

    ax_agr.text(
        0.025,
        0.12,
        "Interpretation Guidance:\n"
        "- Grad-CAM highlights coarse convolutional regions influencing the classifier's output logits. It provides approximate\n"
        "  model attention (including surrounding anatomical context) and is NOT a clinically verified tumor boundary.\n"
        "- Spatial agreement between Grad-CAM and U-Net does not prove that the predicted category is clinically correct.",
        fontsize=7.6,
        color="#4A6074",
        va="bottom",
    )

    # --- 5. Model Information & Footer Disclaimer ---
    ax_meta = fig.add_subplot(gs[4, :])
    ax_meta.axis("off")
    ax_meta.text(0.0, 0.88, "MODEL & EVALUATION INFORMATION", fontsize=8.5, fontweight="bold", color="#12263A")
    ax_meta.text(
        0.0,
        0.34,
        f"Active Classifier: {model_name} (CPU Inference, 128x128 T1-CE MRI preprocessing)\n"
        f"Training Dataset: Figshare Brain Tumor Dataset by Jun Cheng (3,064 slices, 233 unique patients; 3 tumor categories)\n"
        f"Evaluation Protocol: Strict patient-wise splitting (GroupShuffleSplit, 0% patient overlap across train/val/test)\n"
        f"Optional Segmentation: {'LightUNet (271,693 parameters, Dice + BCE loss)' if outline_rgb is not None else 'Not loaded'}",
        fontsize=8.0,
        color="#12263A",
        va="center",
    )
    ax_meta.text(
        0.5,
        0.02,
        f"{disclaimer}  |  Generated locally with Python & Matplotlib (offline, CPU inference).",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#92580E",
    )

    with PdfPages(buf) as pdf:
        pdf.savefig(fig)
    plt.close(fig)
    return buf.getvalue()
