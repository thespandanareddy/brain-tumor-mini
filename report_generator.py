"""Phase 8: Local Multi-Page A4 PDF Report Generator v2 (Matplotlib PdfPages).

Supports:
- Single-slice analyses (Page 1: Summary, verdict, raw + calibrated probabilities, uncertainty/gate,
  quantification table, provenance; Page 2: Visual panels + agreement & methodology notes).
- Multi-slice Patient Case analyses (Page 1: Patient-level aggregated summary, verdict, votes,
  probabilities, uncertainty statement, provenance; Page 2+: Per-slice breakdown table and
  representative slice visual panels).

Educational disclaimer appears on EVERY page.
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

INK = "#16202A"
MUTED = "#4F5D6B"
RULE = "#D9DDE1"
PANEL = "#F4F5F6"
ACCENT = "#0F5C7A"
OK = "#1E7B4F"
WARN = "#A15C07"
BAD = "#A32A2A"


def format_confidence_pct(prob: float | None) -> str:
    if prob is None:
        return "N/A"
    p = float(prob)
    if p >= 0.99995:
        return ">99.99%"
    return f"{p * 100.0:.2f}%"


def compute_verdict_text(
    unsure: bool,
    agreement: dict[str, Any] | None,
    status: str | None = None,
    gate_reason: str | None = None,
) -> tuple[str, str, str, str]:
    if status == "rejected":
        return (
            f"Input rejected by quality/OOD gate ({gate_reason or 'out_of_distribution'}). No tumor label issued.",
            "#FBEAEA",
            BAD,
            BAD,
        )
    if unsure:
        return (
            "Unsure: confidence is below the validation-selected abstention threshold. Manual review required.",
            "#FEF6E7",
            WARN,
            WARN,
        )
    if isinstance(agreement, dict):
        if agreement.get("disagree"):
            return (
                "Confident classification, but CAM explanation energy and U-Net mask show low overlap. Review recommended.",
                "#FBEAEA",
                BAD,
                BAD,
            )
        return (
            "Confident classification. Explanation map and predicted tumor outline overlap above threshold.",
            "#EBF5F0",
            OK,
            OK,
        )
    return (
        "Confident classification (optional segmentation/agreement unavailable).",
        "#EBF3F6",
        ACCENT,
        ACCENT,
    )


def _draw_page_footer(fig: plt.Figure, disclaimer: str, page_num: int, total_pages: int, meta_line: str) -> None:
    fig.text(0.06, 0.025, f"{disclaimer}  |  {meta_line}", fontsize=7.5, color=WARN, fontweight="bold")
    fig.text(0.94, 0.025, f"Page {page_num} / {total_pages}", fontsize=7.5, color=MUTED, ha="right")


def _draw_prob_bars(ax: plt.Axes, probs: dict[str, float] | None, cal_probs: dict[str, float] | None, pred_key: str) -> None:
    cls_keys = ["meningioma", "glioma", "pituitary"]
    cls_labels = ["Meningioma", "Glioma", "Pituitary"]
    y = np.arange(len(cls_keys))

    if not probs:
        ax.axis("off")
        ax.text(0.5, 0.5, "No probabilities\n(input rejected)", ha="center", va="center", color=MUTED, fontsize=9)
        return

    raw_vals = [float(probs.get(k, 0.0)) * 100.0 for k in cls_keys]
    if cal_probs:
        cal_vals = [float(cal_probs.get(k, 0.0)) * 100.0 for k in cls_keys]
        h = 0.34
        ax.barh(y - h / 2, raw_vals, height=h, color="#7A93A6", label="Raw softmax")
        ax.barh(y + h / 2, cal_vals, height=h, color=ACCENT, label="Calibrated")
        for idx, (rv, cv) in enumerate(zip(raw_vals, cal_vals)):
            ax.text(max(rv, cv) + 2.0, idx, f"{cv:.1f}% (raw {rv:.1f}%)", va="center", fontsize=6.8, color=INK)
        ax.legend(loc="lower right", fontsize=6.8, frameon=False)
    else:
        colors = [ACCENT if k == pred_key else "#8BA3B5" for k in cls_keys]
        bars = ax.barh(y, raw_vals, height=0.5, color=colors)
        for bar, k in zip(bars, cls_keys):
            ax.text(bar.get_width() + 2.0, bar.get_y() + bar.get_height() / 2, format_confidence_pct(probs.get(k, 0.0)), va="center", fontsize=7.2, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(cls_labels, fontsize=8.0, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="x", labelsize=7.2)
    ax.set_xlabel("Probability (%)", fontsize=7.6, color=MUTED)
    ax.set_title("Class Probabilities", fontsize=9.0, fontweight="bold", color=INK, pad=5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _build_single_slice_pdf(
    analysis: dict[str, Any],
    project_name: str,
    disclaimer: str,
) -> bytes:
    buf = io.BytesIO()
    status = str(analysis.get("status") or ("unsure" if analysis.get("unsure") else "confident"))
    gate = analysis.get("gate") or {}
    label_key = str(analysis.get("label") or "").lower()
    display_label = CLASS_DISPLAY.get(label_key, label_key.capitalize()) if label_key else "None (Input Rejected)"
    confidence = analysis.get("confidence")
    cal_conf = analysis.get("calibrated_confidence")
    threshold = float(analysis.get("confidence_threshold", 0.92))
    unsure = bool(analysis.get("unsure", False))
    probs = analysis.get("probabilities")
    cal_probs = analysis.get("calibrated_probabilities")
    agreement = analysis.get("agreement")
    quant = analysis.get("quantification")
    unc = analysis.get("uncertainty") or {}
    mv = analysis.get("model_versions") or {}
    filename = str(analysis.get("filename") or "uploaded_mri")
    timestamp = str(analysis.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    cfg_hash = str(analysis.get("config_hash") or mv.get("config_hash") or "N/A")[:12]
    meta_line = f"Classifier: {mv.get('classifier', analysis.get('model_name', 'custom_cnn'))} | Config: {cfg_hash} | {timestamp}"

    with PdfPages(buf) as pdf:
        # ---- PAGE 1: Clinical-Style Structured Summary ----
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")
        gs1 = GridSpec(5, 3, figure=fig1, height_ratios=[0.78, 1.15, 1.05, 1.05, 0.72], hspace=0.38, wspace=0.30, left=0.06, right=0.94, top=0.95, bottom=0.07)

        ax_hdr = fig1.add_subplot(gs1[0, :])
        ax_hdr.axis("off")
        ax_hdr.text(0.0, 0.96, project_name, fontsize=15, fontweight="bold", color=INK, va="top")
        ax_hdr.text(0.0, 0.64, f"Single-Slice MRI Analysis Report  |  Input: {filename}  |  Generated: {timestamp}", fontsize=8.2, color=MUTED, va="top")
        v_msg, v_bg, v_fg, v_ec = compute_verdict_text(unsure, agreement, status=status, gate_reason=gate.get("reason"))
        ax_hdr.text(
            0.0, 0.18, f"VERDICT: {v_msg}", fontsize=8.3, fontweight="bold", color=v_fg, va="center",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=v_bg, edgecolor=v_ec, linewidth=0.9),
        )

        ax_pred = fig1.add_subplot(gs1[1, :2])
        ax_pred.axis("off")
        ax_pred.add_patch(plt.Rectangle((0, 0.02), 0.96, 0.96, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_pred.transAxes))
        ax_pred.text(0.035, 0.88, "Prediction Summary (3-Class Tumor Model — No Healthy Class)", fontsize=8.0, fontweight="bold", color=MUTED)
        ax_pred.text(0.035, 0.67, display_label, fontsize=15.0, fontweight="bold", color=INK)
        ax_pred.text(0.035, 0.46, f"Status: {status.upper()}   |   Threshold (val): {threshold*100:.0f}%", fontsize=8.3, fontweight="bold", color=v_fg)
        ax_pred.text(
            0.035, 0.28,
            f"Raw Max Softmax: {format_confidence_pct(confidence)}   |   Calibrated: {format_confidence_pct(cal_conf)}",
            fontsize=8.2, color=INK,
        )
        ax_pred.text(
            0.035, 0.08,
            f"Predictive Entropy: {unc.get('predictive_entropy', 'N/A')}   |   Temperature T={unc.get('temperature', 'N/A')}",
            fontsize=7.8, color=MUTED,
        )

        ax_prob = fig1.add_subplot(gs1[1, 2])
        _draw_prob_bars(ax_prob, probs, cal_probs, label_key)

        # Input Gate & Uncertainty Statement
        ax_gate = fig1.add_subplot(gs1[2, :])
        ax_gate.axis("off")
        ax_gate.add_patch(plt.Rectangle((0, 0.04), 1.0, 0.92, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_gate.transAxes))
        ax_gate.text(0.025, 0.84, "Input Quality Gate & Uncertainty Statement", fontsize=8.8, fontweight="bold", color=INK)
        gate_str = (
            f"Gate Status: {'ACCEPTED' if gate.get('accepted', True) else 'REJECTED'} "
            f"(reason={gate.get('reason') or 'none'}, Mahalanobis={gate.get('score')}, threshold={gate.get('threshold')})"
        )
        ax_gate.text(0.025, 0.62, gate_str, fontsize=8.0, color=INK)
        ax_gate.text(
            0.025, 0.16,
            "Uncertainty note: Softmax probabilities are temperature-scaled on validation logits (ECE improved on unseen test),\n"
            "yet high confidence can still occur under heavy noise, domain shift, or healthy brain scans (which are absent from training data).",
            fontsize=7.6, color=MUTED, va="bottom",
        )

        # Tumor Quantification Table
        ax_q = fig1.add_subplot(gs1[3, :])
        ax_q.axis("off")
        ax_q.add_patch(plt.Rectangle((0, 0.04), 1.0, 0.92, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_q.transAxes))
        ax_q.text(0.025, 0.84, "Predicted Tumor Mask Quantification (Approximate)", fontsize=8.8, fontweight="bold", color=INK)
        if isinstance(quant, dict):
            q_text = (
                f"Area (128x128 grid): {quant['area_px']} px ({quant['area_percent']:.2f}% of slice)   |   "
                f"Approx Area: {quant['area_mm2_approx']} mm² (equiv. dia. {quant['equivalent_diameter_mm_approx']} mm)\n"
                f"Centroid: ({quant['centroid_px']['x']}, {quant['centroid_px']['y']}) px   |   "
                f"Bounding Box: x=[{quant['bbox_px']['x_min']}, {quant['bbox_px']['x_max']}], y=[{quant['bbox_px']['y_min']}, {quant['bbox_px']['y_max']}]   |   "
                f"Coarse Quadrant: {quant['coarse_location']}\n"
                f"Spacing note: {quant['spacing_source']} (approximate; external upload spacing unknown)."
            )
            ax_q.text(0.025, 0.20, q_text, fontsize=7.9, color=INK, va="bottom", linespacing=1.45)
        else:
            ax_q.text(0.025, 0.48, "No predicted tumor pixels detected (empty mask, rejected input, or U-Net unavailable).", fontsize=8.0, color=MUTED)

        # Provenance & Model Versions
        ax_prov = fig1.add_subplot(gs1[4, :])
        ax_prov.axis("off")
        ax_prov.text(0.0, 0.86, "Model Provenance & Reproducibility", fontsize=8.6, fontweight="bold", color=INK)
        ax_prov.text(
            0.0, 0.16,
            f"Classifier: {mv.get('classifier', analysis.get('model_name'))}  |  "
            f"Segmentation: {mv.get('segmentation', 'N/A')}  |  "
            f"Explanation Method: {analysis.get('explanation_method', mv.get('explanation_method', 'gradcam'))}\n"
            f"Config SHA-256: {analysis.get('config_hash', 'N/A')}  |  Git Commit: {mv.get('git_commit', 'N/A')}  |  Analysis ID: {analysis.get('analysis_id', 'N/A')}",
            fontsize=7.6, color=MUTED, va="bottom", linespacing=1.45,
        )

        _draw_page_footer(fig1, disclaimer, 1, 2, meta_line)
        pdf.savefig(fig1)
        plt.close(fig1)

        # ---- PAGE 2: Visual Panels & Explanation Agreement ----
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=250, facecolor="white")
        gs2 = GridSpec(3, 3, figure=fig2, height_ratios=[0.45, 2.2, 1.35], hspace=0.32, wspace=0.22, left=0.06, right=0.94, top=0.95, bottom=0.07)

        ax_h2 = fig2.add_subplot(gs2[0, :])
        ax_h2.axis("off")
        ax_h2.text(0.0, 0.85, f"{project_name} — Visual Panels", fontsize=13.5, fontweight="bold", color=INK, va="top")
        ax_h2.text(0.0, 0.35, f"Input: {filename}  |  Explanation: {analysis.get('explanation_method', 'gradcam')}  |  Overlays: Predicted (#F5B83D)", fontsize=8.2, color=MUTED)

        orig_u8 = analysis.get("orig_u8")
        cam_rgb = analysis.get("gradcam_rgb")
        out_rgb = analysis.get("outline_rgb")

        orig_title = (
            f"1. MRI Slice ({orig_u8.shape[1]}x{orig_u8.shape[0]})"
            if isinstance(orig_u8, np.ndarray) and orig_u8.ndim >= 2
            else "1. MRI Slice"
        )
        for col, (arr, title, cmap) in enumerate([
            (orig_u8, orig_title, "gray"),
            (cam_rgb, f"2. Explanation ({analysis.get('explanation_method', 'CAM')})", None),
            (out_rgb, "3. U-Net Predicted Outline", None),
        ]):
            ax_im = fig2.add_subplot(gs2[1, col])
            if arr is not None:
                ax_im.imshow(arr, cmap=cmap, interpolation="lanczos")
            else:
                ax_im.set_facecolor("#0C0F12")
                ax_im.text(0.5, 0.5, "Not available", color="#B8C2CC", ha="center", va="center", fontsize=9, transform=ax_im.transAxes)
            ax_im.set_title(title, fontsize=9.0, fontweight="bold", color=INK, pad=6)
            ax_im.set_xticks([])
            ax_im.set_yticks([])

        ax_n2 = fig2.add_subplot(gs2[2, :])
        ax_n2.axis("off")
        ax_n2.add_patch(plt.Rectangle((0, 0.05), 1.0, 0.90, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_n2.transAxes))
        ax_n2.text(0.025, 0.86, "Explanation–Segmentation Agreement & Interpretation", fontsize=9.0, fontweight="bold", color=INK)
        if isinstance(agreement, dict):
            agr_line = (
                f"Status: {str(agreement.get('status', 'unknown')).upper()}  |  "
                f"CAM Energy Inside U-Net Mask: {agreement.get('energy_in_mask', 'N/A')} (threshold {agreement.get('energy_threshold', 'N/A')})  |  "
                f"Legacy Binary IoU: {agreement.get('iou', 'N/A')}"
            )
            ax_n2.text(0.025, 0.65, agr_line, fontsize=8.1, color=INK, fontweight="bold")
        else:
            ax_n2.text(0.025, 0.65, "Agreement unavailable (segmentation not run or input rejected).", fontsize=8.1, color=MUTED)
        ax_n2.text(
            0.025, 0.14,
            "- CAM saliency maps highlight approximate convolutional regions affecting the class logit; they are NOT tumor boundaries.\n"
            "- Spatial agreement between CAM and U-Net does not prove clinical correctness; our Phase 4 study showed energy-in-mask\n"
            "  agreement alone has wide patient-clustered confidence intervals and should only be treated as an auxiliary visual check.",
            fontsize=7.8, color=MUTED, va="bottom", linespacing=1.45,
        )

        _draw_page_footer(fig2, disclaimer, 2, 2, meta_line)
        pdf.savefig(fig2)
        plt.close(fig2)

    return buf.getvalue()


def _build_patient_case_pdf(
    analysis: dict[str, Any],
    project_name: str,
    disclaimer: str,
) -> bytes:
    buf = io.BytesIO()
    slices: list[dict[str, Any]] = analysis.get("slices", [])
    status = str(analysis.get("status", "unsure"))
    label_key = str(analysis.get("label") or "").lower()
    display_label = CLASS_DISPLAY.get(label_key, label_key.capitalize()) if label_key else "None (All Slices Rejected)"
    timestamp = str(analysis.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    mv = analysis.get("model_versions") or {}
    cfg_hash = str(analysis.get("config_hash") or mv.get("config_hash") or "N/A")[:12]
    meta_line = f"Patient Case ({len(slices)} slices) | Classifier: {mv.get('classifier', 'custom_cnn')} | Config: {cfg_hash}"

    # Determine pages: Page 1 (Summary), Page 2 (Per-Slice Table), Page 3 (Representative Slices)
    total_pages = 3 if any(s.get("_orig_u8") is not None for s in slices) else 2

    with PdfPages(buf) as pdf:
        # ---- PAGE 1: Patient-Level Summary ----
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")
        gs1 = GridSpec(4, 3, figure=fig1, height_ratios=[0.78, 1.25, 1.05, 0.85], hspace=0.38, wspace=0.30, left=0.06, right=0.94, top=0.95, bottom=0.07)

        ax_h = fig1.add_subplot(gs1[0, :])
        ax_h.axis("off")
        ax_h.text(0.0, 0.96, project_name, fontsize=15, fontweight="bold", color=INK, va="top")
        ax_h.text(0.0, 0.64, f"Multi-Slice Patient Case Report  |  Case: {analysis.get('case_title', 'Uploaded Patient Study')}  |  Generated: {timestamp}", fontsize=8.2, color=MUTED, va="top")
        v_msg, v_bg, v_fg, v_ec = compute_verdict_text(bool(analysis.get("unsure")), None, status=status)
        ax_h.text(
            0.0, 0.18, f"PATIENT VERDICT: {v_msg}", fontsize=8.3, fontweight="bold", color=v_fg, va="center",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=v_bg, edgecolor=v_ec, linewidth=0.9),
        )

        ax_p = fig1.add_subplot(gs1[1, :2])
        ax_p.axis("off")
        ax_p.add_patch(plt.Rectangle((0, 0.02), 0.96, 0.96, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_p.transAxes))
        ax_p.text(0.035, 0.88, "Patient-Level Aggregated Classification (Mean Softmax Across Accepted Slices)", fontsize=7.9, fontweight="bold", color=MUTED)
        ax_p.text(0.035, 0.68, display_label, fontsize=15.0, fontweight="bold", color=INK)
        ax_p.text(0.035, 0.48, f"Status: {status.upper()}   |   Accepted: {analysis.get('accepted_count', 0)} / {len(slices)}   |   Rejected: {analysis.get('rejected_count', 0)}", fontsize=8.2, fontweight="bold", color=v_fg)
        ax_p.text(0.035, 0.30, f"Patient Confidence (raw): {format_confidence_pct(analysis.get('confidence'))}   |   Calibrated: {format_confidence_pct(analysis.get('calibrated_confidence'))}", fontsize=8.1, color=INK)
        votes = analysis.get("slice_vote_counts") or {}
        ax_p.text(0.035, 0.12, f"Per-Slice Argmax Votes: Meningioma={votes.get('meningioma', 0)}, Glioma={votes.get('glioma', 0)}, Pituitary={votes.get('pituitary', 0)}", fontsize=8.0, color=MUTED)

        ax_bar = fig1.add_subplot(gs1[1, 2])
        _draw_prob_bars(ax_bar, analysis.get("probabilities"), analysis.get("calibrated_probabilities"), label_key)

        ax_u = fig1.add_subplot(gs1[2, :])
        ax_u.axis("off")
        ax_u.add_patch(plt.Rectangle((0, 0.04), 1.0, 0.92, facecolor=PANEL, edgecolor=RULE, linewidth=0.9, transform=ax_u.transAxes))
        ax_u.text(0.025, 0.84, "Patient-Level Aggregation & Uncertainty Statement", fontsize=8.8, fontweight="bold", color=INK)
        ax_u.text(
            0.025, 0.16,
            "Patient-level probabilities average softmax outputs across all gate-accepted slices in the study, then take argmax.\n"
            "Averaging reduces single-slice variance (test patient accuracy 94.29% vs slice accuracy 90.62%, n=35 test patients),\n"
            "but small test-patient count (n=35) and absence of a healthy class remain key study limitations.",
            fontsize=7.9, color=MUTED, va="bottom", linespacing=1.45,
        )

        ax_pr = fig1.add_subplot(gs1[3, :])
        ax_pr.axis("off")
        ax_pr.text(0.0, 0.84, "Model Provenance", fontsize=8.6, fontweight="bold", color=INK)
        ax_pr.text(
            0.0, 0.22,
            f"Classifier: {mv.get('classifier')}  |  Segmentation: {mv.get('segmentation')}  |  Explanation: {mv.get('explanation_method')}\n"
            f"Config SHA-256: {analysis.get('config_hash', 'N/A')}  |  Git Commit: {mv.get('git_commit', 'N/A')}  |  Analysis ID: {analysis.get('analysis_id')}",
            fontsize=7.6, color=MUTED, va="bottom", linespacing=1.45,
        )

        _draw_page_footer(fig1, disclaimer, 1, total_pages, meta_line)
        pdf.savefig(fig1)
        plt.close(fig1)

        # ---- PAGE 2: Per-Slice Results Table ----
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")
        ax_t = fig2.add_axes([0.05, 0.08, 0.90, 0.85])
        ax_t.axis("off")
        fig2.text(0.06, 0.955, f"{project_name} — Per-Slice Findings Table ({len(slices)} slices)", fontsize=12.5, fontweight="bold", color=INK)

        col_labels = ["#", "Filename", "Status", "Prediction", "Raw Conf", "Cal Conf", "Tumor Area", "Gate"]
        rows_data = []
        for idx, s in enumerate(slices[:32], start=1):
            q = s.get("quantification")
            area_s = f"{q['area_percent']:.2f}%" if isinstance(q, dict) else "—"
            g = s.get("gate") or {}
            g_s = "OK" if g.get("accepted", False) else str(g.get("reason") or s.get("error") or "err")[:16]
            rows_data.append([
                str(idx),
                str(s.get("filename", ""))[:22],
                str(s.get("status", "error")),
                str(s.get("label") or "—"),
                format_confidence_pct(s.get("confidence")),
                format_confidence_pct(s.get("calibrated_confidence")),
                area_s,
                g_s,
            ])

        tbl = ax_t.table(
            cellText=rows_data,
            colLabels=col_labels,
            loc="upper center",
            cellLoc="left",
            colWidths=[0.05, 0.24, 0.11, 0.14, 0.11, 0.11, 0.11, 0.13],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.3)
        tbl.scale(1.0, 1.32)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor(RULE)
            if r == 0:
                cell.set_facecolor(INK)
                cell.set_text_props(color="white", fontweight="bold")
            elif r % 2 == 0:
                cell.set_facecolor(PANEL)

        _draw_page_footer(fig2, disclaimer, 2, total_pages, meta_line)
        pdf.savefig(fig2)
        plt.close(fig2)

        # ---- PAGE 3: Representative Slice Visualizations (up to 3 slices) ----
        if total_pages >= 3:
            vis_slices = [s for s in slices if s.get("_orig_u8") is not None][:3]
            fig3 = plt.figure(figsize=(8.27, 11.69), dpi=250, facecolor="white")
            fig3.text(0.06, 0.955, f"{project_name} — Representative Slice Overlays", fontsize=12.5, fontweight="bold", color=INK)
            gs3 = GridSpec(len(vis_slices), 3, figure=fig3, hspace=0.28, wspace=0.18, left=0.06, right=0.94, top=0.91, bottom=0.08)
            for row, s in enumerate(vis_slices):
                for col, (arr, title, cmap) in enumerate([
                    (s.get("_orig_u8"), f"Slice: {s.get('filename', '')[:20]}", "gray"),
                    (s.get("_cam_rgb"), f"Explanation ({s.get('label') or 'rejected'})", None),
                    (s.get("_out_rgb"), "U-Net Outline (#F5B83D)", None),
                ]):
                    ax = fig3.add_subplot(gs3[row, col])
                    if arr is not None:
                        ax.imshow(arr, cmap=cmap, interpolation="lanczos")
                    else:
                        ax.set_facecolor("#0C0F12")
                        ax.text(0.5, 0.5, "N/A", color="#B8C2CC", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(title, fontsize=8.2, fontweight="bold", color=INK)
                    ax.set_xticks([])
                    ax.set_yticks([])
            _draw_page_footer(fig3, disclaimer, 3, total_pages, meta_line)
            pdf.savefig(fig3)
            plt.close(fig3)

    return buf.getvalue()


def build_analysis_pdf_bytes(
    analysis: dict[str, Any],
    project_name: str,
    disclaimer: str = "Educational project. Not for medical diagnosis.",
) -> bytes:
    """Render either a single-slice or multi-slice patient-case analysis into a multi-page A4 PDF."""
    if analysis.get("is_patient_case"):
        return _build_patient_case_pdf(analysis, project_name=project_name, disclaimer=disclaimer)
    return _build_single_slice_pdf(analysis, project_name=project_name, disclaimer=disclaimer)
