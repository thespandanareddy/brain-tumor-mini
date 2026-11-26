"""Stage 6: Prediction Confidence Assessment and Selective Classification.

Uses the classifier's maximum softmax probability to abstain ("Unsure") on
low-confidence predictions. The confidence threshold is selected STRICTLY on
validation data and evaluated on unseen test patients (slice-level and patient-level).

IMPORTANT NOTE: Maximum softmax probability is a heuristic confidence score,
NOT a mathematically calibrated probability of clinical correctness.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data_prep import (
    build_or_load_dataset,
    configure_cpu,
    load_config,
    resolve_path,
    save_or_load_splits,
)
from evaluate import (
    aggregate_patient_predictions,
    load_trained_classifier,
    predict_on_indices,
)
from utils.repro import write_metrics_json


def evaluate_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate selective classification metrics for a given softmax confidence threshold."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accepted = confidences >= threshold

    total = len(labels)
    n_accepted = int(accepted.sum())
    n_unsure = int(total - n_accepted)
    coverage = n_accepted / max(total, 1)
    unsure_rate = n_unsure / max(total, 1)

    if n_accepted > 0:
        acc_confident = float((preds[accepted] == labels[accepted]).mean())
    else:
        acc_confident = 0.0

    if n_unsure > 0:
        acc_unsure = float((preds[~accepted] == labels[~accepted]).mean())
    else:
        acc_unsure = 0.0

    overall_acc = float((preds == labels).mean()) if total > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "total_samples": int(total),
        "accepted_count": n_accepted,
        "unsure_count": n_unsure,
        "coverage_percent": round(100.0 * coverage, 2),
        "unsure_percent": round(100.0 * unsure_rate, 2),
        "confident_accuracy": round(acc_confident, 4),
        "unsure_subset_accuracy": round(acc_unsure, 4),
        "overall_unfiltered_accuracy": round(overall_acc, 4),
    }


def select_threshold_on_validation(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    min_coverage: float = 0.70,
    step: float = 0.02,
) -> tuple[float, list[dict[str, Any]]]:
    """Select confidence threshold strictly on validation predictions.

    Strategy: evaluate thresholds in [0.40, 0.98]. Among thresholds achieving
    coverage >= min_coverage, choose the one with highest confident accuracy
    (breaking ties by higher coverage). If none meet min_coverage, fall back
    to the highest threshold that achieves >= 50% coverage, or 0.50.
    """
    grid = np.arange(0.40, 0.99, step)
    table = [evaluate_threshold(val_probs, val_labels, float(t)) for t in grid]

    eligible = [row for row in table if row["coverage_percent"] >= min_coverage * 100.0]
    if not eligible:
        eligible = [row for row in table if row["coverage_percent"] >= 50.0]
    if not eligible:
        return 0.50, table

    # Maximize confident accuracy; if tied within 0.002, prefer higher coverage
    best_acc = max(r["confident_accuracy"] for r in eligible)
    near_best = [r for r in eligible if r["confident_accuracy"] >= best_acc - 0.002]
    chosen = max(near_best, key=lambda r: (r["coverage_percent"], r["confident_accuracy"]))
    return float(chosen["threshold"]), table


def save_accuracy_coverage_plot(
    val_table: list[dict[str, Any]],
    test_table: list[dict[str, Any]],
    selected_threshold: float,
    out_path: Path,
) -> None:
    val_cov = [r["coverage_percent"] for r in val_table if r["accepted_count"] > 0]
    val_acc = [r["confident_accuracy"] * 100.0 for r in val_table if r["accepted_count"] > 0]

    test_cov = [r["coverage_percent"] for r in test_table if r["accepted_count"] > 0]
    test_acc = [r["confident_accuracy"] * 100.0 for r in test_table if r["accepted_count"] > 0]

    sel_test = min(test_table, key=lambda r: abs(r["threshold"] - selected_threshold))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)

    # Panel 1: Accuracy vs Coverage
    axes[0].plot(val_cov, val_acc, marker="o", markersize=3.5, label="Validation", color="#4A90A4")
    axes[0].plot(test_cov, test_acc, marker="s", markersize=3.5, label="Unseen Test", color="#0E7C86")
    axes[0].scatter(
        [sel_test["coverage_percent"]],
        [sel_test["confident_accuracy"] * 100.0],
        color="#C0392B",
        s=75,
        zorder=5,
        label=f"Selected τ={selected_threshold:.2f} (Test)",
    )
    axes[0].set_title("Selective Accuracy vs Coverage", fontweight="bold")
    axes[0].set_xlabel("Accepted Predictions / Coverage (%)")
    axes[0].set_ylabel("Accuracy Among Confident Predictions (%)")
    axes[0].set_xlim(0, 105)
    axes[0].set_ylim(50, 103)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower left")

    # Panel 2: Threshold vs Test Accuracy & Coverage
    t_vals = [r["threshold"] for r in test_table]
    t_acc = [r["confident_accuracy"] * 100.0 for r in test_table]
    t_cov = [r["coverage_percent"] for r in test_table]
    axes[1].plot(t_vals, t_acc, label="Test Confident Accuracy (%)", color="#0E7C86", linewidth=2)
    axes[1].plot(t_vals, t_cov, label="Test Coverage (%)", color="#12263A", linestyle="--", linewidth=2)
    axes[1].axvline(
        selected_threshold,
        color="#C0392B",
        linestyle=":",
        linewidth=1.8,
        label=f"Selected τ={selected_threshold:.2f}",
    )
    axes[1].set_title("Effect of Confidence Threshold on Unseen Test Set", fontweight="bold")
    axes[1].set_xlabel("Softmax Confidence Threshold (τ)")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left")

    fig.suptitle("Prediction Confidence Assessment (Threshold Selected on Validation Only)", fontweight="bold")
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

    best_ckpt_path = models_dir / "best_classifier.pt"
    if not best_ckpt_path.exists():
        raise FileNotFoundError(
            f"Best classifier not found at {best_ckpt_path}. Run train_classifier.py first."
        )

    model, ckpt = load_trained_classifier(best_ckpt_path, cfg, device)
    model_name = ckpt["model_name"]
    in_channels = int(ckpt["model_meta"]["in_channels"])
    batch_size = int(cfg["training"]["batch_size"])

    min_cov = float(cfg["confidence"]["min_coverage"])
    step = float(cfg["confidence"]["threshold_grid_step"])

    # 1. Select threshold STRICTLY on validation set
    val_out = predict_on_indices(
        model, dataset, patient_splits["val_idx"], in_channels, batch_size, device
    )
    selected_tau, val_table = select_threshold_on_validation(
        val_out["probs"], val_out["labels"], min_coverage=min_cov, step=step
    )
    val_selected = evaluate_threshold(val_out["probs"], val_out["labels"], selected_tau)

    # 2. Evaluate strictly on unseen test set (slice-level and patient-level)
    test_out = predict_on_indices(
        model, dataset, patient_splits["test_idx"], in_channels, batch_size, device
    )
    test_selected_slice = evaluate_threshold(test_out["probs"], test_out["labels"], selected_tau)
    grid = np.arange(0.40, 0.99, step)
    test_table = [evaluate_threshold(test_out["probs"], test_out["labels"], float(t)) for t in grid]

    pat_agg = aggregate_patient_predictions(test_out["probs"], test_out["labels"], test_out["pids"])
    test_selected_patient = evaluate_threshold(pat_agg["probs"], pat_agg["labels"], selected_tau)

    # Save threshold artifact for Flask app (preserve any calibration/uncertainty extensions)
    conf_thresh_path = models_dir / "confidence_threshold.json"
    existing_extra: dict[str, Any] = {}
    if conf_thresh_path.exists():
        try:
            with open(conf_thresh_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for opt_k in ("recommended_uncertainty_signal", "recommended_signal_threshold", "temperature", "available_signals"):
                if opt_k in prev:
                    existing_extra[opt_k] = prev[opt_k]
        except Exception:
            pass

    threshold_payload = {
        "model_name": model_name,
        "confidence_threshold": round(selected_tau, 3),
        "selection_split": "validation_only",
        "min_coverage_constraint": min_cov,
        "calibration_note": (
            "Maximum softmax probability is NOT equivalent to a calibrated probability of "
            "correctness. Deep neural networks can still output high softmax probabilities on "
            "ambiguous or out-of-domain images."
        ),
        **existing_extra,
    }
    write_metrics_json(conf_thresh_path, threshold_payload, config=cfg, script="confidence.py")

    # Save full analysis JSON
    analysis = {
        "model_name": model_name,
        "selected_threshold": round(selected_tau, 3),
        "threshold_selection_method": (
            f"Grid search on validation data only (min validation coverage >= {min_cov*100:.0f}%), "
            "maximizing accuracy among confident predictions."
        ),
        "calibration_note": threshold_payload["calibration_note"],
        "validation_at_selected_threshold": val_selected,
        "test_slice_level_at_selected_threshold": test_selected_slice,
        "test_patient_level_at_selected_threshold": test_selected_patient,
        "test_accuracy_vs_coverage_table": test_table,
    }
    write_metrics_json(metrics_dir / "confidence_analysis.json", analysis, config=cfg, script="confidence.py")

    # Save accuracy-vs-coverage CSV
    csv_path = metrics_dir / "accuracy_vs_coverage.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(test_table[0].keys()))
        writer.writeheader()
        writer.writerows(test_table)

    save_accuracy_coverage_plot(
        val_table=val_table,
        test_table=test_table,
        selected_threshold=selected_tau,
        out_path=charts_dir / "accuracy_vs_coverage.png",
    )

    print("\n" + "=" * 72)
    print(f"CONFIDENCE ASSESSMENT RESULTS ({model_name})")
    print("=" * 72)
    print(f"Selected threshold (from validation ONLY): tau = {selected_tau:.2f}")
    print(
        f"Validation slice-level:   Confident Acc={val_selected['confident_accuracy']:.4f} | "
        f"Accepted={val_selected['coverage_percent']:.1f}% | Unsure={val_selected['unsure_percent']:.1f}%"
    )
    print(
        f"Test slice-level (n={test_selected_slice['total_samples']}): "
        f"Confident Acc={test_selected_slice['confident_accuracy']:.4f} "
        f"(vs unfiltered {test_selected_slice['overall_unfiltered_accuracy']:.4f}) | "
        f"Accepted={test_selected_slice['coverage_percent']:.1f}% | "
        f"Unsure={test_selected_slice['unsure_percent']:.1f}%"
    )
    print(
        f"Test patient-level (n={test_selected_patient['total_samples']}): "
        f"Confident Acc={test_selected_patient['confident_accuracy']:.4f} "
        f"(vs unfiltered {test_selected_patient['overall_unfiltered_accuracy']:.4f}) | "
        f"Accepted={test_selected_patient['coverage_percent']:.1f}% | "
        f"Unsure={test_selected_patient['unsure_percent']:.1f}%"
    )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
