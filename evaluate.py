"""Stage 4 Evaluation: Slice-level, patient-level, and data-leakage comparison evaluation.

Evaluates trained Custom CNN and MobileNetV2 models on:
1. Unseen patient-wise test set (slice-level AND patient-level aggregated probabilities).
2. Random slice-wise test set (strictly for demonstrating data leakage).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from data_prep import (
    BrainTumorClassificationDataset,
    build_or_load_dataset,
    configure_cpu,
    load_config,
    resolve_path,
    save_or_load_splits,
    verify_patient_split,
)
from models import create_classifier
from stats_utils import bootstrap_ci, mcnemar_test
from utils.repro import set_all_seeds, write_metrics_json


def load_trained_classifier(
    ckpt_path: Path,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a saved classifier checkpoint onto CPU/device."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    # Avoid downloading ImageNet weights at inference/eval time since state_dict overwrites them
    model, _ = create_classifier(model_name, cfg, load_pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def predict_on_indices(
    model: nn.Module,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray | list[int],
    in_channels: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run inference on a given index list and return probabilities, preds, labels, and PIDs."""
    ds = BrainTumorClassificationDataset(
        images_u8=dataset["images"],
        labels=dataset["labels"],
        pids=dataset["pids"],
        indices=indices,
        in_channels=in_channels,
        is_train=False,
        aug_cfg={"enabled": False},
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    probs_list: list[np.ndarray] = []
    labels_list: list[int] = []
    pids_list: list[str] = []
    idx_list: list[int] = []

    model.eval()
    with torch.no_grad():
        for images, labels, pids, ds_indices in loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)
            labels_list.extend(labels.numpy().tolist())
            pids_list.extend(list(pids))
            idx_list.extend(ds_indices.numpy().tolist())

    all_probs = np.concatenate(probs_list, axis=0)
    all_preds = np.argmax(all_probs, axis=1)
    all_labels = np.asarray(labels_list, dtype=np.int64)
    return {
        "probs": all_probs,
        "preds": all_preds,
        "labels": all_labels,
        "pids": np.asarray(pids_list, dtype=str),
        "indices": np.asarray(idx_list, dtype=np.int64),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted precision, recall, F1, per-class metrics, and confusion matrix."""
    num_classes = len(class_names)
    labels_range = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_range, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_range, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_range, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_range)

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f1_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    return {
        "num_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(p_weighted), 4),
        "weighted_recall": round(float(r_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_patient_predictions(
    probs: np.ndarray,
    labels: np.ndarray,
    pids: np.ndarray,
) -> dict[str, Any]:
    """Aggregate slice predictions per patient by averaging softmax class probabilities."""
    pid_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    pid_labels: dict[str, list[int]] = defaultdict(list)

    for p_vec, lbl, pid in zip(probs, labels, pids):
        pid_probs[str(pid)].append(p_vec)
        pid_labels[str(pid)].append(int(lbl))

    unique_pids = sorted(pid_probs.keys())
    mean_probs = []
    true_labels = []
    slice_counts = []

    for pid in unique_pids:
        mean_p = np.mean(np.stack(pid_probs[pid], axis=0), axis=0)
        mean_probs.append(mean_p)
        # Majority true label (all slices of one patient share the same tumor type in this dataset)
        vals, counts = np.unique(pid_labels[pid], return_counts=True)
        true_labels.append(int(vals[np.argmax(counts)]))
        slice_counts.append(len(pid_probs[pid]))

    mean_probs_arr = np.stack(mean_probs, axis=0)
    preds_arr = np.argmax(mean_probs_arr, axis=1)
    labels_arr = np.asarray(true_labels, dtype=np.int64)
    return {
        "pids": unique_pids,
        "probs": mean_probs_arr,
        "preds": preds_arr,
        "labels": labels_arr,
        "slice_counts": slice_counts,
    }


def save_confusion_matrix_plot(
    cm: list[list[int]],
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    arr = np.asarray(cm, dtype=np.int64)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    im = ax.imshow(arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    display_names = [c.capitalize() for c in class_names]
    ax.set(
        xticks=np.arange(len(display_names)),
        yticks=np.arange(len(display_names)),
        xticklabels=display_names,
        yticklabels=display_names,
        ylabel="True Tumor Category",
        xlabel="Predicted Tumor Category",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            row_sum = arr[i].sum()
            pct = 100.0 * arr[i, j] / row_sum if row_sum > 0 else 0.0
            ax.text(
                j,
                i,
                f"{arr[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "#12263A",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_comparison_charts(
    eval_results: dict[str, Any],
    charts_dir: Path,
) -> None:
    # 1. Patient-wise model comparison (Slice-level vs Patient-level)
    patient_entries = eval_results.get("patient_wise", {})
    if patient_entries:
        model_names = list(patient_entries.keys())
        slice_acc = [patient_entries[m]["slice_level"]["accuracy"] * 100 for m in model_names]
        slice_f1 = [patient_entries[m]["slice_level"]["macro_f1"] * 100 for m in model_names]
        pat_acc = [patient_entries[m]["patient_level"]["accuracy"] * 100 for m in model_names]
        pat_f1 = [patient_entries[m]["patient_level"]["macro_f1"] * 100 for m in model_names]

        x = np.arange(len(model_names))
        width = 0.19
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
        b1 = ax.bar(x - 1.5 * width, slice_acc, width, label="Slice Accuracy (%)", color="#0E7C86")
        b2 = ax.bar(x - 0.5 * width, slice_f1, width, label="Slice Macro F1 (%)", color="#4A90A4")
        b3 = ax.bar(x + 0.5 * width, pat_acc, width, label="Patient Accuracy (%)", color="#12263A")
        b4 = ax.bar(x + 1.5 * width, pat_f1, width, label="Patient Macro F1 (%)", color="#5B7083")

        for bars in (b1, b2, b3, b4):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, 112)
        ax.set_title("Unseen Patient-Wise Test Performance: Slice-Level vs Patient-Level", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        plt.tight_layout()
        fig.savefig(charts_dir / "model_comparison.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Patient-wise vs Random Slice-wise Leakage Comparison
    random_entries = eval_results.get("random_slice_leakage_demo", {})
    common_models = [m for m in patient_entries if m in random_entries]
    if common_models:
        pat_slice_acc = [patient_entries[m]["slice_level"]["accuracy"] * 100 for m in common_models]
        rand_slice_acc = [random_entries[m]["slice_level"]["accuracy"] * 100 for m in common_models]

        x = np.arange(len(common_models))
        width = 0.32
        fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=150)
        b1 = ax.bar(x - width / 2, pat_slice_acc, width, label="Patient-Wise Split (Valid)", color="#0E7C86")
        b2 = ax.bar(
            x + width / 2,
            rand_slice_acc,
            width,
            label="Random Slice Split (Leaked - Invalid)",
            color="#B84A4A",
        )
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels(common_models)
        ax.set_ylabel("Slice-Level Test Accuracy (%)")
        ax.set_ylim(0, 112)
        ax.set_title("Data Leakage Impact: Patient-Wise vs Random Slice-Wise Split", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        plt.tight_layout()
        fig.savefig(charts_dir / "leakage_comparison.png", bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    cfg = load_config()
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, slice_splits = save_or_load_splits(cfg, dataset)

    # Re-verify patient-wise split strictly
    verify_patient_split(
        dataset["pids"],
        np.asarray(patient_splits["train_idx"], dtype=np.int64),
        np.asarray(patient_splits["val_idx"], dtype=np.int64),
        np.asarray(patient_splits["test_idx"], dtype=np.int64),
        verbose=True,
    )

    class_names = list(cfg["dataset"]["class_names"])
    batch_size = int(cfg["training"]["batch_size"])
    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])

    eval_summary: dict[str, Any] = {
        "class_names": class_names,
        "patient_wise": {},
        "random_slice_leakage_demo": {},
        "sanity_checks": [],
        "leakage_explanation": (
            "In the random slice-wise split, adjacent 2D MRI slices from the same patient "
            "appear in both training and test sets. Because nearby slices of the same brain "
            "and tumor are visually near-identical, models memorize patient-specific anatomy "
            "and achieve artificially inflated slice-level metrics. Patient-wise splitting "
            "evaluates true generalization to completely unseen patients."
        ),
    }

    csv_rows: list[dict[str, Any]] = []
    boot_cfg = cfg.get("bootstrap", {})
    n_boot = int(boot_cfg.get("n_boot", 2000))
    boot_alpha = float(boot_cfg.get("alpha", 0.05))
    boot_seed = int(boot_cfg.get("seed", cfg["project"]["random_seed"]))
    macro_f1_fn = lambda yt, yp: float(
        f1_score(yt, yp, labels=list(range(len(class_names))), average="macro", zero_division=0)
    )

    evaluation_ci: dict[str, Any] = {
        "n_boot": n_boot,
        "alpha": boot_alpha,
        "confidence_level": round(1.0 - boot_alpha, 4),
        "method": "Patient-clustered percentile bootstrap (patients with replacement; slices within resampled patients for slice level)",
        "models": {},
    }
    paired_slice_preds: dict[str, dict[str, np.ndarray]] = {}
    paired_patient_preds: dict[str, dict[str, Any]] = {}

    for model_name in ("custom_cnn", "mobilenet_v2"):
        # 1. Patient-wise evaluation (primary valid evaluation)
        pat_ckpt = models_dir / f"{model_name}_patient_best.pt"
        if pat_ckpt.exists():
            model, ckpt = load_trained_classifier(pat_ckpt, cfg, device)
            in_ch = int(ckpt["model_meta"]["in_channels"])

            slice_out = predict_on_indices(
                model, dataset, patient_splits["test_idx"], in_ch, batch_size, device
            )
            slice_metrics = compute_classification_metrics(
                slice_out["labels"], slice_out["preds"], class_names
            )

            pat_agg = aggregate_patient_predictions(
                slice_out["probs"], slice_out["labels"], slice_out["pids"]
            )
            patient_metrics = compute_classification_metrics(
                pat_agg["labels"], pat_agg["preds"], class_names
            )

            # Patient-clustered 95% bootstrap CIs (slice and patient levels)
            evaluation_ci["models"][model_name] = {
                "slice_level": {
                    "n_samples": int(len(slice_out["labels"])),
                    "n_patients": int(len(pat_agg["pids"])),
                    "accuracy": bootstrap_ci(
                        accuracy_score,
                        slice_out["labels"],
                        slice_out["preds"],
                        groups=slice_out["pids"],
                        n_boot=n_boot,
                        seed=boot_seed,
                        alpha=boot_alpha,
                    ),
                    "macro_f1": bootstrap_ci(
                        macro_f1_fn,
                        slice_out["labels"],
                        slice_out["preds"],
                        groups=slice_out["pids"],
                        n_boot=n_boot,
                        seed=boot_seed + 1,
                        alpha=boot_alpha,
                    ),
                },
                "patient_level": {
                    "n_samples": int(len(pat_agg["labels"])),
                    "n_patients": int(len(pat_agg["pids"])),
                    "accuracy": bootstrap_ci(
                        accuracy_score,
                        pat_agg["labels"],
                        pat_agg["preds"],
                        groups=np.asarray(pat_agg["pids"], dtype=str),
                        n_boot=n_boot,
                        seed=boot_seed + 2,
                        alpha=boot_alpha,
                    ),
                    "macro_f1": bootstrap_ci(
                        macro_f1_fn,
                        pat_agg["labels"],
                        pat_agg["preds"],
                        groups=np.asarray(pat_agg["pids"], dtype=str),
                        n_boot=n_boot,
                        seed=boot_seed + 3,
                        alpha=boot_alpha,
                    ),
                },
            }
            paired_slice_preds[model_name] = {
                "indices": slice_out["indices"],
                "correct": slice_out["preds"] == slice_out["labels"],
            }
            paired_patient_preds[model_name] = {
                "pids": pat_agg["pids"],
                "correct": pat_agg["preds"] == pat_agg["labels"],
            }

            eval_summary["patient_wise"][model_name] = {
                "slice_level": slice_metrics,
                "patient_level": patient_metrics,
                "aggregation_method": "Mean predicted softmax probabilities across all slices per patient",
            }

            # Sanity check: flag if patient-wise accuracy exceeds 99%
            if slice_metrics["accuracy"] > 0.99 or patient_metrics["accuracy"] > 0.99:
                warning = (
                    f"SANITY CHECK ALERT for {model_name}: patient-wise accuracy exceeded 99% "
                    f"(slice={slice_metrics['accuracy']:.4f}, patient={patient_metrics['accuracy']:.4f}). "
                    "Investigate potential leakage, duplicates, or evaluation errors."
                )
                print(f"\nWARNING: {warning}")
                eval_summary["sanity_checks"].append(warning)
            else:
                eval_summary["sanity_checks"].append(
                    f"PASS: {model_name} patient-wise accuracy is realistic "
                    f"(slice={slice_metrics['accuracy']:.4f}, patient={patient_metrics['accuracy']:.4f})."
                )

            save_confusion_matrix_plot(
                slice_metrics["confusion_matrix"],
                class_names,
                title=f"{model_name} — Patient-Wise Test (Slice-Level, n={slice_metrics['num_samples']})",
                out_path=charts_dir / f"confusion_matrix_{model_name}_patient_slice.png",
            )
            save_confusion_matrix_plot(
                patient_metrics["confusion_matrix"],
                class_names,
                title=f"{model_name} — Patient-Wise Test (Patient-Level, n={patient_metrics['num_samples']})",
                out_path=charts_dir / f"confusion_matrix_{model_name}_patient_level.png",
            )

            csv_rows.append(
                {
                    "model": model_name,
                    "split": "patient_wise",
                    "evaluation_unit": "slice",
                    "n_samples": slice_metrics["num_samples"],
                    "accuracy": slice_metrics["accuracy"],
                    "macro_precision": slice_metrics["macro_precision"],
                    "macro_recall": slice_metrics["macro_recall"],
                    "macro_f1": slice_metrics["macro_f1"],
                }
            )
            csv_rows.append(
                {
                    "model": model_name,
                    "split": "patient_wise",
                    "evaluation_unit": "patient",
                    "n_samples": patient_metrics["num_samples"],
                    "accuracy": patient_metrics["accuracy"],
                    "macro_precision": patient_metrics["macro_precision"],
                    "macro_recall": patient_metrics["macro_recall"],
                    "macro_f1": patient_metrics["macro_f1"],
                }
            )

        # 2. Random slice-wise evaluation (leakage comparison ONLY)
        rand_ckpt = models_dir / f"{model_name}_random_slice_best.pt"
        if rand_ckpt.exists():
            model, ckpt = load_trained_classifier(rand_ckpt, cfg, device)
            in_ch = int(ckpt["model_meta"]["in_channels"])

            rand_out = predict_on_indices(
                model, dataset, slice_splits["test_idx"], in_ch, batch_size, device
            )
            rand_metrics = compute_classification_metrics(
                rand_out["labels"], rand_out["preds"], class_names
            )
            eval_summary["random_slice_leakage_demo"][model_name] = {
                "warning": "NOT a valid generalization estimate (contains patient leakage).",
                "leakage_stats": slice_splits["leakage_stats"],
                "slice_level": rand_metrics,
            }
            save_confusion_matrix_plot(
                rand_metrics["confusion_matrix"],
                class_names,
                title=f"{model_name} — Random Slice Split (LEAKAGE DEMO, n={rand_metrics['num_samples']})",
                out_path=charts_dir / f"confusion_matrix_{model_name}_random_slice.png",
            )
            csv_rows.append(
                {
                    "model": model_name,
                    "split": "random_slice_LEAKED",
                    "evaluation_unit": "slice",
                    "n_samples": rand_metrics["num_samples"],
                    "accuracy": rand_metrics["accuracy"],
                    "macro_precision": rand_metrics["macro_precision"],
                    "macro_recall": rand_metrics["macro_recall"],
                    "macro_f1": rand_metrics["macro_f1"],
                }
            )

    # Build explicit leakage comparison summary
    leakage_comparison = {
        "leakage_stats": slice_splits["leakage_stats"],
        "models": {},
        "explanation": eval_summary["leakage_explanation"],
    }
    for m in eval_summary["patient_wise"]:
        if m in eval_summary["random_slice_leakage_demo"]:
            p_acc = eval_summary["patient_wise"][m]["slice_level"]["accuracy"]
            r_acc = eval_summary["random_slice_leakage_demo"][m]["slice_level"]["accuracy"]
            p_f1 = eval_summary["patient_wise"][m]["slice_level"]["macro_f1"]
            r_f1 = eval_summary["random_slice_leakage_demo"][m]["slice_level"]["macro_f1"]
            leakage_comparison["models"][m] = {
                "patient_wise_slice_accuracy": p_acc,
                "random_slice_accuracy_leaked": r_acc,
                "accuracy_inflation_due_to_leakage": round(r_acc - p_acc, 4),
                "patient_wise_slice_macro_f1": p_f1,
                "random_slice_macro_f1_leaked": r_f1,
                "macro_f1_inflation_due_to_leakage": round(r_f1 - p_f1, 4),
            }

    # Paired McNemar comparison between CustomCNN and MobileNetV2
    mcnemar_payload: dict[str, Any] = {
        "model_a": "custom_cnn",
        "model_b": "mobilenet_v2",
        "slice_level": None,
        "patient_level": None,
    }
    if "custom_cnn" in paired_slice_preds and "mobilenet_v2" in paired_slice_preds:
        assert np.array_equal(
            paired_slice_preds["custom_cnn"]["indices"],
            paired_slice_preds["mobilenet_v2"]["indices"],
        )
        mcnemar_payload["slice_level"] = mcnemar_test(
            paired_slice_preds["custom_cnn"]["correct"],
            paired_slice_preds["mobilenet_v2"]["correct"],
        )
    if "custom_cnn" in paired_patient_preds and "mobilenet_v2" in paired_patient_preds:
        assert paired_patient_preds["custom_cnn"]["pids"] == paired_patient_preds["mobilenet_v2"]["pids"]
        mcnemar_payload["patient_level"] = mcnemar_test(
            paired_patient_preds["custom_cnn"]["correct"],
            paired_patient_preds["mobilenet_v2"]["correct"],
        )

    # Save JSON and CSV outputs with reproducibility provenance
    write_metrics_json(metrics_dir / "evaluation_summary.json", eval_summary, config=cfg, script="evaluate.py")
    write_metrics_json(metrics_dir / "leakage_comparison.json", leakage_comparison, config=cfg, script="evaluate.py")
    write_metrics_json(metrics_dir / "evaluation_ci.json", evaluation_ci, config=cfg, seed=boot_seed, script="evaluate.py")
    write_metrics_json(metrics_dir / "mcnemar.json", mcnemar_payload, config=cfg, seed=boot_seed, script="evaluate.py")

    if csv_rows:
        csv_path = metrics_dir / "model_comparison.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    save_comparison_charts(eval_summary, charts_dir)

    # Print clean summary table
    print("\n" + "=" * 78)
    print("EVALUATION SUMMARY")
    print("=" * 78)
    for row in csv_rows:
        print(
            f"{row['model']:13s} | {row['split']:20s} | {row['evaluation_unit']:7s} "
            f"(n={row['n_samples']:3d}) | Acc={row['accuracy']:.4f} | "
            f"MacroP={row['macro_precision']:.4f} | MacroR={row['macro_recall']:.4f} | "
            f"MacroF1={row['macro_f1']:.4f}"
        )
    print("=" * 78)
    for msg in eval_summary["sanity_checks"]:
        print(msg)

    return 0


if __name__ == "__main__":
    sys.exit(main())
