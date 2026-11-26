"""Phase 2: Patient-wise 5-fold cross-validation using official cvind.mat (or GroupKFold fallback).

Enforces strict patient-wise separation on every fold via verify_patient_split(),
uses an inner patient-wise validation split (~15% of training patients) for early stopping,
and evaluates both slice-level and patient-level metrics per fold and pooled across all patients.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_prep import (
    BrainTumorClassificationDataset,
    build_or_load_dataset,
    compute_balanced_class_weights,
    configure_cpu,
    load_config,
    resolve_path,
    verify_patient_split,
)
from evaluate import aggregate_patient_predictions, compute_classification_metrics, predict_on_indices
from models import count_parameters, create_classifier
from train_classifier import evaluate_epoch
from utils.repro import set_all_seeds, write_metrics_json


def load_cv_folds(
    dataset: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, str, bool]:
    """Load official cvind.mat folds if present and 100% patient-disjoint; else GroupKFold(5).

    Returns:
        (fold_ids [1..K], fold_source_description, used_official_cvind)
    """
    cv_cfg = cfg.get("cv", {})
    n_folds = int(cv_cfg.get("n_folds", 5))
    pids = dataset["pids"]
    labels = dataset["labels"]
    files = dataset["files"]
    cvind_path = resolve_path(cv_cfg.get("cvind_path", "data/raw/cvind.mat"))

    if cv_cfg.get("use_official_cvind", True) and cvind_path.exists():
        cvind_arr: np.ndarray | None = None
        try:
            with h5py.File(cvind_path, "r") as f:
                if "cvind" in f:
                    cvind_arr = np.asarray(f["cvind"][()]).ravel().astype(np.int64)
        except OSError:
            mat = scipy.io.loadmat(str(cvind_path))
            if "cvind" in mat:
                cvind_arr = np.asarray(mat["cvind"]).ravel().astype(np.int64)

        expected_files = [f"{i}.mat" for i in range(1, len(files) + 1)]
        if (
            cvind_arr is not None
            and len(cvind_arr) == len(pids)
            and list(files) == expected_files
            and is_patient_disjoint_folds(pids, cvind_arr)
        ):
            return cvind_arr, "official_cvind.mat (verified patient-disjoint)", True

    # Fallback: GroupKFold on patient IDs
    gkf = GroupKFold(n_splits=n_folds)
    fold_ids = np.zeros(len(pids), dtype=np.int64)
    indices = np.arange(len(pids))
    for fold_num, (_, test_idx) in enumerate(gkf.split(indices, labels, groups=pids), start=1):
        fold_ids[test_idx] = fold_num

    if not is_patient_disjoint_folds(pids, fold_ids):
        raise RuntimeError("GroupKFold produced overlapping patients across folds.")
    return fold_ids, f"GroupKFold({n_folds}) fallback on patient IDs", False


def is_patient_disjoint_folds(pids: np.ndarray, fold_ids: np.ndarray) -> bool:
    """Return True iff every patient ID appears in exactly one fold."""
    unique_folds = np.unique(fold_ids)
    fold_pid_sets = [set(str(p) for p in pids[fold_ids == f]) for f in unique_folds]
    for i in range(len(fold_pid_sets)):
        for j in range(i + 1, len(fold_pid_sets)):
            if fold_pid_sets[i] & fold_pid_sets[j]:
                return False
    return True


def make_inner_patient_val_split(
    train_val_idx: np.ndarray,
    pids: np.ndarray,
    labels: np.ndarray,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a class-valid inner patient-wise train/val split from train_val_idx."""
    unique_classes = np.unique(labels[train_val_idx])
    overall_dist = np.array([(labels[train_val_idx] == c).mean() for c in unique_classes])

    best_pair = None
    best_imbalance = float("inf")
    for offset in range(40):
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed + offset)
        rel_tr, rel_va = next(
            gss.split(train_val_idx, labels[train_val_idx], groups=pids[train_val_idx])
        )
        tr_idx = train_val_idx[rel_tr]
        va_idx = train_val_idx[rel_va]
        if len(np.unique(labels[tr_idx])) < len(unique_classes) or len(np.unique(labels[va_idx])) < len(unique_classes):
            continue
        va_dist = np.array([(labels[va_idx] == c).mean() for c in unique_classes])
        imb = float(np.abs(va_dist - overall_dist).max())
        if imb < best_imbalance:
            best_imbalance = imb
            best_pair = (tr_idx, va_idx)
            if imb < 0.04:
                break

    if best_pair is None:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
        rel_tr, rel_va = next(
            gss.split(train_val_idx, labels[train_val_idx], groups=pids[train_val_idx])
        )
        return train_val_idx[rel_tr], train_val_idx[rel_va]
    return best_pair


def train_and_eval_fold(
    model_name: str,
    fold_num: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    dataset: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    max_epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Train one CV fold with inner validation early stopping and evaluate on held-out fold."""
    verify_patient_split(dataset["pids"], train_idx, val_idx, test_idx, verbose=False)
    set_all_seeds(seed + fold_num * 31)

    m_cfg = cfg["training"][model_name]
    lr = float(m_cfg["learning_rate"])
    weight_decay = float(m_cfg.get("weight_decay", 1e-4))
    patience = int(m_cfg.get("early_stopping_patience", 4))
    class_names = list(cfg["dataset"]["class_names"])

    model, model_meta = create_classifier(model_name, cfg, load_pretrained=True)
    if model_name == "mobilenet_v2" and not model_meta["pretrained_loaded"]:
        raise RuntimeError(f"MobileNetV2 pretrained weights unavailable: {model_meta.get('pretrained_error')}")

    model = model.to(device)
    in_channels = int(model_meta["in_channels"])

    train_ds = BrainTumorClassificationDataset(
        dataset["images"],
        dataset["labels"],
        dataset["pids"],
        train_idx,
        in_channels=in_channels,
        is_train=True,
        aug_cfg=cfg["augmentation"],
        seed=seed + fold_num,
    )
    val_ds = BrainTumorClassificationDataset(
        dataset["images"],
        dataset["labels"],
        dataset["pids"],
        val_idx,
        in_channels=in_channels,
        is_train=False,
        aug_cfg={"enabled": False},
        seed=seed + fold_num,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    class_weights = compute_balanced_class_weights(
        dataset["labels"][train_idx], num_classes=len(class_names)
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    no_improve = 0

    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for images, labels, _, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        _, val_acc, val_f1 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_f1)

        if val_f1 > best_val_f1 + 1e-4 or (abs(val_f1 - best_val_f1) <= 1e-4 and val_acc > best_val_acc):
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1

        if no_improve >= patience and epoch < max_epochs:
            break

    elapsed = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    slice_out = predict_on_indices(model, dataset, test_idx, in_channels, batch_size, device)
    slice_metrics = compute_classification_metrics(slice_out["labels"], slice_out["preds"], class_names)
    pat_agg = aggregate_patient_predictions(slice_out["probs"], slice_out["labels"], slice_out["pids"])
    pat_metrics = compute_classification_metrics(pat_agg["labels"], pat_agg["preds"], class_names)

    return {
        "fold": int(fold_num),
        "n_train_slices": int(len(train_idx)),
        "n_val_slices": int(len(val_idx)),
        "n_test_slices": int(len(test_idx)),
        "n_test_patients": int(len(pat_agg["pids"])),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": round(float(best_val_f1), 4),
        "elapsed_seconds": round(float(elapsed), 2),
        "slice_level": slice_metrics,
        "patient_level": pat_metrics,
        "_oof_slice_labels": slice_out["labels"],
        "_oof_slice_preds": slice_out["preds"],
        "_oof_pat_labels": pat_agg["labels"],
        "_oof_pat_preds": pat_agg["preds"],
    }


def save_cv_boxplot(cv_summary: dict[str, Any], out_path: Path) -> None:
    """Save a crisp boxplot showing per-fold slice & patient accuracy and macro-F1."""
    models_data = cv_summary.get("models", {})
    if not models_data:
        return

    n_models = len(models_data)
    fig, axes = plt.subplots(1, n_models, figsize=(6.2 * n_models, 4.4), dpi=150, squeeze=False)
    for ax, (model_name, m_res) in zip(axes[0], models_data.items()):
        folds = m_res["folds"]
        s_acc = [f["slice_level"]["accuracy"] * 100.0 for f in folds]
        s_f1 = [f["slice_level"]["macro_f1"] * 100.0 for f in folds]
        p_acc = [f["patient_level"]["accuracy"] * 100.0 for f in folds]
        p_f1 = [f["patient_level"]["macro_f1"] * 100.0 for f in folds]

        data = [s_acc, s_f1, p_acc, p_f1]
        labels = ["Slice Acc", "Slice F1", "Patient Acc", "Patient F1"]
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5)
        colors = ["#0F5C7A", "#3B7A94", "#16202A", "#5B7083"]
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
            patch.set_edgecolor("#16202A")
        for med in bp["medians"]:
            med.set_color("#FFFFFF")
            med.set_linewidth(1.8)

        # Overlay per-fold points for full transparency
        for i, vals in enumerate(data, start=1):
            ax.scatter([i] * len(vals), vals, color="#16202A", s=26, zorder=5, alpha=0.85)

        ax.set_ylabel("Score (%)")
        ax.set_ylim(max(0.0, min(min(d) for d in data) - 10.0), 102.0)
        ax.set_title(f"{model_name} — {len(folds)}-Fold Patient-Wise CV", fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run patient-wise 5-fold cross-validation.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["custom_cnn", "mobilenet_v2"],
        default=None,
        help="Models to cross-validate (default from config.yaml: custom_cnn).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick verification mode (1 fold, 2 epochs, writes ONLY under results/quick_test/).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs per fold.")
    args = parser.parse_args()

    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    set_all_seeds(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    class_names = list(cfg["dataset"]["class_names"])

    cv_cfg = cfg.get("cv", {})
    models_to_run = args.models or list(cv_cfg.get("default_models", ["custom_cnn"]))
    fold_ids, fold_source, used_official = load_cv_folds(dataset, cfg)
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    if args.quick:
        folds_to_run = unique_folds[: int(cv_cfg.get("quick_folds", 1))]
        max_epochs = int(args.epochs or cv_cfg.get("quick_epochs", 2))
        batch_size = int(cfg["training"]["quick_mode"]["batch_size"])
        base_out = resolve_path(cfg["paths"]["quick_results_dir"])
        metrics_dir = base_out / "metrics"
        charts_dir = base_out / "charts"
    else:
        folds_to_run = unique_folds
        max_epochs = int(args.epochs or cv_cfg.get("max_epochs", 12))
        batch_size = int(cfg["training"]["batch_size"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])

    metrics_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    est_sec_per_ep = {"custom_cnn": 30.0, "mobilenet_v2": 55.0}
    est_total_min = sum(est_sec_per_ep.get(m, 35.0) * max_epochs * len(folds_to_run) for m in models_to_run) / 60.0
    print(f"\n5-Fold CV Source: {fold_source}")
    print(
        f"Models: {models_to_run} | Folds: {folds_to_run} | Max epochs/fold: {max_epochs} | "
        f"Quick: {args.quick} | Estimated CPU time: ~{est_total_min:.1f} min"
    )

    cv_summary: dict[str, Any] = {
        "quick_mode": bool(args.quick),
        "fold_source": fold_source,
        "used_official_cvind": bool(used_official),
        "n_folds_configured": len(unique_folds),
        "n_folds_executed": len(folds_to_run),
        "inner_val_ratio": float(cv_cfg.get("inner_val_ratio", 0.15)),
        "max_epochs": max_epochs,
        "models": {},
    }

    total_t0 = time.perf_counter()
    for model_name in models_to_run:
        fold_records: list[dict[str, Any]] = []
        oof_s_true, oof_s_pred = [], []
        oof_p_true, oof_p_pred = [], []

        for fold_num in folds_to_run:
            test_idx = np.where(fold_ids == fold_num)[0]
            train_val_idx = np.where(fold_ids != fold_num)[0]
            if args.quick:
                # Trim inner training patients slightly in --quick for fast smoke check
                rng = np.random.default_rng(seed + fold_num)
                tv_pids = sorted(list(set(str(p) for p in dataset["pids"][train_val_idx])))
                rng.shuffle(tv_pids)
                keep_pids = set(tv_pids[:30])
                train_val_idx = np.asarray(
                    [i for i in train_val_idx if str(dataset["pids"][i]) in keep_pids],
                    dtype=np.int64,
                )

            tr_idx, va_idx = make_inner_patient_val_split(
                train_val_idx,
                dataset["pids"],
                dataset["labels"],
                val_ratio=float(cv_cfg.get("inner_val_ratio", 0.15)),
                seed=seed + fold_num * 100,
            )

            print(
                f"\n[{model_name}] Fold {fold_num}/{len(unique_folds)} | "
                f"train={len(tr_idx)} val={len(va_idx)} test={len(test_idx)}"
            )
            rec = train_and_eval_fold(
                model_name=model_name,
                fold_num=fold_num,
                train_idx=tr_idx,
                val_idx=va_idx,
                test_idx=test_idx,
                dataset=dataset,
                cfg=cfg,
                device=device,
                max_epochs=max_epochs,
                batch_size=batch_size,
                seed=seed,
            )
            oof_s_true.append(rec.pop("_oof_slice_labels"))
            oof_s_pred.append(rec.pop("_oof_slice_preds"))
            oof_p_true.append(rec.pop("_oof_pat_labels"))
            oof_p_pred.append(rec.pop("_oof_pat_preds"))
            fold_records.append(rec)
            print(
                f"  Fold {fold_num} done ({rec['elapsed_seconds']}s, best ep {rec['best_epoch']}): "
                f"slice_acc={rec['slice_level']['accuracy']:.4f}, "
                f"slice_f1={rec['slice_level']['macro_f1']:.4f}, "
                f"pat_acc={rec['patient_level']['accuracy']:.4f}, "
                f"pat_f1={rec['patient_level']['macro_f1']:.4f}"
            )

        s_accs = [r["slice_level"]["accuracy"] for r in fold_records]
        s_f1s = [r["slice_level"]["macro_f1"] for r in fold_records]
        p_accs = [r["patient_level"]["accuracy"] for r in fold_records]
        p_f1s = [r["patient_level"]["macro_f1"] for r in fold_records]

        pooled_s_true = np.concatenate(oof_s_true)
        pooled_s_pred = np.concatenate(oof_s_pred)
        pooled_p_true = np.concatenate(oof_p_true)
        pooled_p_pred = np.concatenate(oof_p_pred)

        cv_summary["models"][model_name] = {
            "folds": fold_records,
            "summary": {
                "slice_accuracy_mean": round(float(np.mean(s_accs)), 4),
                "slice_accuracy_std": round(float(np.std(s_accs, ddof=1)) if len(s_accs) > 1 else 0.0, 4),
                "slice_macro_f1_mean": round(float(np.mean(s_f1s)), 4),
                "slice_macro_f1_std": round(float(np.std(s_f1s, ddof=1)) if len(s_f1s) > 1 else 0.0, 4),
                "patient_accuracy_mean": round(float(np.mean(p_accs)), 4),
                "patient_accuracy_std": round(float(np.std(p_accs, ddof=1)) if len(p_accs) > 1 else 0.0, 4),
                "patient_macro_f1_mean": round(float(np.mean(p_f1s)), 4),
                "patient_macro_f1_std": round(float(np.std(p_f1s, ddof=1)) if len(p_f1s) > 1 else 0.0, 4),
            },
            "pooled_oof": {
                "slice_level": compute_classification_metrics(pooled_s_true, pooled_s_pred, class_names),
                "patient_level": compute_classification_metrics(pooled_p_true, pooled_p_pred, class_names),
            },
        }

    cv_summary["total_elapsed_seconds"] = round(float(time.perf_counter() - total_t0), 2)
    write_metrics_json(metrics_dir / "cv_summary.json", cv_summary, config=cfg, seed=seed, script="cross_validate.py")
    save_cv_boxplot(cv_summary, charts_dir / "cv_boxplot.png")

    print("\n" + "=" * 72)
    print(f"CROSS-VALIDATION COMPLETE ({'QUICK' if args.quick else 'FULL 5-FOLD'}) in {cv_summary['total_elapsed_seconds']}s")
    for m, m_res in cv_summary["models"].items():
        s = m_res["summary"]
        print(
            f"  {m:12s} | Slice Acc: {s['slice_accuracy_mean']:.4f} ± {s['slice_accuracy_std']:.4f} | "
            f"Patient Acc: {s['patient_accuracy_mean']:.4f} ± {s['patient_accuracy_std']:.4f} | "
            f"Patient F1: {s['patient_macro_f1_mean']:.4f} ± {s['patient_macro_f1_std']:.4f}"
        )
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
