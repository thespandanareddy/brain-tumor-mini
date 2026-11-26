"""Phase 3: Probability calibration (ECE, Brier, NLL, temperature scaling) and uncertainty estimation.

Computes:
- Expected Calibration Error (15 equal-width bins), Brier score, NLL, and reliability bins.
- Post-hoc temperature scaling fitted STRICTLY on validation logits by minimizing NLL.
- Uncertainty / confidence signals: max-softmax, calibrated max-softmax, predictive entropy,
  and MC-Dropout (T=20 stochastic passes with Dropout enabled and BatchNorm in eval mode).
- Risk-coverage curves, AURC, and accuracy at 50/60/70/80/90% coverage (slice and patient levels).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_prep import (
    BrainTumorClassificationDataset,
    build_or_load_dataset,
    configure_cpu,
    load_config,
    resolve_path,
    save_or_load_splits,
)
from evaluate import aggregate_patient_predictions, load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax on numpy logits divided by positive temperature."""
    t = max(float(temperature), 1e-6)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def compute_nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Mean negative log-likelihood (cross-entropy) of predicted class probabilities."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    y = np.asarray(labels, dtype=np.int64)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Multi-class Brier score: mean squared error between probability vector and one-hot target."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    n_classes = p.shape[1]
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE (equal-width bins), Brier score, NLL, and reliability bin data."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    confidences = np.max(p, axis=1)
    preds = np.argmax(p, axis=1)
    correct = (preds == y).astype(np.float64)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins_data: list[dict[str, Any]] = []
    ece = 0.0
    n_total = len(y)

    for b in range(int(n_bins)):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == int(n_bins) - 1:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences >= lo) & (confidences < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            mean_conf = float(confidences[in_bin].mean())
            acc = float(correct[in_bin].mean())
            gap = abs(acc - mean_conf)
            ece += (cnt / max(n_total, 1)) * gap
        else:
            mean_conf = None
            acc = None
            gap = None
        bins_data.append(
            {
                "bin_index": b,
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "bin_midpoint": round((lo + hi) / 2.0, 4),
                "count": cnt,
                "mean_confidence": round(mean_conf, 4) if mean_conf is not None else None,
                "accuracy": round(acc, 4) if acc is not None else None,
                "gap": round(gap, 4) if gap is not None else None,
            }
        )

    return {
        "n_samples": int(n_total),
        "n_bins": int(n_bins),
        "accuracy": round(float(correct.mean()), 4) if n_total else 0.0,
        "mean_confidence": round(float(confidences.mean()), 4) if n_total else 0.0,
        "ece": round(float(ece), 5),
        "brier_score": round(compute_brier_score(p, y), 5),
        "nll": round(compute_nll(p, y), 5),
        "reliability_bins": bins_data,
    }


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
) -> dict[str, Any]:
    """Fit a single positive temperature T strictly on validation logits by minimizing NLL.

    Guarantees val NLL after scaling is <= val NLL at T=1.0.
    """
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)

    nll_before = compute_nll(softmax_np(logits, 1.0), labels)

    def objective(log_t: float) -> float:
        t = math.exp(float(log_t))
        return compute_nll(softmax_np(logits, t), labels)

    res = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    opt_t = math.exp(float(res.x))
    nll_after = float(res.fun)

    if nll_after > nll_before:
        opt_t = 1.0
        nll_after = nll_before

    return {
        "temperature": round(float(opt_t), 5),
        "val_nll_before": round(float(nll_before), 5),
        "val_nll_after": round(float(nll_after), 5),
        "val_nll_delta": round(float(nll_after - nll_before), 5),
        "improved_on_val": bool(nll_after < nll_before - 1e-6),
    }


def collect_logits_on_indices(
    model: nn.Module,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray | list[int],
    in_channels: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Run deterministic eval forward pass and collect raw logits, probs, labels, pids, indices."""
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

    logits_list: list[np.ndarray] = []
    labels_list: list[int] = []
    pids_list: list[str] = []
    idx_list: list[int] = []

    model.eval()
    with torch.no_grad():
        for images, labels, pids, ds_indices in loader:
            logits = model(images.to(device)).cpu().numpy()
            logits_list.append(logits)
            labels_list.extend(labels.numpy().tolist())
            pids_list.extend(list(pids))
            idx_list.extend(ds_indices.numpy().tolist())

    all_logits = np.concatenate(logits_list, axis=0)
    all_probs = softmax_np(all_logits, temperature=1.0)
    return {
        "logits": all_logits,
        "probs": all_probs,
        "preds": np.argmax(all_probs, axis=1),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "pids": np.asarray(pids_list, dtype=str),
        "indices": np.asarray(idx_list, dtype=np.int64),
    }


def has_dropout_layers(model: nn.Module) -> bool:
    return any(isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)) for m in model.modules())


def enable_mc_dropout_only(model: nn.Module) -> None:
    """Set model to eval mode (keeping BatchNorm frozen), then turn ONLY Dropout layers to train."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def predict_mc_dropout(
    model: nn.Module,
    input_tensor: torch.Tensor,
    n_passes: int = 20,
    temperature: float = 1.0,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Run T stochastic MC-Dropout forward passes on a batch tensor (B, C, H, W).

    BatchNorm stays strictly in eval mode while Dropout layers sample masks.
    Returns mean_probs, std_probs, predictive_entropy, expected_entropy, mutual_information.
    """
    if not has_dropout_layers(model):
        raise ValueError("Model has no Dropout layers for MC-Dropout.")

    if seed is not None:
        torch.manual_seed(int(seed))

    enable_mc_dropout_only(model)
    pass_probs: list[np.ndarray] = []
    with torch.no_grad():
        for _ in range(int(n_passes)):
            logits = model(input_tensor).cpu().numpy()
            pass_probs.append(softmax_np(logits, temperature=temperature))
    model.eval()

    stacked = np.stack(pass_probs, axis=0)  # (T, B, K)
    mean_probs = stacked.mean(axis=0)
    std_probs = stacked.std(axis=0)
    eps = 1e-12
    pred_entropy = -np.sum(mean_probs * np.log(np.clip(mean_probs, eps, 1.0)), axis=1)
    pass_entropies = -np.sum(stacked * np.log(np.clip(stacked, eps, 1.0)), axis=2)
    expected_entropy = pass_entropies.mean(axis=0)
    mutual_info = np.maximum(0.0, pred_entropy - expected_entropy)

    return {
        "mean_probs": mean_probs,
        "std_probs": std_probs,
        "predictive_entropy": pred_entropy,
        "expected_entropy": expected_entropy,
        "mutual_information": mutual_info,
    }


def collect_mc_dropout_on_indices(
    model: nn.Module,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray | list[int],
    in_channels: int,
    batch_size: int,
    device: torch.device,
    n_passes: int = 20,
    temperature: float = 1.0,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Collect MC-Dropout uncertainty signals over a dataset split."""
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

    mean_probs_l, pred_ent_l, mi_l = [], [], []
    torch.manual_seed(int(seed))
    for images, _, _, _ in loader:
        out = predict_mc_dropout(
            model,
            images.to(device),
            n_passes=n_passes,
            temperature=temperature,
            seed=None,
        )
        mean_probs_l.append(out["mean_probs"])
        pred_ent_l.append(out["predictive_entropy"])
        mi_l.append(out["mutual_information"])

    mean_probs = np.concatenate(mean_probs_l, axis=0)
    return {
        "mean_probs": mean_probs,
        "max_prob": np.max(mean_probs, axis=1),
        "preds": np.argmax(mean_probs, axis=1),
        "predictive_entropy": np.concatenate(pred_ent_l, axis=0),
        "mutual_information": np.concatenate(mi_l, axis=0),
    }


def predictive_entropy_from_probs(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def compute_risk_coverage(
    confidence_scores: np.ndarray,
    correct: np.ndarray,
    coverage_targets: list[float] | None = None,
) -> dict[str, Any]:
    """Compute risk-coverage curve, AURC, and selective accuracy at target coverages.

    Higher confidence_scores = accepted first (lower uncertainty).
    """
    scores = np.asarray(confidence_scores, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    n = len(corr)
    if n == 0:
        raise ValueError("Cannot compute risk-coverage on empty inputs.")

    # Stable descending sort by confidence score
    order = np.argsort(-scores, kind="mergesort")
    sorted_corr = corr[order]
    cum_correct = np.cumsum(sorted_corr, dtype=np.float64)
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / float(n)
    accuracies = cum_correct / k
    risks = 1.0 - accuracies

    aurc = float(np.trapezoid(risks, coverages))
    targets = coverage_targets or [0.50, 0.60, 0.70, 0.80, 0.90]
    acc_at_cov: dict[str, float] = {}
    for t in targets:
        idx = max(0, min(n - 1, int(math.ceil(t * n)) - 1))
        acc_at_cov[f"{int(round(t * 100))}%"] = round(float(accuracies[idx]), 4)

    # Downsample curve to <= 50 evenly spaced points for lightweight JSON storage
    step = max(1, n // 48)
    idxs = sorted(set(list(range(0, n, step)) + [n - 1]))
    curve = [
        {
            "coverage": round(float(coverages[i]), 4),
            "risk": round(float(risks[i]), 4),
            "accuracy": round(float(accuracies[i]), 4),
            "n_accepted": int(i + 1),
        }
        for i in idxs
    ]

    return {
        "n_samples": int(n),
        "aurc": round(aurc, 5),
        "overall_accuracy": round(float(corr.mean()), 4),
        "overall_risk": round(float(1.0 - corr.mean()), 4),
        "accuracy_at_coverage": acc_at_cov,
        "curve": curve,
    }


def select_signal_threshold_on_validation(
    val_scores: np.ndarray,
    val_correct: np.ndarray,
    min_coverage: float = 0.70,
) -> dict[str, Any]:
    """Select an acceptance threshold (score >= threshold) strictly on validation data.

    Never accepts or inspects test data.
    """
    scores = np.asarray(val_scores, dtype=np.float64)
    corr = np.asarray(val_correct, dtype=bool)
    n = len(corr)
    candidates = np.unique(np.quantile(scores, np.linspace(0.0, 0.95, 60)))

    best_acc = -1.0
    best_cov = -1.0
    best_thresh = float(candidates[0])
    for cand in candidates:
        acc_mask = scores >= cand
        cov = float(acc_mask.mean())
        if cov < min_coverage:
            continue
        acc = float(corr[acc_mask].mean()) if acc_mask.any() else 0.0
        if acc > best_acc + 1e-4 or (abs(acc - best_acc) <= 1e-4 and cov > best_cov):
            best_acc = acc
            best_cov = cov
            best_thresh = float(cand)

    return {
        "threshold": round(best_thresh, 5),
        "val_coverage": round(best_cov, 4) if best_cov >= 0 else None,
        "val_selective_accuracy": round(best_acc, 4) if best_acc >= 0 else None,
        "min_coverage": float(min_coverage),
        "selection_split": "validation_only",
    }


def save_reliability_diagram(
    before: dict[str, Any],
    after: dict[str, Any],
    temperature: float,
    model_name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
    for ax, metrics, title in (
        (axes[0], before, f"Before Calibration (T=1.00)\nECE={before['ece']:.4f} | NLL={before['nll']:.4f}"),
        (axes[1], after, f"After Temperature Scaling (T={temperature:.2f})\nECE={after['ece']:.4f} | NLL={after['nll']:.4f}"),
    ):
        mids = [b["bin_midpoint"] for b in metrics["reliability_bins"]]
        accs = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in metrics["reliability_bins"]]
        counts = [b["count"] for b in metrics["reliability_bins"]]
        width = 1.0 / metrics["n_bins"]

        ax.plot([0, 1], [0, 1], linestyle="--", color="#5B7083", linewidth=1.2, label="Perfect calibration")
        ax.bar(
            mids,
            accs,
            width=width * 0.88,
            color="#0F5C7A",
            alpha=0.80,
            edgecolor="#16202A",
            linewidth=0.7,
            label="Observed accuracy",
        )
        for m, a, c in zip(mids, accs, counts):
            if c > 0:
                ax.text(m, min(0.97, a + 0.025), str(c), ha="center", va="bottom", fontsize=7, color="#16202A")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Predicted Confidence")
        ax.set_ylabel("Empirical Accuracy")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(f"Reliability Diagram — {model_name} (Unseen Test Slices, n={before['n_samples']})", fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_risk_coverage_chart(
    signals_test: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=150)
    palette = {
        "max_softmax": ("#0F5C7A", "-"),
        "calibrated_max_softmax": ("#1E7B4F", "--"),
        "predictive_entropy": ("#A15C07", "-."),
        "mc_dropout_mean_conf": ("#16202A", "-"),
        "mc_dropout_mutual_info": ("#A32A2A", ":"),
    }
    labels = {
        "max_softmax": "Max Softmax (raw)",
        "calibrated_max_softmax": "Calibrated Max Softmax",
        "predictive_entropy": "Negative Predictive Entropy",
        "mc_dropout_mean_conf": "MC-Dropout Mean Conf (T=20)",
        "mc_dropout_mutual_info": "MC-Dropout Neg. Mutual Info",
    }
    for key, res in signals_test.items():
        if res is None:
            continue
        color, ls = palette.get(key, ("#333333", "-"))
        cov = [pt["coverage"] * 100.0 for pt in res["curve"]]
        risk = [pt["risk"] * 100.0 for pt in res["curve"]]
        ax.plot(
            cov,
            risk,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{labels.get(key, key)} (AURC={res['aurc']:.4f})",
        )

    ax.set_xlabel("Coverage (% of Test Slices Accepted)")
    ax.set_ylabel("Selective Risk / Error Rate (%)")
    ax.set_title("Risk-Coverage Comparison Across Uncertainty Signals (Unseen Test Slices)", fontweight="bold")
    ax.set_xlim(10, 102)
    ax.set_ylim(0, max(15.0, max(pt["risk"] * 100.0 for r in signals_test.values() if r for pt in r["curve"]) + 3.0))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5)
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
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])

    cal_cfg = cfg.get("calibration", {})
    n_bins = int(cal_cfg.get("num_bins", 15))
    mc_passes = int(cal_cfg.get("mc_dropout_passes", 20))
    cov_targets = [float(x) for x in cal_cfg.get("coverage_targets", [0.50, 0.60, 0.70, 0.80, 0.90])]
    batch_size = int(cfg["training"]["batch_size"])
    min_cov = float(cfg["confidence"]["min_coverage"])

    best_ckpt_path = models_dir / "best_classifier.pt"
    if not best_ckpt_path.exists():
        raise FileNotFoundError(f"Best classifier not found at {best_ckpt_path}")

    model, ckpt = load_trained_classifier(best_ckpt_path, cfg, device)
    model_name = str(ckpt["model_name"])
    in_channels = int(ckpt["model_meta"]["in_channels"])

    val_idx = np.asarray(patient_splits["val_idx"], dtype=np.int64)
    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)

    val_raw = collect_logits_on_indices(model, dataset, val_idx, in_channels, batch_size, device)
    test_raw = collect_logits_on_indices(model, dataset, test_idx, in_channels, batch_size, device)

    # 1. Fit temperature scaling strictly on validation logits
    temp_fit = fit_temperature_scaling(val_raw["logits"], val_raw["labels"])
    temp = float(temp_fit["temperature"])

    val_cal_probs = softmax_np(val_raw["logits"], temperature=temp)
    test_cal_probs = softmax_np(test_raw["logits"], temperature=temp)

    val_before = compute_calibration_metrics(val_raw["probs"], val_raw["labels"], n_bins=n_bins)
    val_after = compute_calibration_metrics(val_cal_probs, val_raw["labels"], n_bins=n_bins)
    test_before = compute_calibration_metrics(test_raw["probs"], test_raw["labels"], n_bins=n_bins)
    test_after = compute_calibration_metrics(test_cal_probs, test_raw["labels"], n_bins=n_bins)

    # Also evaluate secondary model (mobilenet_v2) calibration for completeness if available
    secondary_calibration: dict[str, Any] = {}
    for m_name in ("custom_cnn", "mobilenet_v2"):
        p_ckpt = models_dir / f"{m_name}_patient_best.pt"
        if p_ckpt.exists():
            m_obj, m_ck = load_trained_classifier(p_ckpt, cfg, device)
            m_ch = int(m_ck["model_meta"]["in_channels"])
            mv = collect_logits_on_indices(m_obj, dataset, val_idx, m_ch, batch_size, device)
            mt = collect_logits_on_indices(m_obj, dataset, test_idx, m_ch, batch_size, device)
            m_tf = fit_temperature_scaling(mv["logits"], mv["labels"])
            mt_cal = softmax_np(mt["logits"], temperature=m_tf["temperature"])
            secondary_calibration[m_name] = {
                "temperature_fit": m_tf,
                "test_before": compute_calibration_metrics(mt["probs"], mt["labels"], n_bins=n_bins),
                "test_after": compute_calibration_metrics(mt_cal, mt["labels"], n_bins=n_bins),
            }

    improved_on_test = (
        test_after["ece"] < test_before["ece"] or test_after["nll"] < test_before["nll"]
    )
    apply_by_default = bool(temp_fit["improved_on_val"])

    temperature_payload = {
        "model_name": model_name,
        "temperature": temp,
        "selection_split": "validation_only",
        "val_nll_before": temp_fit["val_nll_before"],
        "val_nll_after": temp_fit["val_nll_after"],
        "improved_on_val": temp_fit["improved_on_val"],
        "test_ece_before": test_before["ece"],
        "test_ece_after": test_after["ece"],
        "test_brier_before": test_before["brier_score"],
        "test_brier_after": test_after["brier_score"],
        "test_nll_before": test_before["nll"],
        "test_nll_after": test_after["nll"],
        "improved_on_test": bool(improved_on_test),
        "apply_by_default": apply_by_default,
    }
    write_metrics_json(models_dir / "temperature.json", temperature_payload, config=cfg, seed=seed, script="calibrate.py")

    calibration_payload = {
        "active_model": model_name,
        "n_bins": n_bins,
        "temperature_fit": temp_fit,
        "validation_before": val_before,
        "validation_after": val_after,
        "test_before": test_before,
        "test_after": test_after,
        "all_models": secondary_calibration,
        "honest_note": (
            f"Temperature T={temp:.3f} fitted on validation logits reduced validation NLL from "
            f"{temp_fit['val_nll_before']:.4f} to {temp_fit['val_nll_after']:.4f}. "
            f"On unseen test slices (n={test_before['n_samples']}), ECE changed from "
            f"{test_before['ece']:.4f} to {test_after['ece']:.4f}, NLL from "
            f"{test_before['nll']:.4f} to {test_after['nll']:.4f}, and Brier from "
            f"{test_before['brier_score']:.4f} to {test_after['brier_score']:.4f}."
        ),
    }
    write_metrics_json(metrics_dir / "calibration.json", calibration_payload, config=cfg, seed=seed, script="calibrate.py")
    save_reliability_diagram(test_before, test_after, temp, model_name, charts_dir / "reliability_diagram.png")

    # 2. Uncertainty signals & risk-coverage comparison (validation selection, test evaluation)
    val_correct = val_raw["preds"] == val_raw["labels"]
    test_correct = test_raw["preds"] == test_raw["labels"]

    val_signals: dict[str, np.ndarray] = {
        "max_softmax": np.max(val_raw["probs"], axis=1),
        "calibrated_max_softmax": np.max(val_cal_probs, axis=1),
        "predictive_entropy": -predictive_entropy_from_probs(val_raw["probs"]),
    }
    test_signals: dict[str, np.ndarray] = {
        "max_softmax": np.max(test_raw["probs"], axis=1),
        "calibrated_max_softmax": np.max(test_cal_probs, axis=1),
        "predictive_entropy": -predictive_entropy_from_probs(test_raw["probs"]),
    }
    test_signal_correct: dict[str, np.ndarray] = {
        "max_softmax": test_correct,
        "calibrated_max_softmax": test_correct,
        "predictive_entropy": test_correct,
    }
    val_signal_correct: dict[str, np.ndarray] = {
        "max_softmax": val_correct,
        "calibrated_max_softmax": val_correct,
        "predictive_entropy": val_correct,
    }

    mc_dropout_ran = False
    mc_test_out: dict[str, np.ndarray] | None = None
    if has_dropout_layers(model):
        print(f"Running MC-Dropout (T={mc_passes} stochastic passes, BatchNorm in eval mode) on val & test...")
        mc_val_out = collect_mc_dropout_on_indices(
            model, dataset, val_idx, in_channels, batch_size, device, n_passes=mc_passes, temperature=1.0, seed=seed
        )
        mc_test_out = collect_mc_dropout_on_indices(
            model, dataset, test_idx, in_channels, batch_size, device, n_passes=mc_passes, temperature=1.0, seed=seed + 1
        )
        val_signals["mc_dropout_mean_conf"] = mc_val_out["max_prob"]
        val_signals["mc_dropout_mutual_info"] = -mc_val_out["mutual_information"]
        val_signal_correct["mc_dropout_mean_conf"] = mc_val_out["preds"] == val_raw["labels"]
        val_signal_correct["mc_dropout_mutual_info"] = mc_val_out["preds"] == val_raw["labels"]

        test_signals["mc_dropout_mean_conf"] = mc_test_out["max_prob"]
        test_signals["mc_dropout_mutual_info"] = -mc_test_out["mutual_information"]
        test_signal_correct["mc_dropout_mean_conf"] = mc_test_out["preds"] == test_raw["labels"]
        test_signal_correct["mc_dropout_mutual_info"] = mc_test_out["preds"] == test_raw["labels"]
        mc_dropout_ran = True

    slice_val_rc: dict[str, Any] = {}
    slice_test_rc: dict[str, Any] = {}
    val_thresholds: dict[str, Any] = {}

    for sig_name in val_signals:
        slice_val_rc[sig_name] = compute_risk_coverage(
            val_signals[sig_name], val_signal_correct[sig_name], coverage_targets=cov_targets
        )
        slice_test_rc[sig_name] = compute_risk_coverage(
            test_signals[sig_name], test_signal_correct[sig_name], coverage_targets=cov_targets
        )
        val_thresholds[sig_name] = select_signal_threshold_on_validation(
            val_signals[sig_name], val_signal_correct[sig_name], min_coverage=min_cov
        )

    # Choose best signal strictly by lowest VALIDATION AURC
    best_signal = min(slice_val_rc.keys(), key=lambda k: slice_val_rc[k]["aurc"])

    # 3. Patient-level uncertainty (n=35 unseen test patients)
    pat_raw = aggregate_patient_predictions(test_raw["probs"], test_raw["labels"], test_raw["pids"])
    pat_cal = aggregate_patient_predictions(test_cal_probs, test_raw["labels"], test_raw["pids"])
    pat_correct = pat_raw["preds"] == pat_raw["labels"]

    patient_signals_test: dict[str, Any] = {
        "max_softmax": compute_risk_coverage(
            np.max(pat_raw["probs"], axis=1), pat_correct, coverage_targets=cov_targets
        ),
        "calibrated_max_softmax": compute_risk_coverage(
            np.max(pat_cal["probs"], axis=1), pat_cal["preds"] == pat_cal["labels"], coverage_targets=cov_targets
        ),
        "predictive_entropy": compute_risk_coverage(
            -predictive_entropy_from_probs(pat_raw["probs"]), pat_correct, coverage_targets=cov_targets
        ),
    }
    if mc_test_out is not None:
        pat_mc = aggregate_patient_predictions(mc_test_out["mean_probs"], test_raw["labels"], test_raw["pids"])
        patient_signals_test["mc_dropout_mean_conf"] = compute_risk_coverage(
            np.max(pat_mc["probs"], axis=1), pat_mc["preds"] == pat_mc["labels"], coverage_targets=cov_targets
        )

    uncertainty_payload = {
        "model_name": model_name,
        "mc_dropout_enabled": mc_dropout_ran,
        "mc_dropout_passes": mc_passes if mc_dropout_ran else 0,
        "temperature_used": temp,
        "best_signal_by_val_aurc": best_signal,
        "default_abstention_signal": "max_softmax",
        "default_threshold": 0.92,
        "validation_risk_coverage": slice_val_rc,
        "validation_selected_thresholds": val_thresholds,
        "test_slice_risk_coverage": slice_test_rc,
        "test_patient_risk_coverage": patient_signals_test,
        "patient_level_note": (
            f"Patient-level risk-coverage is evaluated on n={len(pat_raw['pids'])} unseen test patients "
            f"(only {int((~pat_correct).sum())} misclassified patients). Small n limits statistical power "
            "for comparing patient-level abstention curves."
        ),
    }
    write_metrics_json(
        metrics_dir / "uncertainty_comparison.json",
        uncertainty_payload,
        config=cfg,
        seed=seed,
        script="calibrate.py",
    )
    save_risk_coverage_chart(slice_test_rc, charts_dir / "risk_coverage_comparison.png")

    # Update confidence_threshold.json WITHOUT removing any old keys (preserve tau=0.92 default)
    conf_thresh_path = models_dir / "confidence_threshold.json"
    if conf_thresh_path.exists():
        with open(conf_thresh_path, "r", encoding="utf-8") as f:
            conf_data = json.load(f)
    else:
        conf_data = {
            "model_name": model_name,
            "confidence_threshold": 0.92,
            "selection_split": "validation_only",
            "min_coverage_constraint": min_cov,
        }
    conf_data["recommended_uncertainty_signal"] = best_signal
    conf_data["recommended_signal_threshold"] = val_thresholds[best_signal]["threshold"]
    conf_data["temperature"] = temp
    conf_data["available_signals"] = {
        k: {
            "val_threshold": val_thresholds[k]["threshold"],
            "val_aurc": slice_val_rc[k]["aurc"],
            "test_aurc": slice_test_rc[k]["aurc"],
        }
        for k in slice_test_rc
    }
    write_metrics_json(conf_thresh_path, conf_data, config=cfg, seed=seed, script="calibrate.py")

    print("\n" + "=" * 78)
    print(f"CALIBRATION RESULTS ({model_name}, T={temp:.4f} fitted on validation only)")
    print("=" * 78)
    print(f"  Test BEFORE: ECE={test_before['ece']:.5f} | Brier={test_before['brier_score']:.5f} | NLL={test_before['nll']:.5f}")
    print(f"  Test AFTER:  ECE={test_after['ece']:.5f} | Brier={test_after['brier_score']:.5f} | NLL={test_after['nll']:.5f}")
    print("-" * 78)
    print("UNCERTAINTY SIGNALS (Unseen Test Slices, n=480)")
    for k, r in slice_test_rc.items():
        tag = " *BEST VAL*" if k == best_signal else ""
        print(f"  {k:24s} | Val AURC={slice_val_rc[k]['aurc']:.5f} | Test AURC={r['aurc']:.5f} | Acc@70%={r['accuracy_at_coverage']['70%']:.4f}{tag}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
