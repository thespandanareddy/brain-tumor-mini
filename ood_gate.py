"""Phase 6B: Out-of-Distribution (OOD) and Input Quality Gate.

Combines:
1. Pre-model image quality checks (channels, finiteness, min size 64x64, non-constant, aspect ratio).
2. Class-conditional Mahalanobis distance on penultimate features fitted STRICTLY on TRAIN slices
   with covariance shrinkage.
3. Logit Energy score as a secondary OOD score.
4. Rejection threshold chosen STRICTLY on VALIDATION slices (<=5% validation false-rejection rate).

IMPORTANT LIMITATION: The Figshare dataset contains ONLY three tumor classes and NO healthy brain
scans. Therefore, this gate CANNOT distinguish a healthy/tumor-free brain MRI from a tumor-bearing
brain MRI; it only detects image quality defects and non-MRI / strongly out-of-domain inputs.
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
from PIL import Image, ImageDraw
from scipy.special import logsumexp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data_prep import (
    BrainTumorClassificationDataset,
    build_or_load_dataset,
    configure_cpu,
    load_config,
    prepare_classifier_tensor,
    preprocess_raw_image,
    resolve_path,
    save_or_load_splits,
)
from evaluate import load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


def check_image_quality(
    raw_image: np.ndarray,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic pre-model input quality checks returning machine-readable reason."""
    ood_cfg = (cfg or {}).get("ood", {})
    min_size = int(ood_cfg.get("min_image_size", 64))
    min_std = float(ood_cfg.get("min_std_threshold", 1e-4))
    min_ar = float(ood_cfg.get("min_aspect_ratio", 0.5))
    max_ar = float(ood_cfg.get("max_aspect_ratio", 2.0))

    arr = np.asarray(raw_image)
    if arr.ndim == 3:
        if arr.shape[2] in (1, 3, 4):
            arr = arr[:, :, :3].mean(axis=-1)
        else:
            return {"accepted": False, "reason": "invalid_channels", "detail": f"Unsupported shape {arr.shape}"}
    elif arr.ndim != 2:
        return {"accepted": False, "reason": "invalid_channels", "detail": f"Expected 2D image, got {arr.ndim}D"}

    arr = arr.astype(np.float32)
    if arr.size == 0 or not np.isfinite(arr).all():
        return {"accepted": False, "reason": "non_finite_pixels", "detail": "Image contains NaN or infinite pixels."}

    h, w = arr.shape
    if h < min_size or w < min_size:
        return {
            "accepted": False,
            "reason": "low_resolution",
            "detail": f"Image size {w}x{h} is below minimum {min_size}x{min_size}.",
        }

    ar = float(w) / float(h)
    if ar < min_ar or ar > max_ar:
        return {
            "accepted": False,
            "reason": "extreme_aspect_ratio",
            "detail": f"Aspect ratio {ar:.2f} outside accepted range [{min_ar}, {max_ar}].",
        }

    rng_val = float(arr.max() - arr.min())
    std_val = float(arr.std())
    if rng_val < min_std or std_val < min_std:
        return {
            "accepted": False,
            "reason": "constant_image",
            "detail": "Image is blank or constant intensity.",
        }

    return {"accepted": True, "reason": None, "detail": "ok", "shape": [int(h), int(w)]}


def extract_penultimate_and_logits(
    model: nn.Module,
    x: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract penultimate dense features (input to final nn.Linear) and raw logits."""
    captured: list[torch.Tensor] = []

    # Locate the final nn.Linear classification layer
    last_linear: nn.Module | None = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is None:
        raise RuntimeError("Could not locate final Linear layer for penultimate feature extraction.")

    def pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
        captured.append(inputs[0].detach().cpu())

    handle = last_linear.register_forward_pre_hook(pre_hook)
    model.eval()
    try:
        with torch.no_grad():
            logits = model(x).detach().cpu().numpy()
    finally:
        handle.remove()

    feats = captured[0].numpy().astype(np.float64)
    return feats, logits.astype(np.float64)


def compute_energy_score(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Negative free energy E(x) = -T * logsumexp(logits / T). Higher = more OOD."""
    t = max(float(temperature), 1e-6)
    return -t * logsumexp(np.asarray(logits, dtype=np.float64) / t, axis=1)


def fit_mahalanobis_params(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    num_classes: int = 3,
    shrinkage: float = 0.10,
) -> dict[str, np.ndarray]:
    """Fit class-conditional means and shrunk shared covariance strictly from TRAIN features/labels."""
    z = np.asarray(train_features, dtype=np.float64)
    y = np.asarray(train_labels, dtype=np.int64)
    d = z.shape[1]

    means = np.zeros((num_classes, d), dtype=np.float64)
    centered_parts = []
    for c in range(num_classes):
        zc = z[y == c]
        if len(zc) == 0:
            raise ValueError(f"Missing class {c} in training features.")
        mu_c = zc.mean(axis=0)
        means[c] = mu_c
        centered_parts.append(zc - mu_c)

    centered = np.concatenate(centered_parts, axis=0)
    cov = (centered.T @ centered) / max(len(centered) - 1, 1)
    mean_var = float(np.trace(cov) / max(d, 1))
    cov_shrunk = (1.0 - float(shrinkage)) * cov + float(shrinkage) * max(mean_var, 1e-6) * np.eye(d, dtype=np.float64)
    precision = np.linalg.pinv(cov_shrunk)
    return {"class_means": means, "precision": precision}


def mahalanobis_scores(
    features: np.ndarray,
    class_means: np.ndarray,
    precision: np.ndarray,
) -> np.ndarray:
    """Return minimum squared Mahalanobis distance across classes (lower = in-distribution)."""
    z = np.asarray(features, dtype=np.float64)
    dists = []
    for c in range(class_means.shape[0]):
        diff = z - class_means[c][None, :]
        # diag(diff @ precision @ diff.T)
        d2 = np.einsum("ni,ij,nj->n", diff, precision, diff)
        dists.append(np.maximum(0.0, d2))
    return np.min(np.stack(dists, axis=1), axis=1)


def select_ood_threshold_on_validation(
    val_scores: np.ndarray,
    max_val_rejection_rate: float = 0.05,
) -> float:
    """Choose OOD rejection threshold strictly on validation scores (never inspects labels or test data)."""
    q = float(np.clip(1.0 - float(max_val_rejection_rate), 0.50, 0.999))
    return float(np.quantile(np.asarray(val_scores, dtype=np.float64), q))


class InputGate:
    """Runtime quality + Mahalanobis/Energy OOD input gate loaded from saved .npz artifact."""

    def __init__(
        self,
        class_means: np.ndarray,
        precision: np.ndarray,
        mahalanobis_threshold: float,
        energy_threshold: float,
        energy_temperature: float = 1.0,
        model_name: str = "custom_cnn",
        cfg: dict[str, Any] | None = None,
    ) -> None:
        self.class_means = np.asarray(class_means, dtype=np.float64)
        self.precision = np.asarray(precision, dtype=np.float64)
        self.mahalanobis_threshold = float(mahalanobis_threshold)
        self.energy_threshold = float(energy_threshold)
        self.energy_temperature = float(energy_temperature)
        self.model_name = model_name
        self.cfg = cfg or {}

    @classmethod
    def from_npz(cls, path: Path, cfg: dict[str, Any] | None = None) -> "InputGate":
        data = np.load(path, allow_pickle=False)
        return cls(
            class_means=data["class_means"],
            precision=data["precision"],
            mahalanobis_threshold=float(data["mahalanobis_threshold"]),
            energy_threshold=float(data["energy_threshold"]),
            energy_temperature=float(data["energy_temperature"]),
            model_name=str(data["model_name"].item()) if data["model_name"].ndim == 0 else str(data["model_name"]),
            cfg=cfg,
        )

    def evaluate_raw(
        self,
        raw_image: np.ndarray,
        clf_model: nn.Module,
        in_channels: int,
        image_size: int,
        device: torch.device,
    ) -> dict[str, Any]:
        """Run pre-model quality checks followed by Mahalanobis + Energy OOD scoring."""
        q = check_image_quality(raw_image, self.cfg)
        if not q["accepted"]:
            return {
                "accepted": False,
                "reason": q["reason"],
                "detail": q["detail"],
                "score": None,
                "threshold": round(self.mahalanobis_threshold, 3),
                "energy_score": None,
                "energy_threshold": round(self.energy_threshold, 3),
            }

        img_01 = preprocess_raw_image(raw_image, image_size=image_size)
        t = prepare_classifier_tensor(img_01, in_channels=in_channels).unsqueeze(0).to(device)
        feats, logits = extract_penultimate_and_logits(clf_model, t)
        m_score = float(mahalanobis_scores(feats, self.class_means, self.precision)[0])
        e_score = float(compute_energy_score(logits, temperature=self.energy_temperature)[0])

        is_ood = m_score > self.mahalanobis_threshold
        return {
            "accepted": not is_ood,
            "reason": "out_of_distribution" if is_ood else None,
            "detail": (
                f"Mahalanobis score {m_score:.1f} exceeds validation gate threshold {self.mahalanobis_threshold:.1f}."
                if is_ood
                else "Passed quality and in-distribution checks."
            ),
            "score": round(m_score, 3),
            "threshold": round(self.mahalanobis_threshold, 3),
            "energy_score": round(e_score, 3),
            "energy_threshold": round(self.energy_threshold, 3),
        }


def _build_local_ood_sets(seed: int = 42, image_size: int = 128) -> dict[str, list[np.ndarray]]:
    """Build purely offline synthetic OOD image sets (zero network downloads)."""
    rng = np.random.default_rng(seed)
    sets: dict[str, list[np.ndarray]] = {}

    # 1. Uniform noise
    sets["uniform_noise"] = [
        rng.uniform(0.0, 255.0, size=(image_size, image_size)).astype(np.float32) for _ in range(60)
    ]

    # 2. Blank / constant images
    sets["blank_constant"] = [
        np.full((image_size, image_size), float(val), dtype=np.float32)
        for val in np.linspace(0, 255, 30)
    ]

    # 3. Linear gradients (horizontal, vertical, diagonal)
    grads = []
    yy, xx = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    for k in range(60):
        angle = rng.uniform(0, 2 * np.pi)
        g = np.cos(angle) * xx + np.sin(angle) * yy
        g = (g - g.min()) / max(float(g.max() - g.min()), 1e-6) * 255.0
        grads.append(g.astype(np.float32))
    sets["linear_gradients"] = grads

    # 4. Pillow-generated geometric tiled patterns (checkerboards & stripes)
    tiles = []
    for k in range(60):
        img = Image.new("L", (image_size, image_size), color=int(rng.integers(10, 40)))
        draw = ImageDraw.Draw(img)
        step = int(rng.choice([8, 12, 16, 24]))
        for y in range(0, image_size, step):
            for x in range(0, image_size, step):
                if ((x // step) + (y // step)) % 2 == 0:
                    draw.rectangle([x, y, x + step - 1, y + step - 1], fill=int(rng.integers(180, 255)))
        tiles.append(np.asarray(img, dtype=np.float32))
    sets["tiled_patterns"] = tiles

    # 5. Screenshot-like UI drawing crops (bright background, dark toolbars, rectangles, text-like bars)
    shots = []
    for k in range(60):
        bg = int(rng.integers(220, 255))
        img = Image.new("L", (image_size, image_size), color=bg)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, image_size, int(rng.integers(14, 28))], fill=int(rng.integers(20, 70)))
        for _ in range(int(rng.integers(4, 10))):
            x0 = int(rng.integers(4, image_size - 24))
            y0 = int(rng.integers(28, image_size - 16))
            x1 = min(image_size - 2, x0 + int(rng.integers(16, 70)))
            y1 = min(image_size - 2, y0 + int(rng.integers(6, 26)))
            draw.rectangle([x0, y0, x1, y1], fill=int(rng.integers(80, 200)), outline=int(rng.integers(0, 60)))
        shots.append(np.asarray(img, dtype=np.float32))
    sets["screenshot_like_drawings"] = shots

    return sets


def _collect_split_feats(
    model: nn.Module,
    dataset: dict[str, np.ndarray],
    indices: np.ndarray,
    in_channels: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ds = BrainTumorClassificationDataset(
        dataset["images"], dataset["labels"], dataset["pids"],
        indices, in_channels=in_channels, is_train=False, aug_cfg={"enabled": False},
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats_l, logits_l, labels_l = [], [], []
    for imgs, lbls, _, _ in loader:
        f, lg = extract_penultimate_and_logits(model, imgs.to(device))
        feats_l.append(f)
        logits_l.append(lg)
        labels_l.append(lbls.numpy())
    return np.concatenate(feats_l, axis=0), np.concatenate(logits_l, axis=0), np.concatenate(labels_l, axis=0)


def save_ood_histogram(
    id_scores: np.ndarray,
    ood_scores_by_set: dict[str, list[float]],
    threshold: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=150)
    all_ood = [s for vals in ood_scores_by_set.values() for s in vals]
    clip_hi = float(np.percentile(np.concatenate([id_scores, np.array(all_ood)]) if all_ood else id_scores, 98))
    clip_hi = max(clip_hi, threshold * 1.4)
    bins = np.linspace(0.0, clip_hi, 36)

    ax.hist(np.clip(id_scores, 0, clip_hi), bins=bins, density=True, alpha=0.65, color="#0F5C7A", label="In-distribution test MRIs (n=480)")
    if all_ood:
        ax.hist(np.clip(all_ood, 0, clip_hi), bins=bins, density=True, alpha=0.55, color="#A32A2A", label=f"Combined OOD sets (n={len(all_ood)})")
    ax.axvline(threshold, color="#16202A", linestyle="--", linewidth=2.0, label=f"Val 95% Gate Threshold ({threshold:.1f})")

    ax.set_xlabel("Squared Mahalanobis Distance (clipped at 98th pct)")
    ax.set_ylabel("Density")
    ax.set_title("Input Gate Score Distribution: In-Distribution MRI vs Local OOD Sets", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5)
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

    ood_cfg = cfg.get("ood", {})
    max_val_rej = float(ood_cfg.get("max_val_rejection_rate", 0.05))
    shrinkage = float(ood_cfg.get("covariance_shrinkage", 0.10))
    energy_temp = float(ood_cfg.get("energy_temperature", 1.0))
    batch_size = int(cfg["training"]["batch_size"])
    image_size = int(cfg["dataset"]["image_size"])
    num_classes = len(cfg["dataset"]["class_names"])

    best_ckpt = models_dir / "best_classifier.pt"
    model, ckpt = load_trained_classifier(best_ckpt, cfg, device)
    model_name = str(ckpt["model_name"])
    in_channels = int(ckpt["model_meta"]["in_channels"])

    train_idx = np.asarray(patient_splits["train_idx"], dtype=np.int64)
    val_idx = np.asarray(patient_splits["val_idx"], dtype=np.int64)
    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)

    print(f"Fitting Mahalanobis & Energy OOD gate for {model_name} on TRAIN ({len(train_idx)} slices)...")
    tr_feats, _tr_logits, tr_labels = _collect_split_feats(model, dataset, train_idx, in_channels, batch_size, device)
    va_feats, va_logits, _ = _collect_split_feats(model, dataset, val_idx, in_channels, batch_size, device)
    te_feats, te_logits, _ = _collect_split_feats(model, dataset, test_idx, in_channels, batch_size, device)

    params = fit_mahalanobis_params(tr_feats, tr_labels, num_classes=num_classes, shrinkage=shrinkage)
    va_m_scores = mahalanobis_scores(va_feats, params["class_means"], params["precision"])
    te_m_scores = mahalanobis_scores(te_feats, params["class_means"], params["precision"])

    va_e_scores = compute_energy_score(va_logits, temperature=energy_temp)
    te_e_scores = compute_energy_score(te_logits, temperature=energy_temp)

    # Thresholds selected STRICTLY on validation slices
    m_thresh = select_ood_threshold_on_validation(va_m_scores, max_val_rejection_rate=max_val_rej)
    e_thresh = select_ood_threshold_on_validation(va_e_scores, max_val_rejection_rate=max_val_rej)

    # Save gate artifact
    gate_npz = models_dir / "ood_gate.npz"
    np.savez_compressed(
        gate_npz,
        class_means=params["class_means"],
        precision=params["precision"],
        mahalanobis_threshold=np.array(m_thresh, dtype=np.float64),
        energy_threshold=np.array(e_thresh, dtype=np.float64),
        energy_temperature=np.array(energy_temp, dtype=np.float64),
        model_name=np.array(model_name),
    )

    gate = InputGate.from_npz(gate_npz, cfg=cfg)

    # Evaluate on in-distribution validation & test slices
    val_accept_m = float((va_m_scores <= m_thresh).mean())
    test_accept_m = float((te_m_scores <= m_thresh).mean())
    test_accept_e = float((te_e_scores <= e_thresh).mean())

    # Evaluate on local offline OOD sets (no downloads!)
    ood_sets = _build_local_ood_sets(seed=seed, image_size=image_size)
    ood_summary: dict[str, Any] = {}
    ood_scores_for_hist: dict[str, list[float]] = {}

    for set_name, imgs in ood_sets.items():
        n_total = len(imgs)
        n_rej_total = 0
        n_rej_quality = 0
        n_rej_mahal = 0
        n_rej_energy = 0
        m_list: list[float] = []
        reason_counts: dict[str, int] = {}

        for raw in imgs:
            res = gate.evaluate_raw(raw, model, in_channels, image_size, device)
            if not res["accepted"]:
                n_rej_total += 1
                r = str(res["reason"])
                reason_counts[r] = reason_counts.get(r, 0) + 1
                if r == "out_of_distribution":
                    n_rej_mahal += 1
                else:
                    n_rej_quality += 1
            if res["score"] is not None:
                m_list.append(float(res["score"]))
            if res["energy_score"] is not None and float(res["energy_score"]) > e_thresh:
                n_rej_energy += 1

        if m_list:
            ood_scores_for_hist[set_name] = m_list

        ood_summary[set_name] = {
            "n_samples": n_total,
            "rejected_count": n_rej_total,
            "rejection_rate_percent": round(100.0 * n_rej_total / max(n_total, 1), 2),
            "rejected_by_quality_check": n_rej_quality,
            "rejected_by_mahalanobis": n_rej_mahal,
            "rejected_by_energy_alt": n_rej_energy,
            "energy_rejection_rate_percent": round(100.0 * n_rej_energy / max(n_total, 1), 2),
            "mean_mahalanobis": round(float(np.mean(m_list)), 2) if m_list else None,
            "reason_breakdown": reason_counts,
        }

    # Build histogram bin data for native SVG chart in Phase 12
    all_ood_flat = [s for vals in ood_scores_for_hist.values() for s in vals]
    clip_hi = float(np.percentile(np.concatenate([te_m_scores, np.array(all_ood_flat)]) if all_ood_flat else te_m_scores, 98))
    clip_hi = max(clip_hi, m_thresh * 1.4)
    edges = np.linspace(0.0, clip_hi, 25)
    id_hist, _ = np.histogram(np.clip(te_m_scores, 0, clip_hi), bins=edges)
    ood_hist, _ = np.histogram(np.clip(all_ood_flat, 0, clip_hi), bins=edges) if all_ood_flat else (np.zeros(len(edges) - 1, dtype=int), edges)

    save_ood_histogram(te_m_scores, ood_scores_for_hist, m_thresh, charts_dir / "ood_gate_histogram.png")

    report = {
        "model_name": model_name,
        "gate_method": "quality_checks + class_conditional_mahalanobis",
        "alternative_score": "logit_energy",
        "fit_split": "train_only",
        "threshold_selection_split": "validation_only",
        "max_val_rejection_rate": max_val_rej,
        "covariance_shrinkage": shrinkage,
        "mahalanobis_threshold": round(m_thresh, 3),
        "energy_threshold": round(e_thresh, 3),
        "validation_id": {
            "n_slices": int(len(val_idx)),
            "acceptance_rate_percent": round(val_accept_m * 100.0, 2),
            "mean_mahalanobis": round(float(va_m_scores.mean()), 2),
        },
        "test_id": {
            "n_slices": int(len(test_idx)),
            "acceptance_rate_percent": round(test_accept_m * 100.0, 2),
            "energy_acceptance_rate_percent": round(test_accept_e * 100.0, 2),
            "mean_mahalanobis": round(float(te_m_scores.mean()), 2),
            "median_mahalanobis": round(float(np.median(te_m_scores)), 2),
        },
        "ood_sets": ood_summary,
        "cifar10_status": "not_cached_locally_skipped_offline",
        "histogram_bins": [
            {
                "bin_lower": round(float(edges[i]), 2),
                "bin_upper": round(float(edges[i + 1]), 2),
                "id_count": int(id_hist[i]),
                "ood_count": int(ood_hist[i]),
            }
            for i in range(len(edges) - 1)
        ],
        "healthy_brain_limitation": (
            "CRITICAL LIMITATION: Because the Figshare Jun Cheng training dataset contains ONLY three "
            "tumor classes (meningioma, glioma, pituitary tumor) and ZERO healthy/tumor-free brain MRIs, "
            "healthy brain MRIs share nearly identical cranial anatomy with tumor-bearing slices and are "
            "NOT reliably rejected by this OOD gate. This system must NEVER be used to screen healthy scans."
        ),
    }
    write_metrics_json(metrics_dir / "ood_gate.json", report, config=cfg, seed=seed, script="ood_gate.py")

    print("\n" + "=" * 84)
    print(f"OOD INPUT GATE RESULTS ({model_name}, Mahal threshold={m_thresh:.2f}, Energy threshold={e_thresh:.2f})")
    print("=" * 84)
    print(f"  In-Distribution Test MRIs (n={len(test_idx)}): Accepted = {test_accept_m*100:.2f}% (Energy alt: {test_accept_e*100:.2f}%)")
    for s_name, s_info in ood_summary.items():
        print(
            f"  OOD {s_name:24s} (n={s_info['n_samples']:2d}): "
            f"Rejected = {s_info['rejection_rate_percent']:6.2f}% "
            f"(quality={s_info['rejected_by_quality_check']}, mahal={s_info['rejected_by_mahalanobis']}, energy_alt={s_info['energy_rejection_rate_percent']:.1f}%)"
        )
    print(f"\n  Limitation: {report['healthy_brain_limitation']}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
