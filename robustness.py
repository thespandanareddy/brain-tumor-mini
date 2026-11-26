"""Phase 6A: Input perturbation robustness stress-testing on the 480 unseen test slices.

Applies six reproducible MRI / imaging corruption families at multiple severities before
model tensor preparation:
  1. Gaussian noise (sigma 0.02..0.20)
  2. Gaussian blur (sigma 0.5..3.0)
  3. Brightness shift (-0.30..+0.30)
  4. Contrast scaling (0.50..1.50)
  5. Rotation (5..30 degrees)
  6. JPEG compression (quality 90..10)

Evaluates slice accuracy, patient accuracy, mean confidence, and selective accuracy at
the fixed validation-selected threshold tau for both CustomCNN and MobileNetV2.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch

from data_prep import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_or_load_dataset,
    configure_cpu,
    load_config,
    normalize_image,
    resolve_path,
    save_or_load_splits,
)
from evaluate import aggregate_patient_predictions, load_trained_classifier
from utils.repro import set_all_seeds, write_metrics_json


def apply_perturbation(
    img_01: np.ndarray,
    kind: str,
    severity: float,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a named perturbation to a 2D [0,1] float32 image, preserving shape and [0,1] range."""
    arr = np.clip(np.asarray(img_01, dtype=np.float32), 0.0, 1.0)
    if rng is None:
        rng = np.random.default_rng(42)

    if kind == "clean":
        return arr.copy()

    if kind == "gaussian_noise":
        noisy = arr + rng.normal(0.0, float(severity), size=arr.shape).astype(np.float32)
        return normalize_image(np.clip(noisy, 0.0, 1.0))

    if kind == "gaussian_blur":
        blurred = gaussian_filter(arr, sigma=float(severity)).astype(np.float32)
        return normalize_image(np.clip(blurred, 0.0, 1.0))

    if kind == "brightness_shift":
        # Clip saturation/underexposure without re-stretching back to [0,1] so intensity shifts persist
        return np.clip(arr + float(severity), 0.0, 1.0).astype(np.float32)

    if kind == "contrast_scale":
        mu = float(arr.mean())
        scaled = (arr - mu) * float(severity) + mu
        return np.clip(scaled, 0.0, 1.0).astype(np.float32)

    if kind == "rotation":
        pil = Image.fromarray(arr, mode="F")
        rot = pil.rotate(float(severity), resample=Image.BILINEAR, fillcolor=0.0)
        return np.clip(np.asarray(rot, dtype=np.float32), 0.0, 1.0)

    if kind == "jpeg_compression":
        u8 = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(u8, mode="L").save(buf, format="JPEG", quality=int(round(severity)))
        buf.seek(0)
        with Image.open(buf) as dec:
            out = np.asarray(dec.convert("L"), dtype=np.float32) / 255.0
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    raise ValueError(f"Unknown perturbation kind: '{kind}'")


def _eval_perturbed_batch(
    model: torch.nn.Module,
    imgs_01: np.ndarray,
    labels: np.ndarray,
    pids: np.ndarray,
    in_channels: int,
    tau: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    n = len(imgs_01)
    probs_parts = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            chunk = imgs_01[start : start + batch_size]
            if in_channels == 1:
                t = torch.from_numpy(chunk[:, None, :, :].astype(np.float32))
            else:
                rgb = np.repeat(chunk[:, None, :, :], 3, axis=1).astype(np.float32)
                rgb = (rgb - IMAGENET_MEAN[None, :, :, :]) / IMAGENET_STD[None, :, :, :]
                t = torch.from_numpy(rgb.astype(np.float32))
            probs = torch.softmax(model(t.to(device)), dim=1).cpu().numpy()
            probs_parts.append(probs)

    all_probs = np.concatenate(probs_parts, axis=0)
    preds = np.argmax(all_probs, axis=1)
    confs = np.max(all_probs, axis=1)
    correct = preds == labels
    slice_acc = float(correct.mean())

    accepted = confs >= tau
    cov = float(accepted.mean())
    sel_acc = float(correct[accepted].mean()) if accepted.any() else None

    pat_agg = aggregate_patient_predictions(all_probs, labels, pids)
    pat_acc = float((pat_agg["preds"] == pat_agg["labels"]).mean())

    return {
        "slice_accuracy": round(slice_acc, 4),
        "patient_accuracy": round(pat_acc, 4),
        "mean_confidence": round(float(confs.mean()), 4),
        "selective_accuracy": round(sel_acc, 4) if sel_acc is not None else None,
        "coverage_percent": round(cov * 100.0, 2),
        "n_accepted": int(accepted.sum()),
    }


def save_robustness_figure(results: dict[str, Any], out_path: Path) -> None:
    pert_order = [
        ("gaussian_noise", "Gaussian Noise (sigma)"),
        ("gaussian_blur", "Gaussian Blur (sigma)"),
        ("brightness_shift", "Brightness Shift"),
        ("contrast_scale", "Contrast Scale"),
        ("rotation", "Rotation (degrees)"),
        ("jpeg_compression", "JPEG Quality (higher=cleaner)"),
    ]
    models = list(results["models"].keys())
    colors = {"custom_cnn": "#0F5C7A", "mobilenet_v2": "#16202A"}
    markers = {"custom_cnn": "o", "mobilenet_v2": "s"}

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 7.6), dpi=150)
    for ax, (p_key, title) in zip(axes.ravel(), pert_order):
        for m_name in models:
            entries = results["models"][m_name]["perturbations"][p_key]
            xs = [e["severity"] for e in entries]
            ys = [e["slice_accuracy"] * 100.0 for e in entries]
            clean_y = results["models"][m_name]["clean"]["slice_accuracy"] * 100.0
            ax.plot(xs, ys, marker=markers.get(m_name, "o"), linewidth=2.0, color=colors.get(m_name, "#555"), label=f"{m_name} (clean {clean_y:.1f}%)")
        if p_key == "jpeg_compression":
            ax.invert_xaxis()
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Slice Accuracy (%)")
        ax.set_ylim(25, 102)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.8, loc="lower left")

    fig.suptitle("Test-Time Perturbation Robustness (n=480 Unseen Test Slices)", fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config()
    rob_cfg = cfg.get("robustness", {})
    seed = int(rob_cfg.get("seed", cfg["project"]["random_seed"]))
    set_all_seeds(seed)
    device = configure_cpu(cfg)
    dataset = build_or_load_dataset(cfg)
    patient_splits, _ = save_or_load_splits(cfg, dataset)

    models_dir = resolve_path(cfg["paths"]["models_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    charts_dir = resolve_path(cfg["paths"]["charts_dir"])
    batch_size = int(cfg["training"]["batch_size"])

    tau = 0.92
    ct_path = models_dir / "confidence_threshold.json"
    if ct_path.exists():
        tau = float(json.loads(ct_path.read_text(encoding="utf-8")).get("confidence_threshold", 0.92))

    test_idx = np.asarray(patient_splits["test_idx"], dtype=np.int64)
    test_imgs = dataset["images"][test_idx].astype(np.float32) / 255.0
    test_labels = dataset["labels"][test_idx].astype(np.int64)
    test_pids = dataset["pids"][test_idx].astype(str)

    pert_specs: dict[str, list[float]] = {
        "gaussian_noise": [float(x) for x in rob_cfg.get("gaussian_noise_sigmas", [0.02, 0.05, 0.10, 0.15, 0.20])],
        "gaussian_blur": [float(x) for x in rob_cfg.get("gaussian_blur_sigmas", [0.5, 1.0, 1.5, 2.0, 3.0])],
        "brightness_shift": [float(x) for x in rob_cfg.get("brightness_shifts", [-0.30, -0.15, 0.15, 0.30])],
        "contrast_scale": [float(x) for x in rob_cfg.get("contrast_scales", [0.50, 0.75, 1.25, 1.50])],
        "rotation": [float(x) for x in rob_cfg.get("rotation_degrees", [5, 10, 15, 20, 30])],
        "jpeg_compression": [float(x) for x in rob_cfg.get("jpeg_qualities", [90, 70, 50, 30, 10])],
    }

    # Pre-generate perturbed test arrays once (shared identically across models!)
    print("Generating seeded perturbed test sets (6 families x severities on n=480 test slices)...")
    perturbed_cache: dict[tuple[str, float], np.ndarray] = {}
    for p_idx, (p_kind, severities) in enumerate(pert_specs.items()):
        for s_idx, sev in enumerate(severities):
            rng = np.random.default_rng(seed + p_idx * 100 + s_idx)
            perturbed_cache[(p_kind, sev)] = np.stack(
                [apply_perturbation(img, p_kind, sev, rng=rng) for img in test_imgs],
                axis=0,
            )

    payload: dict[str, Any] = {
        "n_test_slices": int(len(test_idx)),
        "n_test_patients": int(len(set(test_pids.tolist()))),
        "fixed_confidence_threshold": tau,
        "perturbation_specs": pert_specs,
        "models": {},
    }

    for model_name in ("custom_cnn", "mobilenet_v2"):
        ckpt_path = models_dir / f"{model_name}_patient_best.pt"
        if not ckpt_path.exists():
            continue
        model, ckpt = load_trained_classifier(ckpt_path, cfg, device)
        in_ch = int(ckpt["model_meta"]["in_channels"])

        clean_metrics = _eval_perturbed_batch(model, test_imgs, test_labels, test_pids, in_ch, tau, batch_size, device)
        pert_out: dict[str, list[dict[str, Any]]] = {}
        for p_kind, severities in pert_specs.items():
            rows = []
            for sev in severities:
                m = _eval_perturbed_batch(
                    model, perturbed_cache[(p_kind, sev)], test_labels, test_pids, in_ch, tau, batch_size, device
                )
                rows.append({"severity": sev, **m})
            pert_out[p_kind] = rows

        payload["models"][model_name] = {
            "clean": clean_metrics,
            "perturbations": pert_out,
        }

    write_metrics_json(metrics_dir / "robustness.json", payload, config=cfg, seed=seed, script="robustness.py")
    save_robustness_figure(payload, charts_dir / "robustness_curves.png")

    print("\n" + "=" * 86)
    print("ROBUSTNESS SUMMARY AT HIGHEST SEVERITY (Unseen Test Set, n=480 slices / 35 patients)")
    print("=" * 86)
    for m_name, m_res in payload["models"].items():
        c = m_res["clean"]
        print(f"\nModel: {m_name} | Clean Slice Acc={c['slice_accuracy']:.4f}, Patient Acc={c['patient_accuracy']:.4f}, SelAcc@tau={c['selective_accuracy']}")
        for p_kind, rows in m_res["perturbations"].items():
            # Worst-case severity entry (lowest slice_accuracy)
            worst = min(rows, key=lambda r: r["slice_accuracy"])
            print(
                f"  {p_kind:18s} (sev={str(worst['severity']):5s}) | "
                f"SliceAcc={worst['slice_accuracy']:.4f} | PatAcc={worst['patient_accuracy']:.4f} | "
                f"MeanConf={worst['mean_confidence']:.4f} | SelAcc={worst['selective_accuracy']} (cov={worst['coverage_percent']}%)"
            )
    print("=" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
