"""Stages 2 & 3: Data preprocessing, synchronized augmentation, and patient-wise splitting.

Key guarantees:
- Verified Figshare MATLAB fields: cjdata.image, cjdata.label, cjdata.PID, cjdata.tumorMask.
- Verified label mapping: 1 -> meningioma (idx 0), 2 -> glioma (idx 1), 3 -> pituitary (idx 2).
- Patient-wise splitting via GroupShuffleSplit ensures zero patient overlap across
  train, validation, and test splits.
- Separate random slice-wise split is provided ONLY for data-leakage comparison.
- Augmentation is applied ONLY to training data; validation and test data are never augmented.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import yaml
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset
from tqdm import tqdm

from scripts.download_data import read_mat_slice
from utils.repro import set_all_seeds, write_metrics_json

PROJECT_ROOT = Path(__file__).resolve().parent

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (PROJECT_ROOT / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def set_seed(seed: int) -> None:
    set_all_seeds(seed)


def configure_cpu(cfg: dict[str, Any]) -> torch.device:
    num_threads = int(cfg.get("cpu", {}).get("num_threads", 4))
    torch.set_num_threads(max(1, num_threads))
    device = torch.device("cpu")
    print(f"Computation device: {device} (PyTorch CPU threads: {torch.get_num_threads()})")
    return device


def normalize_image(image: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D grayscale image to float32 in [0.0, 1.0]."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    mn = float(np.min(img))
    mx = float(np.max(img))
    if mx - mn < 1e-8:
        return np.zeros_like(img, dtype=np.float32)
    return np.clip((img - mn) / (mx - mn), 0.0, 1.0).astype(np.float32)


def resize_image(img_01: np.ndarray, image_size: int = 128) -> np.ndarray:
    """Resize normalized [0, 1] grayscale image to (image_size, image_size)."""
    pil_img = Image.fromarray(img_01.astype(np.float32), mode="F")
    resized = pil_img.resize((image_size, image_size), resample=Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def resize_mask(mask: np.ndarray, image_size: int = 128) -> np.ndarray:
    """Resize binary segmentation mask to (image_size, image_size) using nearest neighbor."""
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    pil_mask = Image.fromarray(mask_u8 * 255, mode="L")
    resized = pil_mask.resize((image_size, image_size), resample=Image.NEAREST)
    return (np.asarray(resized) > 127).astype(np.uint8)


def preprocess_raw_image(raw_image: np.ndarray, image_size: int = 128) -> np.ndarray:
    """Convert raw 2D/3D image array to normalized (image_size, image_size) float32 in [0, 1]."""
    img_01 = normalize_image(raw_image)
    return resize_image(img_01, image_size=image_size)


def prepare_classifier_tensor(img_01: np.ndarray, in_channels: int = 1) -> torch.Tensor:
    """Convert normalized 2D [0, 1] image into a PyTorch tensor for Custom CNN or MobileNetV2.

    - in_channels == 1: (1, H, W) float32 in [0, 1]
    - in_channels == 3: (3, H, W) float32 repeated to RGB and ImageNet-normalized
    """
    arr = np.asarray(img_01, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {arr.shape}")
    if in_channels == 1:
        tensor_np = arr[None, :, :]
    elif in_channels == 3:
        rgb = np.repeat(arr[None, :, :], 3, axis=0)
        tensor_np = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    else:
        raise ValueError(f"Unsupported in_channels={in_channels}; expected 1 or 3")
    return torch.from_numpy(tensor_np.astype(np.float32))


def augment_pair(
    img_01: np.ndarray,
    mask: np.ndarray | None = None,
    max_rotation_deg: float = 10.0,
    horizontal_flip_prob: float = 0.5,
    brightness_range: float = 0.10,
    max_translate_frac: float = 0.0,
    scale_range: float = 0.0,
    contrast_range: float = 0.0,
    gamma_range: float = 0.0,
    gaussian_noise_prob: float = 0.0,
    gaussian_noise_std: float = 0.0,
    gaussian_blur_prob: float = 0.0,
    gaussian_blur_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply realistic, synchronized MRI data augmentation for training ONLY.

    Geometric transforms (horizontal flip, rotation, translation, scale) are applied
    identically to the MRI image and any segmentation mask via a single-pass affine warp.
    Photometric/scanner transforms (brightness, contrast, gamma, mild blur, Gaussian sensor
    noise) are applied ONLY to the MRI slice, never to masks. Validation and test sets must
    never call this function.
    """
    if rng is None:
        rng = np.random.default_rng()

    out_img = img_01.astype(np.float32).copy()
    out_mask = mask.astype(np.uint8).copy() if mask is not None else None

    # 1. Horizontal flip (synchronized)
    if horizontal_flip_prob > 0 and rng.random() < horizontal_flip_prob:
        out_img = np.ascontiguousarray(np.fliplr(out_img))
        if out_mask is not None:
            out_mask = np.ascontiguousarray(np.fliplr(out_mask))

    # 2. Synchronized single-pass affine transform: rotation + translation + zoom/scale
    if max_rotation_deg > 0 or max_translate_frac > 0 or scale_range > 0:
        h, w = out_img.shape
        cx, cy = w / 2.0, h / 2.0
        angle_deg = float(rng.uniform(-max_rotation_deg, max_rotation_deg)) if max_rotation_deg > 0 else 0.0
        scale = float(rng.uniform(1.0 - scale_range, 1.0 + scale_range)) if scale_range > 0 else 1.0
        tx = float(rng.uniform(-max_translate_frac, max_translate_frac)) * w if max_translate_frac > 0 else 0.0
        ty = float(rng.uniform(-max_translate_frac, max_translate_frac)) * h if max_translate_frac > 0 else 0.0

        theta = math.radians(angle_deg)
        inv_s = 1.0 / max(scale, 1e-4)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        a = inv_s * cos_t
        b = inv_s * sin_t
        c = cx - a * (cx + tx) - b * (cy + ty)
        d = -inv_s * sin_t
        e = inv_s * cos_t
        f = cy - d * (cx + tx) - e * (cy + ty)
        coeffs = (a, b, c, d, e, f)

        pil_img = Image.fromarray(out_img, mode="F")
        pil_img = pil_img.transform((w, h), Image.AFFINE, data=coeffs, resample=Image.BILINEAR, fillcolor=0.0)
        out_img = np.clip(np.asarray(pil_img, dtype=np.float32), 0.0, 1.0)

        if out_mask is not None:
            pil_mask = Image.fromarray(out_mask * 255, mode="L")
            pil_mask = pil_mask.transform((w, h), Image.AFFINE, data=coeffs, resample=Image.NEAREST, fillcolor=0)
            out_mask = (np.asarray(pil_mask) > 127).astype(np.uint8)

    # 3. Mild brightness scaling (MRI only)
    if brightness_range > 0:
        factor = float(rng.uniform(1.0 - brightness_range, 1.0 + brightness_range))
        out_img = np.clip(out_img * factor, 0.0, 1.0).astype(np.float32)

    # 4. Mild contrast adjustment around slice mean (MRI only)
    if contrast_range > 0:
        c_factor = float(rng.uniform(1.0 - contrast_range, 1.0 + contrast_range))
        mean_val = float(out_img.mean())
        out_img = np.clip((out_img - mean_val) * c_factor + mean_val, 0.0, 1.0).astype(np.float32)

    # 5. Mild gamma intensity curve adjustment (MRI only)
    if gamma_range > 0:
        gamma = float(rng.uniform(1.0 - gamma_range, 1.0 + gamma_range))
        out_img = np.clip(np.power(np.clip(out_img, 0.0, 1.0), gamma), 0.0, 1.0).astype(np.float32)

    # 6. Mild Gaussian PSF blur (MRI only)
    if gaussian_blur_prob > 0 and gaussian_blur_sigma > 0 and rng.random() < gaussian_blur_prob:
        sigma = float(rng.uniform(0.25, max(0.26, gaussian_blur_sigma)))
        out_img = np.clip(gaussian_filter(out_img, sigma=sigma), 0.0, 1.0).astype(np.float32)

    # 7. Mild Gaussian sensor noise (MRI only)
    if gaussian_noise_prob > 0 and gaussian_noise_std > 0 and rng.random() < gaussian_noise_prob:
        noise_std = float(rng.uniform(0.005, max(0.006, gaussian_noise_std)))
        noise = rng.normal(0.0, noise_std, size=out_img.shape).astype(np.float32)
        out_img = np.clip(out_img + noise, 0.0, 1.0).astype(np.float32)

    return out_img, out_mask


def build_or_load_dataset(cfg: dict[str, Any], force_rebuild: bool = False) -> dict[str, np.ndarray]:
    """Build or load the preprocessed 128x128 dataset cache from extracted .mat files."""
    cache_path = resolve_path(cfg["dataset"]["processed_cache"])
    if cache_path.exists() and not force_rebuild:
        data = np.load(cache_path, allow_pickle=False)
        return {k: data[k] for k in data.files}

    extracted_dir = resolve_path(cfg["dataset"]["extracted_dir"])
    image_size = int(cfg["dataset"]["image_size"])
    label_map = {int(k): v for k, v in cfg["dataset"]["label_map"].items()}
    class_names = list(cfg["dataset"]["class_names"])

    mat_files = sorted(
        extracted_dir.glob("*.mat"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    if not mat_files:
        raise FileNotFoundError(
            f"No .mat files found in {extracted_dir}. Run 'python scripts/download_data.py' first."
        )

    images_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    has_mask_list: list[bool] = []
    labels_list: list[int] = []
    pids_list: list[str] = []
    files_list: list[str] = []

    skipped = 0
    print(f"Building preprocessed {image_size}x{image_size} dataset cache from {len(mat_files)} .mat files...")
    for mat_path in tqdm(mat_files, desc="Preprocessing .mat slices"):
        try:
            sample, _ = read_mat_slice(mat_path)
            raw_label = sample["label"]
            if raw_label not in label_map:
                skipped += 1
                continue
            cls_idx = class_names.index(label_map[raw_label])
            img_raw = sample["image"]
            if img_raw.ndim != 2 or img_raw.size == 0 or not np.isfinite(img_raw).all():
                skipped += 1
                continue

            img_resized = preprocess_raw_image(img_raw, image_size=image_size)
            img_u8 = np.clip(np.round(img_resized * 255.0), 0, 255).astype(np.uint8)

            mask_raw = sample["mask"]
            if mask_raw is not None and mask_raw.shape == img_raw.shape and int(mask_raw.sum()) > 0:
                mask_resized = resize_mask(mask_raw, image_size=image_size)
                has_valid_mask = bool(mask_resized.sum() > 0)
            else:
                mask_resized = np.zeros((image_size, image_size), dtype=np.uint8)
                has_valid_mask = False

            images_list.append(img_u8)
            masks_list.append(mask_resized)
            has_mask_list.append(has_valid_mask)
            labels_list.append(cls_idx)
            pids_list.append(sample["pid"])
            files_list.append(sample["file"])
        except Exception as exc:
            print(f"Warning: skipping corrupted file {mat_path.name}: {exc}")
            skipped += 1

    if not images_list:
        raise RuntimeError("No valid MRI slices could be loaded from the dataset.")

    dataset = {
        "images": np.stack(images_list, axis=0),
        "masks": np.stack(masks_list, axis=0),
        "has_mask": np.asarray(has_mask_list, dtype=bool),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "pids": np.asarray(pids_list, dtype=str),
        "files": np.asarray(files_list, dtype=str),
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **dataset)
    print(
        f"Saved preprocessed cache to {cache_path} "
        f"({len(images_list)} valid slices, {skipped} skipped)."
    )
    return dataset


def verify_patient_split(
    pids: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    verbose: bool = True,
) -> bool:
    """Strictly verify that no patient ID appears in more than one split.

    Raises ValueError if any overlap is detected.
    """
    train_pids = set(str(p) for p in pids[train_idx])
    val_pids = set(str(p) for p in pids[val_idx])
    test_pids = set(str(p) for p in pids[test_idx])

    tv_overlap = train_pids & val_pids
    tt_overlap = train_pids & test_pids
    vt_overlap = val_pids & test_pids

    if tv_overlap or tt_overlap or vt_overlap:
        raise ValueError(
            "SPLIT CHECK FAILED: Patient overlap detected! "
            f"train∩val={len(tv_overlap)}, train∩test={len(tt_overlap)}, val∩test={len(vt_overlap)}"
        )

    # Also verify slice index disjointness
    idx_sets = [set(map(int, train_idx)), set(map(int, val_idx)), set(map(int, test_idx))]
    if (idx_sets[0] & idx_sets[1]) or (idx_sets[0] & idx_sets[2]) or (idx_sets[1] & idx_sets[2]):
        raise ValueError("SPLIT CHECK FAILED: Slice index overlap detected across splits!")

    if verbose:
        print("SPLIT CHECK PASSED: no patient appears in more than one split.")
    return True


def create_patient_wise_splits(
    pids: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Create reproducible patient-wise train/val/test splits using GroupShuffleSplit.

    Selects the best class-balanced GroupShuffleSplit seed starting from random_seed so
    all three tumor categories are proportionally represented in train, val, and test.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    n_samples = len(pids)
    indices = np.arange(n_samples)
    unique_classes = np.unique(labels)
    overall_dist = np.array([(labels == c).mean() for c in unique_classes], dtype=np.float64)

    best_split = None
    best_imbalance = float("inf")

    for offset in range(50):
        seed = random_seed + offset
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        train_val_idx, test_idx = next(gss_test.split(indices, labels, groups=pids))

        relative_val = val_ratio / (train_ratio + val_ratio)
        gss_val = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1000)
        rel_train, rel_val = next(
            gss_val.split(train_val_idx, labels[train_val_idx], groups=pids[train_val_idx])
        )
        train_idx = train_val_idx[rel_train]
        val_idx = train_val_idx[rel_val]

        # Ensure every class appears in every split
        if any(len(np.unique(labels[s])) < len(unique_classes) for s in (train_idx, val_idx, test_idx)):
            continue

        # Measure max absolute class-proportion deviation across val and test
        val_dist = np.array([(labels[val_idx] == c).mean() for c in unique_classes])
        test_dist = np.array([(labels[test_idx] == c).mean() for c in unique_classes])
        imbalance = float(max(np.abs(val_dist - overall_dist).max(), np.abs(test_dist - overall_dist).max()))

        if imbalance < best_imbalance:
            best_imbalance = imbalance
            best_split = (train_idx, val_idx, test_idx, seed)
            if imbalance < 0.03:
                break

    if best_split is None:
        raise RuntimeError("Could not find a valid patient-wise split containing all classes.")

    train_idx, val_idx, test_idx, chosen_seed = best_split
    verify_patient_split(pids, train_idx, val_idx, test_idx, verbose=True)

    names = class_names or [str(c) for c in unique_classes]

    def _summarize(idx: np.ndarray) -> dict[str, Any]:
        split_pids = sorted(list(set(str(p) for p in pids[idx])))
        slice_counts = Counter(int(x) for x in labels[idx])
        pid_class_counts: Counter[str] = Counter()
        for pid in split_pids:
            first_lbl = int(labels[idx][pids[idx] == pid][0])
            pid_class_counts[names[first_lbl]] += 1
        return {
            "num_slices": int(len(idx)),
            "num_patients": int(len(split_pids)),
            "slices_per_class": {names[c]: int(slice_counts.get(c, 0)) for c in range(len(names))},
            "patients_per_class": {c: int(pid_class_counts.get(c, 0)) for c in names},
            "patient_ids": split_pids,
        }

    return {
        "split_type": "patient_wise",
        "method": "GroupShuffleSplit",
        "seed_used": int(chosen_seed),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "summary": {
            "train": _summarize(train_idx),
            "val": _summarize(val_idx),
            "test": _summarize(test_idx),
        },
    }


def create_random_slice_splits(
    pids: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Create a random slice-wise split STRICTLY for demonstrating data leakage.

    WARNING: Do NOT use this split to report valid generalization performance.
    """
    n_samples = len(labels)
    indices = np.arange(n_samples)

    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=random_seed)
    train_val_idx, test_idx = next(sss_test.split(indices, labels))

    relative_val = val_ratio / (train_ratio + val_ratio)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=relative_val, random_state=random_seed + 1)
    rel_train, rel_val = next(sss_val.split(train_val_idx, labels[train_val_idx]))
    train_idx = train_val_idx[rel_train]
    val_idx = train_val_idx[rel_val]

    train_pids = set(str(p) for p in pids[train_idx])
    val_pids = set(str(p) for p in pids[val_idx])
    test_pids = set(str(p) for p in pids[test_idx])

    leaked_test_pids = test_pids & train_pids
    leaked_val_pids = val_pids & train_pids

    names = class_names or [str(c) for c in sorted(set(int(x) for x in labels))]
    return {
        "split_type": "random_slice_wise_leakage_demo",
        "warning": (
            "EXPERIMENTAL LEAKAGE DEMONSTRATION ONLY. Multiple slices from the same patient "
            "appear across train, val, and test splits."
        ),
        "seed_used": int(random_seed),
        "train_idx": train_idx.tolist(),
        "val_idx": val_idx.tolist(),
        "test_idx": test_idx.tolist(),
        "leakage_stats": {
            "total_test_patients": len(test_pids),
            "test_patients_also_in_train": len(leaked_test_pids),
            "test_patient_leakage_percent": round(100.0 * len(leaked_test_pids) / max(len(test_pids), 1), 2),
            "total_val_patients": len(val_pids),
            "val_patients_also_in_train": len(leaked_val_pids),
            "val_patient_leakage_percent": round(100.0 * len(leaked_val_pids) / max(len(val_pids), 1), 2),
        },
        "summary": {
            "train": {"num_slices": int(len(train_idx)), "num_patients": len(train_pids)},
            "val": {"num_slices": int(len(val_idx)), "num_patients": len(val_pids)},
            "test": {"num_slices": int(len(test_idx)), "num_patients": len(test_pids)},
        },
        "class_names": names,
    }


def save_or_load_splits(
    cfg: dict[str, Any],
    dataset: dict[str, np.ndarray],
    force_rebuild: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate (or load) and verify both patient-wise and random slice-wise splits."""
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    patient_split_path = metrics_dir / "patient_splits.json"
    slice_split_path = metrics_dir / "slice_splits.json"

    if patient_split_path.exists() and slice_split_path.exists() and not force_rebuild:
        with open(patient_split_path, "r", encoding="utf-8") as f:
            patient_splits = json.load(f)
        with open(slice_split_path, "r", encoding="utf-8") as f:
            slice_splits = json.load(f)
        # Always re-verify patient separation even when loading from disk
        verify_patient_split(
            dataset["pids"],
            np.asarray(patient_splits["train_idx"], dtype=np.int64),
            np.asarray(patient_splits["val_idx"], dtype=np.int64),
            np.asarray(patient_splits["test_idx"], dtype=np.int64),
            verbose=True,
        )
        return patient_splits, slice_splits

    sp_cfg = cfg["splitting"]
    class_names = list(cfg["dataset"]["class_names"])

    patient_splits = create_patient_wise_splits(
        pids=dataset["pids"],
        labels=dataset["labels"],
        train_ratio=float(sp_cfg["train_ratio"]),
        val_ratio=float(sp_cfg["val_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        random_seed=int(sp_cfg["random_seed"]),
        class_names=class_names,
    )
    write_metrics_json(patient_split_path, patient_splits, config=cfg, script="data_prep.py")

    slice_splits = create_random_slice_splits(
        pids=dataset["pids"],
        labels=dataset["labels"],
        train_ratio=float(sp_cfg["train_ratio"]),
        val_ratio=float(sp_cfg["val_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        random_seed=int(sp_cfg["random_seed"]),
        class_names=class_names,
    )
    write_metrics_json(slice_split_path, slice_splits, config=cfg, script="data_prep.py")

    return patient_splits, slice_splits


def create_quick_patient_subset(
    dataset: dict[str, np.ndarray],
    max_patients: int = 27,
    random_seed: int = 42,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Create a small patient-wise subset for --quick pipeline verification."""
    pids = dataset["pids"]
    labels = dataset["labels"]
    rng = np.random.default_rng(random_seed)

    selected_pids: list[str] = []
    unique_classes = sorted(set(int(x) for x in labels))
    per_class = max(3, max_patients // len(unique_classes))

    for c in unique_classes:
        class_pids = sorted(list(set(str(p) for p in pids[labels == c])))
        rng.shuffle(class_pids)
        selected_pids.extend(class_pids[:per_class])

    mask = np.isin(pids, selected_pids)
    sub_indices = np.where(mask)[0]
    sub_pids = pids[sub_indices]
    sub_labels = labels[sub_indices]

    rel_splits = create_patient_wise_splits(
        pids=sub_pids,
        labels=sub_labels,
        train_ratio=0.67,
        val_ratio=0.16,
        test_ratio=0.17,
        random_seed=random_seed,
        class_names=class_names,
    )
    # Map relative indices back to full dataset indices
    train_idx = sub_indices[np.asarray(rel_splits["train_idx"], dtype=np.int64)]
    val_idx = sub_indices[np.asarray(rel_splits["val_idx"], dtype=np.int64)]
    test_idx = sub_indices[np.asarray(rel_splits["test_idx"], dtype=np.int64)]

    verify_patient_split(pids, train_idx, val_idx, test_idx, verbose=True)
    rel_splits["train_idx"] = train_idx.tolist()
    rel_splits["val_idx"] = val_idx.tolist()
    rel_splits["test_idx"] = test_idx.tolist()
    rel_splits["split_type"] = "quick_patient_subset"
    return rel_splits


def compute_balanced_class_weights(labels: np.ndarray, num_classes: int = 3) -> torch.Tensor:
    classes = np.arange(num_classes)
    present = np.unique(labels)
    weights = np.ones(num_classes, dtype=np.float32)
    computed = compute_class_weight(class_weight="balanced", classes=present, y=labels)
    for cls_id, w in zip(present, computed):
        weights[int(cls_id)] = float(w)
    return torch.tensor(weights, dtype=torch.float32)


class BrainTumorClassificationDataset(Dataset):
    """PyTorch Dataset for MRI tumor classification."""

    def __init__(
        self,
        images_u8: np.ndarray,
        labels: np.ndarray,
        pids: np.ndarray,
        indices: np.ndarray | list[int],
        in_channels: int = 1,
        is_train: bool = False,
        aug_cfg: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.images_u8 = images_u8[self.indices]
        self.labels = labels[self.indices].astype(np.int64)
        self.pids = pids[self.indices]
        self.in_channels = in_channels
        self.is_train = is_train
        self.aug_cfg = aug_cfg or {}
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str, int]:
        img_01 = self.images_u8[idx].astype(np.float32) / 255.0
        if self.is_train and self.aug_cfg.get("enabled", True):
            img_01, _ = augment_pair(
                img_01,
                mask=None,
                max_rotation_deg=float(self.aug_cfg.get("max_rotation_deg", 10.0)),
                horizontal_flip_prob=float(self.aug_cfg.get("horizontal_flip_prob", 0.5)),
                brightness_range=float(self.aug_cfg.get("brightness_range", 0.10)),
                max_translate_frac=float(self.aug_cfg.get("max_translate_frac", 0.0)),
                scale_range=float(self.aug_cfg.get("scale_range", 0.0)),
                contrast_range=float(self.aug_cfg.get("contrast_range", 0.0)),
                gamma_range=float(self.aug_cfg.get("gamma_range", 0.0)),
                gaussian_noise_prob=float(self.aug_cfg.get("gaussian_noise_prob", 0.0)),
                gaussian_noise_std=float(self.aug_cfg.get("gaussian_noise_std", 0.0)),
                gaussian_blur_prob=float(self.aug_cfg.get("gaussian_blur_prob", 0.0)),
                gaussian_blur_sigma=float(self.aug_cfg.get("gaussian_blur_sigma", 0.0)),
                rng=self.rng,
            )
        tensor = prepare_classifier_tensor(img_01, in_channels=self.in_channels)
        return tensor, int(self.labels[idx]), str(self.pids[idx]), int(self.indices[idx])


class BrainTumorSegmentationDataset(Dataset):
    """PyTorch Dataset for MRI tumor segmentation with synchronized image/mask augmentation."""

    def __init__(
        self,
        images_u8: np.ndarray,
        masks_u8: np.ndarray,
        labels: np.ndarray,
        pids: np.ndarray,
        indices: np.ndarray | list[int],
        is_train: bool = False,
        aug_cfg: dict[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.images_u8 = images_u8[self.indices]
        self.masks_u8 = masks_u8[self.indices]
        self.labels = labels[self.indices].astype(np.int64)
        self.pids = pids[self.indices]
        self.is_train = is_train
        self.aug_cfg = aug_cfg or {}
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, str, int]:
        img_01 = self.images_u8[idx].astype(np.float32) / 255.0
        mask = (self.masks_u8[idx] > 0).astype(np.uint8)
        if self.is_train and self.aug_cfg.get("enabled", True):
            img_01, mask = augment_pair(
                img_01,
                mask=mask,
                max_rotation_deg=float(self.aug_cfg.get("max_rotation_deg", 10.0)),
                horizontal_flip_prob=float(self.aug_cfg.get("horizontal_flip_prob", 0.5)),
                brightness_range=float(self.aug_cfg.get("brightness_range", 0.10)),
                max_translate_frac=float(self.aug_cfg.get("max_translate_frac", 0.0)),
                scale_range=float(self.aug_cfg.get("scale_range", 0.0)),
                contrast_range=float(self.aug_cfg.get("contrast_range", 0.0)),
                gamma_range=float(self.aug_cfg.get("gamma_range", 0.0)),
                gaussian_noise_prob=float(self.aug_cfg.get("gaussian_noise_prob", 0.0)),
                gaussian_noise_std=float(self.aug_cfg.get("gaussian_noise_std", 0.0)),
                gaussian_blur_prob=float(self.aug_cfg.get("gaussian_blur_prob", 0.0)),
                gaussian_blur_sigma=float(self.aug_cfg.get("gaussian_blur_sigma", 0.0)),
                rng=self.rng,
            )
        img_tensor = torch.from_numpy(img_01[None, :, :].astype(np.float32))
        mask_tensor = torch.from_numpy(mask[None, :, :].astype(np.float32))
        return img_tensor, mask_tensor, int(self.labels[idx]), str(self.pids[idx]), int(self.indices[idx])


def main() -> int:
    cfg = load_config()
    set_seed(int(cfg["project"]["random_seed"]))
    dataset = build_or_load_dataset(cfg)
    patient_splits, slice_splits = save_or_load_splits(cfg, dataset)

    print("\nPatient-wise Split Summary:")
    for name in ("train", "val", "test"):
        s = patient_splits["summary"][name]
        print(
            f"  {name.upper():5s}: {s['num_slices']:4d} slices | "
            f"{s['num_patients']:3d} unique patients | "
            f"classes={s['slices_per_class']}"
        )

    leak = slice_splits["leakage_stats"]
    print("\nRandom Slice-wise Split (Leakage Demonstration Only):")
    print(
        f"  Test patients also present in training set: "
        f"{leak['test_patients_also_in_train']} / {leak['total_test_patients']} "
        f"({leak['test_patient_leakage_percent']}%)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
