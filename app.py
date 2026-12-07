"""Stage 9 & Phase 8: Local Offline Flask Web Application (Backend v2) for NeuroScan AI.

Routes:
- GET  /                                 -> Frontend application shell
- GET  /design-system.html               -> Component design system gallery (Phase 9)
- GET  /results/<category>/<filename>    -> Whitelisted PNG charts/visualizations
- GET  /api/health                       -> Live system & model availability status
- GET  /api/info                         -> Backwards-compatible consolidated metrics payload
- GET  /api/summary                      -> Overview & Performance summary metrics
- GET  /api/cv                           -> 5-fold cross-validation metrics
- GET  /api/calibration                  -> Calibration, temperature, uncertainty & risk-coverage
- GET  /api/explainability               -> CAM comparison, faithfulness & agreement v2
- GET  /api/robustness                   -> Perturbation robustness & OOD input gate metrics
- GET  /api/failures                     -> Error analysis & misclassified patient/slice catalog
- GET  /api/failures/<case_id>/figure    -> Whitelisted failure figure PNG by opaque ID
- GET  /api/model-card                   -> Structured model card JSON
- GET  /api/edge-benchmark               -> CPU edge deployment latency/size benchmark
- GET  /api/samples                      -> 6 curated unseen test slices (opaque IDs)
- POST /api/samples/<sample_id>/analyze  -> Single-slice inference + doctor GT (curated only)
- GET  /api/patient-cases                -> 6 curated unseen test patients (opaque IDs)
- POST /api/patient-cases/<id>/analyze   -> Multi-slice patient inference + doctor GT (curated only)
- POST /predict                          -> Single uploaded slice inference (<=5 MB)
- POST /api/patient-case                 -> Multi-slice uploaded patient case (2..40 files, <=60 MB)
- GET  /report/<analysis_id>             -> Multi-page A4 PDF report download
- GET  /report/<analysis_id>.json        -> Structured JSON analysis export

Educational project. Not for medical diagnosis.
"""

from __future__ import annotations

import base64
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime
import io
import json
import random
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter
import torch
from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image, ImageFilter, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from calibrate import predictive_entropy_from_probs, softmax_np
from data_prep import (
    configure_cpu,
    load_config,
    normalize_image,
    prepare_classifier_tensor,
    preprocess_raw_image,
    resolve_path,
)
from evaluate import load_trained_classifier
from explain import (
    CAM_REGISTRY,
    BaseCAM,
    GradCAM,
    compute_energy_in_mask,
    create_cam,
    render_gradcam_overlay,
    render_heatmap_rgba,
)
from ood_gate import InputGate, check_image_quality
from quantify import compute_tumor_hud_geometry, quantify_tumor_mask
from report_generator import build_analysis_pdf_bytes
from scripts.download_data import read_mat_slice
from train_unet import (
    compute_binary_dice_iou,
    load_trained_unet,
    render_outline_overlay,
    render_outline_rgba,
)
from utils.repro import config_hash, get_git_commit

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"
MAX_CACHED_REPORTS = 20
PATIENT_CASE_MAX_MB = 60
PATIENT_CASE_MIN_FILES = 2
PATIENT_CASE_MAX_FILES = 40
DISPLAY_IMAGE_SIZE = 512
DISPLAY_SINGLE_SIZE = 768
DISPLAY_UPLOAD_MAX_SIZE = 1024
THUMBNAIL_SIZE = 128

SAFE_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_magic_bytes(file_bytes: bytes, ext: str) -> tuple[bool, str | None]:
    """Sniff file header magic bytes rather than trusting file extension alone."""
    if len(file_bytes) < 8:
        return False, "File is too small to be a valid MRI image or .mat file."

    ext_l = ext.lower()
    if ext_l == "png":
        if file_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            return False, "File extension is .png but magic bytes do not match PNG signature."
    elif ext_l in ("jpg", "jpeg"):
        if file_bytes[:3] != b"\xff\xd8\xff":
            return False, "File extension is JPEG but magic bytes do not match JPEG signature."
    elif ext_l == "bmp":
        if file_bytes[:2] != b"BM":
            return False, "File extension is .bmp but magic bytes do not match BMP signature."
    elif ext_l in ("tif", "tiff"):
        if file_bytes[:4] not in (b"II*\x00", b"MM\x00*"):
            return False, "File extension is TIFF but magic bytes do not match TIFF signature."
    elif ext_l == "mat":
        is_hdf5 = file_bytes[:8] == b"\x89HDF\r\n\x1a\n"
        is_mat5 = file_bytes[:6] == b"MATLAB"
        if not (is_hdf5 or is_mat5):
            return False, "File extension is .mat but header is neither HDF5 v7.3 nor MATLAB v5."
    return True, None


def _mask_contour(mask_bool: np.ndarray) -> np.ndarray:
    """Compute a crisp, resolution-scaled contour ring around a binary mask."""
    h, w = mask_bool.shape
    side = max(h, w)
    if side >= 700:
        erode_iters, dilate_iters = 2, 2
    elif side >= 384:
        erode_iters, dilate_iters = 1, 2
    else:
        erode_iters, dilate_iters = 1, 1
    eroded = binary_erosion(mask_bool, iterations=erode_iters)
    dilated = binary_dilation(mask_bool, iterations=dilate_iters)
    return np.logical_xor(dilated, eroded)


def _load_native_mat_slice(
    cfg: dict[str, Any],
    mat_filename: str | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load native-resolution (typically 512x512) MRI and doctor tumorMask from .mat if present."""
    if not mat_filename:
        return None, None
    safe_name = Path(str(mat_filename)).name
    if not safe_name.lower().endswith(".mat"):
        return None, None
    extracted_dir = resolve_path(cfg["dataset"]["extracted_dir"])
    mat_path = extracted_dir / safe_name
    if not mat_path.is_file():
        return None, None
    try:
        sample, _ = read_mat_slice(mat_path)
        img = np.asarray(sample["image"], dtype=np.float32)
        if img.ndim != 2 or img.size == 0 or not np.isfinite(img).all():
            return None, None
        raw_mask = sample.get("mask")
        mask = None
        if raw_mask is not None and np.asarray(raw_mask).shape == img.shape:
            mask = (np.asarray(raw_mask) > 0).astype(np.uint8)
        return img, mask
    except Exception:
        return None, None


def _auto_window_display(raw_image: np.ndarray) -> np.ndarray:
    """Robust radiological auto-windowing (0.2-99.6th percentile) for display ONLY.

    Prevents a handful of bright artifact/vascular spike pixels from compressing
    brain parenchyma into muddy dark gray. Never used for model inference tensors.
    """
    img = np.asarray(raw_image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    lo = float(np.percentile(img, 0.2))
    hi = float(np.percentile(img, 99.6))
    if hi - lo < 1e-6:
        return normalize_image(img)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def prepare_display_image(
    raw_image: np.ndarray,
    target_size: int = DISPLAY_IMAGE_SIZE,
    enhance_clarity: bool = True,
) -> np.ndarray:
    """Normalize and enhance raw 2D/3D MRI to [0, 1] float32 for crisp diagnostic display."""
    arr_in = np.asarray(raw_image, dtype=np.float32)
    src_min_dim = min(arr_in.shape[0], arr_in.shape[1]) if arr_in.ndim >= 2 else target_size

    img_01 = _auto_window_display(arr_in)
    u8 = np.clip(np.round(img_01 * 255.0), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(u8, mode="L")
    if pil_img.size != (target_size, target_size):
        pil_img = pil_img.resize((target_size, target_size), resample=Image.LANCZOS)

    if enhance_clarity:
        if src_min_dim < 384:
            pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.5, percent=135, threshold=2))
        elif target_size >= 700:
            pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.3, percent=125, threshold=2))
        else:
            pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1.15, percent=115, threshold=2))

    return np.clip(np.asarray(pil_img, dtype=np.float32) / 255.0, 0.0, 1.0)


def _resize_float_map(arr_01: np.ndarray, target_size: int = DISPLAY_IMAGE_SIZE) -> np.ndarray:
    """Smoothly upsample a continuous [0, 1] map (CAM or U-Net probabilities) with bicubic filtering."""
    arr = np.clip(np.asarray(arr_01, dtype=np.float32), 0.0, 1.0)
    if arr.shape == (target_size, target_size):
        return arr
    pil_map = Image.fromarray(arr, mode="F")
    resized = pil_map.resize((target_size, target_size), resample=Image.BICUBIC)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def _prepare_display_mask(
    mask: np.ndarray,
    target_size: int = DISPLAY_IMAGE_SIZE,
) -> np.ndarray:
    """Return a clean binary mask at display resolution (native pixel-exact if already target_size)."""
    m_bin = (np.asarray(mask) > 0).astype(np.uint8)
    if m_bin.shape == (target_size, target_size):
        return m_bin
    # Smoothly interpolate lower-res fallback/256x256 masks before thresholding to avoid block staircases
    smooth = _resize_float_map(m_bin.astype(np.float32), target_size=target_size)
    return (smooth >= 0.5).astype(np.uint8)


def _make_thumbnail_u8(img_01: np.ndarray, size: int = THUMBNAIL_SIZE) -> np.ndarray:
    """Downsample normalized [0, 1] MRI with Lanczos into a crisp uint8 thumbnail."""
    arr_u8 = np.clip(np.round(np.clip(img_01, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    if arr_u8.shape == (size, size):
        return arr_u8
    pil = Image.fromarray(arr_u8, mode="L").resize((size, size), resample=Image.LANCZOS)
    return np.asarray(pil, dtype=np.uint8)


def encode_array_to_png_data_url(
    arr: np.ndarray,
    upscale_min: int = DISPLAY_IMAGE_SIZE,
    compress_level: int = 1,
    max_dim: int = 0,
) -> str:
    """Encode uint8 grayscale (H,W), RGB (H,W,3), or RGBA (H,W,4) array as PNG data URL."""
    if arr.ndim == 2:
        mode = "L"
    elif arr.ndim == 3 and arr.shape[2] == 3:
        mode = "RGB"
    elif arr.ndim == 3 and arr.shape[2] == 4:
        mode = "RGBA"
    else:
        raise ValueError(f"Unsupported image array shape for PNG encoding: {arr.shape}")

    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    if max_dim > 0 and (img.width > max_dim or img.height > max_dim):
        img = img.resize((max_dim, max_dim), resample=Image.LANCZOS)
    elif upscale_min > 0 and (img.width < upscale_min or img.height < upscale_min):
        img = img.resize((upscale_min, upscale_min), resample=Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compress_level)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_ground_truth_overlay(
    img_01: np.ndarray,
    gt_mask: np.ndarray,
    fill_alpha: float = 0.12,
) -> np.ndarray:
    """Draw a distinct doctor-marked ground-truth contour (#3DDC84) over grayscale MRI."""
    base = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    mask_bool = gt_mask > 0
    if mask_bool.any():
        col = np.array([0.239, 0.863, 0.518], dtype=np.float32)  # #3DDC84
        base[mask_bool] = (1.0 - fill_alpha) * base[mask_bool] + fill_alpha * col
        border = _mask_contour(mask_bool)
        base[border] = col
    return np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8)


def render_ground_truth_rgba(gt_mask: np.ndarray) -> np.ndarray:
    """Return RGBA layer containing doctor-marked ground-truth fill + crisp #3DDC84 border."""
    h, w = gt_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_bool = gt_mask > 0
    if mask_bool.any():
        rgba[mask_bool] = [61, 220, 132, 34]
        border = _mask_contour(mask_bool)
        rgba[border] = [61, 220, 132, 255]
    return rgba


class SampleLibrary:
    """Loads 6 curated unseen test-patient MRI slices safely via opaque IDs."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.samples: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._native_cache: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
        self._hero_cache: dict[str, str] = {}
        self._load_curated_test_samples()

    def _load_curated_test_samples(self) -> None:
        cache_path = resolve_path(self.cfg["dataset"]["processed_cache"])
        splits_path = resolve_path(self.cfg["paths"]["metrics_dir"]) / "patient_splits.json"
        if not cache_path.is_file() or not splits_path.is_file():
            return

        try:
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            test_indices = [int(i) for i in splits.get("test_idx", [])]
            if not test_indices:
                return

            data = np.load(cache_path, allow_pickle=False)
            images = data["images"]
            masks = data["masks"]
            has_mask = data["has_mask"]
            labels = data["labels"]
            pids = data["pids"]
            files = data["files"] if "files" in data.files else None
            class_names = list(self.cfg["dataset"]["class_names"])

            for cls_idx, cls_name in enumerate(class_names):
                candidates = []
                seen_pids: set[str] = set()
                for ds_idx in test_indices:
                    if int(labels[ds_idx]) != cls_idx or not bool(has_mask[ds_idx]):
                        continue
                    pid = str(pids[ds_idx])
                    area = int((masks[ds_idx] > 0).sum())
                    if area < 40:
                        continue
                    candidates.append((area, ds_idx, pid))

                candidates.sort(key=lambda item: item[0], reverse=True)
                picked = 0
                for _area, ds_idx, pid in candidates:
                    if pid in seen_pids:
                        continue
                    seen_pids.add(pid)
                    picked += 1
                    sample_id = f"test_{cls_name}_{picked}"
                    img_u8 = images[ds_idx].astype(np.uint8)
                    gt_mask = (masks[ds_idx] > 0).astype(np.uint8)
                    mat_file = str(files[ds_idx]) if files is not None else None

                    # Generate crisp auto-windowed Lanczos thumbnail from native .mat if present
                    native_img, native_gt = _load_native_mat_slice(self.cfg, mat_file)
                    if native_img is not None:
                        self._native_cache[sample_id] = (native_img, native_gt)
                        thumb_u8 = _make_thumbnail_u8(
                            prepare_display_image(native_img, target_size=DISPLAY_IMAGE_SIZE),
                            size=THUMBNAIL_SIZE,
                        )
                    else:
                        thumb_u8 = img_u8

                    thumb_url = encode_array_to_png_data_url(thumb_u8, upscale_min=0, compress_level=3)

                    display_cls = {
                        "meningioma": "Meningioma",
                        "glioma": "Glioma",
                        "pituitary": "Pituitary Tumor",
                    }.get(cls_name, cls_name.capitalize())

                    self.samples[sample_id] = {
                        "sample_id": sample_id,
                        "display_title": f"{display_cls} Slice #{picked}",
                        "true_label": cls_name,
                        "true_label_display": display_cls,
                        "patient_tag": f"Unseen Test Patient #{len(self.samples) + 1}",
                        "thumbnail_image": thumb_url,
                        "img_u8": img_u8,
                        "gt_mask": gt_mask,
                        "mat_file": mat_file,
                    }
                    if picked >= 2:
                        break
        except Exception as exc:
            print(f"[App] Warning: could not load curated test samples: {exc}")

    def get_native_slice(self, sample_id: str) -> tuple[np.ndarray | None, np.ndarray | None]:
        if sample_id in self._native_cache:
            return self._native_cache[sample_id]
        sample = self.samples.get(sample_id)
        if not sample:
            return None, None
        pair = _load_native_mat_slice(self.cfg, sample.get("mat_file"))
        self._native_cache[sample_id] = pair
        return pair

    def list_public_samples(self) -> list[dict[str, Any]]:
        return [
            {
                "sample_id": s["sample_id"],
                "display_title": s["display_title"],
                "true_label": s["true_label"],
                "true_label_display": s["true_label_display"],
                "patient_tag": s["patient_tag"],
                "thumbnail_image": s["thumbnail_image"],
            }
            for s in self.samples.values()
        ]

    def get_sample(self, sample_id: str) -> dict[str, Any] | None:
        return self.samples.get(sample_id)

    def get_random_hero_sample(self, exclude_id: str | None = None) -> dict[str, Any] | None:
        """Return a random curated unseen test MRI slice encoded at crisp 512x512 for the landing hero."""
        keys = list(self.samples.keys())
        if not keys:
            return None
        pool = [k for k in keys if k != exclude_id] if exclude_id and len(keys) > 1 else keys
        chosen_id = random.choice(pool)
        sample = self.samples[chosen_id]
        if chosen_id not in self._hero_cache:
            native_img, _ = self.get_native_slice(chosen_id)
            src = native_img if native_img is not None else sample["img_u8"]
            disp_01 = prepare_display_image(src, target_size=DISPLAY_IMAGE_SIZE)
            disp_u8 = np.clip(np.round(disp_01 * 255.0), 0, 255).astype(np.uint8)
            self._hero_cache[chosen_id] = encode_array_to_png_data_url(disp_u8, upscale_min=0, compress_level=2)
        return {
            "sample_id": chosen_id,
            "display_title": sample["display_title"],
            "true_label": sample["true_label"],
            "true_label_display": sample["true_label_display"],
            "patient_tag": sample["patient_tag"],
            "hero_image": self._hero_cache[chosen_id],
            "total_samples": len(keys),
        }


class PatientCaseLibrary:
    """Loads curated unseen test-patient multi-slice studies via opaque IDs (2 per class)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.cases: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._native_cache: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
        self._load_curated_patient_cases()

    def _load_curated_patient_cases(self) -> None:
        cache_path = resolve_path(self.cfg["dataset"]["processed_cache"])
        splits_path = resolve_path(self.cfg["paths"]["metrics_dir"]) / "patient_splits.json"
        if not cache_path.is_file() or not splits_path.is_file():
            return

        try:
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            test_indices = [int(i) for i in splits.get("test_idx", [])]
            if not test_indices:
                return

            data = np.load(cache_path, allow_pickle=False)
            images = data["images"]
            masks = data["masks"]
            labels = data["labels"]
            pids = data["pids"]
            files = data["files"] if "files" in data.files else None
            class_names = list(self.cfg["dataset"]["class_names"])

            by_pid: dict[str, list[int]] = defaultdict(list)
            for ds_idx in test_indices:
                by_pid[str(pids[ds_idx])].append(ds_idx)

            for cls_idx, cls_name in enumerate(class_names):
                # Prefer patients with 4..16 slices so demo multi-slice studies load quickly & show rich slice strip
                cands = []
                for pid, idxs in sorted(by_pid.items()):
                    if int(labels[idxs[0]]) != cls_idx or len(idxs) < 3:
                        continue
                    score = -abs(len(idxs) - 8)
                    cands.append((score, len(idxs), pid, idxs))
                cands.sort(key=lambda t: (t[0], t[1]), reverse=True)

                display_cls = {
                    "meningioma": "Meningioma",
                    "glioma": "Glioma",
                    "pituitary": "Pituitary Tumor",
                }.get(cls_name, cls_name.capitalize())

                for rank, (_, n_sl, _pid, idxs) in enumerate(cands[:2], start=1):
                    case_id = f"patient_{cls_name}_{rank}"
                    # Pick representative middle/largest-tumor slice for thumbnail
                    rep_idx = max(idxs, key=lambda i: int((masks[i] > 0).sum()))
                    rep_mat = str(files[rep_idx]) if files is not None else None
                    native_rep, native_rep_gt = _load_native_mat_slice(self.cfg, rep_mat)
                    if native_rep is not None and rep_mat is not None:
                        self._native_cache[rep_mat] = (native_rep, native_rep_gt)
                        thumb_u8 = _make_thumbnail_u8(
                            prepare_display_image(native_rep, target_size=DISPLAY_IMAGE_SIZE),
                            size=THUMBNAIL_SIZE,
                        )
                    else:
                        thumb_u8 = images[rep_idx].astype(np.uint8)
                    thumb_url = encode_array_to_png_data_url(thumb_u8, upscale_min=0, compress_level=3)

                    slice_entries = [
                        {
                            "slice_index": s_i + 1,
                            "filename": f"{case_id}_slice_{s_i + 1:02d}.png",
                            "img_u8": images[ds_i].astype(np.uint8),
                            "gt_mask": (masks[ds_i] > 0).astype(np.uint8),
                            "mat_file": str(files[ds_i]) if files is not None else None,
                        }
                        for s_i, ds_i in enumerate(idxs[:20])
                    ]

                    self.cases[case_id] = {
                        "case_id": case_id,
                        "display_title": f"{display_cls} Study #{rank}",
                        "true_label": cls_name,
                        "true_label_display": display_cls,
                        "n_slices": len(slice_entries),
                        "thumbnail_image": thumb_url,
                        "slices": slice_entries,
                    }
        except Exception as exc:
            print(f"[App] Warning: could not load curated patient cases: {exc}")

    def get_native_slice(self, mat_file: str | None) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not mat_file:
            return None, None
        if mat_file in self._native_cache:
            return self._native_cache[mat_file]
        pair = _load_native_mat_slice(self.cfg, mat_file)
        self._native_cache[mat_file] = pair
        return pair

    def list_public_cases(self) -> list[dict[str, Any]]:
        return [
            {
                "case_id": c["case_id"],
                "display_title": c["display_title"],
                "true_label": c["true_label"],
                "true_label_display": c["true_label_display"],
                "n_slices": c["n_slices"],
                "thumbnail_image": c["thumbnail_image"],
            }
            for c in self.cases.values()
        ]

    def get_case(self, case_id: str) -> dict[str, Any] | None:
        return self.cases.get(case_id)


def decode_uploaded_mri(file_bytes: bytes, filename: str) -> np.ndarray:
    """Decode an uploaded image file (PNG/JPG/BMP/TIFF) or Figshare .mat file into a 2D array."""
    ext = Path(filename).suffix.lower().lstrip(".")
    ok_magic, magic_err = validate_magic_bytes(file_bytes, ext)
    if not ok_magic:
        raise ValueError(magic_err or "Invalid file signature.")

    if ext == "mat":
        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = Path(tmp.name)
        try:
            sample, _ = read_mat_slice(tmp_path)
            img = sample["image"]
            if img.ndim != 2 or img.size == 0:
                raise ValueError("Uploaded .mat file does not contain a valid 2D cjdata.image matrix.")
            return img.astype(np.float32)
        finally:
            tmp_path.unlink(missing_ok=True)

    try:
        with Image.open(io.BytesIO(file_bytes)) as pil_img:
            pil_img.load()
            gray = pil_img.convert("L")
            arr = np.asarray(gray, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unable to decode uploaded image file: {exc}") from exc

    if arr.ndim != 2 or arr.shape[0] < 16 or arr.shape[1] < 16:
        raise ValueError("Image dimensions are too small or invalid (minimum 16x16 pixels).")
    return arr


class ModelRegistry:
    """Loads saved models, calibration temperature, CAM choice, U-Net, and OOD gate once at startup."""

    def __init__(self, cfg: dict[str, Any], load_models: bool = True) -> None:
        self.cfg = cfg
        self.device = configure_cpu(cfg)
        self.class_names: list[str] = list(cfg["dataset"]["class_names"])
        self.image_size: int = int(cfg["dataset"]["image_size"])
        self.gradcam_threshold: float = float(cfg["explainability"]["gradcam_threshold"])
        self.cfg_hash: str = config_hash(cfg)
        self.git_commit: str = get_git_commit()

        self.classifier: torch.nn.Module | None = None
        self.classifier_name: str | None = None
        self.in_channels: int = 1
        self.gradcam: BaseCAM | None = None
        self.explanation_method: str = "gradcam"
        self.cam_colormap: str = str(cfg.get("explain_methods", {}).get("default_colormap", "inferno"))

        self.unet: torch.nn.Module | None = None
        self.unet_name: str | None = None
        self.unet_threshold: float = float(cfg["segmentation"]["mask_threshold"])

        self.confidence_threshold: float = 0.70
        self.confidence_threshold_source: str = "default_fallback"

        self.temperature: float | None = None
        self.input_gate: InputGate | None = None

        self.agreement_threshold: float | None = None
        self.agreement_energy_threshold: float | None = None
        self.recent_analyses: OrderedDict[str, dict[str, Any]] = OrderedDict()

        if load_models:
            self.load_all()

    def load_all(self) -> None:
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])

        # 1. Load explanation choice before instantiating default CAM
        exp_choice_path = models_dir / "explain_choice.json"
        if exp_choice_path.exists():
            try:
                ec = json.loads(exp_choice_path.read_text(encoding="utf-8"))
                chosen_m = str(ec.get("active_classifier_best_method") or ec.get("selected_method") or "gradcam")
                if chosen_m in CAM_REGISTRY:
                    self.explanation_method = chosen_m
                self.cam_colormap = str(ec.get("default_colormap", self.cam_colormap))
            except Exception as exc:
                print(f"[App] Warning: could not read explain_choice.json: {exc}")

        # 2. Load best classifier
        clf_candidates = [
            models_dir / "best_classifier.pt",
            models_dir / "custom_cnn_patient_best.pt",
            models_dir / "mobilenet_v2_patient_best.pt",
        ]
        for ckpt_path in clf_candidates:
            if ckpt_path.exists():
                try:
                    self.classifier, ckpt = load_trained_classifier(ckpt_path, self.cfg, self.device)
                    self.classifier_name = str(ckpt.get("model_name", "unknown"))
                    self.in_channels = int(ckpt.get("model_meta", {}).get("in_channels", 1))
                    self.gradcam = create_cam(self.explanation_method, self.classifier)
                    print(f"[App] Loaded classifier: {self.classifier_name} (CAM={self.explanation_method})")
                    break
                except Exception as exc:
                    print(f"[App] Warning: failed to load classifier {ckpt_path.name}: {exc}")

        # 3. Load saved confidence threshold
        conf_path = models_dir / "confidence_threshold.json"
        if conf_path.exists():
            try:
                data = json.loads(conf_path.read_text(encoding="utf-8"))
                self.confidence_threshold = float(data["confidence_threshold"])
                self.confidence_threshold_source = "validation_selected"
            except Exception as exc:
                print(f"[App] Warning: could not read confidence_threshold.json: {exc}")

        # 4. Load calibration temperature
        temp_path = models_dir / "temperature.json"
        if temp_path.exists():
            try:
                tdata = json.loads(temp_path.read_text(encoding="utf-8"))
                self.temperature = float(tdata["temperature"])
            except Exception as exc:
                print(f"[App] Warning: could not read temperature.json: {exc}")

        # 5. Load optional U-Net segmentation model
        unet_path = models_dir / "unet_best.pt"
        if unet_path.exists():
            try:
                self.unet, unet_ckpt = load_trained_unet(unet_path, self.cfg, self.device)
                self.unet_name = str(unet_ckpt.get("model_name", "light_unet"))
                self.unet_threshold = float(unet_ckpt.get("mask_threshold", self.unet_threshold))
                print(f"[App] Loaded segmentation model: {self.unet_name}")
            except Exception as exc:
                print(f"[App] Warning: optional U-Net could not be loaded: {exc}")
                self.unet = None

        # 6. Load agreement thresholds
        agree_path = models_dir / "agreement_threshold.json"
        if agree_path.exists() and self.unet is not None:
            try:
                adata = json.loads(agree_path.read_text(encoding="utf-8"))
                if "disagreement_threshold_iou" in adata:
                    self.agreement_threshold = float(adata["disagreement_threshold_iou"])
                if "disagreement_threshold_energy" in adata:
                    self.agreement_energy_threshold = float(adata["disagreement_threshold_energy"])
            except Exception as exc:
                print(f"[App] Warning: could not read agreement_threshold.json: {exc}")

        # 7. Load OOD input gate
        gate_path = models_dir / "ood_gate.npz"
        if gate_path.exists() and self.classifier is not None:
            try:
                self.input_gate = InputGate.from_npz(gate_path, cfg=self.cfg)
                print(f"[App] Loaded OOD input gate (Mahalanobis threshold={self.input_gate.mahalanobis_threshold:.2f})")
            except Exception as exc:
                print(f"[App] Warning: could not load ood_gate.npz: {exc}")

    def _store_analysis(self, analysis_id: str, snapshot: dict[str, Any]) -> None:
        self.recent_analyses[analysis_id] = snapshot
        while len(self.recent_analyses) > MAX_CACHED_REPORTS:
            self.recent_analyses.popitem(last=False)

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        return self.recent_analyses.get(analysis_id)

    def _model_versions(self, method_used: str) -> dict[str, Any]:
        return {
            "classifier": self.classifier_name,
            "segmentation": self.unet_name if self.unet is not None else None,
            "explanation_method": method_used,
            "temperature": round(self.temperature, 4) if self.temperature is not None else None,
            "config_hash": self.cfg_hash,
            "git_commit": self.git_commit,
        }

    def predict(
        self,
        raw_image: np.ndarray,
        filename: str = "uploaded_mri",
        *,
        cam_method_override: str | None = None,
        store_in_cache: bool = True,
        bypass_ood: bool = False,
        upscale_min: int = DISPLAY_SINGLE_SIZE,
        display_image: np.ndarray | None = None,
        return_visuals: bool = False,
    ) -> dict[str, Any]:
        if self.classifier is None or self.gradcam is None:
            raise RuntimeError("No trained classification model is loaded. Run 'python train_classifier.py' first.")

        t0 = time.perf_counter()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        analysis_id = uuid.uuid4().hex
        method_used = self.explanation_method
        if cam_method_override and cam_method_override.lower() in CAM_REGISTRY:
            method_used = cam_method_override.lower()

        # 1. Input Quality & OOD Gate check (strictly on canonical 128x128 model input)
        if self.input_gate is not None and not bypass_ood:
            gate_result = self.input_gate.evaluate_raw(
                raw_image, self.classifier, self.in_channels, self.image_size, self.device
            )
        else:
            q = check_image_quality(raw_image, self.cfg)
            gate_result = {
                "accepted": q["accepted"],
                "reason": q["reason"],
                "detail": q["detail"],
                "score": None,
                "threshold": None,
                "energy_score": None,
                "energy_threshold": None,
            }

        # Canonical 128x128 tensor for exact ML inference + high-res enhanced image for visual display
        img_01 = preprocess_raw_image(raw_image, image_size=self.image_size)
        display_src = display_image if display_image is not None else raw_image
        base_target = max(self.image_size, int(upscale_min) if upscale_min > 0 else DISPLAY_SINGLE_SIZE)
        if store_in_cache and np.asarray(display_src).ndim >= 2:
            native_side = max(np.asarray(display_src).shape[0], np.asarray(display_src).shape[1])
            display_size = min(max(base_target, native_side), DISPLAY_UPLOAD_MAX_SIZE)
        else:
            display_size = base_target
        display_01 = prepare_display_image(display_src, target_size=display_size)
        orig_u8 = np.clip(np.round(display_01 * 255.0), 0, 255).astype(np.uint8)
        original_url = encode_array_to_png_data_url(orig_u8, upscale_min=0)

        # If rejected by quality or OOD gate, NEVER emit a tumor classification label
        if not gate_result["accepted"]:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp = {
                "analysis_id": analysis_id,
                "timestamp": timestamp,
                "filename": Path(filename).name,
                "status": "rejected",
                "gate": gate_result,
                "label": None,
                "confidence": None,
                "calibrated_confidence": None,
                "confidence_threshold": round(self.confidence_threshold, 3),
                "unsure": True,
                "probabilities": None,
                "calibrated_probabilities": None,
                "uncertainty": None,
                "heatmap_image": None,
                "outline_image": None,
                "agreement": None,
                "quantification": None,
                "hud": None,
                "original_image": original_url,
                "heatmap_rgba": None,
                "outline_rgba": None,
                "explanation_method": method_used,
                "model_name": self.classifier_name,
                "model_versions": self._model_versions(method_used),
                "config_hash": self.cfg_hash,
                "inference_ms": elapsed_ms,
            }
            if store_in_cache:
                self._store_analysis(
                    analysis_id,
                    {**resp, "orig_u8": orig_u8, "gradcam_rgb": None, "outline_rgb": None},
                )
            if return_visuals:
                resp["_visuals"] = {"_orig_u8": orig_u8, "_cam_rgb": None, "_out_rgb": None}
            return resp

        # 2. Classifier logits + CAM explanation (strictly on 128x128 model input)
        clf_tensor = prepare_classifier_tensor(img_01, in_channels=self.in_channels).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits_np = self.classifier(clf_tensor).cpu().numpy()

        temp_cam: BaseCAM | None = None
        if method_used != self.explanation_method:
            temp_cam = create_cam(method_used, self.classifier)
            try:
                heatmap_01, pred_idx, probs = temp_cam.generate(
                    clf_tensor, target_class=None, out_size=(self.image_size, self.image_size)
                )
            finally:
                temp_cam.remove_hooks()
        else:
            heatmap_01, pred_idx, probs = self.gradcam.generate(
                clf_tensor, target_class=None, out_size=(self.image_size, self.image_size)
            )

        pred_label = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        unsure = bool(confidence < self.confidence_threshold)
        status = "unsure" if unsure else "confident"

        probabilities = {cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(self.class_names)}

        cal_probabilities: dict[str, float] | None = None
        cal_confidence: float | None = None
        if self.temperature is not None:
            cal_p = softmax_np(logits_np, temperature=self.temperature)[0]
            cal_probabilities = {cls_name: round(float(cal_p[i]), 4) for i, cls_name in enumerate(self.class_names)}
            cal_confidence = round(float(cal_p[pred_idx]), 4)

        pred_entropy = float(predictive_entropy_from_probs(probs[None, :])[0])
        uncertainty_payload = {
            "max_softmax": round(confidence, 4),
            "calibrated_max_softmax": cal_confidence,
            "predictive_entropy": round(pred_entropy, 4),
            "max_possible_entropy": round(float(np.log(len(self.class_names))), 4),
            "temperature": round(self.temperature, 4) if self.temperature is not None else None,
        }

        # Render CAM smoothly at native display resolution (512x512)
        legacy_rgb_max = 0 if store_in_cache else 256
        heatmap_hi = _resize_float_map(heatmap_01, target_size=display_size)
        overlay_rgb = render_gradcam_overlay(display_01, heatmap_hi, alpha=0.46, cmap_name=self.cam_colormap)
        heatmap_rgba = render_heatmap_rgba(heatmap_hi, cmap_name=self.cam_colormap)
        heatmap_url = encode_array_to_png_data_url(overlay_rgb, upscale_min=0, max_dim=legacy_rgb_max)
        heatmap_rgba_url = encode_array_to_png_data_url(heatmap_rgba, upscale_min=0)

        outline_rgb: np.ndarray | None = None
        outline_url: str | None = None
        outline_rgba_url: str | None = None
        agreement_payload: dict[str, Any] | None = None
        quant_payload: dict[str, Any] | None = None
        pred_mask_for_hud: np.ndarray | None = None

        if self.unet is not None:
            unet_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(self.device)
            with torch.no_grad():
                seg_prob = torch.sigmoid(self.unet(unet_in))[0, 0].cpu().numpy()
            # Keep exact 128x128 binary mask for quantification & agreement metrics
            pred_mask = (seg_prob >= self.unet_threshold).astype(np.uint8)
            pred_mask_for_hud = pred_mask

            # Upsample and smoothly filter continuous U-Net probability field for vector-crisp contours
            seg_prob_hi = _resize_float_map(seg_prob, target_size=display_size)
            smooth_sigma = 1.8 if display_size >= 700 else 1.3
            seg_prob_hi = gaussian_filter(seg_prob_hi, sigma=smooth_sigma).astype(np.float32)
            pred_mask_hi = (seg_prob_hi >= self.unet_threshold).astype(np.uint8)
            outline_rgb = render_outline_overlay(display_01, pred_mask_hi, fill_alpha=0.12)
            outline_rgba = render_outline_rgba(pred_mask_hi)
            outline_url = encode_array_to_png_data_url(outline_rgb, upscale_min=0, max_dim=legacy_rgb_max)
            outline_rgba_url = encode_array_to_png_data_url(outline_rgba, upscale_min=0)

            uv_cfg = self.cfg.get("unet_variants", {})
            quant_payload = quantify_tumor_mask(
                pred_mask,
                native_reference_size=int(uv_cfg.get("native_reference_size", 512)),
                native_pixel_spacing_mm=float(uv_cfg.get("native_pixel_spacing_mm", 0.49)),
                spacing_source=str(uv_cfg.get("spacing_source", "data/raw/README 2024.txt")),
            )

            cam_bin = (heatmap_01 >= self.gradcam_threshold).astype(np.uint8)
            _, agree_iou = compute_binary_dice_iou(cam_bin, pred_mask)
            energy_in_unet = compute_energy_in_mask(heatmap_01, pred_mask)

            tau_iou = self.agreement_threshold if self.agreement_threshold is not None else 0.002
            tau_energy = self.agreement_energy_threshold if self.agreement_energy_threshold is not None else 0.02
            disagree = bool(energy_in_unet < tau_energy) if self.agreement_energy_threshold is not None else bool(agree_iou < tau_iou)

            agreement_payload = {
                "iou": round(float(agree_iou), 4),
                "threshold": round(float(tau_iou), 4),
                "energy_in_mask": round(float(energy_in_unet), 4),
                "energy_in_mask_pct": round(float(energy_in_unet * 100.0), 2),
                "energy_threshold": round(float(tau_energy), 4),
                "disagree": disagree,
                "status": "disagree" if disagree else "agree",
                "tumor_area_percent": round(100.0 * float(pred_mask.mean()), 2),
                "note": (
                    "Measures fraction of CAM saliency energy inside the U-Net predicted tumor mask (plus legacy IoU). "
                    "Agreement does not prove clinical correctness."
                ),
            }

        uv_cfg_hud = self.cfg.get("unet_variants", {})
        hud_payload = compute_tumor_hud_geometry(
            pred_mask_for_hud,
            heatmap_01,
            native_reference_size=int(uv_cfg_hud.get("native_reference_size", 512)),
            native_pixel_spacing_mm=float(uv_cfg_hud.get("native_pixel_spacing_mm", 0.49)),
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        result = {
            "analysis_id": analysis_id,
            "timestamp": timestamp,
            "filename": Path(filename).name,
            "status": status,
            "gate": gate_result,
            "label": pred_label,
            "confidence": round(confidence, 4),
            "calibrated_confidence": cal_confidence,
            "confidence_threshold": round(self.confidence_threshold, 3),
            "unsure": unsure,
            "probabilities": probabilities,
            "calibrated_probabilities": cal_probabilities,
            "uncertainty": uncertainty_payload,
            "heatmap_image": heatmap_url,
            "outline_image": outline_url,
            "agreement": agreement_payload,
            "quantification": quant_payload,
            "hud": hud_payload,
            "original_image": original_url,
            "heatmap_rgba": heatmap_rgba_url,
            "outline_rgba": outline_rgba_url,
            "explanation_method": method_used,
            "available_explanation_methods": sorted(CAM_REGISTRY.keys()),
            "model_name": self.classifier_name,
            "model_versions": self._model_versions(method_used),
            "config_hash": self.cfg_hash,
            "inference_ms": elapsed_ms,
        }

        if store_in_cache:
            self._store_analysis(
                analysis_id,
                {
                    **result,
                    "orig_u8": orig_u8,
                    "gradcam_rgb": overlay_rgb,
                    "outline_rgb": outline_rgb,
                },
            )
        if return_visuals:
            result["_visuals"] = {
                "_orig_u8": orig_u8,
                "_cam_rgb": overlay_rgb,
                "_out_rgb": outline_rgb,
            }
        return result

    def aggregate_patient_case(
        self,
        slice_results: list[dict[str, Any]],
        slice_visuals: list[dict[str, Any]],
        case_title: str,
        is_sample: bool = False,
        true_label: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate per-slice results into a patient-level verdict and cache for PDF/JSON export."""
        analysis_id = uuid.uuid4().hex
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        class_names = self.class_names

        accepted_slices = [s for s in slice_results if s.get("status") in ("confident", "unsure") and s.get("probabilities")]
        rejected_slices = [s for s in slice_results if s.get("status") == "rejected"]
        error_slices = [s for s in slice_results if s.get("status") == "error"]

        votes = {c: 0 for c in class_names}
        for s in accepted_slices:
            lbl = s.get("label")
            if lbl in votes:
                votes[lbl] += 1

        if accepted_slices:
            mean_raw = {
                c: round(float(np.mean([s["probabilities"][c] for s in accepted_slices])), 4)
                for c in class_names
            }
            pred_label = max(class_names, key=lambda c: mean_raw[c])
            pat_conf = mean_raw[pred_label]
            unsure = bool(pat_conf < self.confidence_threshold)
            status = "unsure" if unsure else "confident"

            if all(s.get("calibrated_probabilities") for s in accepted_slices):
                mean_cal: dict[str, float] | None = {
                    c: round(float(np.mean([s["calibrated_probabilities"][c] for s in accepted_slices])), 4)
                    for c in class_names
                }
                pat_cal_conf: float | None = mean_cal[pred_label]
            else:
                mean_cal = None
                pat_cal_conf = None
        else:
            mean_raw = None
            mean_cal = None
            pred_label = None
            pat_conf = None
            pat_cal_conf = None
            unsure = True
            status = "rejected"

        payload: dict[str, Any] = {
            "analysis_id": analysis_id,
            "is_patient_case": True,
            "is_sample": is_sample,
            "case_title": case_title,
            "timestamp": timestamp,
            "status": status,
            "label": pred_label,
            "confidence": pat_conf,
            "calibrated_confidence": pat_cal_conf,
            "confidence_threshold": round(self.confidence_threshold, 3),
            "unsure": unsure,
            "probabilities": mean_raw,
            "calibrated_probabilities": mean_cal,
            "total_slices": len(slice_results),
            "accepted_count": len(accepted_slices),
            "rejected_count": len(rejected_slices),
            "error_count": len(error_slices),
            "slice_vote_counts": votes,
            "slices": slice_results,
            "explanation_method": self.explanation_method,
            "model_versions": self._model_versions(self.explanation_method),
            "config_hash": self.cfg_hash,
        }
        if is_sample and true_label is not None:
            payload["true_label"] = true_label

        # Cache snapshot with lightweight visual arrays for PDF Page 3
        cached_slices = []
        for s_res, s_vis in zip(slice_results, slice_visuals):
            cached_slices.append({**s_res, **s_vis})
        self._store_analysis(analysis_id, {**payload, "slices": cached_slices})
        return payload


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _summarize_history(hist_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not hist_data:
        return None
    return {
        "model_name": hist_data.get("model_name"),
        "parameters": hist_data.get("parameters"),
        "epochs_completed": hist_data.get("epochs_completed"),
        "best_epoch": hist_data.get("best_epoch"),
        "best_val_macro_f1": hist_data.get("best_val_macro_f1"),
        "best_val_acc": hist_data.get("best_val_acc"),
        "total_training_seconds": hist_data.get("total_training_seconds"),
        "pretrained_loaded": hist_data.get("model_meta", {}).get("pretrained_loaded"),
    }


def _strip_for_json_export(snapshot: dict[str, Any], disclaimer: str) -> dict[str, Any]:
    """Remove numpy arrays and base64 image data URLs for a clean downloadable JSON report."""
    def _clean(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return None
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k.startswith("_") or k in ("orig_u8", "gradcam_rgb", "outline_rgb"):
                    continue
                if isinstance(v, str) and v.startswith("data:image/"):
                    continue
                out[k] = _clean(v)
            return out
        if isinstance(obj, list):
            return [_clean(item) for item in obj]
        return obj

    cleaned = _clean(snapshot)
    cleaned["disclaimer"] = disclaimer
    return cleaned


def create_app(
    config_path: Path | None = None,
    load_models: bool = True,
    registry: ModelRegistry | None = None,
) -> Flask:
    cfg = load_config(config_path)
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    max_single_mb = int(cfg["web"]["max_upload_mb"])
    # Allow up to 60 MB for multi-slice /api/patient-case while enforcing 5 MB per file in /predict
    app.config["MAX_CONTENT_LENGTH"] = PATIENT_CASE_MAX_MB * 1024 * 1024

    allowed_exts = set(str(e).lower() for e in cfg["web"]["allowed_extensions"])
    model_registry = registry if registry is not None else ModelRegistry(cfg, load_models=load_models)
    sample_library = SampleLibrary(cfg)
    patient_case_library = PatientCaseLibrary(cfg)
    app.config["MODEL_REGISTRY"] = model_registry
    app.config["SAMPLE_LIBRARY"] = sample_library
    app.config["PATIENT_CASE_LIBRARY"] = patient_case_library

    disclaimer = str(cfg.get("project", {}).get("disclaimer", "Educational project. Not for medical diagnosis."))
    project_name = str(cfg.get("project", {}).get("name", "NeuroScan AI — Trustworthy Brain Tumor Analysis"))

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify(
                {
                    "error": f"Upload exceeds maximum request size limit ({PATIENT_CASE_MAX_MB} MB for patient cases, {max_single_mb} MB per slice)."
                }
            ),
            413,
        )

    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.route("/design-system.html")
    def design_system_page():
        target = STATIC_DIR / "design-system.html"
        if not target.is_file():
            abort(404)
        return send_from_directory(STATIC_DIR, "design-system.html")

    @app.route("/results/<category>/<path:filename>", methods=["GET"])
    def serve_result_image(category: str, filename: str):
        """Safely serve verified PNG charts and visualizations from results/."""
        if category == "charts":
            base_dir = resolve_path(cfg["paths"]["charts_dir"]).resolve()
        elif category == "visualizations":
            base_dir = resolve_path(cfg["paths"]["visualizations_dir"]).resolve()
        else:
            abort(404)

        if not filename.lower().endswith(".png"):
            abort(404)
        candidate = (base_dir / filename).resolve()
        if not str(candidate).startswith(str(base_dir)) or not candidate.is_file():
            abort(404)
        return send_from_directory(base_dir, filename, mimetype="image/png")

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "offline": True,
                "classifier_loaded": model_registry.classifier is not None,
                "classifier_name": model_registry.classifier_name,
                "unet_loaded": model_registry.unet is not None,
                "unet_name": model_registry.unet_name,
                "agreement_enabled": model_registry.unet is not None,
                "ood_gate_loaded": model_registry.input_gate is not None,
                "temperature_loaded": model_registry.temperature is not None,
                "explanation_method": model_registry.explanation_method,
                "config_hash": model_registry.cfg_hash,
            }
        )

    # ------------------------------------------------------------------
    # Read-only metrics API endpoints (never 500 on missing files)
    # ------------------------------------------------------------------

    @app.route("/api/info", methods=["GET"])
    def api_info():
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        charts_dir = resolve_path(cfg["paths"]["charts_dir"])
        vis_dir = resolve_path(cfg["paths"]["visualizations_dir"])

        ds_stats = _read_json_if_exists(metrics_dir / "dataset_statistics.json")
        patient_splits = _read_json_if_exists(metrics_dir / "patient_splits.json")
        slice_splits = _read_json_if_exists(metrics_dir / "slice_splits.json")
        eval_summary = _read_json_if_exists(metrics_dir / "evaluation_summary.json")
        leakage_comp = _read_json_if_exists(metrics_dir / "leakage_comparison.json")
        gradcam_metrics = _read_json_if_exists(metrics_dir / "gradcam_metrics.json")
        gradcam_diag = _read_json_if_exists(metrics_dir / "gradcam_diagnostic.json")
        conf_metrics = _read_json_if_exists(metrics_dir / "confidence_analysis.json")
        unet_metrics = _read_json_if_exists(metrics_dir / "unet_metrics.json")
        agree_metrics = _read_json_if_exists(metrics_dir / "agreement_analysis.json")

        cnn_hist = _summarize_history(_read_json_if_exists(metrics_dir / "custom_cnn_patient_history.json"))
        mnv2_hist = _summarize_history(_read_json_if_exists(metrics_dir / "mobilenet_v2_patient_history.json"))

        patient_splits_summary = None
        if patient_splits and "summary" in patient_splits:
            patient_splits_summary = {
                split_k: {
                    "num_slices": v.get("num_slices"),
                    "num_patients": v.get("num_patients"),
                    "slices_per_class": v.get("slices_per_class"),
                    "patients_per_class": v.get("patients_per_class"),
                }
                for split_k, v in patient_splits["summary"].items()
            }

        chart_candidates = {
            "class_distribution": ("charts", "class_distribution.png"),
            "model_comparison": ("charts", "model_comparison.png"),
            "leakage_comparison": ("charts", "leakage_comparison.png"),
            "custom_cnn_curves": ("charts", "custom_cnn_patient_curves.png"),
            "mobilenet_v2_curves": ("charts", "mobilenet_v2_patient_curves.png"),
            "cm_custom_cnn_slice": ("charts", "confusion_matrix_custom_cnn_patient_slice.png"),
            "cm_custom_cnn_patient": ("charts", "confusion_matrix_custom_cnn_patient_level.png"),
            "cm_mobilenet_v2_slice": ("charts", "confusion_matrix_mobilenet_v2_patient_slice.png"),
            "cm_mobilenet_v2_patient": ("charts", "confusion_matrix_mobilenet_v2_patient_level.png"),
            "accuracy_vs_coverage": ("charts", "accuracy_vs_coverage.png"),
            "gradcam_overlap": ("charts", "gradcam_overlap_by_class.png"),
            "unet_curves": ("charts", "unet_curves.png"),
            "cv_boxplot": ("charts", "cv_boxplot.png"),
            "reliability_diagram": ("charts", "reliability_diagram.png"),
            "risk_coverage_comparison": ("charts", "risk_coverage_comparison.png"),
            "robustness_curves": ("charts", "robustness_curves.png"),
            "ood_gate_histogram": ("charts", "ood_gate_histogram.png"),
            "edge_benchmark": ("charts", "edge_benchmark.png"),
            "unet_samples": ("visualizations", "unet_segmentation_samples.png"),
            "segmentation_gt_vs_pred": ("visualizations", "segmentation_gt_vs_pred.png"),
            "explainability_methods_grid": ("visualizations", "explainability_methods_grid.png"),
        }
        available_charts = {
            k: f"/results/{cat}/{fname}" if ((charts_dir if cat == "charts" else vis_dir) / fname).is_file() else None
            for k, (cat, fname) in chart_candidates.items()
        }

        return jsonify(
            {
                "project_name": project_name,
                "disclaimer": disclaimer,
                "dataset_url": cfg["dataset"]["url"],
                "class_names": cfg["dataset"]["class_names"],
                "active_models": {
                    "classifier": model_registry.classifier_name,
                    "classifier_loaded": model_registry.classifier is not None,
                    "unet_loaded": model_registry.unet is not None,
                    "unet_name": model_registry.unet_name,
                    "confidence_threshold": round(model_registry.confidence_threshold, 3),
                    "confidence_threshold_source": model_registry.confidence_threshold_source,
                    "agreement_threshold": model_registry.agreement_threshold,
                    "agreement_energy_threshold": model_registry.agreement_energy_threshold,
                    "temperature": model_registry.temperature,
                    "explanation_method": model_registry.explanation_method,
                },
                "dataset_statistics": ds_stats,
                "patient_splits_summary": patient_splits_summary,
                "slice_splits_leakage": slice_splits.get("leakage_stats") if slice_splits else None,
                "training_histories": {"custom_cnn": cnn_hist, "mobilenet_v2": mnv2_hist},
                "evaluation_summary": eval_summary,
                "leakage_comparison": leakage_comp,
                "gradcam_metrics": gradcam_metrics,
                "gradcam_diagnostic": gradcam_diag,
                "confidence_analysis": {
                    "selected_threshold": conf_metrics.get("selected_threshold"),
                    "threshold_selection_method": conf_metrics.get("threshold_selection_method"),
                    "calibration_note": conf_metrics.get("calibration_note"),
                    "validation": conf_metrics.get("validation_at_selected_threshold"),
                    "test_slice": conf_metrics.get("test_slice_level_at_selected_threshold"),
                    "test_patient": conf_metrics.get("test_patient_level_at_selected_threshold"),
                    "test_accuracy_vs_coverage_table": conf_metrics.get("test_accuracy_vs_coverage_table"),
                }
                if conf_metrics
                else None,
                "unet_metrics": unet_metrics,
                "agreement_metrics": {
                    "disagreement_threshold_iou": agree_metrics.get("disagreement_threshold_iou"),
                    "test_summary": agree_metrics.get("test_summary"),
                    "honest_finding": agree_metrics.get("honest_finding"),
                }
                if agree_metrics
                else None,
                "available_charts": available_charts,
            }
        )

    @app.route("/api/summary", methods=["GET"])
    def api_summary():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        mod_dir = resolve_path(cfg["paths"]["models_dir"])
        ps = _read_json_if_exists(m_dir / "patient_splits.json")
        ps_summary = None
        if ps and "summary" in ps:
            ps_summary = {
                k: {
                    "num_slices": v.get("num_slices"),
                    "num_patients": v.get("num_patients"),
                    "slices_per_class": v.get("slices_per_class"),
                    "patients_per_class": v.get("patients_per_class"),
                }
                for k, v in ps["summary"].items()
            }

        return jsonify(
            {
                "project_name": project_name,
                "disclaimer": disclaimer,
                "config_hash": model_registry.cfg_hash,
                "git_commit": model_registry.git_commit,
                "class_names": cfg["dataset"]["class_names"],
                "active_models": {
                    "classifier": model_registry.classifier_name,
                    "segmentation": model_registry.unet_name,
                    "explanation_method": model_registry.explanation_method,
                    "temperature": model_registry.temperature,
                    "confidence_threshold": round(model_registry.confidence_threshold, 3),
                },
                "dataset_statistics": _read_json_if_exists(m_dir / "dataset_statistics.json"),
                "patient_splits_summary": ps_summary,
                "evaluation_summary": _read_json_if_exists(m_dir / "evaluation_summary.json"),
                "evaluation_ci": _read_json_if_exists(m_dir / "evaluation_ci.json"),
                "mcnemar": _read_json_if_exists(m_dir / "mcnemar.json"),
                "leakage_comparison": _read_json_if_exists(m_dir / "leakage_comparison.json"),
                "confidence_analysis": _read_json_if_exists(m_dir / "confidence_analysis.json"),
                "calibration": _read_json_if_exists(m_dir / "calibration.json"),
                "segmentation_comparison": _read_json_if_exists(m_dir / "segmentation_comparison.json"),
                "explainability_summary": _read_json_if_exists(mod_dir / "explain_choice.json"),
                "explainability_comparison": _read_json_if_exists(m_dir / "explainability_comparison.json"),
                "best_classifier_meta": _read_json_if_exists(mod_dir / "best_classifier_meta.json"),
                "ood_gate_summary": _read_json_if_exists(m_dir / "ood_gate.json"),
            }
        )

    @app.route("/api/cv", methods=["GET"])
    def api_cv():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        c_dir = resolve_path(cfg["paths"]["charts_dir"])
        data = _read_json_if_exists(m_dir / "cv_summary.json")
        return jsonify(
            {
                "cv_summary": data,
                "boxplot_url": "/results/charts/cv_boxplot.png" if (c_dir / "cv_boxplot.png").is_file() else None,
                "command": ".\\venv\\Scripts\\python.exe cross_validate.py",
            }
        )

    @app.route("/api/calibration", methods=["GET"])
    def api_calibration():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        mod_dir = resolve_path(cfg["paths"]["models_dir"])
        c_dir = resolve_path(cfg["paths"]["charts_dir"])
        return jsonify(
            {
                "calibration": _read_json_if_exists(m_dir / "calibration.json"),
                "temperature": _read_json_if_exists(mod_dir / "temperature.json"),
                "uncertainty_comparison": _read_json_if_exists(m_dir / "uncertainty_comparison.json"),
                "confidence_analysis": _read_json_if_exists(m_dir / "confidence_analysis.json"),
                "charts": {
                    "reliability_diagram": "/results/charts/reliability_diagram.png"
                    if (c_dir / "reliability_diagram.png").is_file()
                    else None,
                    "risk_coverage_comparison": "/results/charts/risk_coverage_comparison.png"
                    if (c_dir / "risk_coverage_comparison.png").is_file()
                    else None,
                },
                "command": ".\\venv\\Scripts\\python.exe calibrate.py",
            }
        )

    @app.route("/api/explainability", methods=["GET"])
    def api_explainability():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        mod_dir = resolve_path(cfg["paths"]["models_dir"])
        c_dir = resolve_path(cfg["paths"]["charts_dir"])
        v_dir = resolve_path(cfg["paths"]["visualizations_dir"])
        return jsonify(
            {
                "explainability_comparison": _read_json_if_exists(m_dir / "explainability_comparison.json"),
                "explain_choice": _read_json_if_exists(mod_dir / "explain_choice.json"),
                "gradcam_metrics": _read_json_if_exists(m_dir / "gradcam_metrics.json"),
                "gradcam_diagnostic": _read_json_if_exists(m_dir / "gradcam_diagnostic.json"),
                "agreement_v2": _read_json_if_exists(m_dir / "agreement_v2.json"),
                "agreement_analysis": _read_json_if_exists(m_dir / "agreement_analysis.json"),
                "visuals": {
                    "methods_grid": "/results/visualizations/explainability_methods_grid.png"
                    if (v_dir / "explainability_methods_grid.png").is_file()
                    else None,
                    "method_comparison": "/results/charts/explainability_method_comparison.png"
                    if (c_dir / "explainability_method_comparison.png").is_file()
                    else None,
                    "faithfulness_curves": "/results/charts/explainability_faithfulness_curves.png"
                    if (c_dir / "explainability_faithfulness_curves.png").is_file()
                    else None,
                    "segmentation_gt_vs_pred": "/results/visualizations/segmentation_gt_vs_pred.png"
                    if (v_dir / "segmentation_gt_vs_pred.png").is_file()
                    else None,
                },
                "command": ".\\venv\\Scripts\\python.exe explain.py",
            }
        )

    @app.route("/api/robustness", methods=["GET"])
    def api_robustness():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        c_dir = resolve_path(cfg["paths"]["charts_dir"])
        return jsonify(
            {
                "robustness": _read_json_if_exists(m_dir / "robustness.json"),
                "ood_gate": _read_json_if_exists(m_dir / "ood_gate.json"),
                "charts": {
                    "robustness_curves": "/results/charts/robustness_curves.png"
                    if (c_dir / "robustness_curves.png").is_file()
                    else None,
                    "ood_gate_histogram": "/results/charts/ood_gate_histogram.png"
                    if (c_dir / "ood_gate_histogram.png").is_file()
                    else None,
                },
                "command": ".\\venv\\Scripts\\python.exe robustness.py",
            }
        )

    @app.route("/api/failures", methods=["GET"])
    def api_failures():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        data = _read_json_if_exists(m_dir / "failure_cases.json")
        if data is None:
            return jsonify({"failure_cases": None, "command": ".\\venv\\Scripts\\python.exe error_analysis.py"})

        # Attach opaque figure URLs and strip internal figure_file paths
        enriched = json.loads(json.dumps(data))
        for key in ("misclassified_patients", "misclassified_slices"):
            for item in enriched.get(key, []):
                cid = item.get("case_id")
                item["figure_url"] = f"/api/failures/{cid}/figure" if cid else None
                item.pop("figure_file", None)
        return jsonify({"failure_cases": enriched, "command": ".\\venv\\Scripts\\python.exe error_analysis.py"})

    @app.route("/api/failures/<case_id>/figure", methods=["GET"])
    def api_failure_figure(case_id: str):
        """Serve failure case figure strictly by whitelisted opaque case_id."""
        if not SAFE_CASE_ID_RE.match(case_id):
            abort(404)
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        data = _read_json_if_exists(m_dir / "failure_cases.json")
        if not data:
            abort(404)

        valid_ids = {
            item.get("case_id")
            for key in ("misclassified_patients", "misclassified_slices")
            for item in data.get(key, [])
        }
        if case_id not in valid_ids:
            abort(404)

        base_dir = (resolve_path(cfg["paths"]["visualizations_dir"]) / "failures").resolve()
        candidate = (base_dir / f"{case_id}.png").resolve()
        if not str(candidate).startswith(str(base_dir)) or not candidate.is_file():
            abort(404)
        return send_from_directory(base_dir, f"{case_id}.png", mimetype="image/png")

    @app.route("/api/model-card", methods=["GET"])
    def api_model_card():
        card_path = resolve_path(cfg["paths"]["results_dir"]) / "model_card.json"
        return jsonify(
            {
                "model_card": _read_json_if_exists(card_path),
                "command": ".\\venv\\Scripts\\python.exe model_card.py",
            }
        )

    @app.route("/api/edge-benchmark", methods=["GET"])
    def api_edge_benchmark():
        m_dir = resolve_path(cfg["paths"]["metrics_dir"])
        c_dir = resolve_path(cfg["paths"]["charts_dir"])
        return jsonify(
            {
                "edge_benchmark": _read_json_if_exists(m_dir / "edge_benchmark.json"),
                "chart_url": "/results/charts/edge_benchmark.png"
                if (c_dir / "edge_benchmark.png").is_file()
                else None,
                "command": ".\\venv\\Scripts\\python.exe benchmark_edge.py",
            }
        )

    # ------------------------------------------------------------------
    # Single-Slice Upload, Curated Samples, Curated Patient Cases, Multi-Slice Upload
    # ------------------------------------------------------------------

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"error": "Missing form field 'image'. Please upload an MRI image file."}), 400

        uploaded = request.files["image"]
        filename = (uploaded.filename or "").strip()
        if not filename:
            return jsonify({"error": "No file selected. Please choose an MRI slice image."}), 400

        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in allowed_exts:
            allowed_str = ", ".join(sorted(allowed_exts))
            return jsonify({"error": f"Unsupported file format '.{ext}'. Accepted formats: {allowed_str}."}), 400

        file_bytes = uploaded.read()
        if not file_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400
        if len(file_bytes) > max_single_mb * 1024 * 1024:
            return jsonify({"error": f"Uploaded file exceeds the {max_single_mb} MB limit."}), 413

        try:
            raw_img = decode_uploaded_mri(file_bytes, filename)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        cam_override = request.args.get("method") or request.form.get("method")
        try:
            result = model_registry.predict(raw_img, filename=filename, cam_method_override=cam_override)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Prediction failed due to an internal error: {exc}"}), 500

        return jsonify(result), 200

    @app.route("/api/samples", methods=["GET"])
    def list_samples():
        return jsonify({"samples": sample_library.list_public_samples()}), 200

    @app.route("/api/hero-sample", methods=["GET"])
    def get_hero_sample():
        exclude_id = (request.args.get("exclude") or "").strip() or None
        hero = sample_library.get_random_hero_sample(exclude_id=exclude_id)
        if hero is None:
            return jsonify({"sample": None}), 200
        return jsonify({"sample": hero}), 200

    @app.route("/api/samples/<sample_id>/analyze", methods=["POST"])
    def analyze_sample(sample_id: str):
        sample = sample_library.get_sample(sample_id)
        if sample is None:
            return jsonify({"error": "Unknown sample identifier."}), 404

        native_img, native_gt = sample_library.get_native_slice(sample_id)
        display_src = native_img if native_img is not None else sample["img_u8"]
        display_01 = prepare_display_image(display_src, target_size=DISPLAY_SINGLE_SIZE)
        gt_mask_hi = _prepare_display_mask(
            native_gt if native_gt is not None else sample["gt_mask"],
            target_size=DISPLAY_SINGLE_SIZE,
        )
        cam_override = request.args.get("method") or (request.get_json(silent=True) or {}).get("method")

        try:
            result = model_registry.predict(
                sample["img_u8"].astype(np.float32),
                filename=f"{sample_id}.png",
                cam_method_override=cam_override,
                display_image=native_img,
                upscale_min=DISPLAY_SINGLE_SIZE,
            )
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Sample analysis failed: {exc}"}), 500

        gt_rgb = render_ground_truth_overlay(display_01, gt_mask_hi)
        gt_rgba = render_ground_truth_rgba(gt_mask_hi)

        result["is_sample"] = True
        result["sample_id"] = sample_id
        result["sample_title"] = sample["display_title"]
        result["true_label"] = sample["true_label"]
        result["true_label_display"] = sample["true_label_display"]
        result["ground_truth_image"] = encode_array_to_png_data_url(gt_rgb, upscale_min=0)
        result["ground_truth_rgba"] = encode_array_to_png_data_url(gt_rgba, upscale_min=0)
        return jsonify(result), 200

    @app.route("/api/patient-cases", methods=["GET"])
    def list_patient_cases():
        return jsonify({"cases": patient_case_library.list_public_cases()}), 200

    @app.route("/api/patient-cases/<case_id>/analyze", methods=["POST"])
    def analyze_curated_patient_case(case_id: str):
        case = patient_case_library.get_case(case_id)
        if case is None:
            return jsonify({"error": "Unknown curated patient case identifier."}), 404

        if model_registry.classifier is None:
            return jsonify({"error": "No trained classification model is loaded."}), 503

        cam_override = request.args.get("method") or (request.get_json(silent=True) or {}).get("method")
        slice_results: list[dict[str, Any]] = []
        slice_visuals: list[dict[str, Any]] = []

        for s_pos, s_entry in enumerate(case["slices"]):
            img_u8 = s_entry["img_u8"]
            gt_mask = s_entry["gt_mask"]
            native_img, native_gt = patient_case_library.get_native_slice(s_entry.get("mat_file"))
            display_src = native_img if native_img is not None else img_u8
            display_01 = prepare_display_image(display_src, target_size=DISPLAY_IMAGE_SIZE)
            gt_mask_hi = _prepare_display_mask(
                native_gt if native_gt is not None else gt_mask,
                target_size=DISPLAY_IMAGE_SIZE,
            )

            res = model_registry.predict(
                img_u8.astype(np.float32),
                filename=s_entry["filename"],
                cam_method_override=cam_override,
                store_in_cache=False,
                upscale_min=DISPLAY_IMAGE_SIZE,
                display_image=native_img,
                return_visuals=(s_pos < 3),
            )
            vis = res.pop("_visuals", None) or {"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None}
            gt_rgb = render_ground_truth_overlay(display_01, gt_mask_hi)
            gt_rgba = render_ground_truth_rgba(gt_mask_hi)
            thumb_u8 = _make_thumbnail_u8(display_01, size=THUMBNAIL_SIZE)

            res["slice_index"] = s_entry["slice_index"]
            res["is_sample"] = True
            res["true_label"] = case["true_label"]
            res["ground_truth_image"] = encode_array_to_png_data_url(gt_rgb, upscale_min=0, max_dim=256)
            res["ground_truth_rgba"] = encode_array_to_png_data_url(gt_rgba, upscale_min=0)
            res["thumbnail_image"] = encode_array_to_png_data_url(thumb_u8, upscale_min=0, compress_level=3)
            slice_results.append(res)
            slice_visuals.append(vis)

        agg = model_registry.aggregate_patient_case(
            slice_results,
            slice_visuals,
            case_title=case["display_title"],
            is_sample=True,
            true_label=case["true_label"],
        )
        agg["case_id"] = case_id
        agg["true_label_display"] = case["true_label_display"]
        return jsonify(agg), 200

    @app.route("/api/patient-case", methods=["POST"])
    def analyze_uploaded_patient_case():
        """Analyze 2 to 40 uploaded MRI slices as one patient case (<=60 MB total)."""
        files = request.files.getlist("files") or request.files.getlist("images")
        if len(files) < PATIENT_CASE_MIN_FILES:
            return (
                jsonify(
                    {
                        "error": (
                            f"Patient case requires at least {PATIENT_CASE_MIN_FILES} slice files "
                            f"(received {len(files)}). Use /predict for a single slice."
                        )
                    }
                ),
                400,
            )
        if len(files) > PATIENT_CASE_MAX_FILES:
            return (
                jsonify(
                    {
                        "error": f"Patient case supports at most {PATIENT_CASE_MAX_FILES} slice files (received {len(files)})."
                    }
                ),
                400,
            )
        if model_registry.classifier is None:
            return jsonify({"error": "No trained classification model is loaded."}), 503

        cam_override = request.args.get("method") or request.form.get("method")
        slice_results: list[dict[str, Any]] = []
        slice_visuals: list[dict[str, Any]] = []
        total_bytes = 0

        for idx, uploaded in enumerate(files, start=1):
            fname = Path((uploaded.filename or f"slice_{idx}").strip()).name
            ext = Path(fname).suffix.lower().lstrip(".")
            if ext not in allowed_exts:
                slice_results.append(
                    {
                        "slice_index": idx,
                        "filename": fname,
                        "status": "error",
                        "error": f"Unsupported file format '.{ext}'.",
                        "label": None,
                        "probabilities": None,
                    }
                )
                slice_visuals.append({"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None})
                continue

            f_bytes = uploaded.read()
            total_bytes += len(f_bytes)
            if total_bytes > PATIENT_CASE_MAX_MB * 1024 * 1024:
                return jsonify({"error": f"Total patient case upload exceeds {PATIENT_CASE_MAX_MB} MB limit."}), 413

            if not f_bytes:
                slice_results.append(
                    {
                        "slice_index": idx,
                        "filename": fname,
                        "status": "error",
                        "error": "Uploaded file is empty.",
                        "label": None,
                        "probabilities": None,
                    }
                )
                slice_visuals.append({"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None})
                continue

            if len(f_bytes) > max_single_mb * 1024 * 1024:
                slice_results.append(
                    {
                        "slice_index": idx,
                        "filename": fname,
                        "status": "error",
                        "error": f"File exceeds per-slice {max_single_mb} MB limit.",
                        "label": None,
                        "probabilities": None,
                    }
                )
                slice_visuals.append({"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None})
                continue

            try:
                raw_img = decode_uploaded_mri(f_bytes, fname)
            except ValueError as exc:
                slice_results.append(
                    {
                        "slice_index": idx,
                        "filename": fname,
                        "status": "error",
                        "error": str(exc),
                        "label": None,
                        "probabilities": None,
                    }
                )
                slice_visuals.append({"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None})
                continue

            keep_vis = sum(1 for v in slice_visuals if v.get("_orig_u8") is not None) < 3
            res = model_registry.predict(
                raw_img,
                filename=fname,
                cam_method_override=cam_override,
                store_in_cache=False,
                upscale_min=DISPLAY_IMAGE_SIZE,
                return_visuals=keep_vis,
            )
            vis = res.pop("_visuals", None) or {"_orig_u8": None, "_cam_rgb": None, "_out_rgb": None}
            thumb_u8 = _make_thumbnail_u8(
                prepare_display_image(raw_img, target_size=DISPLAY_IMAGE_SIZE),
                size=THUMBNAIL_SIZE,
            )
            res["slice_index"] = idx
            res["thumbnail_image"] = encode_array_to_png_data_url(thumb_u8, upscale_min=0, compress_level=3)
            slice_results.append(res)
            slice_visuals.append(vis)

        agg = model_registry.aggregate_patient_case(
            slice_results,
            slice_visuals,
            case_title=f"Uploaded Patient Study ({len(files)} slices)",
            is_sample=False,
        )
        return jsonify(agg), 200

    # ------------------------------------------------------------------
    # Report Downloads (PDF v2 + JSON export)
    # ------------------------------------------------------------------

    @app.route("/report/<analysis_id>.json", methods=["GET"])
    def download_report_json(analysis_id: str):
        if not analysis_id or not analysis_id.isalnum():
            return jsonify({"error": "Invalid analysis report identifier."}), 400
        snapshot = model_registry.get_analysis(analysis_id)
        if snapshot is None:
            return jsonify({"error": "Analysis session not found or expired."}), 404

        export_obj = _strip_for_json_export(snapshot, disclaimer=disclaimer)
        return Response(
            json.dumps(export_obj, indent=2),
            status=200,
            mimetype="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="neuroscan_report_{analysis_id[:12]}.json"',
                "Cache-Control": "no-store",
            },
        )

    @app.route("/report/<analysis_id>", methods=["GET"])
    def download_report(analysis_id: str):
        if not analysis_id or not analysis_id.isalnum():
            return jsonify({"error": "Invalid analysis report identifier."}), 400

        snapshot = model_registry.get_analysis(analysis_id)
        if snapshot is None:
            return (
                jsonify(
                    {
                        "error": (
                            "Analysis session not found or expired. "
                            "Please analyze an MRI image first to generate a downloadable report."
                        )
                    }
                ),
                404,
            )

        try:
            pdf_bytes = build_analysis_pdf_bytes(
                analysis=snapshot,
                project_name=project_name,
                disclaimer=disclaimer,
            )
        except Exception as exc:
            return jsonify({"error": f"Could not generate PDF report: {exc}"}), 500

        safe_label = str(snapshot.get("label") or "rejected").lower().replace(" ", "_")
        out_name = f"neuroscan_mri_report_{safe_label}.pdf"
        return Response(
            pdf_bytes,
            status=200,
            mimetype="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{out_name}"',
                "Cache-Control": "no-store",
            },
        )

    return app


if __name__ == "__main__":
    cfg = load_config()
    flask_app = create_app()
    host = str(cfg["web"]["host"])
    port = int(cfg["web"]["port"])
    print(f"\nStarting NeuroScan AI web workstation at http://{host}:{port}")
    print("Educational project. Not for medical diagnosis.\n")
    flask_app.run(host=host, port=port, debug=False)
