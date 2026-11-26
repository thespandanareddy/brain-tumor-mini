"""Stage 9: Local Flask Web Application for Trustworthy Brain Tumor MRI Analysis.

Serves an offline clinical radiology dashboard and exposes:
- GET  /                              -> Frontend HTML application
- GET  /api/info                      -> Dynamic dataset, model, and evaluation metrics from results/
- GET  /api/health                    -> Model availability status
- GET  /results/<category>/<filename> -> Safely serves real PNG charts/visualizations from results/
- GET  /api/samples                   -> Lists 6 curated unseen test-patient sample MRIs (opaque IDs)
- POST /api/samples/<sample_id>/analyze -> Runs inference on a curated test sample + doctor ground-truth mask
- POST /predict                       -> MRI classification, Grad-CAM explanation, confidence check,
                                         and optional U-Net outline + agreement analysis
- GET  /report/<analysis_id>          -> Downloadable local PDF report for a completed analysis

Educational project. Not for medical diagnosis.
"""

from __future__ import annotations

import base64
from collections import OrderedDict
from datetime import datetime
import io
import json
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from data_prep import (
    configure_cpu,
    load_config,
    prepare_classifier_tensor,
    preprocess_raw_image,
    resolve_path,
)
from evaluate import load_trained_classifier
from explain import GradCAM, render_gradcam_overlay, render_heatmap_rgba
from report_generator import build_analysis_pdf_bytes
from scripts.download_data import read_mat_slice
from train_unet import (
    compute_binary_dice_iou,
    load_trained_unet,
    render_outline_overlay,
    render_outline_rgba,
)

PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "app" / "static"
MAX_CACHED_REPORTS = 20


def encode_array_to_png_data_url(arr: np.ndarray) -> str:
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
    # Upscale cleanly for crisp display in the radiology viewer while preserving 1:1 aspect ratio
    if img.width < 384:
        img = img.resize((384, 384), resample=Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_ground_truth_overlay(
    img_01: np.ndarray,
    gt_mask: np.ndarray,
    fill_alpha: float = 0.24,
) -> np.ndarray:
    """Draw a distinct amber/gold doctor-marked tumor ground-truth contour over grayscale MRI."""
    base = np.repeat(np.clip(img_01, 0.0, 1.0)[:, :, None], 3, axis=2)
    mask_bool = gt_mask > 0
    if mask_bool.any():
        fill_color = np.array([0.92, 0.64, 0.22], dtype=np.float32)
        base[mask_bool] = (1.0 - fill_alpha) * base[mask_bool] + fill_alpha * fill_color
        eroded = binary_erosion(mask_bool, iterations=1)
        dilated = binary_dilation(mask_bool, iterations=1)
        border = np.logical_xor(dilated, eroded)
        base[border] = np.array([1.0, 0.78, 0.24], dtype=np.float32)
    return np.clip(np.round(base * 255.0), 0, 255).astype(np.uint8)


def render_ground_truth_rgba(gt_mask: np.ndarray) -> np.ndarray:
    """Return RGBA layer containing only the doctor-marked tumor ground-truth fill + gold border."""
    h, w = gt_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    mask_bool = gt_mask > 0
    if mask_bool.any():
        rgba[mask_bool] = [233, 162, 59, 78]
        eroded = binary_erosion(mask_bool, iterations=1)
        dilated = binary_dilation(mask_bool, iterations=1)
        border = np.logical_xor(dilated, eroded)
        rgba[border] = [255, 204, 71, 255]
    return rgba


class SampleLibrary:
    """Loads 6 curated unseen test-patient MRI samples safely via opaque IDs.

    Never exposes arbitrary dataset paths or training/validation slices.
    """

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.samples: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._load_curated_test_samples()

    def _load_curated_test_samples(self) -> None:
        cache_path = resolve_path(self.cfg["dataset"]["processed_cache"])
        splits_path = resolve_path(self.cfg["paths"]["metrics_dir"]) / "patient_splits.json"
        if not cache_path.is_file() or not splits_path.is_file():
            return

        try:
            with open(splits_path, "r", encoding="utf-8") as f:
                splits = json.load(f)
            test_indices = [int(i) for i in splits.get("test_idx", [])]
            if not test_indices:
                return

            data = np.load(cache_path, allow_pickle=False)
            images = data["images"]
            masks = data["masks"]
            has_mask = data["has_mask"]
            labels = data["labels"]
            pids = data["pids"]
            class_names = list(self.cfg["dataset"]["class_names"])

            # Select 2 distinct unseen test patients per tumor category with well-visible tumor masks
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

                # Sort descending by tumor visibility, pick top 2 distinct patients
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

                    # Small crisp thumbnail (128x128)
                    thumb_buf = io.BytesIO()
                    Image.fromarray(img_u8, mode="L").save(thumb_buf, format="PNG")
                    thumb_b64 = base64.b64encode(thumb_buf.getvalue()).decode("ascii")

                    display_cls = {
                        "meningioma": "Meningioma",
                        "glioma": "Glioma",
                        "pituitary": "Pituitary Tumor",
                    }.get(cls_name, cls_name.capitalize())

                    self.samples[sample_id] = {
                        "sample_id": sample_id,
                        "display_title": f"{display_cls} Case #{picked}",
                        "true_label": cls_name,
                        "true_label_display": display_cls,
                        "patient_tag": f"Unseen Test Patient #{len(self.samples) + 1}",
                        "thumbnail_image": f"data:image/png;base64,{thumb_b64}",
                        "img_u8": img_u8,
                        "gt_mask": gt_mask,
                    }
                    if picked >= 2:
                        break
        except Exception as exc:
            print(f"[App] Warning: could not load curated test samples: {exc}")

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


def decode_uploaded_mri(file_bytes: bytes, filename: str) -> np.ndarray:
    """Decode an uploaded image file (PNG/JPG/BMP/TIFF) or Figshare .mat file into a 2D array."""
    ext = Path(filename).suffix.lower().lstrip(".")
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
    """Loads saved models and thresholds once at startup and runs CPU inference safely."""

    def __init__(self, cfg: dict[str, Any], load_models: bool = True) -> None:
        self.cfg = cfg
        self.device = configure_cpu(cfg)
        self.class_names: list[str] = list(cfg["dataset"]["class_names"])
        self.image_size: int = int(cfg["dataset"]["image_size"])
        self.gradcam_threshold: float = float(cfg["explainability"]["gradcam_threshold"])

        self.classifier: torch.nn.Module | None = None
        self.classifier_name: str | None = None
        self.in_channels: int = 1
        self.gradcam: GradCAM | None = None

        self.unet: torch.nn.Module | None = None
        self.unet_threshold: float = float(cfg["segmentation"]["mask_threshold"])

        self.confidence_threshold: float = 0.70
        self.confidence_threshold_source: str = "default_fallback"

        self.agreement_threshold: float | None = None
        self.recent_analyses: OrderedDict[str, dict[str, Any]] = OrderedDict()

        if load_models:
            self.load_all()

    def load_all(self) -> None:
        models_dir = resolve_path(self.cfg["paths"]["models_dir"])

        # 1. Load best classifier (with fallback to individual patient-wise checkpoints)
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
                    self.gradcam = GradCAM(self.classifier, self.classifier.get_gradcam_target_layer())
                    print(f"[App] Loaded classifier: {self.classifier_name} from {ckpt_path.name}")
                    break
                except Exception as exc:
                    print(f"[App] Warning: failed to load classifier {ckpt_path.name}: {exc}")

        if self.classifier is None:
            print("[App] Warning: no trained classifier found. Train models before using /predict.")

        # 2. Load saved confidence threshold (optional fallback)
        conf_path = models_dir / "confidence_threshold.json"
        if conf_path.exists():
            try:
                with open(conf_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.confidence_threshold = float(data["confidence_threshold"])
                self.confidence_threshold_source = "validation_selected"
                print(f"[App] Loaded confidence threshold: tau={self.confidence_threshold:.3f}")
            except Exception as exc:
                print(f"[App] Warning: could not read confidence_threshold.json: {exc}")

        # 3. Load optional U-Net model
        unet_path = models_dir / "unet_best.pt"
        if unet_path.exists():
            try:
                self.unet, unet_ckpt = load_trained_unet(unet_path, self.cfg, self.device)
                self.unet_threshold = float(unet_ckpt.get("mask_threshold", self.unet_threshold))
                print(f"[App] Loaded optional U-Net segmentation model from {unet_path.name}")
            except Exception as exc:
                print(f"[App] Warning: optional U-Net could not be loaded: {exc}")
                self.unet = None
        else:
            print("[App] Optional U-Net checkpoint not found; segmentation outputs will return null.")

        # 4. Load optional agreement threshold
        agree_path = models_dir / "agreement_threshold.json"
        if agree_path.exists() and self.unet is not None:
            try:
                with open(agree_path, "r", encoding="utf-8") as f:
                    adata = json.load(f)
                self.agreement_threshold = float(adata["disagreement_threshold_iou"])
                print(f"[App] Loaded agreement threshold: tau_iou={self.agreement_threshold:.4f}")
            except Exception as exc:
                print(f"[App] Warning: could not read agreement_threshold.json: {exc}")

    def _store_analysis(self, analysis_id: str, snapshot: dict[str, Any]) -> None:
        self.recent_analyses[analysis_id] = snapshot
        while len(self.recent_analyses) > MAX_CACHED_REPORTS:
            self.recent_analyses.popitem(last=False)

    def get_analysis(self, analysis_id: str) -> dict[str, Any] | None:
        return self.recent_analyses.get(analysis_id)

    def predict(self, raw_image: np.ndarray, filename: str = "uploaded_mri") -> dict[str, Any]:
        if self.classifier is None or self.gradcam is None:
            raise RuntimeError(
                "No trained classification model is loaded. Run 'python train_classifier.py' first."
            )

        # Exact preprocessing used during training
        img_01 = preprocess_raw_image(raw_image, image_size=self.image_size)
        clf_tensor = prepare_classifier_tensor(img_01, in_channels=self.in_channels).unsqueeze(0).to(self.device)

        heatmap_01, pred_idx, probs = self.gradcam.generate(
            clf_tensor,
            target_class=None,
            out_size=(self.image_size, self.image_size),
        )

        pred_label = self.class_names[pred_idx]
        confidence = float(probs[pred_idx])
        unsure = bool(confidence < self.confidence_threshold)

        probabilities = {
            cls_name: round(float(probs[i]), 4) for i, cls_name in enumerate(self.class_names)
        }

        orig_u8 = np.clip(np.round(img_01 * 255.0), 0, 255).astype(np.uint8)
        overlay_rgb = render_gradcam_overlay(img_01, heatmap_01, alpha=0.48, cmap_name="turbo")
        heatmap_rgba = render_heatmap_rgba(heatmap_01, cmap_name="turbo")

        original_url = encode_array_to_png_data_url(orig_u8)
        heatmap_url = encode_array_to_png_data_url(overlay_rgb)
        heatmap_rgba_url = encode_array_to_png_data_url(heatmap_rgba)

        outline_rgb: np.ndarray | None = None
        outline_url: str | None = None
        outline_rgba_url: str | None = None
        agreement_payload: dict[str, Any] | None = None

        if self.unet is not None:
            unet_in = torch.from_numpy(img_01[None, None, :, :].astype(np.float32)).to(self.device)
            with torch.no_grad():
                seg_prob = torch.sigmoid(self.unet(unet_in))[0, 0].cpu().numpy()
            pred_mask = (seg_prob >= self.unet_threshold).astype(np.uint8)

            outline_rgb = render_outline_overlay(img_01, pred_mask, fill_alpha=0.26)
            outline_rgba = render_outline_rgba(pred_mask)
            outline_url = encode_array_to_png_data_url(outline_rgb)
            outline_rgba_url = encode_array_to_png_data_url(outline_rgba)

            cam_bin = (heatmap_01 >= self.gradcam_threshold).astype(np.uint8)
            _, agree_iou = compute_binary_dice_iou(cam_bin, pred_mask)
            tau_agree = self.agreement_threshold if self.agreement_threshold is not None else 0.10
            disagree = bool(agree_iou < tau_agree)
            agreement_payload = {
                "iou": round(float(agree_iou), 4),
                "threshold": round(float(tau_agree), 4),
                "disagree": disagree,
                "status": "disagree" if disagree else "agree",
                "tumor_area_percent": round(100.0 * float(pred_mask.mean()), 2),
                "note": (
                    "Compares thresholded Grad-CAM attention against U-Net predicted tumor mask. "
                    "Agreement does not prove clinical correctness."
                ),
            }

        analysis_id = uuid.uuid4().hex
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._store_analysis(
            analysis_id,
            {
                "analysis_id": analysis_id,
                "timestamp": timestamp,
                "filename": Path(filename).name,
                "label": pred_label,
                "confidence": round(confidence, 4),
                "confidence_threshold": round(self.confidence_threshold, 3),
                "unsure": unsure,
                "probabilities": probabilities,
                "agreement": agreement_payload,
                "model_name": self.classifier_name,
                "orig_u8": orig_u8,
                "gradcam_rgb": overlay_rgb,
                "outline_rgb": outline_rgb,
            },
        )

        return {
            "analysis_id": analysis_id,
            "timestamp": timestamp,
            "filename": Path(filename).name,
            "label": pred_label,
            "confidence": round(confidence, 4),
            "confidence_threshold": round(self.confidence_threshold, 3),
            "unsure": unsure,
            "probabilities": probabilities,
            "heatmap_image": heatmap_url,
            "outline_image": outline_url,
            "agreement": agreement_payload,
            # Interactive viewer layers (preserve 1:1 aspect ratio)
            "original_image": original_url,
            "heatmap_rgba": heatmap_rgba_url,
            "outline_rgba": outline_rgba_url,
            "model_name": self.classifier_name,
        }


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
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


def create_app(
    config_path: Path | None = None,
    load_models: bool = True,
    registry: ModelRegistry | None = None,
) -> Flask:
    cfg = load_config(config_path)
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    max_mb = int(cfg["web"]["max_upload_mb"])
    app.config["MAX_CONTENT_LENGTH"] = max_mb * 1024 * 1024

    allowed_exts = set(str(e).lower() for e in cfg["web"]["allowed_extensions"])
    model_registry = registry if registry is not None else ModelRegistry(cfg, load_models=load_models)
    sample_library = SampleLibrary(cfg)
    app.config["MODEL_REGISTRY"] = model_registry
    app.config["SAMPLE_LIBRARY"] = sample_library

    disclaimer = str(
        cfg.get("project", {}).get("disclaimer", "Educational project. Not for medical diagnosis.")
    )
    project_name = str(cfg.get("project", {}).get("name", "Trustworthy Brain Tumor Analysis"))

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err: RequestEntityTooLarge):
        return (
            jsonify(
                {
                    "error": f"Uploaded file exceeds the {max_mb} MB limit. Please select a smaller MRI slice image."
                }
            ),
            413,
        )

    @app.route("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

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
                "classifier_loaded": model_registry.classifier is not None,
                "classifier_name": model_registry.classifier_name,
                "unet_loaded": model_registry.unet is not None,
                "agreement_enabled": model_registry.unet is not None,
            }
        )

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
            "unet_samples": ("visualizations", "unet_segmentation_samples.png"),
            "gradcam_meningioma": ("visualizations", "gradcam_meningioma_samples.png"),
            "gradcam_glioma": ("visualizations", "gradcam_glioma_samples.png"),
            "gradcam_pituitary": ("visualizations", "gradcam_pituitary_samples.png"),
            "agreement_samples": ("visualizations", "agreement_samples.png"),
        }
        available_charts: dict[str, str | None] = {}
        for key, (cat, fname) in chart_candidates.items():
            target = (charts_dir if cat == "charts" else vis_dir) / fname
            available_charts[key] = f"/results/{cat}/{fname}" if target.is_file() else None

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
                    "confidence_threshold": round(model_registry.confidence_threshold, 3),
                    "confidence_threshold_source": model_registry.confidence_threshold_source,
                    "agreement_threshold": model_registry.agreement_threshold,
                },
                "dataset_statistics": ds_stats,
                "patient_splits_summary": patient_splits_summary,
                "slice_splits_leakage": slice_splits.get("leakage_stats") if slice_splits else None,
                "training_histories": {
                    "custom_cnn": cnn_hist,
                    "mobilenet_v2": mnv2_hist,
                },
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
                "unet_metrics": {
                    "base_channels": unet_metrics.get("base_channels"),
                    "parameters": unet_metrics.get("parameters"),
                    "epochs_completed": unet_metrics.get("epochs_completed"),
                    "best_epoch": unet_metrics.get("best_epoch"),
                    "total_training_seconds": unet_metrics.get("total_training_seconds"),
                    "test_overall": unet_metrics.get("test_overall"),
                    "test_per_class": unet_metrics.get("test_per_class"),
                }
                if unet_metrics
                else None,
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
            return (
                jsonify(
                    {
                        "error": (
                            f"Unsupported file format '.{ext}'. "
                            f"Accepted MRI slice formats: {allowed_str}."
                        )
                    }
                ),
                400,
            )

        file_bytes = uploaded.read()
        if not file_bytes:
            return jsonify({"error": "Uploaded file is empty."}), 400
        if len(file_bytes) > max_mb * 1024 * 1024:
            return jsonify({"error": f"Uploaded file exceeds the {max_mb} MB limit."}), 413

        try:
            raw_img = decode_uploaded_mri(file_bytes, filename)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        try:
            result = model_registry.predict(raw_img, filename=filename)
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Prediction failed due to an internal error: {exc}"}), 500

        return jsonify(result), 200

    @app.route("/api/samples", methods=["GET"])
    def list_samples():
        """Return 6 curated unseen test-patient sample MRIs with thumbnails (opaque IDs)."""
        return jsonify({"samples": sample_library.list_public_samples()}), 200

    @app.route("/api/samples/<sample_id>/analyze", methods=["POST"])
    def analyze_sample(sample_id: str):
        """Run the existing analysis pipeline on a curated unseen test sample + doctor ground-truth mask."""
        sample = sample_library.get_sample(sample_id)
        if sample is None:
            return jsonify({"error": "Unknown sample identifier."}), 404

        img_01 = sample["img_u8"].astype(np.float32) / 255.0
        gt_mask = sample["gt_mask"]

        try:
            result = model_registry.predict(sample["img_u8"].astype(np.float32), filename=f"{sample_id}.png")
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 503
        except Exception as exc:
            return jsonify({"error": f"Sample analysis failed: {exc}"}), 500

        gt_rgb = render_ground_truth_overlay(img_01, gt_mask)
        gt_rgba = render_ground_truth_rgba(gt_mask)

        result["is_sample"] = True
        result["sample_id"] = sample_id
        result["sample_title"] = sample["display_title"]
        result["true_label"] = sample["true_label"]
        result["true_label_display"] = sample["true_label_display"]
        result["ground_truth_image"] = encode_array_to_png_data_url(gt_rgb)
        result["ground_truth_rgba"] = encode_array_to_png_data_url(gt_rgba)
        return jsonify(result), 200

    @app.route("/report/<analysis_id>", methods=["GET"])
    def download_report(analysis_id: str):
        """Generate and download a local PDF analysis report for a completed prediction."""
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

        safe_label = str(snapshot["label"]).lower().replace(" ", "_")
        out_name = f"brain_tumor_mri_report_{safe_label}.pdf"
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
    print(f"\nStarting Brain Tumor MRI Analysis web app at http://{host}:{port}")
    print("Educational project. Not for medical diagnosis.\n")
    flask_app.run(host=host, port=port, debug=False)
