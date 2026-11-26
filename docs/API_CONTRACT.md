# NeuroScan AI — Backend v2 API Contract

All endpoints run locally on `http://127.0.0.1:5000` (100% offline, CPU-only). Missing optional metric files return `null` with HTTP `200` (never HTTP `500`). Ground-truth masks are returned **only** for curated unseen test samples/patient cases and **never** for user uploads.

---

## 1. Read-Only Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Single-page application shell (`app/static/index.html`) |
| `GET` | `/design-system.html` | Component design system review gallery |
| `GET` | `/api/health` | Live health, offline flag, loaded models (`classifier`, `unet`, `ood_gate`, `temperature`), `explanation_method`, `config_hash` |
| `GET` | `/api/summary` | Consolidated study summary for Overview & Performance (dataset stats, splits, holdout evaluation, bootstrap 95% CIs, McNemar, leakage, calibration, segmentation, explainability, OOD gate) |
| `GET` | `/api/cv` | Official 5-fold `cvind.mat` patient-wise cross-validation metrics + boxplot URL |
| `GET` | `/api/calibration` | Calibration (`ECE`, `Brier`, `NLL`, 15 reliability bins before/after temperature scaling), uncertainty signals (`AURC`, risk-coverage curves), confidence analysis |
| `GET` | `/api/explainability` | Multi-CAM comparison (`gradcam`, `gradcam_pp`, `eigencam`, `hirescam`, `random_baseline`), deletion/insertion curves, `agreement_v2` with patient-clustered CIs, visual URLs |
| `GET` | `/api/robustness` | 6 perturbation families across severities (slice/patient/selective accuracy) + OOD gate acceptance/rejection & histogram bins |
| `GET` | `/api/failures` | Confusion matrices (counts & row-normalized), subgroup accuracies, per-patient table, and every misclassified test patient/slice with opaque `case_id` and `figure_url` |
| `GET` | `/api/failures/<case_id>/figure` | Whitelisted 4-panel failure figure PNG (`404` on unknown ID or path traversal) |
| `GET` | `/api/model-card` | Structured Model Card generated strictly from `results/metrics/` |
| `GET` | `/api/edge-benchmark` | FP32 PyTorch, dynamic int8, and ONNX Runtime latency/size/accuracy benchmarks |
| `GET` | `/api/info` | Backwards-compatible consolidated metrics endpoint |
| `GET` | `/api/samples` | 6 curated unseen test slices (2 per class, opaque IDs, thumbnails) |
| `GET` | `/api/patient-cases` | 6 curated unseen test multi-slice patient studies (2 per class, opaque IDs, slice counts) |
| `GET` | `/results/<category>/<filename>` | Whitelisted `.png` charts (`charts/`) and visualizations (`visualizations/`) |

---

## 2. Inference & Export Endpoints

| Method | Path | Request | Limits & Security |
| :--- | :--- | :--- | :--- |
| `POST` | `/predict` | `multipart/form-data`, field `image`, optional `method` (`gradcam`/`gradcam_pp`/`eigencam`/`hirescam`) | `<= 5 MB` (`413`), allowed extensions + magic-byte signature verification (`400`), quality + Mahalanobis OOD gate (`status="rejected"`, `label=null` on OOD) |
| `POST` | `/api/samples/<sample_id>/analyze` | Opaque `sample_id`, optional `?method=...` | `404` on unknown ID; includes `is_sample: true`, `true_label`, `ground_truth_image`, `ground_truth_rgba` |
| `POST` | `/api/patient-case` | `multipart/form-data`, field `files` (or `images`), **2 to 40** slice files | `<= 60 MB` total (`413`), `<= 5 MB` per file; invalid files return per-file error entries (`status: "error"`) without failing valid slices |
| `POST` | `/api/patient-cases/<case_id>/analyze` | Opaque `case_id`, optional `?method=...` | `404` on unknown ID; runs all slices of unseen test patient with per-slice ground-truth overlays |
| `GET` | `/report/<analysis_id>` | Alphanumeric `analysis_id` | Multi-page A4 PDF (`%PDF-`, >=2 pages, disclaimer on every page) from 20-item bounded LRU cache (`404` if expired) |
| `GET` | `/report/<analysis_id>.json` | Alphanumeric `analysis_id` | Clean structured JSON export (base64 stripped) with disclaimer & `config_hash` |

---

## 3. Sample Response Payloads (Trimmed)

### `POST /predict` (200 OK — Accepted Slice)
```json
{
  "analysis_id": "a1b2c3d4e5f6...",
  "timestamp": "2026-11-26 18:30:00",
  "filename": "slice_01.png",
  "status": "confident",
  "gate": {
    "accepted": true,
    "reason": null,
    "detail": "Passed quality and in-distribution checks.",
    "score": 28.412,
    "threshold": 77.234,
    "energy_score": -4.812,
    "energy_threshold": -1.304
  },
  "label": "glioma",
  "confidence": 0.9712,
  "calibrated_confidence": 0.9345,
  "confidence_threshold": 0.92,
  "unsure": false,
  "probabilities": {"meningioma": 0.0184, "glioma": 0.9712, "pituitary": 0.0104},
  "calibrated_probabilities": {"meningioma": 0.0412, "glioma": 0.9345, "pituitary": 0.0243},
  "uncertainty": {
    "max_softmax": 0.9712,
    "calibrated_max_softmax": 0.9345,
    "predictive_entropy": 0.1489,
    "max_possible_entropy": 1.0986,
    "temperature": 1.4271
  },
  "quantification": {
    "area_px": 248,
    "slice_pixels": 16384,
    "area_percent": 1.51,
    "area_mm2_approx": 952.7,
    "equivalent_diameter_mm_approx": 34.8,
    "pixel_spacing_mm_approx": 1.96,
    "is_approximate": true,
    "spacing_source": "data/raw/README 2024.txt (512x512 in-plane resolution, 0.49x0.49 mm^2)",
    "centroid_px": {"x": 74.2, "y": 51.8},
    "bbox_px": {"x_min": 64, "y_min": 42, "x_max": 85, "y_max": 63, "width": 22, "height": 22},
    "coarse_location": "upper-right"
  },
  "agreement": {
    "iou": 0.1421,
    "threshold": 0.002,
    "energy_in_mask": 0.1842,
    "energy_in_mask_pct": 18.42,
    "energy_threshold": 0.0218,
    "disagree": false,
    "status": "agree",
    "tumor_area_percent": 1.51
  },
  "explanation_method": "hirescam",
  "available_explanation_methods": ["eigencam", "gradcam", "gradcam_pp", "hirescam"],
  "original_image": "data:image/png;base64,...",
  "heatmap_image": "data:image/png;base64,...",
  "heatmap_rgba": "data:image/png;base64,...",
  "outline_image": "data:image/png;base64,...",
  "outline_rgba": "data:image/png;base64,...",
  "model_name": "custom_cnn",
  "model_versions": {
    "classifier": "custom_cnn",
    "segmentation": "encoder_unet",
    "explanation_method": "hirescam",
    "temperature": 1.4271,
    "config_hash": "a6d03384...",
    "git_commit": "8cffe5c"
  },
  "config_hash": "a6d03384...",
  "inference_ms": 42.6
}
```

### `POST /api/patient-case` (200 OK — Multi-Slice Batch)
```json
{
  "analysis_id": "f9e8d7c6b5a4...",
  "is_patient_case": true,
  "is_sample": false,
  "case_title": "Uploaded Patient Study (3 slices)",
  "timestamp": "2026-11-26 18:31:00",
  "status": "confident",
  "label": "glioma",
  "confidence": 0.9482,
  "calibrated_confidence": 0.9011,
  "confidence_threshold": 0.92,
  "unsure": false,
  "probabilities": {"meningioma": 0.0310, "glioma": 0.9482, "pituitary": 0.0208},
  "calibrated_probabilities": {"meningioma": 0.0621, "glioma": 0.9011, "pituitary": 0.0368},
  "total_slices": 3,
  "accepted_count": 2,
  "rejected_count": 0,
  "error_count": 1,
  "slice_vote_counts": {"meningioma": 0, "glioma": 2, "pituitary": 0},
  "slices": [
    {"slice_index": 1, "filename": "s1.png", "status": "confident", "label": "glioma", "...": "..."},
    {"slice_index": 2, "filename": "bad.png", "status": "error", "error": "File extension is .png but magic bytes do not match PNG signature."},
    {"slice_index": 3, "filename": "s2.png", "status": "confident", "label": "glioma", "...": "..."}
  ],
  "model_versions": {"classifier": "custom_cnn", "segmentation": "encoder_unet", "explanation_method": "hirescam"},
  "config_hash": "a6d03384..."
}
```
