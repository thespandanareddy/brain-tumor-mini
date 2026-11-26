# NeuroScan AI — Phase 0 Project Audit

**Audit date:** 2026-11-26  
**Baseline commit:** `e9f8d1a` (`baseline` on `main`)  
**Active branch:** `upgrade`  
**Archived legacy UI:** `archive/app_static_v1/` (`index.html`, `style.css`, `script.js`)  
**Baseline pytest result:** **12 passed in 21.04s** (`tests/test_split.py`, 0 warnings/failures)  
**Runtime environment:** Windows CPU-only, Python `3.11.16`, PyTorch `2.15.0+cpu`, torchvision `0.29.2+cpu`, NumPy `2.4.6`, SciPy `1.17.1`, scikit-learn `1.9.0`, h5py `3.16.0`, matplotlib `3.11.2`, Pillow `13.0.0`, PyYAML `6.0.4`, Flask `3.1.3`, pytest `9.2.0`.

---

## 1. Repository Module Map

| File | Responsibility | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `config.yaml` | Central configuration (dataset, splits, augmentation, CPU threads, training hyperparams, explainability, confidence, segmentation, agreement, web, paths). | Edited by hand | Read by all scripts |
| `scripts/download_data.py` | Downloads Figshare article `1512427` (Jun Cheng), extracts `.mat` slices, audits HDF5 v7.3 structs (`cjdata`), saves dataset stats & sample figures. | Figshare API or `data/raw/*.zip`, `config.yaml` | `data/extracted/mat/*.mat`, `data/processed/metadata.json`, `results/metrics/dataset_statistics.json`, `results/metrics/dataset_report.txt`, `results/charts/class_distribution.png`, `results/visualizations/sample_mri_images.png`, `results/visualizations/sample_inputs/*.png` |
| `data_prep.py` | Min-max `[0,1]` normalization, `128x128` resizing (bilinear MRI / nearest mask), NPZ caching, synchronized training augmentation, `GroupShuffleSplit` patient-wise splits + zero-overlap guard (`verify_patient_split`), random slice-wise leakage demo split, PyTorch `Dataset` classes. | `data/extracted/mat/*.mat`, `config.yaml` | `data/processed/dataset_128.npz`, `results/metrics/patient_splits.json`, `results/metrics/slice_splits.json` |
| `models.py` | Neural network definitions: `CustomCNN` (360,051 params), `MobileNetV2Classifier` (2,388,227 / 1,845,699 trainable), `LightUNet` (271,693 params at `base_channels=12`), `DiceBCELoss`, `create_classifier`, `count_parameters`. | `config.yaml` | PyTorch `nn.Module` instances |
| `train_classifier.py` | Trains `custom_cnn` and `mobilenet_v2` on `patient` and `random_slice` splits with balanced class weights, Adam, `ReduceLROnPlateau`, early stopping, `--resume`, and isolated `--quick` mode; exports best patient-wise classifier by val macro-F1. | `dataset_128.npz`, `patient_splits.json`, `slice_splits.json`, `config.yaml` | `results/models/{model}_{split}_{best,last}.pt`, `results/models/best_classifier.pt`, `best_classifier_meta.json`, `results/metrics/*_history.json`, `results/charts/*_curves.png`, `results/logs/*_train.log` (or under `results/quick_test/`) |
| `evaluate.py` | Evaluates trained classifiers on unseen test patients (slice-level and mean-softmax patient-level) and on the leaked random-slice split; flags >99% accuracy sanity alerts. | `dataset_128.npz`, split JSONs, classifier `.pt` files | `results/metrics/evaluation_summary.json`, `results/metrics/leakage_comparison.json`, `results/metrics/model_comparison.csv`, 6 confusion matrix PNGs, `model_comparison.png`, `leakage_comparison.png` |
| `explain.py` | Pure-PyTorch `GradCAM` hooked to `get_gradcam_target_layer()`; computes thresholded (`>=0.5`) IoU and % intensity inside ground-truth tumor mask on 480 test slices. | `dataset_128.npz`, `patient_splits.json`, `best_classifier.pt` | `results/metrics/gradcam_metrics.json`, `results/charts/gradcam_overlap_by_class.png`, `results/visualizations/gradcam_{meningioma,glioma,pituitary}_samples.png` |
| `confidence.py` | Sweeps max-softmax threshold (`0.40..0.98`, step `0.02`) on **validation only** (`coverage >= 70%`) and evaluates selective accuracy on unseen test slices and test patients. | `dataset_128.npz`, `patient_splits.json`, `best_classifier.pt` | `results/models/confidence_threshold.json`, `results/metrics/confidence_analysis.json`, `results/metrics/accuracy_vs_coverage.csv`, `results/charts/accuracy_vs_coverage.png` |
| `train_unet.py` | Trains `LightUNet` (`base_channels=12`) on the identical patient-wise split using `DiceBCELoss`; evaluates Dice/IoU overall and per tumor class; supports `--quick` and `--resume`. | `dataset_128.npz`, `patient_splits.json`, `config.yaml` | `results/models/unet_{best,last}.pt`, `results/metrics/unet_metrics.json`, `results/charts/unet_curves.png`, `results/visualizations/unet_segmentation_samples.png`, `results/logs/unet_train.log` |
| `agreement.py` | Measures IoU between binarized Grad-CAM and binarized U-Net masks; chooses disagreement threshold on **validation only** (Youden's J); evaluates error rates on test. | `dataset_128.npz`, `patient_splits.json`, `best_classifier.pt`, `unet_best.pt` | `results/models/agreement_threshold.json`, `results/metrics/agreement_analysis.json`, `results/visualizations/agreement_samples.png` |
| `report_generator.py` | Builds a single-page A4 PDF report locally using `Matplotlib PdfPages` with Overall Verdict banner, class probabilities, 3 MRI panels, agreement summary, and disclaimer. | In-memory prediction snapshot dict | PDF bytes (`%PDF-...`) |
| `app.py` | Local offline Flask app loading `ModelRegistry` and `SampleLibrary` (6 curated test samples); serves static UI, metrics API, inference, curated sample analysis, charts, and PDF downloads. | `config.yaml`, `results/models/*`, `results/metrics/*`, `dataset_128.npz`, `app/static/*` | HTTP JSON, PNG, HTML/CSS/JS, PDF responses |
| `app/static/{index.html,style.css,script.js}` | Legacy v1 web dashboard (archived to `archive/app_static_v1/`). | `/api/info`, `/api/health`, `/api/samples`, `/predict`, `/report/*` | Interactive browser UI |
| `tests/test_split.py` | 12 pytest tests covering patient-wise split integrity, leakage detection, `.mat` reading, preprocessing/augmentation, model shapes + Grad-CAM, Flask API validation, PDF export, and curated sample separation. | Repo modules + `config.yaml` | Test pass/fail report |
| `.vscode/launch.json` | 11 VS Code debug launch configurations for all stages and `app.py`. | — | IDE debug targets |

---

## 2. Complete Inventory of `results/` Files & Producers

### `results/metrics/`
- `dataset_statistics.json`, `dataset_report.txt` ← `scripts/download_data.py`
- `patient_splits.json`, `slice_splits.json` ← `data_prep.py`
- `custom_cnn_patient_history.json`, `custom_cnn_random_slice_history.json`, `mobilenet_v2_patient_history.json`, `mobilenet_v2_random_slice_history.json` ← `train_classifier.py`
- `evaluation_summary.json`, `leakage_comparison.json`, `model_comparison.csv` ← `evaluate.py`
- `gradcam_metrics.json` ← `explain.py`
- `gradcam_diagnostic.json` ← Prior one-off Grad-CAM/HiResCAM diagnostic audit (no standalone tracked script in repo)
- `confidence_analysis.json`, `accuracy_vs_coverage.csv` ← `confidence.py`
- `unet_metrics.json` ← `train_unet.py`
- `agreement_analysis.json` ← `agreement.py`

### `results/models/`
- `best_classifier.pt`, `best_classifier_meta.json`, `{custom_cnn,mobilenet_v2}_{patient,random_slice}_{best,last}.pt` ← `train_classifier.py`
- `confidence_threshold.json` ← `confidence.py`
- `unet_best.pt`, `unet_last.pt` ← `train_unet.py`
- `agreement_threshold.json` ← `agreement.py`

### `results/charts/` (16 PNGs)
- `class_distribution.png` ← `scripts/download_data.py`
- `{custom_cnn,mobilenet_v2}_{patient,random_slice}_curves.png` (4 PNGs) ← `train_classifier.py`
- `confusion_matrix_{custom_cnn,mobilenet_v2}_{patient_slice,patient_level,random_slice}.png` (6 PNGs), `model_comparison.png`, `leakage_comparison.png` ← `evaluate.py`
- `gradcam_overlap_by_class.png` ← `explain.py`
- `accuracy_vs_coverage.png` ← `confidence.py`
- `unet_curves.png` ← `train_unet.py`

### `results/visualizations/` (9 PNGs)
- `sample_mri_images.png`, `sample_inputs/sample_{meningioma_1,glioma_209,pituitary_59}.png` ← `scripts/download_data.py`
- `gradcam_{meningioma,glioma,pituitary}_samples.png` ← `explain.py`
- `unet_segmentation_samples.png` ← `train_unet.py`
- `agreement_samples.png` ← `agreement.py`

### `results/logs/` (5 logs)
- `{custom_cnn,mobilenet_v2}_{patient,random_slice}_train.log` ← `train_classifier.py`
- `unet_train.log` ← `train_unet.py`

---

## 3. `config.yaml` Key Tree

- `project`: `name`, `disclaimer`, `random_seed`
- `dataset`: `name`, `url`, `figshare_article_id`, `raw_dir`, `extracted_dir`, `processed_cache`, `metadata_file`, `image_size`, `label_map` (`1/2/3`), `class_names`
- `splitting`: `train_ratio`, `val_ratio`, `test_ratio`, `random_seed`
- `augmentation`: `enabled`, `max_rotation_deg`, `horizontal_flip_prob`, `brightness_range`
- `cpu`: `device`, `num_threads`, `num_workers`
- `training`: `batch_size`, `custom_cnn.{epochs,learning_rate,weight_decay,early_stopping_patience,in_channels,dropout}`, `mobilenet_v2.{epochs,learning_rate,weight_decay,early_stopping_patience,in_channels,freeze_until_block,dropout}`, `quick_mode.{max_patients,epochs,batch_size}`
- `explainability`: `gradcam_threshold`, `samples_per_class`
- `confidence`: `min_coverage`, `threshold_grid_step`
- `segmentation`: `enabled`, `epochs`, `quick_epochs`, `batch_size`, `learning_rate`, `base_channels`, `early_stopping_patience`, `mask_threshold`, `samples_to_save`
- `agreement`: `gradcam_threshold`, `unet_threshold`, `samples_to_save`
- `web`: `host`, `port`, `max_upload_mb`, `allowed_extensions`
- `paths`: `results_dir`, `metrics_dir`, `charts_dir`, `visualizations_dir`, `models_dir`, `logs_dir`, `quick_results_dir`

---

## 4. Flask Routes (`app.py`)

| Route | Method | Request | Response (200 OK) | Error Codes |
| :--- | :---: | :--- | :--- | :--- |
| `/` | GET | — | Static `app/static/index.html` | 404 if missing |
| `/results/<category>/<path:filename>` | GET | Whitelisted `category in {charts, visualizations}`, `.png` only | PNG binary (`image/png`) | 404 on invalid category, non-PNG, traversal, or missing file |
| `/api/health` | GET | — | `{status, classifier_loaded, classifier_name, unet_loaded, agreement_enabled}` | — |
| `/api/info` | GET | — | Aggregated JSON from `results/metrics/*.json`, active model status, and `available_charts` URL map (missing files → `null`) | — |
| `/api/samples` | GET | — | `{samples: [{sample_id, display_title, true_label, true_label_display, patient_tag, thumbnail_image}]}` (6 curated unseen test slices, opaque IDs) | — |
| `/api/samples/<sample_id>/analyze` | POST | Opaque `sample_id` | Full `/predict` JSON + `is_sample`, `sample_id`, `sample_title`, `true_label`, `true_label_display`, `ground_truth_image`, `ground_truth_rgba` | 404 unknown ID, 503 no model, 500 internal error |
| `/predict` | POST | `multipart/form-data` with field `image` (<=5 MB, `png/jpg/jpeg/bmp/tif/tiff/mat`) | `{analysis_id, timestamp, filename, label, confidence, confidence_threshold, unsure, probabilities, heatmap_image, outline_image, agreement, original_image, heatmap_rgba, outline_rgba, model_name}` | 400 missing/unsupported/empty/corrupt/small image, 413 >5 MB, 503 no model, 500 internal error |
| `/report/<analysis_id>` | GET | Alphanumeric `analysis_id` in bounded 20-item LRU cache | A4 PDF binary (`application/pdf`, `Cache-Control: no-store`) | 400 invalid ID, 404 expired/unknown, 500 render error |

---

## 5. Verification Against Context Brief Metrics

| Metric | Context Brief | Actual (`results/metrics/`) | Status |
| :--- | :---: | :---: | :---: |
| Total slices / unique patients | `3064` / `233` | `3064` / `233` | **MATCH** |
| Mean tumor area % | `1.69%` | `1.69%` | **MATCH** |
| Patient split `seed_used` | `77` | `77` | **MATCH** |
| Train / Val / Test (pts / slices) | `163/2133`, `35/451`, `35/480` | `163/2133`, `35/451`, `35/480` | **MATCH** |
| CustomCNN / MobileNetV2 val macro-F1 | `0.8701` / `0.8549` | `0.8701` / `0.8549` | **MATCH** |
| Selected best classifier | `custom_cnn` | `custom_cnn` | **MATCH** |
| CustomCNN test slice acc / patient acc / pat macro-F1 | `90.62%` / `94.29%` / `94.66%` | `90.62%` / `94.29%` / `94.66%` | **MATCH** |
| MobileNetV2 test slice acc / patient acc | `90.21%` / `94.29%` | `90.21%` / `94.29%` | **MATCH** |
| Leaky random-slice MobileNetV2 acc / overlap % | `93.48%` / `97.83%` | `93.48%` / `97.83%` | **MATCH** |
| Confidence `tau` | `0.92` | `0.92` | **MATCH** |
| Test confident acc / coverage / accepted / unsure | `96.29%` / `72.92%` / `350` / `130` | `96.29%` / `72.92%` / `350` / `130` | **MATCH** |
| CustomCNN / MobileNetV2 Grad-CAM IoU | `0.0153` / `0.0757` | `0.0153` / `0.0757` | **MATCH** |
| LightUNet params / test Dice / test IoU | `271,693` / `0.5828` / `0.4814` | `271,693` / `0.5828` / `0.4814` | **MATCH** |
| LightUNet per-class Dice (men / pit / gli) | `0.8004` / `0.6759` / `0.3800` | `0.8004` / `0.6759` / `0.3800` | **MATCH** |
| Agreement `tau_iou` | `0.0020` | `0.0020` | **MATCH** |
| Agreeing share / acc | `28.96%` / `97.12%` | `28.96%` / `97.12%` | **MATCH** |
| Disagreeing share / acc | `71.04%` / `87.98%` | `71.04%` / `87.98%` | **MATCH** |
| Installed Flask version (minor env diff) | `3.1.1` | `3.1.3` | **NOTE (patch diff)** |

**All 34 baseline metrics match exactly (0 metric mismatches).**

---

## 6. `data/raw/cvind.mat` Inspection

- **Exists:** Yes (`5,736` bytes), MATLAB v7.3 HDF5 format.
- **Structure:** Single dataset key `cvind`, shape `(1, 3064)`, dtype `float64`, values in `{1.0, 2.0, 3.0, 4.0, 5.0}`.
- **Index alignment:** Indices map 1-to-1 to slices `1.mat .. 3064.mat`, which matches `data/processed/dataset_128.npz["files"]` in exact sorted order (`True`).
- **Per-fold breakdown & patient-disjointness check:**
  - Fold 1: `542` slices, `45` patients (`112` meningioma, `245` glioma, `185` pituitary)
  - Fold 2: `679` slices, `46` patients (`167` meningioma, `338` glioma, `174` pituitary)
  - Fold 3: `572` slices, `48` patients (`139` meningioma, `231` glioma, `202` pituitary)
  - Fold 4: `628` slices, `47` patients (`124` meningioma, `325` glioma, `179` pituitary)
  - Fold 5: `643` slices, `47` patients (`166` meningioma, `287` glioma, `190` pituitary)
- **Pairwise patient overlap across all 10 fold pairs:** **ZERO (100% patient-disjoint)**; sum of unique patients across folds = `233` = total dataset unique patients. Official `cvind.mat` folds are verified safe for Phase 2 5-fold cross-validation.

---

## 7. Bugs, Code Smells, and Risks Noted (Not Fixed in Phase 0)

1. **No provenance metadata in metrics JSONs:** Existing scripts write raw dicts without `config_hash`, `seed`, `timestamp_utc`, `git_commit`, or `script` (addressed in Phase 1).
2. **No `requirements.lock` and incomplete deterministic flags:** `data_prep.set_seed` does not configure CPU deterministic flags; `Dataset` uses an internal RNG without explicit worker/epoch determinism helpers (addressed in Phase 1).
3. **Upload validation relies on extension + decoder exceptions, not magic-byte sniffing:** `app.py` checks file extension before decoding rather than inspecting PNG/JPEG/BMP/TIFF/HDF5 signatures upfront (addressed in Phase 14).
4. **Global `MAX_CONTENT_LENGTH = 5 MB` in `app.py`:** Sufficient for single-slice `/predict`, but will reject multi-slice `/api/patient-case` batches unless raised to 60 MB with explicit per-file 5 MB checks (addressed in Phase 8).
5. **Rainbow-like colormaps (`jet` in `explain.py`, `turbo` in `app.py`):** Perceptual sequential colormap (e.g., `inferno` or `magma`) is preferred for clinical readability (addressed in Phases 4 & 9–11).
6. **Near-zero agreement threshold (`tau_iou = 0.0020`):** Driven by `CustomCNN`'s `AdaptiveAvgPool2d(4x4) + Flatten` breaking GAP Grad-CAM; energy-in-mask agreement and stronger CAM methods are needed (addressed in Phase 4).
7. **Upstream `MR*` study-ID suffix caveat in Figshare metadata:** While exact `cjdata.PID` strings have **0%** overlap across train/val/test, inspection of `patient_splits.json` shows some study IDs share a numeric root with letter suffixes (e.g., `MR024780B` in train, `MR024780D` in val, `MR024780E`/`MR024780G` in test). We preserve the verified `cjdata.PID` split per project baseline and document this upstream dataset quirk honestly.
8. **Unused import & minor doc drift:** `explain.py` imports unused `matplotlib.cm as cm`; `README.md` line 129 mentions "9 automated pytest tests" while `tests/test_split.py` actually has 12 tests; `gradcam_diagnostic.json` has no tracked generator script.
9. **In-memory report cache:** `ModelRegistry.recent_analyses` is process-local (fine for single-process offline Flask; would not share across multiple WSGI workers).
10. **Windows Smart App Control & venv DLL inheritance:** Freshly pip-installed compiled binaries (`torch`, `scikit-learn`) inside `venv/` can trigger `[WinError 4551]`. Setting `include-system-site-packages = true` in `venv/pyvenv.cfg` and inheriting the trusted `torch 2.15.0+cpu` and `scikit-learn 1.9.0` from `C:\Users\Admin\anaconda3\envs\mlproject` resolves this cleanly. Any new binary wheel (e.g., `onnxruntime` in Phase 7) must be verified for DLL loading.
11. **Legacy UI violates new design rules:** `app/static/` v1 uses a sidebar, KPI card rows, drop shadows, rounded cards, and repeated disclaimers — safely archived in `archive/app_static_v1/` for full rebuild in Phases 9–13.
