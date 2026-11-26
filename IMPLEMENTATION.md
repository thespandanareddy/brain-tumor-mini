# Implementation Document

## Trustworthy Brain Tumor Analysis: Patient-Level Evaluation, Explainable AI, Confidence Assessment, and Tumor Segmentation Using MRI

---

## 1. Executive Summary

This document details the end-to-end engineering design, algorithms, software architecture, model training pipeline, verification tests, and local web deployment of the **Trustworthy Brain Tumor Analysis** system. The project analyzes T1-weighted contrast-enhanced (T1-CE) 2D brain MRI slices from the **Figshare Brain Tumor Dataset (Jun Cheng)** to perform:

1. **Three-class brain tumor classification** (Meningioma, Glioma, Pituitary Tumor) using a custom CPU-friendly CNN and MobileNetV2 transfer learning.
2. **Leakage-free patient-level evaluation** via `GroupShuffleSplit` with automated zero-patient-overlap checks and a controlled random slice-wise leakage comparison.
3. **Explainable AI (Grad-CAM)** with quantitative ground-truth mask overlap auditing and an architectural diagnostic comparing Flatten+FC vs. Global Average Pooling heads.
4. **Selective confidence assessment** using validation-only softmax threshold optimization to flag low-confidence scans as `Unsure`.
5. **Pixel-level tumor segmentation** via a lightweight CPU-trained U-Net (`LightUNet`) and spatial agreement analysis comparing Grad-CAM attention against U-Net predicted outlines.
6. **Offline clinical radiology web application** built with Flask, plain HTML5, CSS3, and vanilla JavaScript, including synchronized zoom/pan MRI viewing, curated unseen test-patient samples with ground-truth comparison, a dynamic Model Performance Dashboard, and downloadable local PDF analysis reports.

All training, evaluation, explainability, segmentation, and web inference execute locally on a **CPU-only Windows laptop** using free, open-source Python libraries.

---

## 2. System Architecture

### 2.1 High-Level Pipeline Diagram

```mermaid
flowchart TD
    A["Figshare Dataset API (3,064 .mat HDF5 Slices, 233 Patients)"] --> B["Stage 1: scripts/download_data.py (Download, Extract & Verify)"]
    B --> C["Stage 2: data_prep.py (Min-Max Norm, 128x128 Cache, Sync Augmentation)"]
    C --> D["Stage 3: GroupShuffleSplit (163 Train / 35 Val / 35 Test Patients)"]
    D --> E["Stage 4: train_classifier.py (Custom CNN & MobileNetV2)"]
    E --> F["Stage 4: evaluate.py (Slice-Level, Patient-Level & Leakage Audit)"]
    E --> G["Stage 5: explain.py (Grad-CAM Heatmaps & Mask Overlap Audit)"]
    E --> H["Stage 6: confidence.py (Validation Threshold Selection tau=0.92)"]
    D --> I["Stage 7: train_unet.py (LightUNet Segmentation, Dice+BCE)"]
    G --> J["Stage 8: agreement.py (Grad-CAM vs U-Net IoU Agreement)"]
    I --> J
    F --> K["Stage 9: app.py + app/static/* (Offline Flask Radiology Workstation)"]
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L["report_generator.py (Local PDF Analysis Report)"]
```

### 2.2 Technology Stack

| Layer | Technology / Library | Role |
| :--- | :--- | :--- |
| Runtime & OS | Python 3.11.16 (Windows, CPU-only, 4 threads) | Local reproducible execution inside `venv` |
| Deep Learning | PyTorch `2.15.0+cpu`, Torchvision `0.29.2+cpu` | Model definitions, CPU training, transfer learning, Grad-CAM |
| Scientific & Medical I/O | `h5py`, `scipy`, `numpy`, `scikit-learn` | MATLAB v7.3 HDF5 loading, morphology, `GroupShuffleSplit`, metrics |
| Visualization & Reports | `Pillow`, `matplotlib` (`PdfPages`) | Image resizing, colormaps, charts, local A4 PDF report generation |
| Web Backend | `Flask 3.1.3` | Local REST API, static hosting, chart serving, file validation |
| Web Frontend | Plain HTML5, CSS3, Vanilla JavaScript | Offline clinical dashboard, synchronized zoom/pan viewer, print CSS |
| Configuration & QA | `PyYAML`, `tqdm`, `requests`, `pytest` | Centralized config (`config.yaml`), downloads, 12 automated tests |

---

## 3. Repository Structure & Module Breakdown

```text
brain-tumor-mini/
├── config.yaml                  # Centralized hyperparameters, paths, CPU & web settings
├── requirements.txt             # Open-source Python dependencies
├── scripts/
│   └── download_data.py         # Stage 1: Figshare API download, zip extraction, HDF5 audit
├── data_prep.py                 # Stages 2–3: Preprocessing, cache, augmentation, patient splitting
├── models.py                    # CustomCNN, MobileNetV2Classifier, LightUNet, DiceBCELoss
├── train_classifier.py          # Stage 4: Classifier training (--model, --split, --quick, --resume)
├── evaluate.py                  # Stage 4: Slice-level, patient-level, confusion matrices, leakage demo
├── explain.py                   # Stage 5: Pure-PyTorch Grad-CAM & GT mask overlap metrics
├── confidence.py                # Stage 6: Validation threshold sweep & accuracy-vs-coverage analysis
├── train_unet.py                # Stage 7: Lightweight U-Net training & segmentation evaluation
├── agreement.py                 # Stage 8: Grad-CAM vs U-Net IoU & error-rate correlation
├── report_generator.py          # Local Matplotlib PdfPages single-page A4 PDF report builder
├── app.py                       # Stage 9: Flask backend (/predict, /api/info, /api/samples, /report)
├── app/static/
│   ├── index.html               # 4-view clinical dashboard (Overview, Workstation, Performance, Info)
│   ├── style.css                # Clinical design system + responsive drawer + @media print CSS
│   └── script.js                # Safe vanilla JS (textContent only, synchronized zoom/pan)
├── tests/
│   └── test_split.py            # 12 pytest tests covering split integrity, data, models & Flask API
├── results/
│   ├── metrics/                 # Verified JSON & CSV experiment metrics and split indices
│   ├── charts/                  # Training curves, confusion matrices, distributions, coverage plots
│   ├── visualizations/          # Sample MRIs, Grad-CAM, U-Net overlays, agreement grids
│   ├── models/                  # Trained .pt checkpoints and saved validation thresholds
│   ├── logs/                    # Epoch-by-epoch training logs
│   └── quick_test/              # Isolated quick-mode test outputs
└── .vscode/
    └── launch.json              # VS Code debug/launch configurations for all pipeline scripts
```

---

## 4. Stage-by-Stage Technical Implementation

### 4.1 Stage 1 — Dataset Acquisition & Verification (`scripts/download_data.py`)

- **Source Verification**: Queries `https://api.figshare.com/v2/articles/1512427` (Jun Cheng Brain Tumor Dataset, v8), downloads the four archives (`brainTumorDataPublic_1-766.zip` through `2299-3064.zip`), `cvind.mat`, and `README 2024.txt` into `data/raw/` with byte-size verification and automatic resume/skip.
- **Graceful Download Fallback**: On network or integrity failure, exits cleanly with manual download instructions and never generates synthetic data.
- **HDF5 `.mat` Parsing (`read_mat_slice`)**: Uses `h5py` (with `scipy.io.loadmat` fallback for legacy MAT formats). Verified `cjdata` struct fields:
  - `cjdata.PID`: Decoded from MATLAB `uint16` character arrays into clean patient ID strings.
  - `cjdata.label`: Verified mapping `1 -> meningioma (idx 0)`, `2 -> glioma (idx 1)`, `3 -> pituitary (idx 2)`.
  - `cjdata.image` & `cjdata.tumorMask`: Both transposed (`.T`) identically to reverse HDF5 column-major ordering and maintain exact spatial alignment.
- **Verified Dataset Audit (`results/metrics/dataset_statistics.json`)**:
  - **3,064 valid slices**, **0 corrupted files**, **233 unique patients**, **0 multi-label patients**.
  - Dimensions observed: `512 × 512` (3,049 slices) and `256 × 256` (15 slices).
  - Class distribution: Meningioma `708` slices (`23.11%`, `82` patients), Glioma `1,426` slices (`46.54%`, `89` patients), Pituitary `930` slices (`30.35%`, `62` patients).
  - Segmentation masks: `3,064 / 3,064` (`100%`) valid non-empty binary masks; mean tumor area = `1.69%` of slice pixels.

---

### 4.2 Stage 2 — Data Preprocessing & Synchronized Augmentation (`data_prep.py`)

1. **Per-Slice Min-Max Normalization (`normalize_image`)**:
   $$I_{\text{norm}} = \frac{I - \min(I)}{\max(I) - \min(I)} \in [0, 1]$$
   Guarded against zero-variance slices ($\max - \min < 10^{-8}$).
2. **Spatial Resizing & Cache (`build_or_load_dataset`)**:
   - MRI slices resized to `128 × 128` via bilinear interpolation; binary masks resized via nearest-neighbor interpolation to preserve strict `{0, 1}` pixel labels.
   - Cached in `data/processed/dataset_128.npz` (`uint8` scaled images + masks + labels + `pids`) so CPU epochs avoid repeated HDF5 decompression overhead.
3. **Model-Specific Tensor Preparation (`prepare_classifier_tensor`)**:
   - `in_channels=1` (Custom CNN, U-Net): `(1, 128, 128)` float32 in `[0, 1]`.
   - `in_channels=3` (MobileNetV2): Grayscale repeated to 3 channels and normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
   - This exact function is shared between training, evaluation, Grad-CAM, and Flask `/predict` inference.
4. **Synchronized Training-Only Augmentation (`augment_pair`)**:
   - Horizontal flip ($p = 0.5$) and random rotation ($\pm 10^\circ$, bilinear for MRI, nearest-neighbor for mask) applied **identically** to image–mask pairs.
   - Mild brightness scaling ($\pm 10\%$, clipped to `[0, 1]`) applied to the MRI image only.
   - Strictly disabled (`is_train=False`) for validation and test datasets.

---

### 4.3 Stage 3 — Patient-Wise Splitting & Leakage Verification (`data_prep.py`)

- **Patient-Wise Splitting (`create_patient_wise_splits`)**: Applies `GroupShuffleSplit` grouped by `PID` twice (`70% / 15% / 15%`), deterministically selecting a balanced seed (`seed_used=77`) so all three classes are proportionally represented in every split:
  - **Train**: `163` patients (`2,133` slices — 482 Meningioma, 1,030 Glioma, 621 Pituitary).
  - **Validation**: `35` patients (`451` slices — 105 Meningioma, 194 Glioma, 152 Pituitary).
  - **Test (Unseen)**: `35` patients (`480` slices — 121 Meningioma, 202 Glioma, 157 Pituitary).
- **Automated Zero-Overlap Guard (`verify_patient_split`)**: Verifies pairwise empty intersections across train, validation, and test `PID` sets and slice indices; raises `ValueError` and halts training on any overlap. Prints `SPLIT CHECK PASSED: no patient appears in more than one split.`
- **Random Slice-Wise Split (`create_random_slice_splits`)**: Built strictly via `StratifiedShuffleSplit` on slices to demonstrate data leakage. Measured **180 / 184 test patients (97.83%)** overlapping with the training set.

---

### 4.4 Stage 4 — Model Architectures, Training & Evaluation (`models.py`, `train_classifier.py`, `evaluate.py`)

#### Model Architectures

| Model | Input Shape | Architecture Summary | Parameters | Loss & Optimizer |
| :--- | :---: | :--- | :---: | :--- |
| **CustomCNN** | `(1, 128, 128)` | 4× `[Conv3×3 → BN → ReLU → MaxPool2]` (`16→32→64→128`) → `AdaptiveAvgPool2d(4×4)` → `Dropout(0.4)` → `FC(128)` → `ReLU` → `Dropout(0.3)` → `FC(3)` | `360,051` (all trainable) | Weighted Cross-Entropy, Adam (`lr=1e-3`, `wd=1e-4`), `ReduceLROnPlateau` |
| **MobileNetV2Classifier** | `(3, 128, 128)` | Pretrained ImageNet `mobilenet_v2`, blocks `0–13` frozen, blocks `14–18` fine-tuned → `Dropout(0.3)` → `FC(128)` → `ReLU` → `Dropout(0.15)` → `FC(3)` | `2,388,227` total (`1,845,699` trainable) | Weighted Cross-Entropy, Adam (`lr=5e-4`, `wd=1e-4`), `ReduceLROnPlateau` |
| **LightUNet** | `(1, 128, 128)` | 3-stage encoder (`12→24→48`), bottleneck (`96`), 3-stage `ConvTranspose2d` decoder with skip connections, `1×1` output logit conv | `271,693` (all trainable) | `0.5 × BCEWithLogitsLoss + 0.5 × Soft Dice Loss`, Adam (`lr=1e-3`) |

#### Class Imbalance & CPU Optimizations (`config.yaml`)
- Inverse-frequency balanced class weights computed from training slices: `[1.475, 0.690, 1.145]` for `[meningioma, glioma, pituitary]`.
- `torch.set_num_threads(4)`, `batch_size=16`, `num_workers=0`, per-epoch checkpointing (`*_last.pt`) supporting `--resume`, early stopping, and an isolated `--quick` verification mode writing strictly under `results/quick_test/`.
- Best patient-wise model selected automatically by validation macro-F1 (`CustomCNN`, val macro-F1 `0.8701` vs. MobileNetV2 `0.8549`) and exported to `results/models/best_classifier.pt`.

#### Patient-Level Aggregation (`aggregate_patient_predictions`)
For each unseen test patient $p$ with $K_p$ MRI slices and predicted softmax probability vectors $\mathbf{q}_{p,1}, \dots, \mathbf{q}_{p,K_p}$:
$$\bar{\mathbf{q}}_p = \frac{1}{K_p} \sum_{k=1}^{K_p} \mathbf{q}_{p,k}, \qquad \hat{y}_p = \arg\max_c \bar{q}_{p,c}$$

---

### 4.5 Stage 5 — Grad-CAM Explainability & Technical Diagnostic (`explain.py`)

- **Implementation (`GradCAM`)**: Registers forward and full-backward hooks on the final post-BatchNorm/post-ReLU convolutional activation (`CustomCNN.block4[2]`, shape `16×16`, or `MobileNetV2.features[-1]`, shape `4×4`). Computes channel weights $\alpha_k = \frac{1}{HW}\sum_{i,j} \frac{\partial y^c}{\partial A^k_{i,j}}$, forms $L_{\text{CAM}} = \text{ReLU}(\sum_k \alpha_k A^k)$, bilinearly upsamples to `128×128`, and min-max normalizes to `[0, 1]`.
- **Quantitative Overlap Metrics**: Thresholds normalized maps at `0.5` and computes pixel IoU against ground-truth `tumorMask` plus percentage of heatmap intensity inside the tumor mask.
- **Architectural Audit (`results/metrics/gradcam_diagnostic.json`)**: Investigated why standard Grad-CAM on `CustomCNN` yielded low IoU (`0.0153`, `1.40%` intensity inside tumor) across all 480 unseen test slices:
  1. Verified spatial alignment (non-transposed maps beat transposed maps on faithful attribution methods).
  2. Verified `CustomCNN`’s `AdaptiveAvgPool2d(4×4) → Flatten → FC` head assigns spatially varying weights across quadrants, violating standard Grad-CAM’s Global Average Pooling assumption. Elementwise **HiResCAM** ($G \odot A$) on the *identical* `CustomCNN` weights raised IoU ~4× (`0.0153 → 0.0588` on `block4[2]` and `0.0631` / `35.39%` tumor recall on `block4[3]`).
  3. Verified **MobileNetV2** (true `1×1` Global Average Pooling) achieved **0.0757** Grad-CAM IoU, **4.80%** intensity inside tumor, and **62.21%** tumor pixel recall.
  4. Documented geometric upper bound: tumors average only `1.69%` of slice area while upsampled coarse Grad-CAM regions cover ~`13–14%`, confirming Grad-CAM is approximate attention rather than a tumor boundary.

---

### 4.6 Stage 6 — Prediction Confidence Assessment (`confidence.py`)

- Uses maximum softmax probability $c(x) = \max_k p_k(x)$ as a selective abstention score.
- **Validation-Only Threshold Selection (`select_threshold_on_validation`)**: Sweeps $\tau \in [0.40, 0.98]$ in steps of `0.02` strictly on the `451` validation slices, choosing the threshold maximizing selective accuracy subject to validation coverage $\ge 70\%$.
- Selected threshold: **`tau = 0.92`**, saved in `results/models/confidence_threshold.json`.
- Saves the full `accuracy_vs_coverage.csv` and `confidence_analysis.json` tables, which the web frontend also uses dynamically to report real test-set confidence evidence for live predictions.

---

### 4.7 Stage 7 — Lightweight U-Net Segmentation (`train_unet.py`)

- Uses the identical patient-wise split (`2,133` train / `451` val / `480` test slices with valid masks).
- Combined `DiceBCELoss`:
  $$\mathcal{L} = 0.5 \cdot \text{BCEWithLogits}(z, y) + 0.5 \cdot \left(1 - \frac{2\sum \sigma(z)y + 1}{\sum \sigma(z) + \sum y + 1}\right)$$
- Trained for `10` epochs on CPU (`base_channels=12`, `1,588.4s` total, best validation Dice at epoch 9).
- Generates crisp morphological boundary contours (`binary_dilation XOR binary_erosion`) in clinical teal (`Predicted Outline`) for overlays and web display.

---

### 4.8 Stage 8 — Grad-CAM vs. U-Net Agreement Analysis (`agreement.py`)

- Compares binarized Grad-CAM (`>= 0.5`) against binarized U-Net prediction (`>= 0.5`) via pixel IoU.
- Selects disagreement threshold strictly on validation data by maximizing Youden’s $J = \text{TPR} + \text{TNR} - 1$ over positive candidate IoU thresholds (`tau_iou = 0.0020`, saved to `results/models/agreement_threshold.json`).
- Gracefully skips execution with exit code `0` if `unet_best.pt` is absent.

---

### 4.9 Stage 9 — Local Flask Web Application & PDF Reporting (`app.py`, `report_generator.py`, `app/static/*`)

#### Backend REST API Endpoints

| Method & Route | Purpose | Safety & Behavior |
| :--- | :--- | :--- |
| `GET /` | Serves the offline radiology dashboard (`index.html`) | Zero external CDNs; all static assets local |
| `GET /api/health` | Returns loaded status of classifier, U-Net, and agreement | Always returns HTTP `200` JSON |
| `GET /api/info` | Serves dynamic dataset stats, split summaries, training histories, evaluation metrics, confidence table, Grad-CAM audit, U-Net metrics, and available chart URLs | Reads exclusively from `results/metrics/`; returns `null` for missing optional files |
| `GET /results/<cat>/<file>` | Serves verified `.png` charts and visualizations | Strictly whitelisted to `charts` / `visualizations` and `.png` with canonical path-traversal guard |
| `GET /api/samples` | Lists 6 curated unseen test-patient MRI samples (2 per tumor class) with thumbnails | Opaque IDs only (`test_meningioma_1`, etc.); never exposes dataset file paths |
| `POST /api/samples/<id>/analyze` | Runs live classifier + Grad-CAM + U-Net inference on a curated test sample | Returns `ground_truth_image` (gold contour) ONLY for curated test samples |
| `POST /predict` | Runs live CPU inference on an uploaded MRI slice (`form field: "image"`) | Validates format (`png/jpg/jpeg/bmp/tif/tiff/mat`), enforces `5 MB` limit (`413`), handles corrupt files (`400`), gracefully returns `null` if U-Net is missing, never fabricates ground truth |
| `GET /report/<analysis_id>` | Generates and downloads a single-page A4 PDF report via `Matplotlib PdfPages` | Pulls actual cached server prediction snapshot (bounded last-20 LRU cache); returns `404` for unknown IDs |

#### Frontend Engineering (`index.html`, `style.css`, `script.js`)
- **Layout**: Fixed `#101D30` left sidebar (collapsing to responsive drawer below `980px`) with 4 views: **Overview**, **MRI Analysis**, **Model Performance**, and **Model Information & Methodology**.
- **Synchronized Radiology Viewer (`#071014`)**: Supports Side-by-Side (3 panels for uploads; 4 panels including Doctor-Marked Tumor Ground Truth for curated samples) and Single View, with synchronized zoom (`100%–400%`), pointer-drag pan, mouse-wheel zoom, reset view, overlay opacity slider (`0%–100%`), and Grad-CAM low-to-high scale legend.
- **Verdict, Evidence & Plain-Language Agreement**: Computes a single dynamic overall verdict banner, queries the real saved accuracy-vs-coverage table for live confidence evidence, and presents plain-language spatial agreement with expandable technical IoU metrics.
- **Security & Print CSS**: Zero `innerHTML` usage (all dynamic DOM built with `createElement` + `textContent`), regex-validated `data:image/` and `/results/` URLs, plus dedicated `@media print` CSS for browser print-to-PDF reporting.

---

## 5. Verified Experimental Results Summary

All values below come directly from executed CPU experiments saved in `results/metrics/`:

### 5.1 Classification & Data Leakage Comparison

| Model | Split | Unit | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | CPU Train Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** (Active Best) | Patient-wise (Valid) | Slice | 480 | **90.62%** | 90.20% | 91.06% | **90.11%** | 484.4 s (15 ep) |
| **Custom CNN** | Patient-wise (Valid) | **Patient** | **35** | **94.29%** | 94.66% | 94.66% | **94.66%** | — |
| **MobileNetV2** (ImageNet) | Patient-wise (Valid) | Slice | 480 | 90.21% | 89.08% | 89.09% | 89.03% | 569.1 s (10 ep) |
| **MobileNetV2** (ImageNet) | Patient-wise (Valid) | **Patient** | **35** | **94.29%** | 94.66% | 94.66% | **94.66%** | — |
| **MobileNetV2** (Leaked Demo) | Random Slice (Invalid) | Slice | 460 | **93.48%** | 92.39% | 93.97% | **93.01%** | 597.7 s (10 ep) |

### 5.2 Per-Class Unseen Test Results (Custom CNN, Patient-Wise Split)

| Category | Slice Precision | Slice Recall | Slice F1 | Slice Support | Patient F1 | Patient Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Meningioma | 75.16% | 95.04% | 83.94% | 121 | 92.31% | 13 |
| Glioma | 98.91% | 89.60% | 94.03% | 202 | 100.00% | 10 |
| Pituitary Tumor | 96.53% | 88.54% | 92.36% | 157 | 91.67% | 12 |

### 5.3 Confidence Assessment, U-Net Segmentation & Spatial Agreement (Unseen Test Set)

- **Confidence Assessment (`tau = 0.92`, validation-selected)**:
  - Slice-level (`n=480`): Confident accuracy **96.29%** (vs. `90.62%` unfiltered) at **72.92%** coverage (`350` accepted, `130` marked Unsure with `75.38%` accuracy).
  - Patient-level (`n=35`): Confident accuracy **94.44%** at **51.43%** coverage (`18/35` patients).
- **U-Net Segmentation (`n=480` unseen test slices, 10 epochs CPU, `1,588.4s`)**:
  - Overall: **Mean Dice `0.5828`** (Median `0.6739`), **Mean IoU `0.4814`** (Median `0.5082`).
  - Per-Class: Meningioma Dice **`0.8004`** (IoU `0.7101`), Pituitary Dice **`0.6759`** (IoU `0.5618`), Glioma Dice **`0.3800`** (IoU `0.2819`).
- **Grad-CAM vs. U-Net Spatial Agreement (`tau_iou = 0.0020`, validation-selected)**:
  - Agreeing slices (`28.96%`, `n=139`): Classification accuracy **97.12%** (`2.88%` error rate).
  - Disagreeing slices (`71.04%`, `n=341`): Classification accuracy **87.98%** (`12.02%` error rate — 4.2× higher error rate).

---

## 6. Automated Verification & Quality Assurance (`tests/test_split.py`)

All **12 automated pytest tests** pass cleanly:

1. `test_patient_wise_split_no_overlap` — Verifies disjoint patient IDs and `SPLIT CHECK PASSED` output.
2. `test_verify_patient_split_detects_leakage` — Verifies `ValueError` is raised on injected patient overlap.
3. `test_saved_patient_splits_file_integrity` — Verifies saved `patient_splits.json` has zero patient leakage.
4. `test_real_mat_dataset_loading` — Verifies HDF5 `.mat` parsing (`PID`, `image`, `label`, `tumorMask`).
5. `test_preprocessing_and_synchronized_augmentation` — Verifies `[0, 1]` normalization, `128×128` resize, 1/3-channel tensors, and synchronized image+mask geometric transforms.
6. `test_model_output_dimensions_and_gradcam` — Verifies forward shapes for `CustomCNN`, `MobileNetV2Classifier`, `LightUNet`, and `GradCAM` `[0, 1]` output.
7. `test_flask_predict_without_optional_unet` — Verifies graceful `outline_image: null` and `agreement: null` when U-Net is absent.
8. `test_flask_predict_with_optional_unet` — Verifies valid PNG data URLs and agreement dict when U-Net is loaded.
9. `test_flask_invalid_uploads_and_size_limit` — Verifies HTTP `400` on missing field, unsupported format, corrupt bytes, and HTTP `413` on >5 MB uploads.
10. `test_flask_downloadable_pdf_report` — Verifies `GET /report/<analysis_id>` returns valid `%PDF-` bytes and `404` on unknown IDs.
11. `test_flask_api_info_and_result_charts` — Verifies `/api/info`, `/results/` PNG serving, and path-traversal blocking (`404`).
12. `test_flask_curated_samples_and_ground_truth_separation` — Verifies 6 curated unseen test samples return ground truth while arbitrary uploads strictly return `ground_truth_image: None`.

---

## 7. Execution & Deployment Reference (Windows PowerShell)

```powershell
cd f:\brain_tumor_mini_project\brain-tumor-mini

# Run all 12 automated tests
.\venv\Scripts\python.exe -m pytest tests\test_split.py -v

# Re-run full pipeline from scratch (if needed)
.\venv\Scripts\python.exe scripts\download_data.py
.\venv\Scripts\python.exe data_prep.py
.\venv\Scripts\python.exe train_classifier.py --model custom_cnn --split all
.\venv\Scripts\python.exe train_classifier.py --model mobilenet_v2 --split all
.\venv\Scripts\python.exe evaluate.py
.\venv\Scripts\python.exe explain.py
.\venv\Scripts\python.exe confidence.py
.\venv\Scripts\python.exe train_unet.py
.\venv\Scripts\python.exe agreement.py

# Launch the local offline web workstation
.\venv\Scripts\python.exe app.py
# Open http://127.0.0.1:5000 in a browser
```
