# Trustworthy Brain Tumor Analysis: Patient-Level Evaluation, Explainable AI, Confidence Assessment and Tumor Segmentation Using MRI

---

## 1. Project Overview

This undergraduate AI & Machine Learning Engineering mini project builds a complete, locally executable, CPU-compatible brain MRI analysis pipeline focused on **trustworthy medical AI**. Rather than optimizing only for headline slice-level accuracy, the project emphasizes:

- **Patient-level evaluation** (preventing patient data leakage across train, validation, and test splits).
- **Explainable AI (Grad-CAM)** with honest quantitative comparison against ground-truth tumor masks.
- **Confidence assessment** using validation-selected selective abstention (`Unsure` flagging).
- **Tumor segmentation** using a lightweight CPU-trained U-Net.
- **Model agreement analysis** comparing classifier attention (Grad-CAM) with U-Net tumor masks.
- **An offline local radiology web application** built with Flask, plain HTML, CSS, and vanilla JavaScript.

---

## 2. Problem Statement

Deep learning classifiers trained on 2D brain MRI slices frequently report artificially high accuracy (>98–99%) in academic tutorials because individual slices from the same patient are randomly split across training and test sets. Nearby slices from the same MRI scan share nearly identical brain anatomy, allowing networks to memorize patients instead of generalizing to new patients. Furthermore, raw classification labels lack visual explanations, fail to express uncertainty on ambiguous scans, and provide no tumor localization.

---

## 3. Objectives

1. Verify and explore the original Figshare Brain Tumor Dataset (Jun Cheng) directly from its MATLAB (`.mat`) files.
2. Enforce strict **patient-wise data splitting** (`GroupShuffleSplit`) with automated overlap checks and empirically demonstrate the impact of random slice-wise data leakage.
3. Train and compare two CPU-friendly classification models: a **Custom CNN** and **MobileNetV2 (ImageNet transfer learning)** using both slice-level and patient-level metrics.
4. Generate **Grad-CAM** explanations and honestly quantify their overlap (IoU and intensity inside tumor) with ground-truth tumor masks.
5. Implement **confidence assessment** that selects an abstention threshold strictly on validation data and evaluates selective accuracy vs. coverage on unseen test patients.
6. Train a lightweight **U-Net** on the exact same patient-wise split to localize tumor regions, and analyze spatial agreement between Grad-CAM and U-Net.
7. Deliver an offline local **Flask web application** with a clean clinical radiology interface.

---

## 4. Dataset Information

- **Dataset:** Figshare Brain Tumor Dataset by Jun Cheng (Version 8)
- **Original URL:** https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
- **Modality:** T1-weighted contrast-enhanced (T1-CE) 2D brain MRI slices
- **Verified Structure (from official `README 2024.txt` and HDF5 inspection):**
  - File format: 3,064 MATLAB v7.3 (HDF5) `.mat` files (`0` corrupted files).
  - Verified `cjdata` struct fields: `PID`, `image`, `label`, `tumorBorder`, `tumorMask`.
  - Verified label mapping: `1 = meningioma`, `2 = glioma`, `3 = pituitary`.
  - Observed image dimensions: `512 × 512` (3,049 slices) and `256 × 256` (15 slices).
  - Segmentation masks: 3,064 / 3,064 (100.0%) valid non-empty binary masks, averaging **1.69%** of slice area.
  - Unique patients: **233** (`0` patients have more than one tumor class; slices per patient range from 1 to 38, median 13.0, mean 13.15).

| Tumor Category | Raw Label | MRI Slices | Slice Share | Unique Patients |
| :--- | :---: | :---: | :---: | :---: |
| Meningioma | 1 | 708 | 23.11% | 82 |
| Glioma | 2 | 1,426 | 46.54% | 89 |
| Pituitary tumor | 3 | 930 | 30.35% | 62 |
| **Total** | — | **3,064** | **100.00%** | **233** |

> **Important Scope Limitation:** This dataset contains **only three brain tumor categories**. It does **not** contain a healthy/no-tumor class. The system classifies among meningioma, glioma, and pituitary tumor slices and must never be used to screen whether a brain scan is healthy or tumor-free.

---

## 5. Technologies Used

- **Language:** Python 3.11 (CPU-only execution on Windows)
- **Deep Learning:** PyTorch (CPU wheel), Torchvision (MobileNetV2 pretrained weights)
- **Scientific & Medical Data:** `h5py`, `scipy`, `numpy`, `scikit-learn`
- **Image Processing & Visualization:** `Pillow`, `matplotlib`
- **Web Application:** `Flask`, plain HTML5, CSS3, vanilla JavaScript (100% offline, no CDNs or frameworks)
- **Configuration & Testing:** `PyYAML`, `tqdm`, `requests`, `pytest`

---

## 6. System Architecture

```text
Figshare .mat Files (3,064 slices, 233 patients)
        │
        ▼
[Stage 1: scripts/download_data.py]  ──► Dataset verification, stats, distribution charts
        │
        ▼
[Stages 2–3: data_prep.py]           ──► Min-max norm, 128x128 resize, GroupShuffleSplit (70/15/15)
        │                                + Automated Zero-Patient-Overlap Check
        ├──► [Stage 4: train_classifier.py & evaluate.py]
        │         ├── Custom CNN (1-ch, 360K params)
        │         ├── MobileNetV2 (3-ch ImageNet transfer learning, 2.39M params)
        │         └── Slice-level, Patient-level & Leakage Comparison Evaluation
        │
        ├──► [Stage 5: explain.py]      ──► Grad-CAM heatmaps & GT mask overlap metrics
        ├──► [Stage 6: confidence.py]   ──► Validation-selected softmax threshold (tau=0.92)
        ├──► [Stage 7: train_unet.py]   ──► Lightweight U-Net segmentation (272K params)
        ├──► [Stage 8: agreement.py]    ──► Grad-CAM vs U-Net IoU & error-rate analysis
        │
        ▼
[Stage 9: app.py + app/static/*]     ──► Local Offline Flask Radiology Interface (POST /predict)
```

---

## 7. Folder Structure

```text
brain-tumor-mini/
├── README.md
├── requirements.txt
├── config.yaml
├── scripts/
│   └── download_data.py        # Stage 1: Download, extract, verify & explore dataset
├── data_prep.py                # Stages 2–3: Preprocessing, augmentation & patient-wise splitting
├── models.py                   # CustomCNN, MobileNetV2Classifier, LightUNet, DiceBCELoss
├── train_classifier.py         # Stage 4: Train classifiers (--quick, --resume, patient/random_slice)
├── evaluate.py                 # Stage 4: Slice-level, patient-level & leakage evaluation
├── explain.py                  # Stage 5: Grad-CAM visualizations & tumor mask overlap metrics
├── confidence.py               # Stage 6: Validation threshold tuning & accuracy-coverage analysis
├── train_unet.py               # Stage 7: Lightweight U-Net tumor segmentation (optional extension)
├── agreement.py                # Stage 8: Grad-CAM vs U-Net agreement analysis (optional extension)
├── app.py                      # Stage 9: Flask backend serving UI and POST /predict
├── app/
│   └── static/
│       ├── index.html          # Clinical radiology web interface
│       ├── style.css           # Clean, high-contrast system CSS
│       └── script.js           # Safe vanilla JS (textContent only, interactive viewer)
├── results/
│   ├── metrics/                # Real JSON & CSV metrics, splits, dataset report
│   ├── charts/                 # Curves, confusion matrices, distribution & coverage plots
│   ├── visualizations/         # Sample MRIs, Grad-CAM, U-Net & agreement figures
│   ├── models/                 # Saved .pt checkpoints and validation-selected thresholds
│   ├── logs/                   # Training execution logs
│   └── quick_test/             # Isolated quick-mode test outputs (never overwrites final results)
├── tests/
│   └── test_split.py           # 9 automated pytest tests covering split, data, models & Flask API
└── .vscode/
    └── launch.json             # VS Code launch configurations for all scripts
```

---

## 8. File-by-File Explanation (Beginner-Friendly Guide)

- **`config.yaml`**: Single source of truth for paths, image size (`128`), batch size (`16`), epochs, learning rates, split ratios (`70/15/15`), seed (`42`), CPU threads (`4`), and web upload limits (`5 MB`).
- **`scripts/download_data.py`**: Queries the official Figshare API (`article 1512427`), downloads the 4 `.zip` archives and `README 2024.txt`, extracts all 3,064 `.mat` files, inspects every file using `h5py` (transposing HDF5 column-major matrices back to MATLAB orientation), and generates `dataset_statistics.json`, `dataset_report.txt`, `class_distribution.png`, and sample MRI images.
- **`data_prep.py`**: Normalizes each MRI slice via min-max scaling to `[0, 1]`, resizes images to `128 × 128` (bilinear) and binary masks to `128 × 128` (nearest-neighbor), caches them to `data/processed/dataset_128.npz` for fast CPU epochs, applies synchronized light training augmentation (±10° rotation, horizontal flip, ±10% brightness), and creates verified patient-wise splits via `GroupShuffleSplit` plus a separate random slice-wise split strictly for leakage demonstration.
- **`models.py`**: Defines all three neural networks cleanly in PyTorch:
  - `CustomCNN`: 4 convolutional blocks (16 → 32 → 64 → 128 filters with BatchNorm, ReLU, MaxPool), AdaptiveAvgPool(4×4), Dropout, and 2 fully connected layers (360,051 parameters).
  - `MobileNetV2Classifier`: Pretrained ImageNet MobileNetV2 with blocks `0–13` frozen and blocks `14–18` + custom classifier head fine-tuned (2,388,227 total / 1,845,699 trainable parameters). Includes an explicit check that logs and falls back cleanly if pretrained weights cannot be downloaded.
  - `LightUNet`: 4-level encoder–decoder U-Net (`base_channels=12`, 271,693 parameters) trained with `DiceBCELoss` (`0.5 × BCEWithLogitsLoss + 0.5 × Soft Dice Loss`).
- **`train_classifier.py`**: Runs CPU training with balanced class weights (handling the 23% / 47% / 30% class imbalance), Adam optimizer, `ReduceLROnPlateau`, early stopping, per-epoch checkpoints (`--resume`), and `--quick` mode (isolated in `results/quick_test/`). Automatically exports the best patient-wise classifier to `results/models/best_classifier.pt`.
- **`evaluate.py`**: Evaluates trained classifiers on unseen test patients at both **slice level** and **patient level** (averaging softmax probabilities across all slices belonging to each test patient), runs a >99% leakage sanity check, and builds the patient-wise vs. random slice-wise comparison.
- **`explain.py`**: Hooks the post-BatchNorm/post-ReLU final convolutional activation map (`block4[2]`) to compute Grad-CAM heatmaps, saves side-by-side figures per class across distinct test patients, and measures IoU and percentage of heatmap intensity falling inside the ground-truth tumor mask.
- **`confidence.py`**: Sweeps softmax confidence thresholds (`0.40` to `0.98`) on **validation data only**, selects the threshold maximizing selective accuracy subject to ≥70% coverage (`tau = 0.92`), saves it to `results/models/confidence_threshold.json`, and evaluates slice-level and patient-level selective performance on unseen test data.
- **`train_unet.py`**: Trains `LightUNet` on the identical patient-wise split using only slices with valid tumor masks, evaluates Dice and IoU overall and per tumor category on unseen test patients, and saves 4-panel segmentation comparisons.
- **`agreement.py`**: Computes IoU between thresholded Grad-CAM (`≥0.5`) and U-Net predicted tumor masks (`≥0.5`), chooses the disagreement threshold (`tau_iou = 0.0020`) on validation data only, and evaluates whether spatial disagreement correlates with classification errors on test slices. Skips gracefully if `unet_best.pt` is absent.
- **`app.py` & `app/static/*`**: Loads saved models once at startup on CPU, validates file type and 5 MB size limit on `POST /predict`, applies identical preprocessing, returns prediction probabilities, Grad-CAM base64 PNG, optional U-Net outline base64 PNG, and agreement status, and renders an interactive offline radiology viewer with opacity control and side-by-side mode.

---

## 9. Methodology & Key Algorithms

### Patient-Wise Splitting & Why It Matters

Using `GroupShuffleSplit` grouped by `cjdata.PID`:

| Split | Unique Patients | Patient Share | MRI Slices | Meningioma / Glioma / Pituitary Slices |
| :--- | :---: | :---: | :---: | :---: |
| Train | 163 | 70.0% | 2,133 | 482 / 1,030 / 621 |
| Validation | 35 | 15.0% | 451 | 105 / 194 / 152 |
| Test (Unseen) | 35 | 15.0% | 480 | 121 / 202 / 157 |

Automated verification confirmed: `SPLIT CHECK PASSED: no patient appears in more than one split.`

By contrast, in our **random slice-wise leakage experiment**, **180 out of 184 test patients (97.83%)** also appeared in the training set! When high-capacity models like MobileNetV2 see adjacent slices from the same patient during training, they memorize patient-specific cranial geometry and produce inflated test scores that do not reflect clinical generalization to new patients.

### Grad-CAM Explainability

Grad-CAM computes the gradient of the predicted class logit with respect to the feature maps $A^k$ of the last convolutional block (`block4[2]`), global-average-pools those gradients into channel weights $\alpha_k$, computes $\text{ReLU}(\sum_k \alpha_k A^k)$, upsamples to $128 \times 128$, and min-max normalizes to $[0, 1]$. For mask overlap analysis, maps are binarized at `0.5`.

### Confidence Assessment

Given predicted softmax probabilities $p = (p_1, p_2, p_3)$, confidence is $\max_c p_c$. If confidence falls below the validation-selected threshold $\tau$, the prediction is flagged as **Unsure** for human review. Note that raw softmax confidence is a heuristic score, not a calibrated probability of correctness.

### Tumor Segmentation (U-Net) & CPU Design Decisions

To keep training practical on a 4-thread CPU-only Dell laptop without compromising patient-wise separation:
- Input resolution was standardized to `128 × 128` and cached in `data/processed/dataset_128.npz`.
- `CustomCNN` was configured for 15 epochs (~32 s/epoch, 8.1 min total) and `MobileNetV2` for 10 epochs (~57 s/epoch, 9.5 min total) with early blocks `0–13` frozen.
- `LightUNet` was simplified from 16 to `base_channels=12` (271,693 parameters) and trained for 10 epochs (~159 s/epoch, 26.5 min total) using combined `0.5 × BCE + 0.5 × Dice` loss to handle small tumors (~1.69% mean slice area).

---

## 10. Experimental Results (Actual CPU Runs)

All numbers below were generated directly by executing the scripts in this repository on the verified Figshare dataset.

### 10.1 Classification Performance on Unseen Test Patients

| Model | Split | Evaluation Unit | Samples | Accuracy | Macro Precision | Macro Recall | Macro F1 | Training Time (CPU) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** (selected best) | Patient-wise (Valid) | Slice-level | 480 | **90.62%** | 90.20% | 91.06% | **90.11%** | 484.4 s (15 ep) |
| **Custom CNN** | Patient-wise (Valid) | **Patient-level** | **35** | **94.29%** | 94.66% | 94.66% | **94.66%** | — |
| **MobileNetV2** (ImageNet) | Patient-wise (Valid) | Slice-level | 480 | 90.21% | 89.08% | 89.09% | 89.03% | 569.1 s (10 ep) |
| **MobileNetV2** (ImageNet) | Patient-wise (Valid) | **Patient-level** | **35** | **94.29%** | 94.66% | 94.66% | **94.66%** | — |

**Per-Class Test Performance (Selected Best Model: Custom CNN, Patient-Wise Split):**

| Tumor Category | Slice Precision | Slice Recall | Slice F1 | Slice Support | Patient F1 | Patient Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Meningioma | 75.16% | 95.04% | 83.94% | 121 | 92.31% | 13 |
| Glioma | 98.91% | 89.60% | 94.03% | 202 | 100.00% | 10 |
| Pituitary tumor | 96.53% | 88.54% | 92.36% | 157 | 91.67% | 12 |

*Sanity Check:* Passed for both models (neither exceeded 99%). Aggregating slice probabilities per patient improved accuracy from ~90.6% to **94.29%** (33 of 35 unseen test patients classified correctly).

### 10.2 Data Leakage Comparison (Patient-Wise vs. Random Slice-Wise)

| Model | Patient-Wise Slice Acc (Valid) | Random Slice Acc (Leaked — Invalid) | Accuracy Difference | Macro F1 Difference | Test Patients Leaked in Train |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MobileNetV2 | 90.21% | **93.48%** | **+3.27%** | **+3.98%** | 180 / 184 (97.83%) |
| Custom CNN | 90.62% | 86.96%* | -3.66%* | -3.41%* | 180 / 184 (97.83%) |

*\*Custom CNN on the random split stopped early at epoch 11 (best epoch 7, val macro-F1 89.64% vs. 87.01% patient-wise), whereas higher-capacity MobileNetV2 strongly memorized leaked patients (val macro-F1 94.61% and test accuracy inflated to 93.48%).*

### 10.3 Grad-CAM vs. Ground-Truth Tumor Mask Overlap (Honest Report)

Evaluated on all 480 unseen test slices using `custom_cnn` and Grad-CAM binarization threshold `0.5`:

| Tumor Category | Test Slices | Mean IoU (CAM ≥ 0.5 vs GT) | Intensity Inside GT Tumor (%) |
| :--- | :---: | :---: | :---: |
| Meningioma | 121 | 0.0028 | 0.37% |
| Glioma | 202 | 0.0298 | 2.45% |
| Pituitary tumor | 157 | 0.0063 | 0.83% |
| **Overall** | **480** | **0.0153** | **1.40%** |

**Key Responsible-AI Finding:** Despite achieving 90.62% slice-level and 94.29% patient-level classification accuracy, Grad-CAM overlap with the small ground-truth tumor masks (mean 1.69% of slice area) is very low. Visual inspection (`results/visualizations/gradcam_*_samples.png`) reveals that the classifier relies heavily on **surrounding anatomical landmarks and slice-plane geometry** (e.g., skull base / orbits for pituitary scans, broad cranial regions for glioma/meningioma) rather than focusing exclusively on the tumor core. This demonstrates why high classification accuracy alone does not prove clinically localized reasoning and why Grad-CAM is NOT a substitute for tumor segmentation.

### 10.4 Confidence Assessment (Validation-Selected Threshold `tau = 0.92`)

| Split / Unit | Threshold (τ) | Unfiltered Acc | Confident Acc | Accepted (Coverage) | Marked Unsure | Unsure Subset Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (Slices, n=451) | 0.92 | 88.47% | 94.62% | 70.07% (316) | 29.93% (135) | 74.07% |
| **Test (Slices, n=480)** | **0.92** | **90.62%** | **96.29%** | **72.92% (350)** | **27.08% (130)** | **75.38%** |
| **Test (Patients, n=35)** | **0.92** | **94.29%** | **94.44%** | **51.43% (18)** | **48.57% (17)** | **94.12%** |

Abstaining on the 27.1% least confident unseen test slices boosted slice-level accuracy from **90.62% to 96.29%**, while the flagged `Unsure` slices indeed had much lower accuracy (**75.38%**).

### 10.5 Optional Extension: Lightweight U-Net Tumor Segmentation (Unseen Test Patients)

Trained for 10 epochs on CPU (`base_channels=12`, 271,693 parameters, 1,588.4 s total, best epoch 9):

| Tumor Category | Unseen Test Slices | Mean Dice | Mean IoU |
| :--- | :---: | :---: | :---: |
| Meningioma | 121 | **0.8004** | **0.7101** |
| Pituitary tumor | 157 | **0.6759** | **0.5618** |
| Glioma | 202 | 0.3800 | 0.2819 |
| **Overall** | **480** | **0.5828** (Median 0.6739) | **0.4814** (Median 0.5082) |

### 10.6 Optional Extension: Grad-CAM vs. U-Net Spatial Agreement

Validation-selected disagreement threshold: `IoU < 0.0020` (maximized Youden's J on validation errors).

| Unseen Test Subset | Slices | Share | Classification Accuracy | Classification Error Rate |
| :--- | :---: | :---: | :---: | :---: |
| Spatial Agreement (`IoU ≥ 0.0020`) | 139 | 28.96% | **97.12%** | **2.88%** |
| Spatial Disagreement (`IoU < 0.0020`) | 341 | 71.04% | **87.98%** | **12.02%** |

On unseen test slices, spatial disagreement was associated with a **4.2× higher classification error rate** (12.02% vs. 2.88%), making it a useful auxiliary caution signal—though agreement still does not prove a prediction is correct or clinically reliable.

---

## 11. Visual Outputs

Key generated charts and visualizations are stored inside `results/`:
- Dataset class distribution: `results/charts/class_distribution.png`
- Sample MRI slices & ground-truth masks: `results/visualizations/sample_mri_images.png`
- Model comparison & leakage comparison: `results/charts/model_comparison.png`, `results/charts/leakage_comparison.png`
- Confusion matrices: `results/charts/confusion_matrix_*_patient_slice.png` & `*_patient_level.png`
- Grad-CAM visual explanations: `results/visualizations/gradcam_meningioma_samples.png`, `gradcam_glioma_samples.png`, `gradcam_pituitary_samples.png`
- Accuracy vs. coverage plot: `results/charts/accuracy_vs_coverage.png`
- U-Net segmentation comparisons: `results/visualizations/unet_segmentation_samples.png`
- Grad-CAM vs. U-Net agreement examples: `results/visualizations/agreement_samples.png`

---

## 12. Installation & Exact Windows PowerShell Execution Workflow

> **Windows Note:** On Windows 11 systems with Application Control / Smart App Control, invoke `python -m pip` and `python -m pytest` rather than `pip.exe` or `pytest.exe` directly.

```powershell
# Navigate to the project root
cd f:\brain_tumor_mini_project\brain-tumor-mini

# 1. Create a virtual environment (Python 3.11 recommended)
python -m venv venv

# 2. Activate the virtual environment
.\venv\Scripts\Activate.ps1

# 3. Install CPU PyTorch and project dependencies
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 4. Download, extract, and explore the Figshare dataset
python scripts/download_data.py

# 5. Preprocess slices (128x128 cache) and verify patient-wise splits
python data_prep.py

# 6. Run the quick pipeline check (does NOT overwrite final results)
python train_classifier.py --model all --split patient --quick
python train_unet.py --quick

# 7. Run automated tests
python -m pytest tests/test_split.py -v

# 8. Train Custom CNN (patient-wise + random slice-wise leakage comparison)
python train_classifier.py --model custom_cnn --split all

# 9. Train MobileNetV2 (patient-wise + random slice-wise leakage comparison)
python train_classifier.py --model mobilenet_v2 --split all

# 10. Evaluate both classifiers (slice-level, patient-level, leakage comparison)
python evaluate.py

# 11. Generate Grad-CAM explanations and mask overlap metrics
python explain.py

# 12. Perform validation-based confidence assessment
python confidence.py

# 13. Train optional lightweight U-Net segmentation model
python train_unet.py

# 14. Run optional Grad-CAM vs U-Net agreement analysis
python agreement.py

# 15. Start the local Flask web application
python app.py

# 16. Open in your browser:
#     http://127.0.0.1:5000
```

Sample MRI images ready to upload in the web interface are saved in `results/visualizations/sample_inputs/` (`sample_meningioma_1.png`, `sample_glioma_209.png`, `sample_pituitary_59.png`), and raw `.mat` files from `data/extracted/mat/` are also directly accepted.

---

## 13. Future Enhancements

- Post-hoc probability calibration (Temperature Scaling or Monte Carlo Dropout uncertainty estimation).
- Multi-modal 3D MRI datasets (T1, T1-CE, T2, FLAIR such as BraTS) including healthy controls and multi-center external test cohorts.
- Attention-guided or multi-task classification + segmentation models so classifier features focus directly on the lesion rather than skull/background context.
- Higher-resolution (`256 × 256`) training when GPU hardware becomes available.
