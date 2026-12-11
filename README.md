# NeuroScan AI — Trustworthy Brain Tumor MRI Analysis

> **Educational project. Not a medical device. Not for medical diagnosis.**

NeuroScan AI is a 100% offline, CPU-only trustworthy medical-imaging machine learning pipeline and reading-room web workstation built on the Figshare Brain Tumor Dataset (Jun Cheng; 3,064 T1-CE MRI slices across 233 patients and 3 tumor classes: meningioma, glioma, pituitary). Rather than chasing inflated slice-level accuracy, the project enforces verified zero-overlap patient-wise splitting (`GroupShuffleSplit` + official 5-fold `cvind.mat` cross-validation), reports patient-clustered 95% bootstrap confidence intervals and McNemar significance tests, calibrates probabilities via validation-only temperature scaling, abstains (`Unsure`) on uncertain inputs, audits four CAM methods against a random baseline via deletion/insertion faithfulness, segments lesions with a promoted `EncoderUNet` (with HD95 and approximate physical area quantification), guards against non-MRI inputs with a feature-space Mahalanobis OOD gate, benchmarks ONNX Runtime & dynamic int8 CPU deployment, and serves everything in a zero-dependency local Flask workstation with multi-page A4 PDF and JSON reporting.

---

## Workstation Screenshots (Placeholders)

> Run `.\venv\Scripts\python.exe app.py` and capture screenshots at `1366×768` or `1920×1080` into `docs/screenshots/` if needed for reports/slides:
> - `docs/screenshots/01_overview.png` — Study Summary (`#/overview`) with live dynamic abstract, grouped CI table, SVG pipeline, and leakage table.
> - `docs/screenshots/02_analysis_workstation.png` — Dark `#0C0F12` radiological canvas viewer (`#/analysis`) in Patient Case mode with 4 synchronized panels, slice strip, and findings.
> - `docs/screenshots/03_performance_reliability.png` — Native SVG charts with "View as table" toggles (`#/performance`, `#/reliability`, `#/explainability`).
> - `docs/screenshots/04_failures_model_card.png` — Complete unseen test failure inspector (`#/failures`) and printable long-form Model Card (`#/model-card`).

---

## Results Summary (Auto-Generated from `results/metrics/*.json`)

<!-- BEGIN_GENERATED_RESULTS_TABLE -->
| Category | Metric | Value | 95% CI / Spread | n | Level |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Classification (`mobilenet_v2`, active) | Slice accuracy | **93.13%** | 86.47%–97.88% | 480 | Slice |
| Classification (`mobilenet_v2`, active) | Slice macro-F1 | **92.29%** | 84.40%–97.20% | 480 | Slice |
| Classification (`mobilenet_v2`, active) | Patient accuracy | **94.29%** | 85.71%–100.00% | 35 | Patient |
| Classification (`mobilenet_v2`, active) | Patient macro-F1 | **94.66%** | 86.03%–100.00% | 35 | Patient |
| Classification (`custom_cnn`) | Slice / Patient acc (pt F1) | 88.12% / 88.57% (88.64%) | 77.14%–97.14% (pt) | 480 / 35 | Slice / Pat |
| 5-Fold CV (`custom_cnn`, `cvind.mat`) | Slice / Patient acc | 82.02% / 85.08% | +/- 2.73% / +/- 7.98% | 3,064 / 233 | 5-Fold OOF |
| Selective Prediction (`tau=0.76`) | Confident slice acc | **98.24%** at 82.92% cov | Unsure subset 68.29% | 398 | Slice |
| Calibration (`T=0.8535`) | Test ECE (15 bins) | 0.04361 -> **0.03505** | NLL 0.21317 -> 0.20870 | 480 | Slice |
| Segmentation (`encoder_unet`) | Test Mean Dice / HD95 | **0.6566** / **7.86 px** | IoU 0.5585 (vs LightUNet 0.5828) | 480 | Slice |
| Explainability (`gradcam` / `hirescam`) | Active / CustomCNN Faithfulness | **0.1825** / **0.5605** | Random baseline 0.0773 (energy 5.18% / 4.59%) | 120 / 480 | Slice |
| OOD Input Gate (Mahalanobis) | Test ID accept / Noise & Blank reject | **93.54%** / **100.0% & 100.0%** | 49.3% across all 5 synthetic sets (healthy brains NOT covered) | 480 / 270 | Slice |
| Edge CPU (`mobilenet_v2`, 4T) | ONNX Runtime vs PyTorch FP32 | **2.55 ms** vs 26.17 ms | 10.26x faster, exact 93.13% acc (`custom_cnn`: 1.02 ms vs 5.89 ms) | 100 runs | Slice |
<!-- END_GENERATED_RESULTS_TABLE -->

See [docs/RESULTS.md](docs/RESULTS.md) for every complete experimental table (including per-fold CV, reliability bins, 6-perturbation robustness, Agreement v2 negative findings, failure cases, and full edge benchmarks).

---

## Requirements & Setup (Windows PowerShell, CPU-Only)

- **OS & Python:** Windows 10/11, Python 3.11 (CPU-only; tested with PyTorch `2.15.0+cpu`, ONNX Runtime `1.32.0`, Flask `3.1.3`, pytest `9.2.0`).
- **Pinned Lockfile:** `requirements.lock` (exact tested versions) and `requirements.txt` (core dependencies).

```powershell
# 1. Clone / enter repository root
cd f:\brain_tumor_mini_project\brain-tumor-mini

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install CPU PyTorch and project dependencies
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install onnx onnxruntime
```

> **Windows Application Control Note:** Always invoke tools via `.\venv\Scripts\python.exe -m pytest` or `.\venv\Scripts\python.exe -m pip` rather than calling wrapper `.exe` shims directly.

---

## Running the Offline Web Workstation

```powershell
cd f:\brain_tumor_mini_project\brain-tumor-mini
.\venv\Scripts\python.exe app.py
```

Open Chrome or Edge at **`http://127.0.0.1:5000`**.
- **Design System Gallery:** `http://127.0.0.1:5000/design-system.html`
- **Optional Offline Fonts:** To enable `OracleSansVF` `.woff2` offline, see [app/static/fonts/README.txt](app/static/fonts/README.txt). Clean system sans fonts (`Segoe UI` / `Helvetica Neue`) are used automatically with zero network requests otherwise.

---

## Reproducing Results & Verification

### Quality Gate (Tests + Security + Offline + Contrast + Metric Consistency)

```powershell
.\check.ps1
```

### Quick Smoke Pipeline (~2.5 minutes — writes ONLY to `results/quick_test/`)

```powershell
.\run_all.ps1 -Quick
```

### Full End-to-End Pipeline (Expected CPU Times on 4-Thread Windows Laptop)

| Order | Command | Purpose | Expected CPU Time |
| :---: | :--- | :--- | :---: |
| 1 | `.\venv\Scripts\python.exe scripts/download_data.py` | Download/extract Figshare `.mat` files & dataset audit | ~1–3 min (or ~15 s with `--skip-download`) |
| 2 | `.\venv\Scripts\python.exe data_prep.py` | Build `128×128` NPZ cache + zero-overlap `GroupShuffleSplit` & random demo split | ~25 s |
| 3 | `.\venv\Scripts\python.exe train_classifier.py --model custom_cnn --split all` | Train `CustomCNN` (patient-wise + random-slice leakage demo) | ~12 min |
| 4 | `.\venv\Scripts\python.exe train_classifier.py --model mobilenet_v2 --split all` | Train `MobileNetV2` (patient-wise + random-slice leakage demo) | ~18 min |
| 5 | `.\venv\Scripts\python.exe evaluate.py` | Holdout slice/patient evaluation, 2,000-rep bootstrap CIs, McNemar, leakage comparison | ~20 s |
| 6 | `.\venv\Scripts\python.exe cross_validate.py` | Official 5-fold patient-wise CV on `cvind.mat` (`CustomCNN`) | ~22 min |
| 7 | `.\venv\Scripts\python.exe confidence.py` | Validation-only selective abstention threshold sweep (`tau = 0.76`) | ~10 s |
| 8 | `.\venv\Scripts\python.exe calibrate.py` | Validation temperature scaling (`T = 0.8535`), 20-pass MC-Dropout, AURC curves | ~1.5 min |
| 9 | `.\venv\Scripts\python.exe train_unet.py --variant encoder_unet` | Train `EncoderUNet`, compare against `LightUNet` with HD95 & tertiles | ~23 min |
| 10 | `.\venv\Scripts\python.exe explain.py` | Compare 4 CAM methods vs `random_baseline` (localization + deletion/insertion) | ~3 min |
| 11 | `.\venv\Scripts\python.exe agreement.py` | CAM energy inside U-Net mask + 95% patient-clustered CIs (`agreement_v2.json`) | ~25 s |
| 12 | `.\venv\Scripts\python.exe robustness.py` | Evaluate 6 perturbation families across severities for both classifiers | ~2 min |
| 13 | `.\venv\Scripts\python.exe ood_gate.py` | Fit train-only Mahalanobis OOD gate + val 95% threshold + 5 offline OOD sets | ~20 s |
| 14 | `.\venv\Scripts\python.exe error_analysis.py` | Audit all misclassified test patients & slices + save 47 4-panel PNGs | ~45 s |
| 15 | `.\venv\Scripts\python.exe benchmark_edge.py` | Export ONNX (opset 17), dynamic int8, 100-run latency at 1T & 4T | ~1 min |
| 16 | `.\venv\Scripts\python.exe model_card.py` | Assemble `results/model_card.json` strictly from `results/metrics/` | ~2 s |
| 17 | `.\venv\Scripts\python.exe make_results_doc.py` | Auto-generate `docs/RESULTS.md` and sync this README summary table | ~1 s |

---

## Repository Map

```text
brain-tumor-mini/
├── app.py                        # Offline Flask Backend v2 (127.0.0.1:5000)
├── app/static/                   # Zero-dependency reading-room SPA (HTML, CSS, vanilla JS, SVG sprite)
│   ├── index.html                # Main SPA shell (7 routes, top-bar health ping, educational note)
│   ├── design-system.html        # Component design system review gallery
│   ├── css/                      # tokens.css, base.css, components.css, viewer.css, print.css
│   ├── icons/                    # Local line SVG sprite (sprite.svg) + favicon.svg
│   ├── fonts/                    # Self-hosted .woff2 instructions (README.txt)
│   └── js/                       # api.js, store.js, router.js, ui.js, viewer.js, charts.js, main.js, views/*
├── config.yaml                   # Single source of truth for paths, hyperparams, seeds & thresholds
├── utils/repro.py                # Seed control, config SHA-256 hash, atomic JSON metric writer
├── stats_utils.py                # Patient-clustered bootstrap CIs & exact binomial McNemar test
├── data_prep.py                  # Preprocessing, 128x128 NPZ cache, GroupShuffleSplit zero-overlap checks
├── models.py                     # CustomCNN, MobileNetV2Classifier, LightUNet, AttentionUNet, EncoderUNet
├── train_classifier.py           # Patient-wise & random-slice classifier training (--quick, --resume)
├── evaluate.py                   # Holdout evaluation, CIs, McNemar, leakage comparison
├── cross_validate.py             # Official 5-fold patient-wise cross-validation on cvind.mat
├── confidence.py                 # Validation-only selective abstention threshold selection
├── calibrate.py                  # Temperature scaling, MC-Dropout, risk-coverage & AURC
├── explain.py                    # Grad-CAM, Grad-CAM++, Eigen-CAM, HiResCAM vs random baseline
├── train_unet.py                 # Segmentation training & variant comparison with HD95
├── quantify.py                   # Approximate physical tumor area (mm²), centroid, coarse quadrant
├── agreement.py                  # CAM energy-in-U-Net-mask agreement v2 with patient-clustered CIs
├── robustness.py                 # 6-family image perturbation stress testing
├── ood_gate.py                   # Image quality + class-conditional Mahalanobis OOD input gate
├── error_analysis.py             # Complete unseen test failure audit & 4-panel failure PNG generator
├── benchmark_edge.py             # PyTorch FP32, dynamic int8, and ONNX Runtime CPU benchmarks
├── model_card.py                 # Generates results/model_card.json from results/metrics/
├── report_generator.py           # Multi-page A4 PDF v2 generator (Matplotlib PdfPages)
├── make_results_doc.py           # Auto-generates docs/RESULTS.md and README summary table
├── run_all.ps1                   # Reproducible PowerShell pipeline runner (-Quick & full modes)
├── check.ps1                     # CI quality gate (contrast, security/offline, pytest, consistency)
├── scripts/                      # download_data.py, check_contrast.py, qa_static_checks.py, browser_qa.py, check_metrics_consistency.py
├── tests/                        # 10 pytest modules (49 automated tests)
├── docs/                         # ARCHITECTURE.md, API_CONTRACT.md, RESULTS.md, QA_REPORT.md, UI_DESIGN_PLAN.md, VIVA.md, DEMO_SCRIPT.md
├── archive/                      # Preserved legacy artifacts (app_static_v1/, unet_light_v1.pt)
└── results/                      # Saved metrics JSON, charts, visualizations, models, model_card.json
```

---

## Known Limitations & Scope Boundaries

1. **No healthy/tumor-free class:** Every accepted scan is assigned to meningioma, glioma, or pituitary. Healthy brain MRIs share nearly identical cranial anatomy and are **not reliably rejected** by the OOD gate. Never use for healthy screening.
2. **Small unseen holdout test cohort (`n = 35` patients):** Produces wide 95% CIs (`85.71%–100.00%`); the 5-fold CV estimate (`85.08% ± 7.98%`) is more conservative.
3. **2D `128×128` resolution:** Discards 3D volumetric context and fine sub-millimetre borders; physical `mm²` measurements are approximate (`1.96 mm/px` from Figshare README spacing) and cannot know external scanner pixel spacing.
4. **Diffuse glioma segmentation gap:** Promoted `EncoderUNet` reaches `0.8404` Dice on meningioma and `0.7857` on pituitary, but `0.4461` on diffuse gliomas.
5. **Coarse CAM saliency & non-robust agreement:** CAMs show coarse classifier attribution (`0.0853` IoU for `mobilenet_v2` `gradcam`; `0.0658` IoU for `custom_cnn` `hirescam`) rather than clinical tumor boundaries, and CAM–U-Net energy agreement does not reliably separate errors (`0.33x` error-rate ratio, 95% CI `0.0000–1.2017`).
6. **Corruption vulnerability:** Severe Gaussian noise (`σ = 0.20`) drops slice accuracy to `32.71%` on both `mobilenet_v2` and `custom_cnn` while raw softmax remains overconfident (`85.06%` / `99.96%`).

---

## Disclaimer & Licenses

- **Educational Disclaimer:** Educational project. Not a medical device. Not for medical diagnosis, clinical screening, or treatment planning.
- **Dataset License:** Figshare Brain Tumor Dataset by Jun Cheng (Article `1512427`, Version 8), distributed under **CC BY 4.0**. Please cite Jun Cheng et al. (2015, 2016) if reusing the dataset.
- **Font Licenses:** Optional self-hosted `OracleSansVF` is referenced via local OS/offline fallback only (no font binaries bundled). All UI icons in `app/static/icons/sprite.svg` are original local line-art SVGs.
