# NeuroScan AI — System Architecture

> **Educational project. Not a medical device. Not for medical diagnosis.**

NeuroScan AI is a 100% offline, CPU-only trustworthy medical-imaging pipeline and reading-room web workstation built on the Figshare Brain Tumor Dataset (Jun Cheng, 3,064 T1-CE MRI slices, 233 patients, 3 tumor classes).

---

## 1. End-to-End Processing Pipeline

```mermaid
flowchart TD
    A["Figshare .mat Archive (3,064 slices, 233 patients)"] --> B["scripts/download_data.py (HDF5 audit & stats)"]
    B --> C["data_prep.py (min-max [0,1], 128x128 NPZ cache)"]
    C --> D["GroupShuffleSplit by PID (70/15/15, 0% overlap)"]
    C --> E["Official cvind.mat (5-fold patient-disjoint CV)"]
    C --> F["Random Slice Split (Leakage Demo: 97.83% overlap)"]

    D --> G["train_classifier.py (CustomCNN & MobileNetV2)"]
    G --> H["evaluate.py (Slice/Patient metrics, Bootstrap CIs, McNemar)"]
    G --> I["calibrate.py & confidence.py (Val Temp T=1.4271, tau=0.92, AURC)"]
    G --> J["explain.py (HiResCAM, Grad-CAM++, Eigen-CAM, Grad-CAM vs Random)"]
    G --> K["ood_gate.py (Train Mahalanobis + Val 95% Threshold)"]
    G --> L["robustness.py (6 Perturbation Families)"]
    G --> M["benchmark_edge.py (FP32, Dynamic int8, ONNX Runtime)"]

    D --> N["train_unet.py (EncoderUNet vs LightUNet + HD95)"]
    J --> O["agreement.py (CAM Energy in U-Net Mask + 95% CIs)"]
    N --> O
    N --> P["quantify.py (px, approx mm2, centroid, coarse location)"]
    H --> Q["error_analysis.py (All 2 Patients + 45 Slices Audited)"]

    H --> R["model_card.py (results/model_card.json)"]
    I --> R
    J --> R
    K --> R
    L --> R
    M --> R
    N --> R
    Q --> R

    R --> S["app.py (Flask Backend v2 on 127.0.0.1:5000)"]
    S --> T["report_generator.py (Multi-page A4 PDF & JSON Export)"]
    S --> U["app/static/* (7-Route Vanilla JS Reading-Room SPA)"]
```

---

## 2. Live Inference Data Flow (`/predict` and `/api/patient-case`)

1. **Upload & Security Validation (`app.py`):**
   - Checks extension whitelist (`png`, `jpg`, `jpeg`, `bmp`, `tif`, `tiff`, `mat`), file size limits (`5 MB` per slice, `60 MB` total across `2–40` slices for patient cases), and **magic-byte signatures** (never trusting filename extensions alone).
2. **Preprocessing (`data_prep.py`):**
   - Converts to 2D float32, min-max normalizes to `[0, 1]`, resizes to `128 × 128` bilinear.
3. **Quality & OOD Input Gate (`ood_gate.py`):**
   - Checks minimum resolution, non-constant variance, and aspect ratio.
   - Extracts penultimate `CustomCNN` features and computes class-conditional Mahalanobis distance (`threshold = 77.235`, fitted strictly on validation for 95% acceptance).
   - **Fail-safe:** Rejected inputs return `status: "rejected"`, `label: null`, `probabilities: null` — hiding all tumor class labels.
4. **Classification, Calibration & Selective Abstention (`models.py`, `calibrate.py`, `confidence.py`):**
   - Computes raw softmax probabilities, validation-temperature-scaled calibrated probabilities (`T = 1.4271`), predictive entropy, and `Confident` vs `Unsure` status (`tau = 0.92`).
   - In Patient Case mode, averages raw and calibrated probabilities across all accepted slices before taking patient-level argmax.
5. **Explainability, Segmentation & Quantification (`explain.py`, `train_unet.py`, `quantify.py`, `agreement.py`):**
   - Runs selected CAM method (`hirescam` default; user-switchable to `gradcam_pp`, `gradcam`, `eigencam`) rendered in perceptual `inferno` RGBA.
   - Runs promoted `EncoderUNet` (`MobileNetV2` encoder) for thin outline overlay (`#F5B83D`), tumor quantification (`area_px`, approximate `area_mm2_approx`, centroid, coarse location), and CAM energy-in-mask agreement check.
6. **Reporting (`report_generator.py`):**
   - Caches recent analyses in a bounded 20-item in-memory LRU cache (zero persistent storage of user uploads) and generates multi-page A4 PDFs (with mandatory educational disclaimer on every page) and clean `.json` exports.

---

## 3. Module Responsibilities

| Layer | Modules | Role |
| :--- | :--- | :--- |
| **Reproducibility & Stats** | `config.yaml`, `utils/repro.py`, `stats_utils.py` | Global seed management, SHA-256 config hashing, atomic metric metadata, patient-clustered bootstrap CIs, exact binomial McNemar test. |
| **Data & Models** | `scripts/download_data.py`, `data_prep.py`, `models.py` | HDF5 `.mat` verification, `128×128` NPZ caching, zero-overlap `GroupShuffleSplit`, `CustomCNN`, `MobileNetV2Classifier`, `LightUNet`, `AttentionUNet`, `EncoderUNet`, `FocalTverskyLoss`. |
| **Training & Evaluation** | `train_classifier.py`, `evaluate.py`, `cross_validate.py`, `train_unet.py` | Patient-wise & random-slice training, 5-fold official `cvind.mat` CV, U-Net variant comparison with HD95 & tertile metrics. |
| **Trustworthiness Audits** | `calibrate.py`, `confidence.py`, `explain.py`, `agreement.py`, `robustness.py`, `ood_gate.py`, `error_analysis.py`, `quantify.py` | Temperature scaling, MC-Dropout & AURC, 4 CAM methods + faithfulness vs random baseline, Agreement v2 with CIs, 6-perturbation robustness, Mahalanobis OOD gate, full failure gallery, approximate physical quantification. |
| **Deployment & Governance** | `benchmark_edge.py`, `model_card.py`, `report_generator.py`, `app.py` | ONNX Runtime & dynamic int8 benchmarks, automated Model Card generation, PDF v2 & JSON reports, offline Flask Backend v2. |
| **Reading-Room Frontend** | `app/static/index.html`, `app/static/css/*`, `app/static/js/*`, `app/static/icons/*` | Zero-framework, zero-CDN SPA with pure HTML5 Canvas radiological viewer (`viewer.js`), native SVG charts with table toggles (`charts.js`), safe `createElement` DOM builders (`ui.js`), and 7 views. |
| **QA & Documentation** | `tests/*`, `scripts/check_contrast.py`, `scripts/qa_static_checks.py`, `scripts/browser_qa.py`, `scripts/check_metrics_consistency.py`, `make_results_doc.py`, `check.ps1` | Automated 49-test pytest suite, WCAG AA contrast check, XSS/offline static scan, live Chrome & Edge CDP verification, doc-to-JSON consistency enforcement. |

---

## 4. API Summary

All HTTP endpoints are documented with exact request limits and trimmed JSON response schemas in [docs/API_CONTRACT.md](API_CONTRACT.md).
