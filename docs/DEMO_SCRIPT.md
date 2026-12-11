# NeuroScan AI — Live Demo Script & Offline Fallback

**Target Duration:** 5 minutes live (plus 2-minute offline fallback if server/demo fails).  
**Launch Command (run 30 seconds before presenting):**

```powershell
cd f:\brain_tumor_mini_project\brain-tumor-mini
.\venv\Scripts\python.exe app.py
```

Open Chrome or Edge to `http://127.0.0.1:5000` at `1366×768` or `1920×1080` (you may even disconnect Wi-Fi to prove 100% offline execution!).

---

## Part A — 5-Minute Live Demonstration

### 0:00–0:45 — Overview (`#/overview`): Honest Framing & Architecture
1. **Show top bar:** Point out the green **`Offline CPU ready`** status indicator (live `/api/health` ping) and click **`Educational note`** once to display the mandatory educational disclaimer, then press `Esc` to close it cleanly.
2. **Say:** *"NeuroScan AI is a completely offline, CPU-only educational study of trustworthy medical AI on the Figshare Jun Cheng cohort: 3,064 T1-CE MRI slices across 233 patients and 3 tumor classes—with zero healthy brains, which we state up front."*
3. **Point to the Headline Stats & How It Works:** Note that every single number on screen is loaded live from `results/metrics/*.json`: active `mobilenet_v2` achieves `93.13%` slice accuracy and `94.29%` patient accuracy (95% CI `85.71%–100.00%`; `custom_cnn`: `88.12%` slice / `88.57%` patient), temperature scaling (`T = 0.8535`) cuts ECE from `0.04361` to `0.03505`, and `EncoderUNet` achieves `0.6566` test Dice.
4. **Point to the Leakage Table:** Explain why splitting slices randomly leaks `97.83%` (`180 / 184`) of test patients into training.

### 0:45–2:30 — Analysis Workstation (`#/analysis`): Patient Case Mode & Viewer
1. **Click `Analysis` tab.** Ensure the **`Patients`** tab on the left is selected.
2. **Click `Glioma Study #1`** (an unseen test patient). Wait ~1.5 seconds for multi-slice CPU inference.
3. **Demonstrate the dark `#000000` reading-room viewer:**
   - Show all 4 synchronized panels: **Original MRI**, **Explanation (Grad-CAM / HiResCAM in perceptual inferno)**, **Predicted outline (`#F5B83D`)**, and **Doctor-marked outline (`#3DDC84`)**.
   - Scroll the mouse wheel or press **`+`** to zoom in, drag to pan (point out synchronized 60 fps pan/zoom across all 4 panels), hover to show live **Pixel `(x, y)` intensity readout** and the dynamic **approximate scale bar**.
   - Drag **Level (brightness)**, **Window (contrast)**, and **Overlay opacity** sliders; press **`0`** to reset; click **`?`** briefly to show keyboard shortcuts.
4. **Demonstrate Patient Case slice strip:** Click slices or press **Left / Right arrow keys** to step through the patient's slices. Show how the right Findings panel displays the **Patient-level verdict** (aggregated calibrated & raw probabilities, slice vote counts), plus the selected slice's **approximate mm² tumor quantification** and expandable **More statistics & model info**.
5. **Click `Download PDF Report`:** Open the generated 3-page A4 PDF briefly to show the summary page, per-slice table, overlay images, config hash, and mandatory educational disclaimer on every page.
6. **Demonstrate OOD Input Gate rejection:** Switch left tab to **`Upload`**, drop a blank or random noise PNG. Point out the red **`Rejected`** status tag, the Mahalanobis score exceeding threshold `52.36`, and that **zero tumor class labels are displayed**.

### 2:30–3:30 — How It Works (`#/how-it-works`) & Calibration / Robustness
1. **Show Dataset & Cross-Validation:** Highlight our honesty—5-fold official `cvind.mat` patient accuracy is **`85.08% ± 7.98%`** (`custom_cnn`), showing how a single 35-patient test split (`94.29%` for `mobilenet_v2`, `88.57%` for `custom_cnn`) has real sampling variance.
2. **Note McNemar's test** (`p = 0.0018` slice, `p = 0.5000` patient): after training-only augmentation, MobileNetV2 outperforms CustomCNN significantly at slice level (`93.13%` vs `88.12%`).
3. **Reliability & OOD Gate (`results/charts/`):**
   - Temperature scaling (`T = 0.8535`) reduces test ECE `0.04361 → 0.03505`, while selective abstention (`tau = 0.76`) reaches `98.24%` confident slice accuracy.
   - Severe Gaussian noise (`σ = 0.20`) drops accuracy to `32.71%` while raw softmax remains overconfident (`85.06%` / `99.96%`).
   - OOD gate accepts `93.54%` of unseen test MRIs and rejects `100%` of uniform noise & blank inputs (explicitly noting healthy brains are not covered).

### 3:30–4:30 — Explainability & Failures
1. **Explainability audit:** All 4 CAM methods beat the random baseline on faithfulness (`HiResCAM` `+0.5605` test on `custom_cnn`; `Grad-CAM` `+0.1825` test on `mobilenet_v2`), even though coarse pixel IoU is low (`0.0853` / `0.0658`) — proving CAMs are coarse classifier attributions, not clinical tumor borders.
2. **Honest Negative Finding (Agreement v2):** Measuring continuous CAM energy inside `EncoderUNet` masks with patient-clustered 95% CIs yielded a `0.33x` error-rate ratio (`CI 0.0000–1.2017`), showing the earlier `4.2x` binary IoU ratio was not robust.
3. **Failure audit (`results/metrics/failure_cases.json`):** `2 / 35` patients and `33 / 480` slices misclassified (`TP-13`: high-confidence `97.9%` meningioma→pituitary error; `TP-16`: pituitary→meningioma that the abstention gate **caught as Unsure** at `41.5% < 76%`).

### 4:30–5:00 — Edge CPU Deployment & Verification
1. **ONNX Runtime CPU benchmarks:** Cuts 4-thread median latency from `26.17 ms` to **`2.55 ms` (`10.26×` faster)** for active `mobilenet_v2` (`93.13%` acc) and from `5.89 ms` to **`1.02 ms` (`5.79×` faster)** for `custom_cnn` (`88.12%` acc), while honestly noting dynamic int8 only quantized Linear layers.
2. Mention our automated quality gate (`.\check.ps1`: passing unit/Flask tests, 0 security/offline violations, 0 metric mismatches). Invite examiner questions.

---

## Part B — 2-Minute Offline Fallback Script (If Live App Cannot Run)

If the laptop blocks localhost or Python cannot launch during evaluation, present directly from the saved static files (zero execution needed):

1. **0:00–0:30 — Study Summary (`docs/RESULTS.md`):** Open `docs/RESULTS.md` in any viewer/editor. Show Section 2 (`93.13%` slice / `94.29%` patient for `mobilenet_v2` and `88.12%` / `88.57%` for `custom_cnn` with 95% CIs, `97.83%` leakage demo) and Section 3 (5-fold CV `85.08% ± 7.98%`).
2. **0:30–1:00 — Visual Proof (`results/charts/` & `results/visualizations/`):**
   - Open `results/charts/reliability_diagram.png` (ECE `0.0436 → 0.0351`) and `results/charts/robustness_curves.png` (6 perturbation curves).
   - Open `results/visualizations/explainability_methods_grid.png` and `results/visualizations/segmentation_gt_vs_pred.png` (`EncoderUNet` Dice `0.6566` vs `LightUNet` `0.5828`).
3. **1:00–1:30 — Honest Failure & Safety Audit:**
   - Open `results/visualizations/failures/fail_patient_01.png` and `fail_patient_02.png` (all 2 misclassified unseen test patients).
   - Open `results/charts/ood_gate_histogram.png` (`93.54%` ID acceptance, `100%` noise/blank rejection, explicitly noting healthy brains are not covered).
4. **1:30–2:00 — Engineering Rigor (`docs/QA_REPORT.md` & `results/charts/edge_benchmark.png`):**
   - Show `edge_benchmark.png` (`2.55 ms` `mobilenet_v2` / `1.02 ms` `custom_cnn` ONNX Runtime CPU inference) and `docs/QA_REPORT.md`.
