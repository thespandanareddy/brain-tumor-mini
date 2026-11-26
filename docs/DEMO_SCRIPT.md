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
3. **Point to the Abstract & Results Table:** Note that every single number on screen is loaded live from `results/metrics/*.json`: `90.62%` slice accuracy, `94.29%` patient accuracy (95% CI `85.7%–100.0%`), temperature scaling cutting ECE from `0.0423` to `0.0260`, and `EncoderUNet` achieving `0.6566` test Dice.
4. **Point to the Leakage Table at bottom-left:** Explain why splitting slices randomly leaks `97.83%` (`180 / 184`) of test patients into training.

### 0:45–2:30 — Analysis Workstation (`#/analysis`): Patient Case Mode & Viewer
1. **Click `Analysis` tab.** Ensure the **`Patients`** tab on the left is selected.
2. **Click `Glioma Study #1`** (an unseen test patient). Wait ~1.5 seconds for multi-slice CPU inference.
3. **Demonstrate the dark `#0C0F12` reading-room viewer:**
   - Show all 4 synchronized panels: **Original MRI**, **Explanation (HiResCAM in perceptual inferno)**, **Predicted outline (`#F5B83D`)**, and **Doctor-marked outline (`#3DDC84`)**.
   - Scroll the mouse wheel or press **`+`** to zoom in, drag to pan (point out synchronized 60 fps pan/zoom across all 4 panels), hover to show live **Pixel `(x, y)` intensity readout** and the dynamic **approximate scale bar**.
   - Drag **Level (brightness)**, **Window (contrast)**, and **Overlay opacity** sliders; press **`0`** to reset; click **`?`** briefly to show keyboard shortcuts.
4. **Demonstrate Patient Case slice strip:** Click slices or press **Left / Right arrow keys** to step through the patient's slices. Show how the right Findings panel displays the **Patient-level verdict** (aggregated calibrated & raw probabilities, slice vote counts), plus the selected slice's **empirical test confidence evidence**, **approximate mm² tumor quantification**, and expandable **Technical agreement details**.
5. **Click `Download PDF`:** Open the generated 3-page A4 PDF briefly to show the summary page, per-slice table, overlay images, config hash, and mandatory educational disclaimer on every page.
6. **Demonstrate OOD Input Gate rejection:** Switch left tab to **`Upload`**, drop a blank or random noise PNG (or any non-MRI screenshot). Point out the red **`Input rejected`** status tag, the Mahalanobis score exceeding threshold `77.24`, and that **zero tumor class labels are displayed**.

### 2:30–3:30 — Performance (`#/performance`) & Reliability (`#/reliability`)
1. **Click `Performance` tab:**
   - Toggle the native SVG **Confusion Matrix** between `Slice` / `Patient` and `Counts` / `Row %`, and click **`View as table`** on one chart to demonstrate built-in screen-reader & exact-value accessibility.
   - Scroll to **Official 5-Fold Cross-Validation (`cvind.mat`)**: highlight our honesty—patient accuracy across all 5 folds is **`85.08% ± 7.98%`**, showing how a single 35-patient test split (`94.29%`) has real sampling variance.
   - Point to **McNemar's test** (`p = 0.8899` slice, `p = 1.0000` patient): CustomCNN and MobileNetV2 miss the exact same 2 test patients.
2. **Click `Reliability` tab:**
   - Show the **Reliability Diagram** (ECE `0.04227 → 0.02597` after `T = 1.4271`) and **Risk-Coverage curves** (`tau = 0.92` marked).
   - Scroll to the **6 Robustness Small Multiples**: highlight severe Gaussian noise dropping CustomCNN accuracy to `26.04%` while raw softmax stays overconfident (`96.51%`).
   - Show the **OOD Gate table & histogram** (`98.33%` ID accepted, `100%` synthetic OOD rejected vs `0%` for logit energy) and read the red **healthy brain limitation** box aloud.

### 3:30–4:30 — Explainability (`#/explainability`) & Failures (`#/failures`)
1. **Click `Explainability` tab:**
   - Show the CAM comparison table including **`random_baseline`**: `HiResCAM` wins faithfulness (`+0.5773` val, `+0.5959` test vs random `+0.0863`) even though coarse pixel IoU is low (`0.0588`, `4.44%` energy inside GT mask) — proving CAMs are coarse classifier attributions, not clinical tumor borders.
   - Highlight the **Honest Negative Finding** in Agreement v2: switching to interpretable energy-in-mask with patient-clustered 95% CIs yielded a `0.43x` error-rate ratio (`CI 0.06–1.76`), showing the earlier `4.2x` binary IoU ratio was not robust.
2. **Click `Failures` tab:**
   - Show the factual summary: `2 / 35` patients and `45 / 480` slices misclassified.
   - Click `fail_patient_01` (`TP-13`, high-confidence `98.3%` meningioma→pituitary error) and `fail_patient_02` (`TP-16`, pituitary→meningioma that the abstention gate **caught as Unsure** at `89.0% < 92%`).

### 4:30–5:00 — Model Card (`#/model-card`) & Edge Deployment
1. **Click `Model card` tab:** Scroll via the sticky left TOC to **Edge & CPU deployment benchmarks**: highlight **ONNX Runtime** cutting CustomCNN 4-thread median latency from `4.87 ms` to **`1.07 ms` (`4.55×` faster)** with exact `90.62%` test accuracy (while honestly noting dynamic int8 only quantized Linear layers).
2. Mention **`Download model card (JSON)`**, **`Print`**, and our automated quality gate (`.\check.ps1`: 49 passing tests, 0 security/offline violations, 0 metric mismatches). Invite examiner questions.

---

## Part B — 2-Minute Offline Fallback Script (If Live App Cannot Run)

If the laptop blocks localhost or Python cannot launch during evaluation, present directly from the saved static files (zero execution needed):

1. **0:00–0:30 — Study Summary (`docs/RESULTS.md`):** Open `docs/RESULTS.md` in any viewer/editor. Show Section 2 (`90.62%` slice / `94.29%` patient with 95% CIs, `97.83%` leakage demo) and Section 3 (5-fold CV `85.08% ± 7.98%`).
2. **0:30–1:00 — Visual Proof (`results/charts/` & `results/visualizations/`):**
   - Open `results/charts/reliability_diagram.png` (ECE `0.0423 → 0.0260`) and `results/charts/robustness_curves.png` (6 perturbation curves).
   - Open `results/visualizations/explainability_methods_grid.png` and `results/visualizations/segmentation_gt_vs_pred.png` (`EncoderUNet` Dice `0.6566` vs `LightUNet` `0.5828`).
3. **1:00–1:30 — Honest Failure & Safety Audit:**
   - Open `results/visualizations/failures/fail_patient_01.png` and `fail_patient_02.png` (all 2 misclassified unseen test patients).
   - Open `results/charts/ood_gate_histogram.png` (`98.33%` ID acceptance, `100%` non-MRI rejection, explicitly noting healthy brains are not covered).
4. **1:30–2:00 — Engineering Rigor (`docs/QA_REPORT.md` & `results/charts/edge_benchmark.png`):**
   - Show `edge_benchmark.png` (`1.07 ms` ONNX Runtime CPU inference) and `docs/QA_REPORT.md` (49 passing tests, 17/17 WCAG AA contrast, 0 external network requests across Chrome & Edge, 60 fps canvas viewer).
