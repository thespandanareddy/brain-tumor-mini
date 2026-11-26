# NeuroScan AI — Viva & Examiner Q&A Guide (25 Questions)

> All quantitative claims below match `results/metrics/*.json` and are checked automatically by `scripts/check_metrics_consistency.py`.  
> **Educational project. Not a medical device. Not for medical diagnosis.**

---

### 1. Why is patient-wise splitting critical for 2D brain MRI datasets?
A single patient contributes between 1 and 38 adjacent 2D slices (median `13.0`, mean `13.15`) showing nearly identical skull geometry and background anatomy. Splitting slices randomly places **180 of 184 test patients (97.83%)** into the training set simultaneously, letting networks memorize patient anatomy instead of tumor pathology. Grouping strictly by `cjdata.PID` via `GroupShuffleSplit` (`163` train / `35` val / `35` test patients) guarantees **0% patient overlap**, verified automatically by `verify_patient_split()` and unit tests.

### 2. Why did MobileNetV2 inflate under random splitting (+3.27%) while CustomCNN dropped (-3.66%)?
MobileNetV2 has `2,388,227` parameters (`1,845,699` trainable) and rapidly memorized leaked patient anatomy on the random split (validation macro-F1 jumped to `94.61%`, test slice accuracy inflated from `90.21%` to **`93.48%`**). The smaller `CustomCNN` (`360,051` parameters) triggered early stopping at epoch 11 (`best epoch 7`) on the random split (`86.96%` vs `90.62%` patient-wise). Even when headline accuracy doesn't jump for a regularized small CNN, the random split remains scientifically invalid because 97.83% of test patients were already seen during training.

### 3. How does patient-level evaluation work and why did accuracy rise from 90.62% to 94.29%?
For each test patient, we average predicted class softmax probabilities across all of that patient's slices before applying `argmax`. Averaging suppresses isolated noisy or tangential boundary slices: on the unseen test split, `custom_cnn` improved from **`90.62%`** slice accuracy (`n = 480`) to **`94.29%`** patient accuracy (`33 / 35` patients correct; patient macro-F1 **`94.66%`**).

### 4. Why are your 95% confidence intervals wide, and how did you compute them?
With `n = 35` unseen test patients, each single patient changes accuracy by `~2.86` percentage points. Standard i.i.d. slice-level bootstrapping would understate uncertainty because slices within a patient are correlated. We therefore implemented **patient-clustered percentile bootstrapping** (`2,000` replicates in `stats_utils.py`): resampling patients with replacement, and for slice metrics evaluating all slices inside the resampled patients. This yields honest 95% CIs for `custom_cnn` of **`82.42%–97.55%`** (slice accuracy) and **`85.71%–100.00%`** (patient accuracy).

### 5. Why is your official 5-fold CV patient accuracy (85.08%) lower than the single holdout split (94.29%)?
The single seed-77 split evaluates only 35 test patients, which happens to be a favorable partition. Running full 5-fold patient-disjoint cross-validation on the dataset's official `cvind.mat` (verified 100% patient-disjoint across all 233 patients) evaluates **every** patient out-of-fold, yielding **`82.02% ± 2.73%`** slice accuracy and **`85.08% ± 7.98%`** patient accuracy (patient macro-F1 **`85.04% ± 8.51%`**). Reporting both transparently prevents cherry-picking a lucky split.

### 6. Is CustomCNN significantly better than MobileNetV2?
No. Although `custom_cnn` won model selection on validation macro-F1 (`87.01%` vs `85.49%`) and achieved slightly higher test slice accuracy (`90.62%` vs `90.21%`), exact binomial **McNemar's test** gives **`p = 0.8899`** at slice level (`408` both right, `27` CustomCNN-only, `25` MobileNetV2-only, `20` both wrong) and **`p = 1.0000`** at patient level (both models miss the exact same 2 test patients). Choosing `custom_cnn` is justified by validation selection, 6.6× fewer parameters, faster CPU inference (`4.87 ms` vs `25.40 ms` FP32), and stronger JPEG robustness (`85.42%` vs `55.42%` at Q10).

### 7. Why didn't you use a much bigger model like ViT, Swin, or 3D ResNet?
Three grounded reasons: (1) **Data scale:** 163 training patients (~2,133 slices) is too small to train high-capacity Vision Transformers from scratch without severe overfitting; (2) **Modality:** Figshare provides sparse 2D slices per patient rather than isotropic 3D volumetric DICOM series; (3) **Hardware constraint:** the system must train and serve completely offline on a 4-thread CPU laptop. `CustomCNN` trains in 8 minutes and runs in **`1.07 ms`** via ONNX Runtime.

### 8. How did you select the abstention threshold (`tau = 0.92`) without leaking test data?
We swept candidate thresholds (`0.40` to `0.98`, step `0.02`) strictly on the **validation split (`n = 451`)**, maximizing selective accuracy among accepted slices subject to at least `70%` validation coverage. That selected `tau = 0.92` (`94.62%` val accuracy at `70.07%` coverage). Frozen and applied once to unseen test slices, it boosted slice accuracy from `90.62%` to **`96.29%`** at **`72.92%`** coverage (`n = 350`), while the `130` abstained `Unsure` slices had only **`75.38%`** accuracy.

### 9. Why did you add temperature scaling if `argmax` predictions do not change?
Raw neural network softmax scores are typically overconfident. Dividing logits by a single scalar temperature **`T = 1.4271`** fitted strictly on validation NLL does not change top-1 class accuracy, but it improved unseen test calibration across all three proper scoring rules: **ECE (15 bins)** dropped from **`0.04227` to `0.02597`**, **NLL** dropped from **`0.36654` to `0.32401`**, and **Brier score** improved from **`0.15775` to `0.15726`**.

### 10. Did MC-Dropout or predictive entropy beat simple max softmax for selective prediction?
No — and we report that honestly. Using `20` stochastic MC-Dropout forward passes (Dropout active, BatchNorm frozen in eval mode), test slice AURC was `0.02373` (`mc_dropout_mean_conf`) and `0.02611` (`mc_dropout_mutual_info`), compared with `0.02413` for raw `max_softmax`, `0.02358` for `calibrated_max_softmax`, and `0.02362` for `predictive_entropy`. On the **validation split**, `max_softmax` achieved the lowest AURC (`0.03520`), so we kept `max_softmax` at `tau = 0.92` rather than paying a 20× CPU latency penalty for negligible gain.

### 11. Why is Grad-CAM / HiResCAM overlap (IoU) against doctor-marked masks so low?
Even our validation-selected best method (`hirescam` on `custom_cnn`) achieves only **`0.0588`** mean IoU, **`7.50%`** pointing-game hit rate, and **`4.44%`** saliency energy inside the ground-truth tumor mask (whose average size is only `1.69%` of the slice). Two mechanisms cause this: (1) the final convolutional feature map is spatially coarse (`8×8` before upsampling to `128×128`), and (2) the 3-class classifier exploits global anatomical context (e.g., sellar/skull-base geometry for pituitary tumors) as well as lesion texture. This proves CAMs are NOT tumor segmenters.

### 12. If CAM IoU is low, how do you know HiResCAM is actually faithful to the classifier?
We audited all four CAM methods (`gradcam`, `gradcam_pp`, `eigencam`, `hirescam`) against a **`random_baseline`** using 20-step **deletion** (replacing top-attributed pixels with per-slice mean grey) and **insertion** (revealing top-attributed pixels over a Gaussian-blurred baseline) curves across `120` patient-stratified test slices. `HiResCAM` achieved deletion AUC **`0.2959`**, insertion AUC **`0.8918`**, and faithfulness margin **`+0.5959`** (vs random baseline **`+0.0863`**; `Grad-CAM` `+0.2085`), proving it genuinely reflects what pixels drive the classifier's logit.

### 13. Why did you report that the earlier 4.2x Grad-CAM–U-Net agreement finding did NOT hold?
The baseline `agreement.py` binarized coarse `Grad-CAM` maps at `0.5` and measured binary IoU against `LightUNet`, observing a 4.2× point-estimate error-rate ratio (`12.02%` vs `2.88%`) without confidence intervals. When we upgraded to the more interpretable continuous **CAM energy inside the promoted `EncoderUNet` mask** (`hirescam`, validation Youden's J threshold `tau = 0.0218`) with patient-clustered 95% bootstrap CIs, unseen test accuracy was `86.75%` (`CI 72.97%–97.25%`, `n = 234`) when agreeing vs `94.31%` (`CI 87.34%–99.48%`, `n = 246`) when disagreeing — an error-rate ratio of **`0.43x` (`95% CI 0.0631–1.7631`)**. The earlier 4.2× claim was fragile to method choice and small patient sample variance, so we display the agreement check strictly as an auxiliary visual inspection aid with an explicit caveat.

### 14. How did `EncoderUNet` improve over `LightUNet`, and why is glioma Dice still lower?
Replacing `LightUNet` (`271,693` params) with `EncoderUNet` (pretrained `MobileNetV2` encoder + lightweight decoder, `2,599,801` params, 8 CPU epochs) improved validation Dice from `0.5946` to **`0.6534`**, unseen test Dice from `0.5828` to **`0.6566`**, test IoU from `0.4814` to **`0.5585`**, and cut boundary error **HD95 nearly in half** from `14.40 px` to **`7.86 px`**. However, per-class test Dice remains much higher for sharply bordered **meningiomas (`0.8404`)** and **pituitary tumors (`0.7857`)** than for **gliomas (`0.4461`)**, because gliomas have diffuse, infiltrative, heterogeneous borders at `128×128` 2D resolution.

### 15. How are physical tumor areas (`mm²`) calculated and why are they marked "approximate"?
The official Figshare `README 2024.txt` states that `512×512` slices have `0.49 × 0.49 mm²` in-plane pixel spacing. Resizing to `128×128` scales pixel spacing by `4×` to **`1.96 mm/px`** (`3.8416 mm²/px`). Because external PNG/JPG uploads do not carry DICOM `PixelSpacing` headers, physical area (`mm²`), equivalent diameter (`mm`), and the viewer scale bar are explicitly labelled **approximate** everywhere in the UI and PDF reports.

### 16. What did your robustness stress tests reveal?
Evaluated across all `480` unseen test slices under 6 perturbation families, `custom_cnn` remained fairly resilient to **in-plane rotation** (`88.96%` slice / `94.29%` patient at `30°`) and **JPEG compression** (`85.42%` at `Q10`, vs `55.42%` for `mobilenet_v2`), but degraded severely under **Gaussian blur** (`49.58%` at `σ=2.0`), **brightness shifts** (`44.37%` at `-0.3`), and **Gaussian noise** (`26.04%` at `σ=0.20`). Critically, under heavy noise (`σ=0.20`), mean raw softmax stayed **`96.51%`** despite `26.04%` accuracy—proving softmax confidence alone cannot guard against corrupted inputs.

### 17. How does your OOD input gate work and why did you reject the logit energy score?
Our `InputGate` runs deterministic quality checks (size, aspect ratio, non-constant standard deviation) followed by **class-conditional Mahalanobis distance** in `custom_cnn`'s penultimate feature space (fitted on training features with `0.10` covariance shrinkage; threshold **`77.235`** chosen strictly on validation for 95% ID acceptance). It accepted **`98.33%`** of unseen test MRIs and rejected **`100.0%`** of all 5 local non-MRI OOD sets (`uniform_noise`, `blank_constant`, `linear_gradients`, `tiled_patterns`, `screenshot_like_drawings`). By contrast, the logit energy score rejected **`0.0%`** of those OOD sets, showing feature-space geometry is far stronger than logit magnitude here.

### 18. What happens if someone uploads a healthy (tumor-free) brain MRI?
**CRITICAL LIMITATION:** Because the Figshare Jun Cheng dataset contains **zero healthy brains**, every accepted scan is forced into meningioma, glioma, or pituitary. A healthy T1-CE brain MRI shares nearly identical cranial anatomy with tumor-bearing slices and is **NOT reliably rejected** by our Mahalanobis gate. We document this prominently on the Overview, Reliability, and Model Card pages, in the top-bar Educational Note, and on every PDF report. The system must never be used to screen healthy patients.

### 19. What caused the 2 misclassified unseen test patients (`TP-13` and `TP-16`)?
Both `custom_cnn` and `mobilenet_v2` missed the exact same 2 of 35 unseen test patients:
- **`fail_patient_01` (`TP-13`, 5 slices):** True `meningioma` predicted as `pituitary` (`0/5` slices correct, high raw confidence **`98.32%`**, calibrated `95.64%`, medium tumor `1.66%` of slice). This is a genuine high-confidence failure mode where a parasellar/skull-base meningioma resembles pituitary location.
- **`fail_patient_02` (`TP-16`, 14 slices):** True `pituitary` predicted as `meningioma` (`0/14` slices correct, raw confidence **`89.04%`**, calibrated `80.57%`). Notably, the validation-tuned abstention gate (`tau = 0.92`) **successfully flagged this patient as `Unsure`**.

### 20. Why did dynamic int8 quantization not speed up CPU inference while ONNX Runtime did?
PyTorch's dynamic quantization (`torch.ao.quantization.quantize_dynamic`) only quantizes `nn.Linear` layers—for `custom_cnn`, only 2 classifier Linear layers were quantized while all 4 `Conv2d` layers remained FP32. That reduced disk size by **54%** (`1.385 MB` → `0.636 MB`) at exact `90.62%` accuracy, but added slight dequantization overhead on 4 threads (`4.87 ms` → `7.16 ms`). Exporting to **ONNX (opset 17)** and running **ONNX Runtime** fused Conv+BN+ReLU graphs across 4 CPU threads, slashing median latency to **`1.07 ms`** (**`4.55×` faster** for `custom_cnn`) and **`2.90 ms`** (**`8.76×` faster** for `mobilenet_v2`) with max numerical difference `<= 5.3e-5` and exact test accuracy parity.

### 21. How do you guarantee the web workstation is truly offline and secure against upload/XSS attacks?
- **100% offline:** Zero external URLs, CDNs, or remote fonts in `app/static/`. Verified via live Chrome & Edge CDP network logs (`81 / 81` requests strictly on `127.0.0.1`).
- **XSS prevention:** Zero `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `eval`, `new Function`, or `document.write` anywhere in `app/static/js/` (enforced in `check.ps1`); all dynamic `data:image/...` and local figure URLs are regex-validated via `isValidImageUrl`.
- **Upload & path security:** Backend sniffs **magic bytes** (PNG/JPG/BMP/TIFF/HDF5 `.mat`) rather than trusting extensions, enforces `5 MB` per-slice and `60 MB` patient-case limits, keeps uploaded slices strictly in a bounded 20-item RAM LRU cache (zero disk persistence), exposes only opaque sample/patient IDs, and blocks path traversal (`404`).

### 22. Why did you rebuild the UI with plain HTML/CSS/vanilla JS and native SVGs instead of React or Chart.js?
Zero build toolchain, zero `node_modules` supply-chain risk, 100% deterministic offline execution on any Windows lab machine with Python alone, instant cold loads (`~560–600 ms`), native **60 fps** HTML5 Canvas synchronized radiological pan/zoom, and full accessible native SVG charts with a **"View as table"** toggle on every plot.

### 23. How do you ensure documentation and UI numbers never drift out of sync with actual experiments?
Every training/evaluation script stamps `config_hash` (SHA-256 of `config.yaml`), `seed`, `timestamp_utc`, and `git_commit` via `utils/repro.py`. The UI loads 100% of metrics live from Flask APIs backed by `results/metrics/*.json`. `make_results_doc.py` auto-generates `docs/RESULTS.md` and the `README.md` results table directly from JSON, and `scripts/check_metrics_consistency.py` (invoked inside `check.ps1`) cross-checks `README.md`, `docs/RESULTS.md`, `docs/VIVA.md`, and live API payloads against `results/metrics/*.json`—failing CI on any mismatch.

### 24. What are the key ethical considerations of this project?
First, **transparent scope:** prominent disclaimers in the top bar and on every page of every PDF/JSON export clarify it is an educational prototype, not a diagnostic device, and explicitly warn about the missing healthy brain class. Second, **privacy:** Figshare data is de-identified, opaque case IDs prevent raw PID leakage, and uploaded images stay exclusively in local RAM with zero external transmission. Third, **scientific honesty:** we report every negative or weak finding (low CAM IoU, Agreement v2 non-significance, 5-fold CV variance, glioma Dice gap, noise overconfidence, logit energy OOD failure, and int8 Conv2d limitation) alongside our wins.

### 25. What would you do next if continuing this project with GPU hardware and clinical partners?
1. Incorporate a multi-center multi-modal 3D MRI cohort (T1, T1-CE, T2, FLAIR such as BraTS plus verified tumor-free controls) to add a genuine healthy class and test external hospital generalization.
2. Add **split conformal prediction** on validation logits to provide distribution-free finite-sample coverage guarantees for prediction sets (`{"meningioma", "pituitary"}` on ambiguous cases like `TP-13`).
3. Train a **multi-task shared-encoder model** with joint classification + segmentation supervision at `256×256` or 3D patch resolution so classifier features are explicitly regularized to attend to tumor tissue rather than skull landmarks.
4. Implement **static post-training int8 quantization** (with validation calibration tensors) so `Conv2d` layers also accelerate on CPU alongside ONNX Runtime.
