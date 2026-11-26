# NeuroScan AI — Reading-Room Workstation UI Design Plan

## 1. Design Concept

**Reading-room workstation:** quiet, flat light chrome (`#F4F5F6` paper, `#FFFFFF` panels, `1px` `#D9DDE1` hairline rules, zero drop shadows, zero gradients) surrounding one deliberate high-contrast visual focus: the `#0C0F12` dark radiological MRI viewport. Evidence pages read like a scientific publication—dense, scannable tables with units, confidence intervals, and sample sizes (`n`), paired with crisp native SVG plots and Source Serif 4 long-form methodology prose.

---

## 2. Design Token Table

| Token | Hex | Role | Contrast Check (AA >= 4.5:1) |
| :--- | :--- | :--- | :--- |
| `--ink` | `#16202A` | Primary text on paper/panel | `16.3:1` on `#FFFFFF`, `14.9:1` on `#F4F5F6` |
| `--ink-muted` | `#4F5D6B` | Secondary labels, axis text, captions | `6.7:1` on `#FFFFFF`, `6.1:1` on `#F4F5F6` |
| `--paper` | `#F4F5F6` | Page canvas background | — |
| `--panel` | `#FFFFFF` | Flat hairline surface (`1px solid #D9DDE1`) | — |
| `--rule` | `#D9DDE1` | Structural borders & table gridlines | — |
| `--accent` | `#0F5C7A` | Primary actions, active tab underline, primary plot series | `7.4:1` on `#FFFFFF`, `#FFFFFF` on `--accent` is `7.4:1` |
| `--viewer-bg` | `#0C0F12` | Radiological viewport well | — |
| `--viewer-ink` | `#E8EEF2` | Viewer HUD readout & overlay captions | `16.4:1` on `#0C0F12` |
| `--ok` | `#1E7B4F` | Confident status, accepted gate | `5.2:1` on `#FFFFFF`, `4.8:1` on `#EDF7F2` |
| `--warn` | `#8F5106` / `#A15C07` | Unsure status, caution notes (`#A15C07` on `#FFFFFF` = `5.0:1`) | `5.0:1` on `#FFFFFF` |
| `--bad` | `#A32A2A` | Rejected input, error banner, disagreement | `6.9:1` on `#FFFFFF`, `6.2:1` on `#FDF1F1` |
| `--gt-overlay` | `#3DDC84` | Doctor-marked ground-truth outline on dark MRI | `11.1:1` on `#0C0F12` |
| `--pred-overlay` | `#F5B83D` | U-Net predicted tumor outline on dark MRI | `11.4:1` on `#0C0F12` |

---

## 3. Type Scale & Shape Discipline

- **Families:** `IBM Plex Sans` (UI, controls, tables with `font-variant-numeric: tabular-nums`), `Source Serif 4` (Overview abstract and Model Card prose, max width `75ch`). Self-hosted `.woff2` under `/static/fonts/` with `font-display: swap` and offline system fallbacks (`"Segoe UI", system-ui, sans-serif` and `Georgia, serif`).
- **Scale:** `12px` (table captions, metadata), `13px` (controls, table cells, secondary text), `14px` (body default), `16px` (section subheadings), `20px` (section headings), `28px` (page title).
- **Shape & spacing:** `2px` radius on controls/inputs/tags, `4px` on panels, **0 shadows**, `1px` hairline borders, `8px` spacing grid (`4, 8, 16, 24, 32, 48px`).

---

## 4. ASCII Wireframes

### A. Overview (`#/overview`)
```text
+---------------------------------------------------------------------------------------------------+
| NeuroScan AI   [Overview] [Analysis] [Performance] [Reliability] [Explainability] [Failures] [MC] |
|                                                        [Offline: Local CPU OK] [Educational Note] |
+---------------------------------------------------------------------------------------------------+
| Study Summary                                                                                     |
|                                                                                                   |
| [Four-sentence Source Serif 4 abstract generated dynamically from /api/summary, max 75ch width]   |
|                                                                                                   |
| Summary of Verified Unseen-Test Results (grouped table, sortable, tabular-nums)                   |
| +----------------------------------+-----------+------------------+-----+----------+              |
| | Metric                           | Value     | 95% CI           | n   | Level    |              |
| +----------------------------------+-----------+------------------+-----+----------+              |
| | Classification / Selective / Calibration / Segmentation / Explainability rows... |              |
| +----------------------------------+-----------+------------------+-----+----------+              |
|                                                                                                   |
| End-to-End Processing Flow (clean horizontal SVG diagram, no numbered step badges)                |
| [Raw MRI] -> [Normalize & Gate] -> [Classifier + Temp] -> [CAM & U-Net] -> [Verdict & Report]     |
|                                                                                                   |
| How to Read These Numbers (slice vs patient + small Leakage Comparison table) | Limitations list  |
+---------------------------------------------------------------------------------------------------+
```

### B. Analysis Workstation (`#/analysis`)
```text
+---------------------------------------------------------------------------------------------------+
| Top Bar (48px height, single hairline bottom border)                                              |
+------------------------+-----------------------------------------------+--------------------------+
| Study Source (280px)   | Dark Reading-Room Viewer (#0C0F12)            | Findings Panel (340px)   |
|                        | [Grid | Single] [CAM v] [Zoom - 100% + 0] [?] |                          |
| [Curated Patients]     | [Opacity ===] [Bright ===] [Contrast ===]     | Status: [Icon Confident] |
|  - Glioma Study #1     | +---------------------+---------------------+ | Predicted: Glioma        |
|  - Meningioma #1       | | Original MRI        | Explanation (CAM)   | |                          |
|  - Pituitary #1        | |                     | [inferno scale]     | | Probabilities (Cal/Raw)  |
|                        | +---------------------+---------------------+ | Meningioma  ===  2.4%    |
| [Curated Slices]       | | U-Net (#F5B83D)     | Doctor GT (#3DDC84) | | Glioma      ==== 95.1%   |
|  - 6 unseen slices     | |                     | (curated only)      | | Pituitary   ==   2.5%    |
|                        | +---------------------+---------------------+ |                          |
| [Upload]               | Pixel: (64,58) val=0.74 | Scale: 20 mm approx | Uncertainty & Evidence   |
|  Single slice (<=5MB)  | --------------------------------------------- | Quantification Table     |
|  Patient study (2-40)  | Slice Strip (Patient Case mode, <- / -> keys) | Agreement (Plain + Tech) |
|  [Drop zone / Picker]  | [s1] [s2*] [s3] [s4!] [s5] [s6]               | [Download PDF] [JSON]    |
+------------------------+-----------------------------------------------+--------------------------+
```

### C. Performance (`#/performance`)
```text
+---------------------------------------------------------------------------------------------------+
| Top Bar                                                                                           |
+---------------------------------------------------------------------------------------------------+
| Model Performance & Statistical Validation                                                        |
|                                                                                                   |
| Holdout Test Comparison (Models x Slice/Patient Acc & Macro-F1 with 95% CI, n)                    |
| Per-Class Breakdown (Final Model: CustomCNN)                                                      |
|                                                                                                   |
| +------------------------------------------+  +-------------------------------------------------+ |
| | Confusion Matrix [Slice | Patient]       |  | 5-Fold Patient-Wise CV (official cvind.mat)     | |
| | [Counts | Row %]  [View as table]        |  | Native SVG Box Plot + Per-Fold Table            | |
| | Native SVG Heat Matrix                   |  | Mean ± SD & Pooled OOF                          | |
| +------------------------------------------+  +-------------------------------------------------+ |
|                                                                                                   |
| Data Leakage Demonstration (2 sentences + Patient-Wise vs Random-Slice table) | McNemar 2x2 Table |
+---------------------------------------------------------------------------------------------------+
```

---

## 5. Anti-Template Critique & Revisions

Before writing code, we audited our initial mental draft against common AI-dashboard anti-patterns: a first pass risked adding four top-row KPI cards on Overview, decorative pill counters beside workflow steps, a persistent left sidebar competing with the three-column workstation, and tinted callout banners on every page repeating the medical disclaimer. We removed all four: Overview opens directly with a concise data-composed abstract and one grouped publication table; navigation sits in a single quiet 48px top bar so the Analysis workstation owns the full viewport width; the disclaimer lives in one compact top-bar disclosure control (and on every PDF page); and every chart ships with a native SVG implementation plus a `"View as table"` toggle.
