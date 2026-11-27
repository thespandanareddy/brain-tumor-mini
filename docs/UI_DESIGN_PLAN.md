# NeuroScan AI — Oracle Analytics Cloud & OCI Vision (Redwood) Design System

## 1. Context and Goals

**Design Intent:** Deliver a structured, accessible enterprise-analytics dashboard and precision MRI workstation for NeuroScan AI modeled on Oracle Analytics Cloud / Redwood foundations — pairing a warm espresso-charcoal header (`#211E1C`), warm alabaster workspace (`#FBF9F8`), crisp white analytical panels (`#FFFFFF`), enterprise cobalt interactivity (`#3A589E`), a pure black (`#000000`) diagnostic MRI viewport, and strict **WCAG 2.2 AA** keyboard-first accessibility across all seven offline routes.

- **Product Surface:** 100% offline local Flask dashboard web app (`http://127.0.0.1:5000`) serving `Overview`, `Analysis`, `Performance`, `Reliability`, `Explainability`, `Failures`, `Model card`, and `/design-system.html`.
- **Audience:** Developers, technical teams, instructors, and examiners auditing trustworthy medical-imaging ML workflows.
- **Hard Constraints:** Zero external CDN/font requests, zero unsafe HTML DOM sinks, mandatory educational disclaimer in the top bar and PDF/JSON exports, and zero fabricated metrics.

---

## 2. Design Tokens and Foundations

All component styling **must** consume semantic CSS custom properties from `app/static/css/tokens.css` rather than raw hex values.

### 2.1 Color & Surface Tokens (Oracle Redwood Analytics Hybrid)

| Semantic Token | Alias | Value | Role | WCAG 2.2 AA Contrast |
| :--- | :--- | :--- | :--- | :--- |
| `--color-surface-base` | `--viewer-bg` | `#000000` | Pure black diagnostic MRI viewport void | Base imaging void |
| `--color-surface-raised` | `--header-bg` | `#211E1C` | Signature Redwood warm espresso-charcoal top bar & viewer HUD | Dark chrome surface |
| `--color-surface-canvas` | `--paper` | `#FBF9F8` | Warm alabaster application workspace canvas | Primary light canvas |
| `--color-surface-panel` | `--panel` | `#FFFFFF` | Analytical cards, tables, study browser, findings panel | Primary content surface |
| `--color-surface-subtle` | `--panel-alt` | `#F4F1EE` | Warm stone table headers, segmented tracks, callout notes | Secondary surface |
| `--color-border-subtle` | `--rule` | `#E0DCD8` | `1px` warm stone structural dividers & table gridlines | Non-text divider |
| `--color-border-strong` | `--rule-strong` | `#B0AEAB` | Interactive control borders & input outlines (spec `#b0aeab`) | Crisp control boundary |
| `--color-text-primary` | `--ink` | `#161513` | Primary warm charcoal ink on light surfaces (spec `#161513`) | `18.2:1` on `#FFFFFF` |
| `--color-text-secondary` | `--ink-muted` | `#57534E` | Secondary labels, table headers, captions, axis ticks | `7.7:1` on `#FFFFFF` |
| `--color-text-on-dark` | — | `#FBF9F8` | Primary warm alabaster ink on `#211E1C` / `#000000` (spec `#fbf9f8`) | `15.7:1` on `#211E1C` |
| `--color-text-muted-dark` | — | `#B0AEAB` | Secondary warm stone ink on `#211E1C` / `#000000` (spec `#b0aeab`) | `7.4:1` on `#211E1C` |
| `--color-text-inverse` | — | `#FFFFFF` | High-contrast white ink on `#3A589E` buttons & dark fills | `7.0:1` on `#3A589E` |
| `--color-accent` | `--accent` | `#3A589E` | Enterprise cobalt primary actions, active borders, series 1 (spec `#3a589e`) | `7.0:1` on `#FFFFFF` |
| `--color-accent-hover` | `--accent-hover` | `#2C457E` | Cobalt hover fill & link hover | `9.6:1` on `#FFFFFF` |
| `--color-accent-active` | — | `#203461` | Tactile active button press | `12.5:1` on `#FFFFFF` |
| `--color-accent-tint` | `--accent-tint` | `#EEF2FA` | Selected row/item surface & active tab tint | `6.2:1` with `#3A589E` |
| `--color-ok` / `--ok-tint` | `--ok` | `#1B6B46` / `#EAF6F0` | Confident status, agreement | `5.9:1` on tint |
| `--color-warn` / `--warn-tint` | `--warn` | `#8F4F06` / `#FDF4E6` | Unsure abstention, caution | `6.1:1` on tint |
| `--color-bad` / `--bad-tint` | `--bad` | `#A62626` / `#FCEEEE` | Rejected OOD input, disagreement, errors | `6.4:1` on tint |
| `--gt-overlay` | — | `#3DDC84` | Doctor-marked ground-truth tumor contour on `#000000` | `11.8:1` on `#000000` |
| `--pred-overlay` | — | `#F5B83D` | U-Net predicted tumor contour on `#000000` | `11.8:1` on `#000000` |

### 2.2 Typography Scale (Normalized Compact Analytical Scale)

- **Primary Family:** `--font-sans: "OracleSansVF", "OracleSansVFCyGr", -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", sans-serif` (offline local `@font-face` declaration with `font-display: swap`; zero network requests).
- **Monospace:** `--font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace` (config hashes, CLI commands, pixel intensity readouts).
- **Scale (normalized from spec `11.2–20px`):** `xs=11px`, `sm=12px`, `md=13px`, `base=14px` (line-height `1.45`, ~`20px`), `xl=15px`, `2xl=18px`, `3xl=20px`, `4xl=24px`.
- **Numeric Discipline:** Every metric, table numeral, probability, coordinate, and SVG tick **must** use `font-variant-numeric: tabular-nums`.

### 2.3 Spacing, Radius & Motion Tokens

- **Compact Analytical Spacing Scale:** `space-1=4px`, `space-2=6px`, `space-3=8px`, `space-4=12px`, `space-5=16px`, `space-6=20px`, `space-7=24px`.
- **Radii (normalized from spec `radius.xs=7.17px`):** `radius-xs=7px` (buttons, inputs, tabs, chips), `radius-sm=8px` (toolbars, popovers, alerts), `radius-md=10px` (panels, tables, viewer well), `radius-pill=9999px` (status pills, progress tracks, dots).
- **Motion:** `motion-instant=50ms` (active press), `motion-fast=100ms` (hover/focus feedback), `motion-normal=180ms` (state transitions); all motion collapses to `0.01ms` under `prefers-reduced-motion: reduce`.

---

## 3. Component-Level Rules

Every interactive component **must** define all seven states: **default**, **hover**, **focus-visible** (`2px` high-contrast outline with `2px` offset), **active**, **disabled** (`opacity: 0.45`, `cursor: not-allowed`), **loading** (`aria-busy="true"` skeletons), and **error** (`--color-bad` border + `--color-bad-tint` background).

| Component Family | Anatomy & Variants | Keyboard, Pointer & Touch Behavior | Overflow, Long Content & Empty States |
| :--- | :--- | :--- | :--- |
| **Redwood Top Bar** | `52px` sticky `#211E1C` espresso-charcoal bar with `#FBF9F8` brand link, 7 route tabs (`#3A589E` active pill), live `/api/health` badge, and compact `Educational note` popover. | Linear `Tab` order; `Enter`/`Space` activates links and popover; `Esc` closes popover and restores focus. | Horizontal tab scroll under `960px`; zero horizontal page overflow from `1024px` to `1920px+`. |
| **Buttons** | `primary` (`#3A589E` cobalt + `#FFFFFF` ink), `secondary` (`#FFFFFF` + `#B0AEAB` border), `quiet` (transparent hover surface). Heights: `34px` default, `28px` small. | Hover (`100ms`), active (`50ms`), `focus-visible` ring (`#3A589E` on light, `#93B4F5` on dark `#211E1C`). | Explicit action verbs only; `white-space: nowrap`; `flex-wrap` button groups. |
| **Status Tags** | Pill badge (`9999px` radius) ALWAYS combining icon + text + color (`Confident`, `Unsure`, `Rejected`, `Agree`, `Disagree`, `Neutral`). | Semantic read-only indicators (`role="status"` when dynamic). | Contrast `>= 5.9:1` on tinted backgrounds; never color-only. |
| **Analytical Data Tables** | Sticky `#F4F1EE` warm-stone header, sortable buttons (`aria-sort`), right-aligned tabular numeric columns, mandatory `<caption>`, selectable rows (`#EEF2FA`). | Click or `Enter`/`Space` on sort buttons and rows; clear keyboard focus ring. | Horizontal `.table-scroll` prevents layout clipping; missing JSON renders `createEmptyState` with exact CLI command. |
| **Segmented Controls & Forms** | Recessed `#F4F1EE` track with crisp `#FFFFFF` + `#3A589E` active segment; `#FFFFFF` selects/inputs with `#B0AEAB` borders and `7px` radius. | Synchronous `aria-pressed` / `aria-selected` updates; touch-friendly targets `>= 28px`. | Wraps cleanly inside `.section-head` and `.filter-bar`. |
| **DICOM Analysis Viewer** | Light Redwood toolbar & W/L sliders above a pure `#000000` viewport well with `#211E1C` pane headers & monospace HUD + bottom Patient Case slice strip. | Mouse wheel zoom, drag pan, pinch zoom, keyboard `+`/`-`/`0`/Arrows/`[`/`]`/`V`/`?`; `requestAnimationFrame` maintains 60 fps. | Rejected OOD inputs display Original MRI only and hide all tumor labels/overlays. |
| **Native SVG Charts** | Semantic-token SVGs (`role="img"`, `<title>`, `<desc>`) using enterprise cobalt `#3A589E` & Redwood series palette, each paired with a **"View as table"** toggle. | Toggle button updates `aria-pressed` and swaps cleanly to an accessible `.data-table`. | Missing metrics render designed empty state rather than blank containers. |

---

## 4. Accessibility Requirements (WCAG 2.2 AA)

1. **Contrast (SC 1.4.3, 1.4.11):** All text pairs **must** meet `>= 4.5:1` and UI/focus indicators **must** meet `>= 3.0:1`, audited automatically across 19 pairs by `scripts/check_contrast.py`.
2. **Focus Appearance & Not Obscured (SC 2.4.7, 2.4.11, 2.4.13):** `:focus-visible` **must** render a `2px` outline with `2px` offset (`#3A589E` on light surfaces = `7.0:1`; `#93B4F5` inside `#211E1C` dark chrome = `8.3:1`), plus `scroll-margin-top: 68px` so sticky headers never obscure focused controls.
3. **Target Size (SC 2.5.8):** All interactive controls **must** meet `>= 24×24 px` (buttons `28–34px`, tabs `36px`).
4. **Landmarks & Keyboard Workflow:** `lang="en"`, skip link, `<header>`, `<nav>`, `<main tabindex="-1">`, hash-router focus management, and complete keyboard operation of the DICOM viewer.
5. **Dynamic Matrix Legibility:** Confusion matrix cells **must** compute WCAG relative luminance dynamically and choose `#161513` vs `#FFFFFF` so every cell achieves `>= 4.5:1` contrast regardless of cell proportion.

---

## 5. Content and Tone Standards

- **Tone:** Concise, technical, objective, and transparent about limitations and negative experimental results.
- **Action Naming:** Every button/link **must** state the exact outcome (`Download PDF`, `View as table`, `Open analysis workstation`, `Reset`).
- **Evidence Formatting:** Metrics **must** pair exact values with units, sample sizes (`n`), and confidence intervals (`95% CI`) where available.
- **Example (Good):** *"Validation-fitted temperature scaling (T = 1.4271) lowers unseen test ECE from 0.04227 to 0.02597 (n = 480)."*
- **Example (Prohibited):** *"Blazing fast AI! Click here to see awesome accuracy."*

---

## 6. Anti-Patterns & Migration Notes

### Prohibited Implementations
- Raw hex colors embedded in component JS instead of semantic CSS variables.
- Low-contrast warm stone (`#B0AEAB`) text placed on light `#FFFFFF` / `#FBF9F8` backgrounds (`#B0AEAB` **must** only be used for borders on light surfaces or secondary text on dark `#211E1C` / `#000000` surfaces).
- Hidden or suppressed `:focus-visible` rings.
- External CDN font/CSS/JS URLs, `innerHTML`, `eval`, or unvalidated image data URLs.
- Exposing tumor predictions when the OOD input gate rejects an image.

### Migration Notes (InternDicom Dark → Oracle Redwood Analytics Hybrid)
- Retained semantic variable aliases (`--ink`, `--paper`, `--panel`, `--rule`, `--accent`, `--viewer-bg`, etc.) so all seven views transition cleanly without changing functional JS logic.
- Scoped dark-chrome tokens inside `.topbar` and `.viewer-well` (`#211E1C` / `#000000` with `#FBF9F8` & `#B0AEAB` ink) while main analytical panels use `#FFFFFF` on `#FBF9F8` warm alabaster with `#161513` warm ink and `#3A589E` enterprise cobalt accents.
- Upgraded `heatMatrix()` in `app/static/js/charts.js` to compute exact per-cell WCAG luminance when choosing light vs dark cell labels.

---

## 7. QA Checklist

- [ ] `.\venv\Scripts\python.exe scripts/check_contrast.py` passes **19 / 19** WCAG 2.2 AA contrast pairs (`0` failures).
- [ ] `.\venv\Scripts\python.exe scripts/qa_static_checks.py` reports **0** security, offline URL, or accessibility violations.
- [ ] `.\venv\Scripts\python.exe -m pytest -q` passes all **49** automated tests.
- [ ] `.\venv\Scripts\python.exe scripts/check_metrics_consistency.py` reports **0** mismatches across docs and live APIs.
- [ ] `.\venv\Scripts\python.exe scripts/browser_qa.py` passes in Chrome and Edge across `1024×768`, `1366×768`, and `1920×1080` with `0` external requests, `0` console/404/overflow issues, and `~60 fps` viewer pan/zoom.
