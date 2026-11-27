# NeuroScan AI — InternDicom Precision Medical Imaging Design System

## 1. Context and Goals

**Design Intent:** Deliver a structured, dark-first precision DICOM medical-imaging interface for NeuroScan AI that pairs obsidian diagnostic surfaces (`#000000` / `#050607`), crisp clinical cyan interactivity (`#38BDF8`), `Mona Sans` tabular precision typography, and strict **WCAG 2.2 AA** keyboard-first accessibility across all seven offline workstation views.

- **Product Surface:** 100% offline local Flask SPA (`http://127.0.0.1:5000`) comprising a three-region DICOM Analysis workstation and six structured evidence/documentation views (`Overview`, `Performance`, `Reliability`, `Explainability`, `Failures`, `Model card`) plus `/design-system.html`.
- **Audience:** Students, instructors, examiners, and medical-AI researchers inspecting trustworthy ML metrics and reviewing 2D T1-CE brain MRI slices.
- **Hard Constraints:** Zero external CDN/font requests, zero unsafe DOM HTML sinks, mandatory educational disclaimer in top bar and PDF/JSON exports, and zero fabricated metrics.

---

## 2. Design Tokens and Foundations

All component styles **must** reference semantic CSS custom properties from `app/static/css/tokens.css` rather than raw hex values.

### 2.1 Color & Surface Tokens (Dark Precision DICOM Palette)

| Semantic Token | Alias | Value | Role | WCAG 2.2 AA Check |
| :--- | :--- | :--- | :--- | :--- |
| `--color-surface-base` | `--viewer-bg` | `#000000` | Deepest DICOM viewport & canvas void | Base dark surface |
| `--color-surface-strong` | `--paper` | `#050607` | Application shell background | Primary canvas |
| `--color-surface-panel` | `--panel` | `#0B0E13` | Cards, study list, findings panel, tables | Elevated panel |
| `--color-surface-elevated` | `--panel-alt` | `#11161F` | Table headers, segmented tracks, inputs, hover | Secondary surface |
| `--color-surface-subtle` | — | `#18202C` | Pressed states, subtle callouts | Interactive surface |
| `--color-border-subtle` | `--rule` | `#1E2736` | `1px` structural hairlines & table gridlines | Non-text divider |
| `--color-border-strong` | `--rule-strong` | `#324056` | Control borders, sliders, focused dividers | `>= 2.0` crisp edge |
| `--color-text-primary` | `--ink` | `#F2F5F9` | Primary headings, body copy, table numerals | `17.4:1` on panel |
| `--color-text-secondary` | `--ink-muted` | `#9BA8BC` | Secondary labels, captions, axis ticks | `7.9:1` on panel |
| `--color-text-tertiary` | — | `#7D8CA3` | Subtle metadata, secondary hints | `5.5:1` on panel |
| `--color-accent` | `--accent` | `#38BDF8` | Primary CTA fill, active indicator, primary plot series | `9.5:1` on panel |
| `--color-accent-hover` | `--accent-hover` | `#67E8F9` | Hover accent & high-visibility focus ring | `13.4:1` on panel |
| `--color-accent-active` | — | `#0EA5E9` | Tactile active button press | `7.5:1` with dark ink |
| `--color-accent-tint` | `--accent-tint` | `#0B2535` | Active study selection & selected table row | `7.7:1` with accent |
| `--color-text-on-accent` | — | `#050607` | Text/icons inside primary cyan buttons | `10.2:1` on accent |
| `--color-ok` / `--ok-tint` | `--ok` | `#34D399` / `#09261D` | Confident status, offline CPU ready, agreement | `8.4:1` on tint |
| `--color-warn` / `--warn-tint` | `--warn` | `#FBBF24` / `#291D06` | Unsure abstention, caution states | `9.5:1` on tint |
| `--color-bad` / `--bad-tint` | `--bad` | `#F87171` / `#2C0E11` | Rejected OOD input, error states, disagreement | `5.9:1` on tint |
| `--gt-overlay` | — | `#3DDC84` | Doctor-marked ground-truth tumor contour | `11.8:1` on `#000000` |
| `--pred-overlay` | — | `#F5B83D` | U-Net predicted tumor contour | `11.8:1` on `#000000` |

### 2.2 Typography Scale

- **Primary Family:** `--font-sans: "Mona Sans", "Helvetica Neue", Helvetica, Arial, "Segoe UI", system-ui, sans-serif` (offline local `@font-face` declaration with `font-display: swap`; zero network fetches).
- **Monospace:** `--font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace` (config hashes, CLI commands, pixel readouts).
- **Scale:** `xs=11px`, `sm=12px`, `md=13px`, `lg=13.33px`, `xl=14px` (base), `2xl=16px`, `3xl=20px`, `4xl=24px`.
- **Line Heights:** UI controls/tables `1.45`; base reading/editorial prose `28px` (`--line-height-prose: 28px`, capped at `75ch`).
- **Numeric Discipline:** All metrics, probabilities, coordinates, table numbers, and SVG axis values **must** use `font-variant-numeric: tabular-nums`.

### 2.3 Spacing, Radius & Motion Tokens

- **Spacing Scale:** `space-1=4px`, `space-2=7px`, `space-3=8px`, `space-4=10px`, `space-5=16px`, `space-6=18.5px`, `space-7=20px`, `space-8=24px`.
- **Radii:** `radius-xs=6px` (controls/buttons/inputs), `radius-sm=8px` (compact cards/toolbars/chips), `radius-md=12px` (panels/tables/viewer well), `radius-lg=50px` (status pills/health badge), `radius-pill=9999px` (dots/thumbs).
- **Motion:** `motion-instant=50ms` (active press), `motion-fast=100ms` (hover/focus border & fill), `motion-normal=200ms` (panel/tab/popover state). All motion **must** collapse to `0.01ms` under `@media (prefers-reduced-motion: reduce)`.

---

## 3. Component-Level Rules

Every interactive component **must** explicitly style and support all seven states: **default**, **hover**, **focus-visible** (`2px solid var(--focus-ring)` with `2px` offset), **active** (`50ms` tactile feedback), **disabled** (`opacity: 0.42`, `cursor: not-allowed`, no hover highlight), **loading** (`aria-busy="true"` skeleton or spinner-free status banner), and **error** (`--color-bad` border and `--bad-tint` fill with actionable message).

| Component Family | Anatomy & Variants | Interaction (Keyboard, Pointer, Touch) | Overflow, Long Content & Empty States |
| :--- | :--- | :--- | :--- |
| **Top Bar & Navigation** | `52px` sticky obsidian chrome (`--color-surface-panel`), brand mark, 7 route tabs, live `/api/health` pill, compact `Educational note` popover. | `Tab` linear order; `Enter`/`Space` activates links and popover; `Esc` closes popover and restores focus. | Horizontal tab scroll at `<960px`; zero horizontal page overflow down to `1024px`. |
| **Buttons** | `primary` (cyan fill `#38BDF8` + `#050607` ink), `secondary` (elevated surface + strong border), `quiet` (transparent hover surface). Sizes: default (`34px` min-height), `sm` (`28px`). | Pointer hover (`100ms`), active press (`50ms`), keyboard `Enter`/`Space`, `focus-visible` ring. | Action-verb labels only; `white-space: nowrap`; `flex-wrap: wrap` button groups. |
| **Status Tags & Pills** | Pill (`50px` radius) ALWAYS combining icon + text + color (`Confident`, `Unsure`, `Rejected`, `Agree`, `Disagree`, `Neutral`). | Non-interactive indicators (`role="status"` when live). | Never rely on color alone; contrast `>= 4.5:1` on tinted pill background. |
| **Data Tables** | Sticky `thead`, sortable column buttons (`aria-sort`), right-aligned tabular numeric columns, mandatory `<caption>`, optional row click/selection. | Click or `Enter`/`Space` on header sort buttons and selectable rows; `focus-visible` on rows. | Horizontal `.table-scroll` wrapper prevents viewport blow-out; missing data renders `createEmptyState`. |
| **Segmented Controls & Tabs** | Recessed track (`--color-surface-elevated`) with crisp active segment (`--color-accent-tint` + `--color-accent` border). | `aria-pressed` / `aria-selected` updated synchronously on click or `Enter`/`Space`. | Wrap cleanly inside `.section-head` on narrower screens. |
| **Radiological DICOM Viewer** | Light-weight dark toolbar + W/L & opacity sliders + `#000000` viewport well (2×2 grid or single panel) + HUD (pixel readout, approximate scale bar, `inferno` colorbar, outline legend) + Patient Case slice strip. | Mouse wheel zoom, drag pan, two-finger touch pinch, keyboard `+`/`-`/`0`/Arrows/`[`/`]`/`V`/`?`. `requestAnimationFrame` coalescing maintains 60 fps. | Rejected OOD inputs display Original MRI only and hide all tumor labels/overlays; empty state instructs source selection. |
| **Native SVG Charts** | Accessible `<svg role="img">` with `<title>`, `<desc>`, semantic `var(--...)` strokes/text, and paired **"View as table"** toggle button. | Toggle button is keyboard-focusable with `aria-pressed`; tabular view uses full `.data-table`. | Missing metric files render `createEmptyState` with exact CLI reproduction command. |
| **File Dropzones & Forms** | Dashed `1px` border (`--color-border-strong`), `12px` radius, dragover highlight (`--color-accent-tint`), accessible `role="button"` + hidden `<input type="file">`. | Click, `Enter`/`Space`, or pointer drag-and-drop; supports single slice (`<=5 MB`) and multi-slice batch (`2–40` files, `<=60 MB`). | Per-file magic-byte and size errors list cleanly inside `.upload-errors-list` without crashing valid slices. |

---

## 4. Accessibility Requirements (WCAG 2.2 AA)

Every criterion below **must** be verifiable in automated tests (`scripts/check_contrast.py`, `scripts/qa_static_checks.py`, `tests/test_qa_smoke.py`, `scripts/browser_qa.py`):

1. **Contrast (SC 1.4.3, 1.4.11):** All body and control text pairs **must** meet `>= 4.5:1`; graphical overlays, borders, and focus rings **must** meet `>= 3.0:1`. Verified by `scripts/check_contrast.py` across 19 token pairs.
2. **Focus Appearance & Not Obscured (SC 2.4.7, 2.4.11, 2.4.13):** `:focus-visible` **must** display a `2px solid #67E8F9` outline with `2px` offset (`14.3:1` vs `#050607`) and `scroll-margin-top: 72px` so sticky top bars never obscure focused elements.
3. **Target Size (SC 2.5.8):** Interactive controls **must** meet at least `24×24 px` minimum target size (default buttons `34px` height, compact buttons `28px`, nav tabs `52px`).
4. **Landmarks & Keyboard Navigation:** `lang="en"`, skip link (`Skip to main content`), `<header>`, `<nav>`, `<main tabindex="-1">`, focus transfer on hash route changes, and full keyboard operation of the DICOM viewer (`+`, `-`, `0`, Arrows, `[`, `]`, `V`, `?`, `Esc`).
5. **Non-Color Semantics & Chart Access:** Status tags **must** pair icon + label + color; every SVG chart **must** expose `<title>`, `<desc>`, and a keyboard-operable **"View as table"** toggle.
6. **Print Inversion:** `@media print` **must** invert dark obsidian surfaces to clean `#FFFFFF` paper and `#000000` ink so printed Overview and Model Card documents remain ink-efficient and legible.

---

## 5. Content and Tone Standards

- **Tone:** Concise, clinical, empirical, and honest. Never exaggerate accuracy or hide negative results.
- **Labels:** Use explicit action verbs (`Download PDF`, `View as table`, `Reset view`, `Trigger toast`), never vague actions (`Click here`, `Submit`, `OK`).
- **Metric Presentation:** Always attach units (`%`, `px`, `ms`, `mm² approx`), sample sizes (`n`), evaluation level (`Slice` vs `Patient`), and `95% CI` where computed.
- **Example (Good):** *"At confidence >= 92%, 96.3% of unseen test slices were classified correctly (n = 350)."*
- **Example (Prohibited):** *"99% AI Confidence Score! Click here to see magic results!"*

---

## 6. Anti-Patterns & Migration Notes

### Prohibited Implementations
- Raw hex colors scattered inside component JS or ad-hoc inline styles instead of semantic CSS variables.
- Low-contrast muted grey text (`< 4.5:1`) on dark `#050607` / `#0B0E13` panels.
- Removing or suppressing `:focus-visible` outlines.
- External CDN stylesheets, Google Fonts, icon packs, or analytics scripts.
- Unsafe DOM injection (`innerHTML`, `outerHTML`, `insertAdjacentHTML`, `eval`, `document.write`) or unvalidated image URLs.
- Displaying any tumor class label or probability when the OOD input gate rejects a file.

### Migration Notes (v1.0 Light Reading-Room → v1.1 InternDicom Dark Precision)
- Preserved legacy CSS custom property names (`--ink`, `--paper`, `--panel`, `--rule`, `--accent`, etc.) as aliases to the new semantic dark tokens so existing views migrate seamlessly without breaking class bindings.
- Migrated all native SVG charts in `app/static/js/charts.js` and the pipeline diagram in `app/static/js/views/overview.js` from hardcoded light hex fills (`#16202A`, `#FFFFFF`, `#E4E7EB`) to semantic CSS variables and dark-surface-tuned clinical series colors.
- Updated `app/static/css/print.css` to explicitly reset dark backgrounds and borders to white paper / black ink during printing.

---

## 7. QA Checklist

- [ ] `.\venv\Scripts\python.exe scripts/check_contrast.py` passes **100%** of WCAG 2.2 AA token pairs (`0` failures).
- [ ] `.\venv\Scripts\python.exe scripts/qa_static_checks.py` reports **0** security, offline URL, or accessibility violations.
- [ ] `.\venv\Scripts\python.exe -m pytest -q` passes all **49+** automated tests.
- [ ] `.\venv\Scripts\python.exe scripts/check_metrics_consistency.py` reports **0** metric mismatches across docs and live APIs.
- [ ] `.\venv\Scripts\python.exe scripts/browser_qa.py` passes in both **Chrome** and **Edge** across `1024×768`, `1366×768`, and `1920×1080` with `0` external requests, `0` console/page errors, `0` horizontal overflow, live patient-case E2E success, and `~60 fps` DICOM canvas pan/zoom.
