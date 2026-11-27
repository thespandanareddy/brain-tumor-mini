# NeuroScan AI — Phase 14 Quality Assurance Report

**Date:** 2026-11-26  
**Gate Script:** `.\check.ps1` (exit code `0`)  
**Browsers Verified:** Google Chrome (headless CDP) and Microsoft Edge (headless CDP) on Windows CPU-only localhost (`127.0.0.1`)

---

## 1. Summary of Checks Executed

| Check Area | Tool / Verification Method | Result | Measured Evidence |
| :--- | :--- | :--- | :--- |
| **Offline Isolation** | Live CDP network log (`scripts/browser_qa.py`) + static regex scan (`scripts/qa_static_checks.py`) | **PASS** | `81 / 81` HTTP requests strictly on `127.0.0.1` in Chrome and Edge; `0` external URLs in `app/static/` (excluding standard SVG/XLink `xmlns`). |
| **Frontend Security** | Static grep + pytest (`test_qa_smoke.py`) | **PASS** | `0` occurrences of `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `eval(`, `new Function`, or `document.write`. All dynamic image URLs regex-validated via `isValidImageUrl`. |
| **Backend Upload & Path Security** | `tests/test_split.py`, `tests/test_backend_v2.py`, `tests/test_qa_smoke.py` | **PASS** | Magic-byte signature verification for PNG/JPG/BMP/TIFF and HDF5 `.mat`; `5 MB` per-slice and `60 MB` patient-case limits enforced; path traversal blocked (`404`); live OOD gate rejects blank & noise PNGs with `status="rejected"` and `label=null`. |
| **Accessibility & Contrast** | `scripts/check_contrast.py` + `scripts/qa_static_checks.py` | **PASS** | `19 / 19` WCAG 2.2 AA token pairs passed (ratios `5.68:1` to `18.25:1`, focus ring `7.96:1`). Landmarks (`<header>`, `<nav>`, `<main>`), skip link, `lang="en"`, `:focus-visible`, `prefers-reduced-motion`, table captions, SVG `<title>`/`<desc>`, and "View as table" toggles on every SVG chart verified. |
| **Performance** | Browser Performance API (`scripts/browser_qa.py`) + `/predict` `inference_ms` | **PASS** | First load `563 ms` (Edge) / `599 ms` warm (`1075 ms` cold Chrome); canvas viewer pan/zoom hit **`60.2 fps`** (`16.6 ms` median frame) in Chrome and **`59.5–61.0 fps`** (`16.4–16.8 ms`) in Edge; `/predict` reports per-slice CPU `inference_ms`. |
| **Responsive Layout** | Headless Chrome & Edge across `1024x768`, `1366x768`, `1920x1080` on `/design-system.html` + all 7 SPA routes | **PASS** | `0` horizontal overflow issues (`scrollWidth <= innerWidth`), `0` console errors, `0` uncaught exceptions, `0` failed (`>=400`) HTTP responses; live curated patient case analysis completed end-to-end. |
| **Automated Test Suite** | `.\venv\Scripts\python.exe -m pytest -q` via `.\check.ps1` | **PASS** | **`49 passed`** (exceeding 35+ target), including full route smoke test, 14-metric API-vs-JSON equality check, and live OOD/patient-case end-to-end tests. |

---

## 2. Issues Found & Fixed During QA

1. **Runtime health-store typo (`app/static/js/main.js`):** Live CDP inspection caught `TypeError: appStore.set is not a function` inside `checkHealth()` because `store.js` exports `setState()`. Fixed to `appStore.setState(...)`, restoring live top-bar health updates and yielding `0` uncaught exceptions.
2. **Missing favicon 404 (`GET /favicon.ico`):** Live browser requests logged a `404` for `/favicon.ico`. Added a local inline-style SVG icon (`app/static/icons/favicon.svg`) linked from both `index.html` and `design-system.html`, yielding `0` failed requests.
3. **Self-hosted `.woff2` 404 prevention (`app/static/css/tokens.css`):** Commented out missing `.woff2` `url(...)` fallbacks while retaining `@font-face` with `local(...)` and `font-display: swap` so the app runs offline with zero 404 noise until optional font files are placed in `app/static/fonts/`.
4. **Comment string matched strict security grep (`app/static/js/ui.js`):** Removed the literal word `innerHTML` from the file header comment so raw-pattern security greps return strictly zero matches.

---

## 3. Known Caveats & Remaining Notes

- **Optional offline `.woff2` font files:** `OracleSansVF` `.woff2` is not bundled in Git; `app/static/fonts/README.txt` documents how to place it locally and uncomment its `url(...)` entry in `tokens.css`. Clean system sans fonts (`Segoe UI` / `Helvetica Neue`) render offline with zero 404 errors in the meantime.
- **Documentation metric consistency:** Hooked into `check.ps1` step `[4/4]` and activated in Phase 15 (`scripts/check_metrics_consistency.py`).
