/* ==========================================================================
   NeuroScan AI — Oracle Analytics Cloud / Redwood Design System Gallery
   Demonstrates every semantic token, OracleSansVF normalized scale, 7px
   radii, compact analytical spacing, and WCAG 2.2 AA states.
   ========================================================================== */

import {
  createButton,
  createDataTable,
  createDefinitionList,
  createEmptyState,
  createErrorState,
  createFigure,
  createPageHeader,
  createSegmentedControl,
  createSkeleton,
  createStatusTag,
  createTooltip,
  el,
  showToast,
  svgIcon,
} from "/static/js/ui.js";

const root = document.getElementById("ds-main");

root.appendChild(
  createPageHeader(
    "Oracle Redwood Analytics design system",
    "Warm espresso header (#211E1C), warm alabaster canvas (#FBF9F8), crisp white panels (#FFFFFF), enterprise cobalt (#3A589E), and #000000 DICOM viewport.",
    [
      createButton({
        label: "Trigger toast",
        variant: "secondary",
        icon: "info",
        onClick: () => showToast("Offline Oracle Analytics workstation notification."),
      }),
      createButton({
        label: "Trigger error toast",
        variant: "quiet",
        icon: "alert",
        onClick: () => showToast("Simulated validation error.", true),
      }),
    ]
  )
);

// 1. Semantic Color & Surface Tokens
const tokens = [
  ["Redwood raised chrome", "--color-surface-raised", "#211E1C"],
  ["DICOM viewport base", "--color-surface-base", "#000000"],
  ["Warm alabaster canvas", "--color-surface-canvas", "#FBF9F8"],
  ["Analytical panel surface", "--color-surface-panel", "#FFFFFF"],
  ["Warm stone subtle", "--color-surface-subtle", "#F4F1EE"],
  ["Warm stone border", "--color-border-strong", "#B0AEAB"],
  ["Primary warm ink", "--color-text-primary", "#161513"],
  ["Secondary stone ink", "--color-text-secondary", "#57534E"],
  ["Enterprise cobalt accent", "--color-accent", "#3A589E"],
  ["Cobalt hover", "--color-accent-hover", "#2C457E"],
  ["Cobalt selection tint", "--color-accent-tint", "#EEF2FA"],
  ["Status OK (Confident)", "--color-ok", "#1B6B46"],
  ["Status Warn (Unsure)", "--color-warn", "#8F4F06"],
  ["Status Bad (Rejected)", "--color-bad", "#A62626"],
  ["Doctor GT / U-Net overlays", "--gt-overlay", "#3DDC84 / #F5B83D"],
];

const swatchGrid = el("div", { className: "grid-3" });
for (const [name, cssVar, hex] of tokens) {
  const sw = el("div", { className: "panel panel-tight" }, [
    el("div", {
      style: `height:26px;background:var(${cssVar});border:1px solid var(--color-border-subtle);border-radius:var(--radius-xs);margin-bottom:8px;`,
    }),
    el("div", { style: "font-weight:600;font-size:13px;", text: name }),
    el("div", { className: "muted num", style: "font-size:12px;", text: `${cssVar}  ${hex}` }),
  ]);
  swatchGrid.appendChild(sw);
}
root.appendChild(
  el("section", { className: "section-block" }, [
    el("h2", { text: "Semantic palette tokens (WCAG 2.2 AA)", style: "margin-bottom:12px;" }),
    swatchGrid,
  ])
);

// 2. Typography, Spacing & Radius Scale
const typePanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "OracleSansVF normalized scale (11 / 12 / 13 / 14 / 15 / 18 / 20 / 24 px)", style: "margin-bottom:12px;" }),
  el("p", { style: "font-size:var(--font-size-4xl);font-weight:600;line-height:1.22;margin-bottom:6px;", text: "24px Page title — NeuroScan AI Analytics" }),
  el("p", { style: "font-size:var(--font-size-3xl);font-weight:600;margin-bottom:6px;", text: "20px Section heading — Patient-level evaluation" }),
  el("p", { style: "font-size:var(--font-size-2xl);font-weight:600;margin-bottom:6px;", text: "18px Subsection heading — Calibration & OOD gate" }),
  el("p", { style: "font-size:var(--font-size-base);margin-bottom:6px;", text: "14px Base analytical body with tabular numerals: 90.62% slice (82.42% to 97.55%, n = 480)." }),
  el("p", { style: "font-size:var(--font-size-md);margin-bottom:6px;", className: "muted", text: "13px Control and data table cell copy." }),
  el("p", { style: "font-size:var(--font-size-sm);margin-bottom:6px;", className: "muted", text: "12px Caption, axis tick, and HUD annotation copy." }),
  el("p", { style: "font-size:var(--font-size-xs);margin-bottom:12px;", className: "muted", text: "11px Compact slice-strip index and keyboard keycap labels." }),
  el("p", {
    className: "serif-prose",
    text: "Long-form analytical prose uses 15px size with generous line height capped at 75 characters per line across abstracts and the Model Card.",
  }),
  el("div", { style: "margin-top:14px;" }, [
    createDefinitionList([
      ["Compact spacing scale", "4px, 6px, 8px, 12px, 16px, 20px, 24px"],
      ["Normalized radius tokens", "xs=7px (from 7.17px), sm=8px, md=10px, pill=9999px"],
      ["Motion tokens", "instant=50ms, fast=100ms, normal=180ms (prefers-reduced-motion safe)"],
    ]),
  ]),
]);
root.appendChild(typePanel);

// 3. Controls & States
const controlsPanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "Controls, status pills, inputs & states", style: "margin-bottom:12px;" }),
  el("div", { className: "btn-group", style: "margin-bottom:14px;" }, [
    createButton({ label: "Analyze study", variant: "primary", icon: "play" }),
    createButton({ label: "Download PDF", variant: "secondary", icon: "download" }),
    createButton({ label: "Reset view", variant: "quiet", icon: "reset" }),
    createButton({ label: "Disabled primary", variant: "primary", disabled: true }),
    createButton({ label: "Disabled secondary", variant: "secondary", disabled: true }),
  ]),
  el("div", { className: "btn-group", style: "margin-bottom:14px;" }, [
    createStatusTag("confident"),
    createStatusTag("unsure"),
    createStatusTag("rejected"),
    createStatusTag("agree"),
    createStatusTag("disagree"),
    createStatusTag("neutral"),
  ]),
  el("div", { style: "margin-bottom:14px;" }, [
    createSegmentedControl(
      [
        { value: "grid", label: "Side-by-side" },
        { value: "single", label: "Single panel" },
      ],
      "grid",
      () => {},
      "Viewer layout mode"
    ),
  ]),
  el("div", { className: "filter-bar" }, [
    el("div", { className: "field" }, [
      el("label", { className: "field-label", for: "ds-select", text: "CAM method" }),
      el("select", { id: "ds-select", className: "select" }, [
        el("option", { value: "hirescam", text: "HiResCAM" }),
        el("option", { value: "gradcam", text: "Grad-CAM" }),
      ]),
    ]),
    el("div", { className: "field", style: "min-width:180px;" }, [
      el("label", { className: "field-label", for: "ds-slider", text: "Overlay opacity" }),
      el("input", { id: "ds-slider", className: "slider", type: "range", min: "0", max: "100", value: "72" }),
    ]),
    el("div", { className: "field" }, [
      el("span", { className: "field-label", text: "Keyboard-accessible tooltip" }),
      createTooltip("Hover or focus for ECE definition", "Expected Calibration Error measures weighted gap between confidence and accuracy across 15 equal-width bins."),
    ]),
  ]),
  el("div", { className: "dropzone", tabindex: "0", role: "button", "aria-label": "Sample drop area" }, [
    svgIcon("upload", "icon-lg"),
    el("div", { className: "dropzone-title", text: "Drop MRI slice or click to browse" }),
    el("div", { className: "dropzone-hint", text: "PNG, JPEG, BMP, TIFF, or Figshare .mat (max 5 MB per slice)" }),
  ]),
]);
root.appendChild(controlsPanel);

// 4. Local SVG Icons
const iconNames = [
  "upload", "play", "download", "reset", "zoom-in", "zoom-out", "layers",
  "alert", "check", "info", "file", "grid", "activity", "shield", "cpu", "help", "printer",
];
const iconRow = el("div", { className: "btn-group" });
for (const name of iconNames) {
  iconRow.appendChild(
    el("span", { className: "status-tag is-neutral" }, [svgIcon(name), el("span", { text: name })])
  );
}
root.appendChild(
  el("section", { className: "panel section-block" }, [
    el("h2", { text: "Local inline-SVG icon sprite (24px, 1.5px stroke)", style: "margin-bottom:12px;" }),
    iconRow,
  ])
);

// 5. Sortable Data Table & Definition List
const tableSample = createDataTable({
  caption: "Sortable analytical table (tabular numerals, sticky warm-stone header)",
  columns: [
    { key: "model", label: "Model" },
    { key: "slice_acc", label: "Slice accuracy (%)", numeric: true },
    { key: "patient_acc", label: "Patient accuracy (%)", numeric: true },
    { key: "n", label: "Test slices (n)", numeric: true },
  ],
  rows: [
    { model: "CustomCNN", slice_acc: 90.62, patient_acc: 94.29, n: 480 },
    { model: "MobileNetV2", slice_acc: 90.21, patient_acc: 94.29, n: 480 },
  ],
});

const defSample = el("div", { className: "panel" }, [
  el("h3", { text: "Definition list", style: "margin-bottom:12px;" }),
  createDefinitionList([
    ["Active classifier", "CustomCNN (360,051 parameters)"],
    ["Segmentation model", "EncoderUNet (MobileNetV2 encoder)"],
    ["Abstention threshold", "0.92 (selected on validation only)"],
    ["Calibration temperature", "1.4271"],
  ]),
]);

root.appendChild(el("section", { className: "grid-2 section-block" }, [tableSample, defSample]));

// 6. Empty, Error & Loading States
root.appendChild(
  el("section", { className: "grid-3 section-block" }, [
    createEmptyState("Metrics file not computed yet", "Generate cross-validation metrics to inspect fold dispersion.", ".\\venv\\Scripts\\python.exe cross_validate.py"),
    createErrorState("Inference service unavailable", "Flask backend did not respond on 127.0.0.1:5000. Restart app.py and retry.", () => {}),
    el("div", { className: "panel" }, [el("h3", { text: "Loading skeleton", style: "margin-bottom:12px;" }), createSkeleton(5)]),
  ])
);

// 7. Pure #000000 DICOM Viewport Container Preview
const viewerPreview = el("div", { className: "viewer-well" }, [
  el("div", { className: "viewer-placeholder", style: "min-height:140px;" }, [
    svgIcon("grid", "icon-lg"),
    el("div", { text: "Pure #000000 DICOM viewport void with #211E1C Redwood HUD, #F5B83D U-Net outline, and #3DDC84 doctor ground truth." }),
  ]),
  el("div", { className: "viewer-hud" }, [
    el("div", { className: "viewer-legend" }, [
      el("span", { className: "legend-item" }, [el("span", { className: "legend-swatch is-pred" }), "Predicted outline"]),
      el("span", { className: "legend-item" }, [el("span", { className: "legend-swatch is-gt" }), "Doctor ground truth"]),
    ]),
    el("span", { text: "Zoom 100%  |  Pixel (64, 64)" }),
  ]),
]);
root.appendChild(
  el("section", { className: "section-block" }, [
    createFigure({
      title: "Diagnostic MRI viewport inside Redwood analytics chrome",
      content: viewerPreview,
      caption: "Warm alabaster (#FBF9F8) and white (#FFFFFF) analytical panels frame the pure black (#000000) radiological viewport.",
    }),
  ])
);
