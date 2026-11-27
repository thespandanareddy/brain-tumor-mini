/* ==========================================================================
   NeuroScan AI — InternDicom Precision Design System Gallery Renderer
   Demonstrates every semantic token, type/spacing/radius/motion scale,
   and all 7 interactive component states using safe createElement builders.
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
    "InternDicom design system",
    "Dark precision DICOM medical-imaging tokens, Mona Sans scale, 50/100/200ms motion, and WCAG 2.2 AA interactive states.",
    [
      createButton({
        label: "Trigger toast",
        variant: "secondary",
        icon: "info",
        onClick: () => showToast("Offline DICOM workstation notification."),
      }),
      createButton({
        label: "Trigger error toast",
        variant: "quiet",
        icon: "alert",
        onClick: () => showToast("Simulated upload validation error.", true),
      }),
    ]
  )
);

// 1. Semantic Color & Surface Tokens
const tokens = [
  ["Surface base (DICOM void)", "--color-surface-base", "#000000"],
  ["Surface strong (shell)", "--color-surface-strong", "#050607"],
  ["Surface panel", "--color-surface-panel", "#0B0E13"],
  ["Surface elevated", "--color-surface-elevated", "#11161F"],
  ["Border strong", "--color-border-strong", "#324056"],
  ["Text primary", "--color-text-primary", "#F2F5F9"],
  ["Text secondary", "--color-text-secondary", "#9BA8BC"],
  ["Clinical cyan accent", "--color-accent", "#38BDF8"],
  ["Accent hover / Focus ring", "--color-accent-hover", "#67E8F9"],
  ["Status OK (Confident)", "--color-ok", "#34D399"],
  ["Status Warn (Unsure)", "--color-warn", "#FBBF24"],
  ["Status Bad (Rejected)", "--color-bad", "#F87171"],
  ["Doctor GT overlay", "--gt-overlay", "#3DDC84"],
  ["U-Net Pred overlay", "--pred-overlay", "#F5B83D"],
  ["Accent tint", "--color-accent-tint", "#0B2535"],
];

const swatchGrid = el("div", { className: "grid-3" });
for (const [name, cssVar, hex] of tokens) {
  const sw = el("div", { className: "panel panel-tight" }, [
    el("div", {
      style: `height:28px;background:var(${cssVar});border:1px solid var(--color-border-strong);border-radius:var(--radius-xs);margin-bottom:8px;`,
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

// 2. Typography, Spacing, Radius & Motion Scale
const typePanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "Mona Sans typography scale (11 / 12 / 13 / 13.33 / 14 / 16 / 20 / 24 px)", style: "margin-bottom:12px;" }),
  el("p", { style: "font-size:var(--font-size-4xl);font-weight:600;line-height:1.25;margin-bottom:8px;", text: "24px Page title — NeuroScan AI Precision DICOM" }),
  el("p", { style: "font-size:var(--font-size-3xl);font-weight:600;margin-bottom:8px;", text: "20px Section heading — Patient-level evaluation" }),
  el("p", { style: "font-size:var(--font-size-2xl);font-weight:600;margin-bottom:8px;", text: "16px Subsection heading — Calibration & OOD gate" }),
  el("p", { style: "font-size:var(--font-size-xl);margin-bottom:8px;", text: "14px Base body with tabular numerals: 90.62% slice (82.42% to 97.55%, n = 480)." }),
  el("p", { style: "font-size:var(--font-size-md);margin-bottom:8px;", className: "muted", text: "13px Control and data table cell copy." }),
  el("p", { style: "font-size:var(--font-size-sm);margin-bottom:6px;", className: "muted", text: "12px Caption, axis tick, and HUD annotation copy." }),
  el("p", { style: "font-size:var(--font-size-xs);margin-bottom:16px;", className: "muted", text: "11px Compact slice-strip index and keyboard keycap labels." }),
  el("p", {
    className: "serif-prose",
    text: "Long-form reading prose uses 28px line-height capped at 75 characters per line for comfortable scanning across the Overview abstract and Model Card.",
  }),
  el("div", { style: "margin-top:16px;" }, [
    createDefinitionList([
      ["Spacing tokens", "4px, 7px, 8px, 10px, 16px, 18.5px, 20px, 24px"],
      ["Radius tokens", "xs=6px (controls), sm=8px (cards), md=12px (panels), lg=50px (pills)"],
      ["Motion tokens", "instant=50ms (press), fast=100ms (hover), normal=200ms (panel)"],
    ]),
  ]),
]);
root.appendChild(typePanel);

// 3. Interactive Controls in Required States
const controlsPanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "Controls, status pills, inputs & states", style: "margin-bottom:12px;" }),
  el("div", { className: "btn-group", style: "margin-bottom:16px;" }, [
    createButton({ label: "Analyze study", variant: "primary", icon: "play" }),
    createButton({ label: "Download PDF", variant: "secondary", icon: "download" }),
    createButton({ label: "Reset view", variant: "quiet", icon: "reset" }),
    createButton({ label: "Disabled action", variant: "primary", disabled: true }),
    createButton({ label: "Disabled secondary", variant: "secondary", disabled: true }),
  ]),
  el("div", { className: "btn-group", style: "margin-bottom:16px;" }, [
    createStatusTag("confident"),
    createStatusTag("unsure"),
    createStatusTag("rejected"),
    createStatusTag("agree"),
    createStatusTag("disagree"),
    createStatusTag("neutral"),
  ]),
  el("div", { style: "margin-bottom:16px;" }, [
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
  caption: "Sortable sample table (tabular numerals, sticky obsidian header)",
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

// 7. Precision DICOM Viewport Surface Preview
const viewerPreview = el("div", { className: "viewer-well" }, [
  el("div", { className: "viewer-placeholder", style: "min-height:140px;" }, [
    svgIcon("grid", "icon-lg"),
    el("div", { text: "Pure #000000 DICOM viewport void with #F5B83D U-Net prediction and #3DDC84 doctor ground-truth outlines." }),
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
      title: "Precision DICOM viewport container",
      content: viewerPreview,
      caption: "Obsidian panel chrome (#0B0E13) frames pure black (#000000) diagnostic MRI viewports for zero glare.",
    }),
  ])
);
