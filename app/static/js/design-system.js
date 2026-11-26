/* ==========================================================================
   NeuroScan AI — Design System Gallery Renderer (Phase 9)
   Demonstrates every component in every state using safe DOM builders only.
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
    "Design system",
    "Reading-room workstation tokens, typography scale, icons, and interactive states.",
    [
      createButton({
        label: "Trigger toast",
        variant: "secondary",
        icon: "info",
        onClick: () => showToast("Offline workstation toast notification."),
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

// 1. Color tokens
const tokens = [
  ["Ink", "--ink", "#16202A"],
  ["Ink muted", "--ink-muted", "#4F5D6B"],
  ["Paper", "--paper", "#F4F5F6"],
  ["Panel", "--panel", "#FFFFFF"],
  ["Rule", "--rule", "#D9DDE1"],
  ["Accent", "--accent", "#0F5C7A"],
  ["Viewer bg", "--viewer-bg", "#0C0F12"],
  ["OK", "--ok", "#1E7B4F"],
  ["Warn", "--warn", "#A15C07"],
  ["Bad", "--bad", "#A32A2A"],
  ["GT overlay", "--gt-overlay", "#3DDC84"],
  ["Pred overlay", "--pred-overlay", "#F5B83D"],
];

const swatchGrid = el("div", { className: "grid-3" });
for (const [name, cssVar, hex] of tokens) {
  const sw = el("div", { className: "panel panel-tight" }, [
    el("div", {
      style: `height:28px;background:var(${cssVar});border:1px solid var(--rule);border-radius:2px;margin-bottom:8px;`,
    }),
    el("div", { style: "font-weight:600;font-size:13px;", text: name }),
    el("div", { className: "muted num", style: "font-size:12px;", text: `${cssVar}  ${hex}` }),
  ]);
  swatchGrid.appendChild(sw);
}
root.appendChild(el("section", { className: "section-block" }, [el("h2", { text: "Palette tokens", style: "margin-bottom:12px;" }), swatchGrid]));

// 2. Typography scale & Prose
const typePanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "Typography scale (12 / 13 / 14 / 16 / 20 / 28 px)", style: "margin-bottom:12px;" }),
  el("p", { style: "font-size:28px;font-weight:600;line-height:1.2;margin-bottom:8px;", text: "28px Page title — NeuroScan AI" }),
  el("p", { style: "font-size:20px;font-weight:600;margin-bottom:8px;", text: "20px Section heading — Statistical validation" }),
  el("p", { style: "font-size:16px;font-weight:600;margin-bottom:8px;", text: "16px Subsection heading — Patient-level aggregation" }),
  el("p", { style: "font-size:14px;margin-bottom:8px;", text: "14px Body text with tabular numerals: 90.62% (82.42% to 97.55%, n = 480)." }),
  el("p", { style: "font-size:13px;margin-bottom:8px;", className: "muted", text: "13px Control and table cell copy." }),
  el("p", { style: "font-size:12px;margin-bottom:16px;", className: "muted", text: "12px Caption and axis annotation text." }),
  el("p", {
    className: "serif-prose",
    text: "Source Serif 4 long-form prose capped at 75 characters per line for comfortable reading across abstracts and Model Card sections.",
  }),
]);
root.appendChild(typePanel);

// 3. Buttons, Status Tags, Segmented Control, Tabs, Form Controls, Tooltip
const controlsPanel = el("div", { className: "panel section-block" }, [
  el("h2", { text: "Controls, status tags, and inputs", style: "margin-bottom:12px;" }),
  el("div", { className: "btn-group", style: "margin-bottom:16px;" }, [
    createButton({ label: "Analyze study", variant: "primary", icon: "play" }),
    createButton({ label: "Download PDF", variant: "secondary", icon: "download" }),
    createButton({ label: "Reset view", variant: "quiet", icon: "reset" }),
    createButton({ label: "Disabled action", variant: "primary", disabled: true }),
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
      el("input", { id: "ds-slider", className: "slider", type: "range", min: "0", max: "100", value: "65" }),
    ]),
    el("div", { className: "field" }, [
      el("span", { className: "field-label", text: "Accessible tooltip" }),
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
  caption: "Sortable sample table (tabular numerals, sticky header)",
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

// 6. States & Figure
root.appendChild(
  el("section", { className: "grid-3 section-block" }, [
    createEmptyState("Metrics file not computed yet", "Generate cross-validation metrics to inspect fold dispersion.", ".\\venv\\Scripts\\python.exe cross_validate.py"),
    createErrorState("Inference service unavailable", "Flask backend did not respond on 127.0.0.1:5000. Restart app.py and retry.", () => {}),
    el("div", { className: "panel" }, [el("h3", { text: "Loading skeleton", style: "margin-bottom:12px;" }), createSkeleton(5)]),
  ])
);

const viewerPreview = el("div", { className: "viewer-well" }, [
  el("div", { className: "viewer-placeholder", style: "min-height:140px;" }, [
    svgIcon("grid", "icon-lg"),
    el("div", { text: "Dark reading-room viewer surface (#0C0F12) with #F5B83D prediction and #3DDC84 ground-truth outlines." }),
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
      title: "Figure component with dark viewer contrast",
      content: viewerPreview,
      caption: "Viewer well remains #0C0F12 while surrounding application chrome stays quiet light grey/white.",
    }),
  ])
);
