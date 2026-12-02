/* ==========================================================================
   NeuroScan AI — Pure HTML5 Canvas Reading-Room Radiological Viewer
   Zero libraries. Synchronized zoom/pan, live window/level brightness &
   contrast, overlay opacity, pixel readout, approximate scale bar, inferno
   colorbar, and 60fps requestAnimationFrame rendering.
   ========================================================================== */

import {
  clearChildren,
  createButton,
  createSegmentedControl,
  el,
  isValidImageUrl,
  svgIcon,
} from "/static/js/ui.js";

// Perceptual Inferno colormap control points (matplotlib inferno 0..1)
const INFERNO_STOPS = [
  [0.0, 0, 0, 4],
  [0.14, 27, 12, 65],
  [0.29, 74, 12, 107],
  [0.43, 120, 28, 109],
  [0.57, 165, 44, 96],
  [0.71, 207, 68, 70],
  [0.86, 237, 105, 37],
  [0.95, 251, 155, 6],
  [1.0, 252, 255, 164],
];

function drawInfernoColorbar(canvas) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;
  const imgData = ctx.createImageData(w, h);
  for (let x = 0; x < w; x++) {
    const t = w > 1 ? x / (w - 1) : 0;
    let r = 0;
    let g = 0;
    let b = 0;
    for (let i = 0; i < INFERNO_STOPS.length - 1; i++) {
      const a = INFERNO_STOPS[i];
      const c = INFERNO_STOPS[i + 1];
      if (t >= a[0] && t <= c[0]) {
        const u = (t - a[0]) / Math.max(1e-6, c[0] - a[0]);
        r = Math.round(a[1] + (c[1] - a[1]) * u);
        g = Math.round(a[2] + (c[2] - a[2]) * u);
        b = Math.round(a[3] + (c[3] - a[3]) * u);
        break;
      }
    }
    for (let y = 0; y < h; y++) {
      const idx = (y * w + x) * 4;
      imgData.data[idx] = r;
      imgData.data[idx + 1] = g;
      imgData.data[idx + 2] = b;
      imgData.data[idx + 3] = 255;
    }
  }
  ctx.putImageData(imgData, 0, 0);
}

function loadValidatedImage(dataUrl) {
  return new Promise((resolve) => {
    if (!isValidImageUrl(dataUrl)) {
      resolve(null);
      return;
    }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = dataUrl;
  });
}

export function createRadiologyViewer(containerEl, { onSliceNav = null } = {}) {
  const state = {
    layout: "grid", // "grid" | "single"
    singlePanel: "original",
    zoom: 1.0,
    panX: 0,
    panY: 0,
    brightness: 0, // -60..60
    contrast: 1.0, // 0.5..2.0
    opacity: 0.72, // 0..1
    slice: null,
    images: {
      original: null,
      heatmap: null,
      outline: null,
      gt: null,
    },
    rawPixels: null,
    imgW: 0,
    imgH: 0,
    offscreenBase: document.createElement("canvas"),
    baseDirty: true,
    rafId: null,
    isInteracting: false,
    settleTimer: null,
    cursorText: "Move cursor over MRI for pixel intensity",
  };

  let paneCanvases = [];
  let activePointers = new Map();
  let pinchStartDist = null;
  let pinchStartZoom = 1.0;
  let dragStart = null;

  // Build chrome: toolbar + sliders + dark viewer well
  const root = el("div", { className: "viewer-column" });
  const toolbar = el("div", { className: "viewer-toolbar" });
  const controlsRow = el("div", { className: "viewer-controls-row" });
  const well = el("div", { className: "viewer-well" });
  const gridEl = el("div", { className: "viewer-grid" });
  const hudEl = el("div", { className: "viewer-hud" });

  // Toolbar controls
  const zoomReadout = el("span", {
    className: "num",
    style: "font-size:12px;color:var(--ink-muted);min-width:44px;text-align:center;",
    text: "100%",
  });

  const singleSelect = el(
    "select",
    {
      className: "select hidden",
      "aria-label": "Single view panel",
      onChange: (e) => {
        state.singlePanel = e.target.value;
        rebuildPanes();
        scheduleRender();
      },
    },
    []
  );

  const layoutControl = createSegmentedControl(
    [
      { value: "grid", label: "Side-by-side" },
      { value: "single", label: "Single view" },
    ],
    "grid",
    (val) => {
      state.layout = val;
      singleSelect.classList.toggle("hidden", val !== "single");
      rebuildPanes();
      scheduleRender();
    },
    "Viewer layout"
  );

  // Keyboard shortcuts popover
  const shortcutsWrap = el("div", { className: "shortcuts-wrap" });
  const shortcutsPopover = el("div", {
    className: "shortcuts-popover hidden",
    role: "dialog",
    "aria-label": "Viewer keyboard shortcuts",
  }, [
    el("div", { style: "font-weight:600;margin-bottom:6px;", text: "Viewer keyboard shortcuts" }),
    ...[
      ["Zoom in / out", "+ / -"],
      ["Reset zoom & W/L", "0"],
      ["Pan image", "Arrow keys"],
      ["Previous / next slice", "[ / ] or Left / Right"],
      ["Toggle grid / single", "V"],
      ["Close popovers", "Esc"],
    ].map(([desc, keyText]) =>
      el("div", { className: "shortcut-row" }, [
        el("span", { text: desc }),
        el("kbd", { text: keyText }),
      ])
    ),
  ]);

  const helpBtn = createButton({
    label: "?",
    variant: "secondary",
    size: "sm",
    ariaLabel: "Show keyboard shortcuts",
    onClick: (e) => {
      e.stopPropagation();
      const isHidden = shortcutsPopover.classList.contains("hidden");
      shortcutsPopover.classList.toggle("hidden", !isHidden);
      helpBtn.setAttribute("aria-expanded", isHidden ? "true" : "false");
    },
  });
  helpBtn.setAttribute("aria-expanded", "false");
  shortcutsWrap.appendChild(helpBtn);
  shortcutsWrap.appendChild(shortcutsPopover);

  const toolbarLeft = el("div", { className: "viewer-toolbar-group" }, [layoutControl, singleSelect]);
  const toolbarRight = el("div", { className: "viewer-toolbar-group" }, [
    createButton({
      label: "",
      icon: "zoom-out",
      variant: "secondary",
      size: "sm",
      ariaLabel: "Zoom out",
      onClick: () => setZoom(state.zoom / 1.25),
    }),
    zoomReadout,
    createButton({
      label: "",
      icon: "zoom-in",
      variant: "secondary",
      size: "sm",
      ariaLabel: "Zoom in",
      onClick: () => setZoom(state.zoom * 1.25),
    }),
    createButton({
      label: "Reset",
      icon: "reset",
      variant: "secondary",
      size: "sm",
      onClick: () => resetView(),
    }),
    shortcutsWrap,
  ]);
  toolbar.appendChild(toolbarLeft);
  toolbar.appendChild(toolbarRight);

  // Sliders row: Brightness, Contrast, Overlay opacity
  const brightVal = el("span", { className: "num", text: "0" });
  const brightInput = el("input", {
    type: "range",
    className: "slider",
    min: "-60",
    max: "60",
    step: "2",
    value: "0",
    "aria-label": "Window level brightness",
    onInput: (e) => {
      state.brightness = Number(e.target.value);
      brightVal.textContent = String(state.brightness);
      state.baseDirty = true;
      scheduleRender();
    },
  });

  const contrastVal = el("span", { className: "num", text: "1.00x" });
  const contrastInput = el("input", {
    type: "range",
    className: "slider",
    min: "0.5",
    max: "2.0",
    step: "0.05",
    value: "1.0",
    "aria-label": "Window width contrast",
    onInput: (e) => {
      state.contrast = Number(e.target.value);
      contrastVal.textContent = `${state.contrast.toFixed(2)}x`;
      state.baseDirty = true;
      scheduleRender();
    },
  });

  const opacityVal = el("span", { className: "num", text: "72%" });
  const opacityInput = el("input", {
    type: "range",
    className: "slider",
    min: "0",
    max: "100",
    step: "2",
    value: "72",
    "aria-label": "Overlay opacity",
    onInput: (e) => {
      state.opacity = Number(e.target.value) / 100.0;
      opacityVal.textContent = `${e.target.value}%`;
      scheduleRender();
    },
  });

  controlsRow.appendChild(
    el("label", { className: "field" }, [
      el("span", { className: "field-label" }, [el("span", { text: "Level (brightness)" }), brightVal]),
      brightInput,
    ])
  );
  controlsRow.appendChild(
    el("label", { className: "field" }, [
      el("span", { className: "field-label" }, [el("span", { text: "Window (contrast)" }), contrastVal]),
      contrastInput,
    ])
  );
  controlsRow.appendChild(
    el("label", { className: "field" }, [
      el("span", { className: "field-label" }, [el("span", { text: "Overlay opacity" }), opacityVal]),
      opacityInput,
    ])
  );

  // HUD elements inside dark viewer well
  const pixelReadoutEl = el("span", { text: state.cursorText });
  const scaleWrap = el("span", { className: "scale-bar-wrap hidden" });
  const scaleLine = el("span", { className: "scale-bar-line", style: "width:40px;" });
  const scaleLabel = el("span", { text: "20 mm (approx)" });
  scaleWrap.appendChild(scaleLine);
  scaleWrap.appendChild(scaleLabel);

  const legendWrap = el("div", { className: "viewer-legend" });
  const predLegend = el("span", { className: "legend-item" }, [
    el("span", { className: "legend-swatch is-pred" }),
    el("span", { text: "Predicted U-Net" }),
  ]);
  const gtLegend = el("span", { className: "legend-item hidden" }, [
    el("span", { className: "legend-swatch is-gt" }),
    el("span", { text: "Doctor-marked" }),
  ]);
  const cbCanvas = el("canvas", { className: "colorbar-canvas", width: "72", height: "8", "aria-hidden": "true" });
  drawInfernoColorbar(cbCanvas);
  const camLegend = el("span", { className: "colorbar-strip" }, [
    el("span", { text: "CAM: Low" }),
    cbCanvas,
    el("span", { text: "High" }),
  ]);

  legendWrap.appendChild(camLegend);
  legendWrap.appendChild(predLegend);
  legendWrap.appendChild(gtLegend);

  hudEl.appendChild(pixelReadoutEl);
  hudEl.appendChild(scaleWrap);
  hudEl.appendChild(legendWrap);

  well.appendChild(gridEl);
  well.appendChild(hudEl);

  root.appendChild(toolbar);
  root.appendChild(controlsRow);
  root.appendChild(well);
  containerEl.appendChild(root);

  function clampPan() {
    if (state.zoom <= 1.001) {
      state.panX = 0;
      state.panY = 0;
      return;
    }
    const maxOffset = (state.zoom - 1.0) * 0.55;
    state.panX = Math.max(-maxOffset, Math.min(maxOffset, state.panX));
    state.panY = Math.max(-maxOffset, Math.min(maxOffset, state.panY));
  }

  function markInteracting() {
    state.isInteracting = true;
    if (state.settleTimer !== null) {
      window.clearTimeout(state.settleTimer);
    }
    state.settleTimer = window.setTimeout(() => {
      state.settleTimer = null;
      state.isInteracting = false;
      scheduleRender();
    }, 120);
  }

  function setZoom(nextZoom) {
    state.zoom = Math.max(1.0, Math.min(6.0, nextZoom));
    zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
    clampPan();
    markInteracting();
    scheduleRender();
  }

  function resetView() {
    state.zoom = 1.0;
    state.panX = 0;
    state.panY = 0;
    state.brightness = 0;
    state.contrast = 1.0;
    state.opacity = 0.72;
    brightInput.value = "0";
    brightVal.textContent = "0";
    contrastInput.value = "1.0";
    contrastVal.textContent = "1.00x";
    opacityInput.value = "72";
    opacityVal.textContent = "72%";
    zoomReadout.textContent = "100%";
    state.baseDirty = true;
    scheduleRender();
  }

  function updateOffscreenBase() {
    if (!state.images.original || !state.imgW || !state.imgH) return;
    const oc = state.offscreenBase;
    if (oc.width !== state.imgW || oc.height !== state.imgH) {
      oc.width = state.imgW;
      oc.height = state.imgH;
    }
    const octx = oc.getContext("2d");
    if (!octx) return;
    const b = state.brightness;
    const c = state.contrast;
    if (b === 0 && Math.abs(c - 1.0) < 1e-6) {
      octx.clearRect(0, 0, state.imgW, state.imgH);
      octx.drawImage(state.images.original, 0, 0, state.imgW, state.imgH);
      state.baseDirty = false;
      return;
    }
    if (!state.rawPixels) return;
    const src = state.rawPixels.data;
    const out = octx.createImageData(state.imgW, state.imgH);
    const dst = out.data;
    for (let i = 0; i < src.length; i += 4) {
      const v = (src[i] - 128) * c + 128 + b;
      const cl = v < 0 ? 0 : v > 255 ? 255 : v;
      dst[i] = cl;
      dst[i + 1] = cl;
      dst[i + 2] = cl;
      dst[i + 3] = 255;
    }
    octx.putImageData(out, 0, 0);
    state.baseDirty = false;
  }

  function updateScaleBar(canvasCssWidth) {
    const q = state.slice && state.slice.quantification;
    const spacingMm = q && q.pixel_spacing_mm_approx ? Number(q.pixel_spacing_mm_approx) : null;
    if (!spacingMm || !canvasCssWidth || !state.images.original) {
      scaleWrap.classList.add("hidden");
      return;
    }
    // 128x128 model grid corresponds to ~250.88 mm FOV
    const fovMm = 128.0 * spacingMm;
    const pxPerMm = (canvasCssWidth * state.zoom) / fovMm;
    const candidatesMm = [5, 10, 20, 40, 50];
    let chosenMm = 20;
    for (const mm of candidatesMm) {
      const px = mm * pxPerMm;
      if (px >= 28 && px <= 96) {
        chosenMm = mm;
        break;
      }
    }
    const barPx = Math.max(16, Math.min(120, Math.round(chosenMm * pxPerMm)));
    scaleLine.style.width = `${barPx}px`;
    scaleLabel.textContent = `${chosenMm} mm (approx)`;
    scaleWrap.classList.remove("hidden");
  }

  function renderNow() {
    state.rafId = null;
    if (!state.images.original || !paneCanvases.length) return;
    if (state.baseDirty) {
      updateOffscreenBase();
    }

    let firstCssW = 0;
    for (const item of paneCanvases) {
      const { canvas, kind } = item;
      const rect = canvas.getBoundingClientRect();
      const cssW = Math.max(128, Math.round(rect.width || 256));
      const cssH = Math.max(128, Math.round(rect.height || 256));
      if (!firstCssW) firstCssW = cssW;

      const baseDpr = state.isInteracting
        ? (window.devicePixelRatio || 1)
        : Math.max(window.devicePixelRatio || 1, 2);
      const dpr = Math.min(baseDpr, 2);
      const targetW = Math.round(cssW * dpr);
      const targetH = Math.round(cssH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) continue;
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = "#000000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Compute centered square image transform with synchronized zoom & pan
      const side = Math.min(canvas.width, canvas.height);
      const drawW = side * state.zoom;
      const drawH = side * state.zoom;
      const cx = canvas.width / 2 + state.panX * side;
      const cy = canvas.height / 2 + state.panY * side;
      const dx = cx - drawW / 2;
      const dy = cy - drawH / 2;

      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = state.isInteracting ? "medium" : "high";
      ctx.drawImage(state.offscreenBase, dx, dy, drawW, drawH);

      if (kind === "heatmap" && state.images.heatmap) {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(state.images.heatmap, dx, dy, drawW, drawH);
      } else if (kind === "outline" && state.images.outline) {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(state.images.outline, dx, dy, drawW, drawH);
      } else if (kind === "gt" && state.images.gt) {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(state.images.gt, dx, dy, drawW, drawH);
      }
      ctx.restore();
    }
    updateScaleBar(firstCssW);
  }

  function scheduleRender() {
    if (state.rafId !== null) return;
    state.rafId = window.requestAnimationFrame(renderNow);
  }

  function getAvailablePanels() {
    if (!state.slice) return [];
    const panels = [{ kind: "original", title: "Original MRI" }];
    if (state.slice.status === "rejected" || state.slice.status === "error") {
      return panels;
    }
    const camName = (state.slice.explanation_method || "CAM").toUpperCase();
    if (state.images.heatmap) {
      panels.push({ kind: "heatmap", title: `Explanation (${camName})` });
    }
    if (state.images.outline) {
      panels.push({ kind: "outline", title: "Predicted outline (U-Net)" });
    }
    if (state.slice.is_sample && state.images.gt) {
      panels.push({ kind: "gt", title: "Doctor-marked outline (GT)" });
    }
    return panels;
  }

  function updateCursorReadout(e, canvas) {
    if (!state.rawPixels || !state.imgW || !state.imgH) return;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const localX = e.clientX - rect.left;
    const localY = e.clientY - rect.top;
    const side = Math.min(rect.width, rect.height);
    const drawSide = side * state.zoom;
    const cx = rect.width / 2 + state.panX * side;
    const cy = rect.height / 2 + state.panY * side;
    const nx = (localX - (cx - drawSide / 2)) / drawSide;
    const ny = (localY - (cy - drawSide / 2)) / drawSide;

    if (nx < 0 || nx >= 1 || ny < 0 || ny >= 1) {
      pixelReadoutEl.textContent = "Cursor outside slice bounds";
      return;
    }
    const px = Math.min(state.imgW - 1, Math.max(0, Math.floor(nx * state.imgW)));
    const py = Math.min(state.imgH - 1, Math.max(0, Math.floor(ny * state.imgH)));
    const idx = (py * state.imgW + px) * 4;
    const rawVal = state.rawPixels.data[idx];
    // Report coordinates in 128x128 canonical model grid for consistency with centroid
    const mx = Math.floor(nx * 128);
    const my = Math.floor(ny * 128);
    pixelReadoutEl.textContent = `Pixel (${mx}, ${my}) | ${state.imgW}x${state.imgH} | Intensity ${rawVal}/255`;
  }

  function bindStageEvents(stageEl, canvas) {
    stageEl.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
        setZoom(state.zoom * factor);
      },
      { passive: false }
    );

    stageEl.addEventListener("pointerdown", (e) => {
      stageEl.setPointerCapture(e.pointerId);
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (activePointers.size === 2) {
        const pts = Array.from(activePointers.values());
        pinchStartDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        pinchStartZoom = state.zoom;
        dragStart = null;
      } else {
        dragStart = {
          x: e.clientX,
          y: e.clientY,
          panX: state.panX,
          panY: state.panY,
          side: Math.min(stageEl.clientWidth || 256, stageEl.clientHeight || 256),
        };
        stageEl.classList.add("is-panning");
      }
    });

    stageEl.addEventListener("pointermove", (e) => {
      updateCursorReadout(e, canvas);
      if (!activePointers.has(e.pointerId)) return;
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

      if (activePointers.size === 2 && pinchStartDist) {
        const pts = Array.from(activePointers.values());
        const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (pinchStartDist > 4) {
          setZoom(pinchStartZoom * (dist / pinchStartDist));
        }
        return;
      }
      if (dragStart && state.zoom > 1.001) {
        const dx = (e.clientX - dragStart.x) / Math.max(64, dragStart.side);
        const dy = (e.clientY - dragStart.y) / Math.max(64, dragStart.side);
        state.panX = dragStart.panX + dx;
        state.panY = dragStart.panY + dy;
        clampPan();
        markInteracting();
        scheduleRender();
      }
    });

    const endPointer = (e) => {
      activePointers.delete(e.pointerId);
      if (activePointers.size < 2) pinchStartDist = null;
      if (activePointers.size === 0) {
        dragStart = null;
        stageEl.classList.remove("is-panning");
      }
    };
    stageEl.addEventListener("pointerup", endPointer);
    stageEl.addEventListener("pointercancel", endPointer);

    stageEl.addEventListener("keydown", (e) => {
      const step = 0.08;
      if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        setZoom(state.zoom * 1.2);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        setZoom(state.zoom / 1.2);
      } else if (e.key === "0") {
        e.preventDefault();
        resetView();
      } else if (e.key === "ArrowUp" && state.zoom > 1.001) {
        e.preventDefault();
        state.panY += step;
        clampPan();
        scheduleRender();
      } else if (e.key === "ArrowDown" && state.zoom > 1.001) {
        e.preventDefault();
        state.panY -= step;
        clampPan();
        scheduleRender();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        if (state.zoom > 1.001) {
          state.panX += step;
          clampPan();
          scheduleRender();
        } else if (onSliceNav) {
          onSliceNav(-1);
        }
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        if (state.zoom > 1.001) {
          state.panX -= step;
          clampPan();
          scheduleRender();
        } else if (onSliceNav) {
          onSliceNav(1);
        }
      }
    });
  }

  function rebuildPanes() {
    clearChildren(gridEl);
    paneCanvases = [];

    if (!state.slice || !state.images.original) {
      gridEl.className = "viewer-grid is-single";
      gridEl.appendChild(
        el("div", { className: "viewer-placeholder" }, [
          svgIcon("grid", "icon-lg"),
          el("div", { style: "font-weight:600;color:var(--viewer-ink);", text: "Select a curated patient study, sample slice, or upload MRI files" }),
          el("p", {
            style: "max-width:44ch;font-size:13px;",
            text: "Supports synchronized pan/zoom, window/level adjustment, CAM saliency overlay, U-Net predicted tumor contour, and doctor-marked ground truth on unseen test studies.",
          }),
        ])
      );
      return;
    }

    const available = getAvailablePanels();
    // Refresh single-panel dropdown options
    clearChildren(singleSelect);
    for (const p of available) {
      const opt = el("option", { value: p.kind, text: p.title });
      if (p.kind === state.singlePanel) opt.selected = true;
      singleSelect.appendChild(opt);
    }
    if (!available.some((p) => p.kind === state.singlePanel)) {
      state.singlePanel = available[0].kind;
      singleSelect.value = state.singlePanel;
    }

    const visible =
      state.layout === "single" || available.length === 1
        ? available.filter((p) => p.kind === state.singlePanel)
        : available;

    gridEl.className = visible.length === 1 ? "viewer-grid is-single" : "viewer-grid";

    gtLegend.classList.toggle("hidden", !(state.slice.is_sample && state.images.gt));
    const isRejected = state.slice.status === "rejected" || state.slice.status === "error";
    predLegend.classList.toggle("hidden", isRejected || !state.images.outline);
    camLegend.classList.toggle("hidden", isRejected || !state.images.heatmap);

    for (const p of visible) {
      const canvas = el("canvas", {
        className: "viewer-canvas",
        role: "img",
        "aria-label": `${p.title} radiological viewport`,
      });
      const stage = el(
        "div",
        {
          className: "viewer-pane-stage",
          tabindex: "0",
          "aria-label": `${p.title}. Use plus or minus to zoom, arrow keys to pan, zero to reset.`,
        },
        [canvas]
      );
      bindStageEvents(stage, canvas);

      const pane = el("div", { className: "viewer-pane" }, [
        el("div", { className: "viewer-pane-head" }, [
          el("span", { style: "font-weight:600;", text: p.title }),
          el("span", {
            style: "color:var(--viewer-muted);",
            text: state.slice.filename || "",
          }),
        ]),
        stage,
      ]);
      gridEl.appendChild(pane);
      paneCanvases.push({ kind: p.kind, canvas, stage });
    }
  }

  async function setSlice(sliceData) {
    state.slice = sliceData;
    if (!sliceData || !sliceData.original_image) {
      state.images = { original: null, heatmap: null, outline: null, gt: null };
      state.rawPixels = null;
      rebuildPanes();
      return;
    }

    const [origImg, heatImg, outImg, gtImg] = await Promise.all([
      loadValidatedImage(sliceData.original_image),
      loadValidatedImage(sliceData.heatmap_rgba),
      loadValidatedImage(sliceData.outline_rgba),
      sliceData.is_sample ? loadValidatedImage(sliceData.ground_truth_rgba) : Promise.resolve(null),
    ]);

    state.images = {
      original: origImg,
      heatmap: heatImg,
      outline: outImg,
      gt: gtImg,
    };

    if (origImg) {
      state.imgW = origImg.naturalWidth || 256;
      state.imgH = origImg.naturalHeight || 256;
      const tmp = document.createElement("canvas");
      tmp.width = state.imgW;
      tmp.height = state.imgH;
      const tctx = tmp.getContext("2d");
      if (tctx) {
        tctx.drawImage(origImg, 0, 0);
        state.rawPixels = tctx.getImageData(0, 0, state.imgW, state.imgH);
      }
      state.baseDirty = true;
    }

    rebuildPanes();
    scheduleRender();
  }

  function showLoading(message = "Running local CPU inference...") {
    clearChildren(gridEl);
    paneCanvases = [];
    gridEl.className = "viewer-grid is-single";
    gridEl.appendChild(
      el("div", { className: "viewer-placeholder", "aria-busy": "true" }, [
        svgIcon("cpu", "icon-lg"),
        el("div", { style: "font-weight:600;color:var(--viewer-ink);", text: message }),
      ])
    );
  }

  // Global keyboard shortcuts when Analysis view is mounted
  function onDocKeydown(e) {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

    if (e.key === "Escape") {
      shortcutsPopover.classList.add("hidden");
      helpBtn.setAttribute("aria-expanded", "false");
      return;
    }
    if (e.key === "?") {
      const isHidden = shortcutsPopover.classList.contains("hidden");
      shortcutsPopover.classList.toggle("hidden", !isHidden);
      helpBtn.setAttribute("aria-expanded", isHidden ? "true" : "false");
      return;
    }
    if (!state.images.original) return;
    if (e.key === "[") {
      if (onSliceNav) onSliceNav(-1);
    } else if (e.key === "]") {
      if (onSliceNav) onSliceNav(1);
    } else if (e.key === "v" || e.key === "V") {
      const next = state.layout === "grid" ? "single" : "grid";
      state.layout = next;
      singleSelect.classList.toggle("hidden", next !== "single");
      const btns = layoutControl.querySelectorAll(".segmented-btn");
      for (const b of btns) {
        const match = b.dataset.val === next;
        b.classList.toggle("is-active", match);
        b.setAttribute("aria-pressed", match ? "true" : "false");
      }
      rebuildPanes();
      scheduleRender();
    } else if (e.key === "+" || e.key === "=") {
      setZoom(state.zoom * 1.2);
    } else if (e.key === "-" || e.key === "_") {
      setZoom(state.zoom / 1.2);
    } else if (e.key === "0") {
      resetView();
    } else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && document.activeElement.tagName !== "DIV") {
      if (onSliceNav) onSliceNav(e.key === "ArrowLeft" ? -1 : 1);
    }
  }

  function onDocClick(e) {
    if (!shortcutsPopover.classList.contains("hidden") && !shortcutsWrap.contains(e.target)) {
      shortcutsPopover.classList.add("hidden");
      helpBtn.setAttribute("aria-expanded", "false");
    }
  }

  const onResize = () => scheduleRender();
  document.addEventListener("keydown", onDocKeydown);
  document.addEventListener("click", onDocClick);
  window.addEventListener("resize", onResize);

  // Initial empty state
  rebuildPanes();

  // Expose controlled handle for Phase 14 pan/zoom frame-timing verification
  const handle = {
    setSlice,
    showLoading,
    setZoom,
    setPan(px, py) {
      state.panX = px;
      state.panY = py;
      clampPan();
      markInteracting();
      scheduleRender();
    },
    renderNow,
    resetView,
    destroy() {
      if (state.rafId !== null) window.cancelAnimationFrame(state.rafId);
      if (state.settleTimer !== null) window.clearTimeout(state.settleTimer);
      document.removeEventListener("keydown", onDocKeydown);
      document.removeEventListener("click", onDocClick);
      window.removeEventListener("resize", onResize);
      if (window.__neuroscanViewer === handle) {
        delete window.__neuroscanViewer;
      }
    },
  };
  window.__neuroscanViewer = handle;
  return handle;
}
