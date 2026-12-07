/* ==========================================================================
   NeuroScan AI — Pure HTML5 Canvas PACS Radiological Viewer + Neon HUD
   Zero external libraries. Features:
   - Default large single-scan PACS HUD view with neon leader arrow pointing
     to the detected tumor, Tumor Type + Confidence callout badge, orange ROI
     bounding frame, coral/pink U-Net polygon contour, cyan & emerald double-
     headed caliper arrows (mm), area pill (cm^2), and orientation angle arc.
   - One-click switch to 4-Panel Grid (Original MRI, CAM Heatmap, Predicted
     U-Net Outline, Doctor GT) + live toggles for HUD Arrows, CAM Glow, & GT.
   - Synchronized zoom/pan, live window/level brightness & contrast, overlay
     opacity, pixel readout, approximate scale bar, and 60fps rendering.
   ========================================================================== */

import {
  clearChildren,
  createButton,
  createSegmentedControl,
  el,
  isValidImageUrl,
  svgIcon,
} from "/static/js/ui.js";

const CLASS_DISPLAY = {
  meningioma: "MENINGIOMA",
  glioma: "GLIOMA",
  pituitary: "PITUITARY TUMOR",
};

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

/* ---------- Canvas Vector Helpers for PACS Neon HUD ---------- */

function roundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

function drawArrowHead(ctx, tipX, tipY, angleRad, headLen, headHalfW, fillColor) {
  ctx.save();
  ctx.translate(tipX, tipY);
  ctx.rotate(angleRad);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-headLen, -headHalfW);
  ctx.lineTo(-headLen * 0.78, 0);
  ctx.lineTo(-headLen, headHalfW);
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.restore();
}

function drawDoubleArrowLine(ctx, x1, y1, x2, y2, color, s) {
  const dist = Math.hypot(x2 - x1, y2 - y1);
  if (dist < 6 * s) return;
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const headLen = Math.min(9.5 * s, dist * 0.34);
  const headHalfW = headLen * 0.44;
  const nx = -Math.sin(ang);
  const ny = Math.cos(ang);
  const tickHalf = 4.5 * s;

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.0 * s;
  ctx.shadowColor = color;
  ctx.shadowBlur = 6 * s;

  // Main caliper shaft
  ctx.beginPath();
  ctx.moveTo(x1 + Math.cos(ang) * headLen * 0.55, y1 + Math.sin(ang) * headLen * 0.55);
  ctx.lineTo(x2 - Math.cos(ang) * headLen * 0.55, y2 - Math.sin(ang) * headLen * 0.55);
  ctx.stroke();

  // Crisp end ticks perpendicular to axis (classic PACS caliper marks)
  ctx.lineWidth = 1.6 * s;
  ctx.beginPath();
  ctx.moveTo(x1 - nx * tickHalf, y1 - ny * tickHalf);
  ctx.lineTo(x1 + nx * tickHalf, y1 + ny * tickHalf);
  ctx.moveTo(x2 - nx * tickHalf, y2 - ny * tickHalf);
  ctx.lineTo(x2 + nx * tickHalf, y2 + ny * tickHalf);
  ctx.stroke();

  // Filled double arrowheads
  drawArrowHead(ctx, x1, y1, ang + Math.PI, headLen, headHalfW, color);
  drawArrowHead(ctx, x2, y2, ang, headLen, headHalfW, color);
  ctx.restore();
}

function rectsOverlap(a, b, pad = 4) {
  return !(
    a.x + a.w + pad <= b.x ||
    b.x + b.w + pad <= a.x ||
    a.y + a.h + pad <= b.y ||
    b.y + b.h + pad <= a.y
  );
}

function clampRectToBounds(x, y, w, h, bounds) {
  const cx = Math.max(bounds.left, Math.min(bounds.right - w, x));
  const cy = Math.max(bounds.top, Math.min(bounds.bottom - h, y));
  return { x: cx, y: cy, w, h };
}

function pickBestRect(candidates, occupied, bounds, pad) {
  let best = null;
  let bestScore = Infinity;
  for (const cand of candidates) {
    const r = clampRectToBounds(cand.x, cand.y, cand.w, cand.h, bounds);
    let penalty = cand.priority || 0;
    for (const occ of occupied) {
      if (rectsOverlap(r, occ, pad)) {
        const ox = Math.max(0, Math.min(r.x + r.w, occ.x + occ.w) - Math.max(r.x, occ.x));
        const oy = Math.max(0, Math.min(r.y + r.h, occ.y + occ.h) - Math.max(r.y, occ.y));
        penalty += 10000 + ox * oy * (occ.weight || 1);
      }
    }
    if (penalty < bestScore) {
      bestScore = penalty;
      best = r;
    }
  }
  return best;
}

function drawGlassPill(ctx, rect, borderColor, text, textColor, s, { subtext = null, fontSize = 12.5 } = {}) {
  ctx.save();
  roundedRectPath(ctx, rect.x, rect.y, rect.w, rect.h, 6 * s);
  ctx.fillStyle = "rgba(6, 7, 13, 0.88)";
  ctx.shadowColor = borderColor;
  ctx.shadowBlur = 9 * s;
  ctx.fill();

  ctx.shadowBlur = 4 * s;
  ctx.lineWidth = 1.65 * s;
  ctx.strokeStyle = borderColor;
  ctx.stroke();
  ctx.shadowBlur = 0;

  ctx.textBaseline = "middle";
  if (subtext) {
    ctx.textAlign = "left";
    ctx.font = `700 ${9.2 * s}px "Segoe UI", system-ui, sans-serif`;
    ctx.fillStyle = borderColor;
    ctx.fillText(subtext, rect.x + 11 * s, rect.y + rect.h * 0.31);

    ctx.font = `700 ${fontSize * s}px "Bahnschrift", "Segoe UI", system-ui, sans-serif`;
    ctx.fillStyle = textColor;
    ctx.fillText(text, rect.x + 11 * s, rect.y + rect.h * 0.69);
  } else {
    ctx.textAlign = "center";
    ctx.font = `700 ${fontSize * s}px "Cascadia Mono", "Consolas", "Segoe UI", monospace`;
    ctx.fillStyle = textColor;
    ctx.fillText(text, rect.x + rect.w / 2, rect.y + rect.h / 2 + 0.5 * s);
  }
  ctx.restore();
}

function formatTumorTitle(label) {
  const key = String(label || "").toLowerCase();
  return CLASS_DISPLAY[key] || String(label || "UNKNOWN").toUpperCase();
}

function drawTumorHud(ctx, slice, sliceMeta, geom, canvasW, canvasH, dpr, { isCompact = false } = {}) {
  const { dx, dy, drawW, drawH } = geom;
  const s = dpr * (isCompact ? 0.72 : 1.0);
  const hud = slice && slice.hud;

  // Subtle corner DICOM/PACS telemetry (always safe)
  ctx.save();
  ctx.font = `500 ${10.5 * s}px "Cascadia Mono", "Consolas", monospace`;
  ctx.fillStyle = "rgba(196, 192, 224, 0.72)";
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  const sliceLabel =
    sliceMeta && sliceMeta.totalSlices > 1
      ? `Slice: ${sliceMeta.sliceIndex + 1}/${sliceMeta.totalSlices} · T1-CE MRI`
      : "Slice: 1/1 · T1-CE MRI";
  ctx.fillText(sliceLabel, 12 * s, canvasH - 10 * s);

  if (!isCompact) {
    const camTag = String((slice && slice.explanation_method) || "hirescam").toUpperCase();
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(192, 132, 252, 0.78)";
    ctx.fillText(`NEUROSCAN PACS HUD · ${camTag}`, 12 * s, 10 * s);

    if (hud && hud.source === "segmentation") {
      ctx.textBaseline = "bottom";
      ctx.textAlign = "right";
      ctx.fillStyle = "rgba(180, 176, 204, 0.65)";
      ctx.fillText("Scale approx. 0.49 mm/px", canvasW - 12 * s, canvasH - 10 * s);
    }
  }
  ctx.restore();

  // Safety: never draw tumor annotations on rejected / OOD scans
  if (!slice || slice.status === "rejected" || slice.status === "error") {
    if (slice && slice.status === "rejected" && !isCompact) {
      const msg = "NON-MRI / OOD REJECTED — NO TUMOR LABEL";
      ctx.save();
      ctx.font = `700 ${11.5 * s}px "Segoe UI", system-ui, sans-serif`;
      const tw = ctx.measureText(msg).width;
      const bw = tw + 24 * s;
      const bh = 28 * s;
      const r = { x: (canvasW - bw) / 2, y: 34 * s, w: bw, h: bh };
      drawGlassPill(ctx, r, "#FB7185", msg, "#FECDD3", s, { fontSize: 11 });
      ctx.restore();
    }
    return;
  }

  if (!hud || !hud.detected) return;

  const toX = (nx) => dx + nx * drawW;
  const toY = (ny) => dy + ny * drawH;

  const isUnsure = Boolean(slice.unsure);
  const isCamFallback = hud.source === "cam_focus";
  const heroColor = isUnsure ? "#FACC15" : "#F472B6";
  const boxColor = "#FB923C";
  const contourColor = "#FB7185";
  const majorColor = "#38BDF8";
  const minorColor = "#34D399";
  const areaColor = "#FACC15";

  // Tumor ROI bounding box in canvas pixels (lightly padded)
  const bb = hud.bbox_norm || { x_min: 0.4, y_min: 0.4, x_max: 0.6, y_max: 0.6 };
  const padPx = Math.max(8 * s, 0.022 * drawW);
  const bx1 = toX(bb.x_min) - padPx;
  const by1 = toY(bb.y_min) - padPx;
  const bx2 = toX(bb.x_max) + padPx;
  const by2 = toY(bb.y_max) + padPx;
  const bw = Math.max(18 * s, bx2 - bx1);
  const bh = Math.max(18 * s, by2 - by1);

  const cx = toX(hud.centroid_norm ? hud.centroid_norm.x : 0.5);
  const cy = toY(hud.centroid_norm ? hud.centroid_norm.y : 0.5);

  // 1. Orange PACS ROI Bounding Frame + corner brackets (signature reference aesthetic)
  ctx.save();
  ctx.fillStyle = "rgba(251, 146, 60, 0.045)";
  ctx.fillRect(bx1, by1, bw, bh);

  ctx.strokeStyle = boxColor;
  ctx.lineWidth = 1.65 * s;
  ctx.shadowColor = boxColor;
  ctx.shadowBlur = 7 * s;
  if (isCamFallback) {
    ctx.setLineDash([6 * s, 4 * s]);
  }
  ctx.strokeRect(bx1, by1, bw, bh);
  ctx.setLineDash([]);

  // Corner L-brackets
  const cornerLen = Math.min(13 * s, bw * 0.28, bh * 0.28);
  ctx.lineWidth = 2.6 * s;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(bx1, by1 + cornerLen);
  ctx.lineTo(bx1, by1);
  ctx.lineTo(bx1 + cornerLen, by1);
  // Top-right
  ctx.moveTo(bx2 - cornerLen, by1);
  ctx.lineTo(bx2, by1);
  ctx.lineTo(bx2, by1 + cornerLen);
  // Bottom-right
  ctx.moveTo(bx2, by2 - cornerLen);
  ctx.lineTo(bx2, by2);
  ctx.lineTo(bx2 - cornerLen, by2);
  // Bottom-left
  ctx.moveTo(bx1 + cornerLen, by2);
  ctx.lineTo(bx1, by2);
  ctx.lineTo(bx1, by2 - cornerLen);
  ctx.stroke();
  ctx.restore();

  // 2. Coral/Pink Geometric Tumor Contour Polygon
  if (Array.isArray(hud.contour_norm) && hud.contour_norm.length >= 3) {
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(toX(hud.contour_norm[0][0]), toY(hud.contour_norm[0][1]));
    for (let i = 1; i < hud.contour_norm.length; i++) {
      ctx.lineTo(toX(hud.contour_norm[i][0]), toY(hud.contour_norm[i][1]));
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(251, 113, 133, 0.14)";
    ctx.fill();
    ctx.strokeStyle = contourColor;
    ctx.lineWidth = 2.1 * s;
    ctx.shadowColor = contourColor;
    ctx.shadowBlur = 8 * s;
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.restore();
  }

  // 3. Double-Headed Caliper Measurement Arrows (Major in Cyan, Minor in Emerald)
  let majX1 = 0;
  let majY1 = 0;
  let majX2 = 0;
  let majY2 = 0;
  if (hud.major_axis) {
    majX1 = toX(hud.major_axis.x1);
    majY1 = toY(hud.major_axis.y1);
    majX2 = toX(hud.major_axis.x2);
    majY2 = toY(hud.major_axis.y2);
    drawDoubleArrowLine(ctx, majX1, majY1, majX2, majY2, majorColor, s);
  }

  let minX1 = 0;
  let minY1 = 0;
  let minX2 = 0;
  let minY2 = 0;
  if (hud.minor_axis && !isCompact) {
    minX1 = toX(hud.minor_axis.x1);
    minY1 = toY(hud.minor_axis.y1);
    minX2 = toX(hud.minor_axis.x2);
    minY2 = toY(hud.minor_axis.y2);
    drawDoubleArrowLine(ctx, minX1, minY1, minX2, minY2, minorColor, s);
  }

  // 4. Subtle Emerald Orientation Angle Indicator near top-right corner of ROI frame (matches photo)
  if (!isCompact && hud.angle_deg !== null && hud.angle_deg !== undefined && bw > 36 * s) {
    const ax = bx2 - Math.min(20 * s, bw * 0.25);
    const ay = by1;
    const rayLen = 24 * s;
    const rad = Math.max(0.22, Math.min(1.25, (Number(hud.angle_deg) * Math.PI) / 180));
    ctx.save();
    ctx.strokeStyle = minorColor;
    ctx.lineWidth = 1.7 * s;
    ctx.shadowColor = minorColor;
    ctx.shadowBlur = 5 * s;
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax - Math.sin(rad * 0.6) * rayLen, ay - Math.cos(rad * 0.6) * rayLen);
    ctx.moveTo(ax, ay);
    ctx.lineTo(ax + Math.sin(rad * 0.7) * rayLen, ay - Math.cos(rad * 0.7) * rayLen);
    ctx.stroke();

    ctx.setLineDash([3 * s, 3 * s]);
    ctx.beginPath();
    ctx.arc(ax, ay, 13 * s, -Math.PI * 0.78, -Math.PI * 0.22);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();
  }

  // 5. Collision-Aware Placement Engine for Callout Pills + Prominent Leader Arrow
  const bounds = {
    left: 10 * s,
    top: (isCompact ? 10 : 28) * s,
    right: canvasW - 10 * s,
    bottom: canvasH - 26 * s,
  };

  // Treat the tumor bounding box itself as a protected region so pills never cover the lesion
  const occupied = [{ x: bx1 - 4 * s, y: by1 - 4 * s, w: bw + 8 * s, h: bh + 8 * s, weight: 3.5 }];

  // 5A. HERO TUMOR TYPE + CONFIDENCE CALLOUT BADGE + LEADER ARROW
  const tumorName = formatTumorTitle(slice.label);
  const confVal =
    slice.calibrated_confidence !== null && slice.calibrated_confidence !== undefined
      ? slice.calibrated_confidence
      : slice.confidence;
  const confPct = confVal !== null && confVal !== undefined ? `${(Number(confVal) * 100).toFixed(1)}%` : "";
  const heroMain = confPct ? `${tumorName} · ${confPct}` : tumorName;
  const heroSub = isUnsure
    ? "UNSURE · REVIEW REQUIRED"
    : isCamFallback
      ? "AI FOCUS REGION"
      : "DETECTED BRAIN TUMOR";

  ctx.save();
  ctx.font = `700 ${13.5 * s}px "Bahnschrift", "Segoe UI", system-ui, sans-serif`;
  const mainW = ctx.measureText(heroMain).width;
  ctx.font = `700 ${9.2 * s}px "Segoe UI", system-ui, sans-serif`;
  const subW = ctx.measureText(heroSub).width;
  ctx.restore();

  const heroW = Math.max(mainW, subW) + 24 * s;
  const heroH = 44 * s;
  const gap = 28 * s;

  // Prefer open corners away from the tumor centroid
  const tumorOnLeft = cx < canvasW * 0.5;
  const tumorOnTop = cy < canvasH * 0.5;
  const heroCandidates = [
    // Opposite horizontal side, near top/upper-mid
    {
      x: tumorOnLeft ? Math.min(bounds.right - heroW, bx2 + gap) : Math.max(bounds.left, bx1 - gap - heroW),
      y: Math.max(bounds.top, by1 - heroH * 0.45),
      w: heroW,
      h: heroH,
      priority: 0,
    },
    // Top-left or Top-right open black corner (classic PACS callout spot)
    {
      x: tumorOnLeft ? bounds.right - heroW - 4 * s : bounds.left + 4 * s,
      y: bounds.top + 4 * s,
      w: heroW,
      h: heroH,
      priority: 5,
    },
    // Opposite vertical side
    {
      x: tumorOnLeft ? bounds.right - heroW - 4 * s : bounds.left + 4 * s,
      y: tumorOnTop ? bounds.bottom - heroH - 4 * s : bounds.top + 4 * s,
      w: heroW,
      h: heroH,
      priority: 12,
    },
    // Centered above ROI box
    {
      x: cx - heroW / 2,
      y: by1 - heroH - gap * 0.85,
      w: heroW,
      h: heroH,
      priority: 20,
    },
    // Centered below ROI box
    {
      x: cx - heroW / 2,
      y: by2 + gap * 0.85,
      w: heroW,
      h: heroH,
      priority: 25,
    },
  ];

  const heroRect = pickBestRect(heroCandidates, occupied, bounds, 8 * s);
  occupied.push({ ...heroRect, weight: 8 });

  // Compute leader arrow anchor on the hero badge edge closest to the tumor
  const heroMidX = heroRect.x + heroRect.w / 2;
  const heroMidY = heroRect.y + heroRect.h / 2;
  let startX = heroMidX;
  let startY = heroMidY;
  if (cx > heroRect.x + heroRect.w) {
    startX = heroRect.x + heroRect.w;
    startY = Math.max(heroRect.y + 8 * s, Math.min(heroRect.y + heroRect.h - 8 * s, cy));
  } else if (cx < heroRect.x) {
    startX = heroRect.x;
    startY = Math.max(heroRect.y + 8 * s, Math.min(heroRect.y + heroRect.h - 8 * s, cy));
  } else if (cy > heroRect.y + heroRect.h) {
    startY = heroRect.y + heroRect.h;
  } else {
    startY = heroRect.y;
  }

  // Target point on the tumor boundary facing the badge (so arrow points cleanly AT the tumor!)
  let targetX = cx;
  let targetY = cy;
  if (Array.isArray(hud.contour_norm) && hud.contour_norm.length >= 3) {
    let bestD = Infinity;
    for (const pt of hud.contour_norm) {
      const px = toX(pt[0]);
      const py = toY(pt[1]);
      const d = Math.hypot(px - startX, py - startY);
      if (d < bestD) {
        bestD = d;
        targetX = px;
        targetY = py;
      }
    }
    // Pull tip slightly inward toward centroid (3px) so arrowhead clearly touches lesion edge
    const pullAng = Math.atan2(cy - targetY, cx - targetX);
    targetX += Math.cos(pullAng) * 2.5 * s;
    targetY += Math.sin(pullAng) * 2.5 * s;
  }

  // Draw prominent glowing elbowed leader arrow pointing straight to the tumor!
  const kneeOffset = Math.min(22 * s, Math.abs(targetX - startX) * 0.32);
  const kneeX = startX + (targetX >= startX ? kneeOffset : -kneeOffset);
  const kneeY = startY;
  const tipAngle = Math.atan2(targetY - kneeY, targetX - kneeX);
  const arrowLen = 12 * s;
  const arrowHalfW = 5.4 * s;

  ctx.save();
  // Dark halo underneath arrow for razor-sharp contrast over bright skull bone
  ctx.strokeStyle = "rgba(0, 0, 0, 0.78)";
  ctx.lineWidth = 5.2 * s;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(startX, startY);
  ctx.lineTo(kneeX, kneeY);
  ctx.lineTo(targetX - Math.cos(tipAngle) * arrowLen * 0.5, targetY - Math.sin(tipAngle) * arrowLen * 0.5);
  ctx.stroke();

  // Luminous neon leader shaft
  ctx.strokeStyle = heroColor;
  ctx.lineWidth = 2.4 * s;
  ctx.shadowColor = heroColor;
  ctx.shadowBlur = 10 * s;
  ctx.beginPath();
  ctx.moveTo(startX, startY);
  ctx.lineTo(kneeX, kneeY);
  ctx.lineTo(targetX - Math.cos(tipAngle) * arrowLen * 0.45, targetY - Math.sin(tipAngle) * arrowLen * 0.45);
  ctx.stroke();

  // Crisp filled arrowhead
  drawArrowHead(ctx, targetX, targetY, tipAngle, arrowLen, arrowHalfW, heroColor);

  // Small luminous anchor dot on badge edge + concentric target dot at lesion
  ctx.fillStyle = "#FFFFFF";
  ctx.beginPath();
  ctx.arc(startX, startY, 2.8 * s, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = heroColor;
  ctx.lineWidth = 1.5 * s;
  ctx.beginPath();
  ctx.arc(targetX, targetY, 5.2 * s, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();

  // Draw the Hero Tumor Classification Pill on top of the arrow start
  drawGlassPill(ctx, heroRect, heroColor, heroMain, "#F8F7FC", s, {
    subtext: heroSub,
    fontSize: 13.5,
  });

  // 5B. MEASUREMENT CALLOUT PILLS (Major Diameter mm, Area cm^2, Minor Width mm, Angle deg)
  const measurePills = [];
  if (hud.major_axis && hud.major_axis.length_mm !== null) {
    measurePills.push({
      text: `${Number(hud.major_axis.length_mm).toFixed(1)}mm`,
      border: majorColor,
      ink: "#E0F2FE",
      anchorX: (majX1 + majX2) / 2,
      anchorY: (majY1 + majY2) / 2,
      prefer: "bottom",
    });
  }
  if (hud.area_cm2 !== null && hud.area_cm2 !== undefined) {
    const areaText =
      Number(hud.area_cm2) >= 0.1
        ? `${Number(hud.area_cm2).toFixed(2)}cm²`
        : `${Number(hud.area_mm2).toFixed(0)}mm²`;
    measurePills.push({
      text: areaText,
      border: areaColor,
      ink: "#FEF9C3",
      anchorX: cx,
      anchorY: by2,
      prefer: "bottom",
    });
  }
  if (!isCompact && hud.minor_axis && hud.minor_axis.length_mm !== null) {
    measurePills.push({
      text: `${Number(hud.minor_axis.length_mm).toFixed(1)}mm`,
      border: minorColor,
      ink: "#D1FAE5",
      anchorX: (minX1 + minX2) / 2,
      anchorY: (minY1 + minY2) / 2,
      prefer: "side",
    });
  }
  if (!isCompact && hud.angle_deg !== null && hud.angle_deg !== undefined && bw > 36 * s) {
    measurePills.push({
      text: `${Number(hud.angle_deg).toFixed(1)}°`,
      border: minorColor,
      ink: "#D1FAE5",
      anchorX: bx2 - Math.min(20 * s, bw * 0.25),
      anchorY: by1 - 16 * s,
      prefer: "top-right",
    });
  }

  for (const mp of measurePills) {
    ctx.save();
    ctx.font = `700 ${12 * s}px "Cascadia Mono", "Consolas", "Segoe UI", monospace`;
    const tw = ctx.measureText(mp.text).width;
    ctx.restore();
    const pw = tw + 18 * s;
    const ph = 24 * s;

    const cands =
      mp.prefer === "top-right"
        ? [
            { x: bx2 + 6 * s, y: by1 - ph - 4 * s, w: pw, h: ph, priority: 0 },
            { x: bx2 - pw, y: by1 - ph - 8 * s, w: pw, h: ph, priority: 5 },
            { x: bx1 - pw - 8 * s, y: by1 - ph - 4 * s, w: pw, h: ph, priority: 10 },
          ]
        : mp.prefer === "side"
          ? [
              { x: bx2 + 10 * s, y: cy - ph / 2, w: pw, h: ph, priority: 0 },
              { x: bx1 - pw - 10 * s, y: cy - ph / 2, w: pw, h: ph, priority: 4 },
              { x: cx - pw / 2, y: by2 + 10 * s, w: pw, h: ph, priority: 12 },
              { x: cx - pw / 2, y: by1 - ph - 10 * s, w: pw, h: ph, priority: 16 },
            ]
          : [
              { x: cx - pw / 2, y: by2 + 10 * s, w: pw, h: ph, priority: 0 },
              { x: cx - pw / 2, y: by2 + ph + 16 * s, w: pw, h: ph, priority: 4 },
              { x: bx1 - pw - 10 * s, y: by2 - ph, w: pw, h: ph, priority: 8 },
              { x: bx2 + 10 * s, y: by2 - ph, w: pw, h: ph, priority: 10 },
              { x: cx - pw / 2, y: by1 - ph - 10 * s, w: pw, h: ph, priority: 14 },
            ];

    const pr = pickBestRect(cands, occupied, bounds, 5 * s);
    occupied.push({ ...pr, weight: 5 });

    // Subtle thin leader connector from measurement pill to its caliper/box anchor if separated
    const pmx = pr.x + pr.w / 2;
    const pmy = pr.y + pr.h / 2;
    const sep = Math.hypot(pmx - mp.anchorX, pmy - mp.anchorY);
    if (sep > 18 * s && sep < 190 * s && mp.prefer !== "top-right") {
      ctx.save();
      ctx.strokeStyle = mp.border;
      ctx.globalAlpha = 0.65;
      ctx.lineWidth = 1.2 * s;
      ctx.setLineDash([3 * s, 3 * s]);
      ctx.beginPath();
      ctx.moveTo(pmx, pmy);
      ctx.lineTo(mp.anchorX, mp.anchorY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    drawGlassPill(ctx, pr, mp.border, mp.text, mp.ink, s, { fontSize: 12 });
  }
}

export function createRadiologyViewer(containerEl, { onSliceNav = null } = {}) {
  const state = {
    layout: "hud", // "hud" (default large PACS HUD scan) | "grid" (4-panel CAM/Mask/GT grid)
    showHud: true,
    showCamInHud: false,
    showGtInHud: false,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    brightness: 0, // -60..60
    contrast: 1.0, // 0.5..2.0
    opacity: 0.72, // 0..1
    slice: null,
    sliceMeta: { sliceIndex: 0, totalSlices: 1 },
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
  const gridEl = el("div", { className: "viewer-grid is-single" });
  const hudEl = el("div", { className: "viewer-hud" });

  // Toolbar controls
  const zoomReadout = el("span", {
    className: "num",
    style: "font-size:12px;color:var(--ink-muted);min-width:44px;text-align:center;",
    text: "100%",
  });

  function syncToggleButtons() {
    hudToggleBtn.classList.toggle("is-on", state.showHud);
    hudToggleBtn.setAttribute("aria-pressed", state.showHud ? "true" : "false");

    camToggleBtn.classList.toggle("is-on", state.showCamInHud);
    camToggleBtn.setAttribute("aria-pressed", state.showCamInHud ? "true" : "false");
    camToggleBtn.classList.toggle("hidden", state.layout !== "hud");

    const hasGt = Boolean(state.slice && state.slice.is_sample && state.images.gt);
    gtToggleBtn.classList.toggle("is-on", state.showGtInHud);
    gtToggleBtn.setAttribute("aria-pressed", state.showGtInHud ? "true" : "false");
    gtToggleBtn.classList.toggle("hidden", state.layout !== "hud" || !hasGt);

    if (state.slice) {
      const isRejected = state.slice.status === "rejected" || state.slice.status === "error";
      hudLegend.classList.toggle("hidden", isRejected || !state.showHud);
      camLegend.classList.toggle("hidden", isRejected || !state.images.heatmap || (state.layout === "hud" && !state.showCamInHud));
    }
  }

  const hudToggleBtn = el(
    "button",
    {
      type: "button",
      className: "hud-toggle-pill is-on",
      "aria-pressed": "true",
      title: "Toggle neon tumor arrows, bounding box & measurement callouts (H)",
      onClick: () => {
        state.showHud = !state.showHud;
        syncToggleButtons();
        scheduleRender();
      },
    },
    [el("span", { className: "hud-toggle-dot is-pink", "aria-hidden": "true" }), el("span", { text: "HUD Arrows" })]
  );

  const camToggleBtn = el(
    "button",
    {
      type: "button",
      className: "hud-toggle-pill",
      "aria-pressed": "false",
      title: "Overlay selected CAM saliency heatmap under the PACS HUD (C)",
      onClick: () => {
        state.showCamInHud = !state.showCamInHud;
        syncToggleButtons();
        scheduleRender();
      },
    },
    [el("span", { className: "hud-toggle-dot is-orange", "aria-hidden": "true" }), el("span", { text: "CAM Heat" })]
  );

  const gtToggleBtn = el(
    "button",
    {
      type: "button",
      className: "hud-toggle-pill hidden",
      "aria-pressed": "false",
      title: "Overlay doctor-marked ground-truth tumor contour",
      onClick: () => {
        state.showGtInHud = !state.showGtInHud;
        syncToggleButtons();
        scheduleRender();
      },
    },
    [el("span", { className: "hud-toggle-dot is-gt", "aria-hidden": "true" }), el("span", { text: "Doctor GT" })]
  );

  const layoutControl = createSegmentedControl(
    [
      { value: "hud", label: "HUD Scan" },
      { value: "grid", label: "4-Panel Grid" },
    ],
    "hud",
    (val) => {
      state.layout = val;
      syncToggleButtons();
      rebuildPanes();
      scheduleRender();
    },
    "Viewer layout"
  );

  // Keyboard shortcuts popover
  const shortcutsWrap = el("div", { className: "shortcuts-wrap" });
  const shortcutsPopover = el(
    "div",
    {
      className: "shortcuts-popover hidden",
      role: "dialog",
      "aria-label": "Viewer keyboard shortcuts",
    },
    [
      el("div", { style: "font-weight:600;margin-bottom:6px;", text: "Viewer keyboard shortcuts" }),
      ...[
        ["Zoom in / out", "+ / -"],
        ["Reset zoom & W/L", "0"],
        ["Pan image", "Arrow keys"],
        ["Previous / next slice", "[ / ] or Left / Right"],
        ["Switch HUD / 4-Panel", "V"],
        ["Toggle HUD arrows", "H"],
        ["Toggle CAM heat (HUD)", "C"],
        ["Close popovers", "Esc"],
      ].map(([desc, keyText]) =>
        el("div", { className: "shortcut-row" }, [
          el("span", { text: desc }),
          el("kbd", { text: keyText }),
        ])
      ),
    ]
  );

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

  const toolbarLeft = el("div", { className: "viewer-toolbar-group" }, [
    layoutControl,
    hudToggleBtn,
    camToggleBtn,
    gtToggleBtn,
  ]);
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

  // HUD elements inside dark viewer well footer
  const pixelReadoutEl = el("span", { text: state.cursorText });
  const scaleWrap = el("span", { className: "scale-bar-wrap hidden" });
  const scaleLine = el("span", { className: "scale-bar-line", style: "width:40px;" });
  const scaleLabel = el("span", { text: "20 mm (approx)" });
  scaleWrap.appendChild(scaleLine);
  scaleWrap.appendChild(scaleLabel);

  const legendWrap = el("div", { className: "viewer-legend" });
  const hudLegend = el("span", { className: "legend-item" }, [
    el("span", { className: "legend-swatch is-hud" }),
    el("span", { text: "Tumor HUD" }),
  ]);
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

  legendWrap.appendChild(hudLegend);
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

      if (kind === "hud") {
        if (state.showCamInHud && state.images.heatmap) {
          ctx.globalAlpha = state.opacity * 0.72;
          ctx.drawImage(state.images.heatmap, dx, dy, drawW, drawH);
          ctx.globalAlpha = 1.0;
        }
        if (state.showGtInHud && state.slice && state.slice.is_sample && state.images.gt) {
          ctx.globalAlpha = state.opacity;
          ctx.drawImage(state.images.gt, dx, dy, drawW, drawH);
          ctx.globalAlpha = 1.0;
        }
        if (state.showHud) {
          drawTumorHud(ctx, state.slice, state.sliceMeta, { dx, dy, drawW, drawH }, canvas.width, canvas.height, dpr, {
            isCompact: false,
          });
        }
      } else if (kind === "heatmap" && state.images.heatmap) {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(state.images.heatmap, dx, dy, drawW, drawH);
      } else if (kind === "outline" && state.images.outline) {
        ctx.globalAlpha = state.opacity;
        ctx.drawImage(state.images.outline, dx, dy, drawW, drawH);
        ctx.globalAlpha = 1.0;
        if (state.showHud) {
          drawTumorHud(ctx, state.slice, state.sliceMeta, { dx, dy, drawW, drawH }, canvas.width, canvas.height, dpr, {
            isCompact: true,
          });
        }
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

  function getGridPanels() {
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
            style: "max-width:46ch;font-size:13px;",
            text: "Opens in PACS HUD Scan mode with tumor localization arrow, tumor type badge, bounding frame, and caliper measurements — or switch to the 4-Panel CAM/Mask/GT grid in one click.",
          }),
        ])
      );
      syncToggleButtons();
      return;
    }

    const isRejected = state.slice.status === "rejected" || state.slice.status === "error";
    const visible =
      state.layout === "hud"
        ? [{ kind: "hud", title: isRejected ? "Input Gate — Rejected Scan" : "PACS Tumor Localization HUD" }]
        : getGridPanels();

    gridEl.className = visible.length === 1 ? "viewer-grid is-single" : "viewer-grid";

    gtLegend.classList.toggle("hidden", !(state.slice.is_sample && state.images.gt));
    predLegend.classList.toggle("hidden", isRejected || !state.images.outline || state.layout === "hud");
    camLegend.classList.toggle("hidden", isRejected || !state.images.heatmap || (state.layout === "hud" && !state.showCamInHud));
    hudLegend.classList.toggle("hidden", isRejected || !state.showHud);
    syncToggleButtons();

    for (const p of visible) {
      const canvas = el("canvas", {
        className: "viewer-canvas",
        role: "img",
        "aria-label": `${p.title} radiological viewport`,
      });
      const stage = el(
        "div",
        {
          className: p.kind === "hud" ? "viewer-pane-stage is-hud-stage" : "viewer-pane-stage",
          tabindex: "0",
          "aria-label": `${p.title}. Use plus or minus to zoom, arrow keys to pan, zero to reset.`,
        },
        [canvas]
      );
      bindStageEvents(stage, canvas);

      const pane = el("div", { className: p.kind === "hud" ? "viewer-pane is-hud-pane" : "viewer-pane" }, [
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

  async function setSlice(sliceData, meta = null) {
    state.slice = sliceData;
    state.sliceMeta = meta || { sliceIndex: 0, totalSlices: 1 };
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
      const next = state.layout === "hud" ? "grid" : "hud";
      state.layout = next;
      const btns = layoutControl.querySelectorAll(".segmented-btn");
      for (const b of btns) {
        const match = b.dataset.val === next;
        b.classList.toggle("is-active", match);
        b.setAttribute("aria-pressed", match ? "true" : "false");
      }
      syncToggleButtons();
      rebuildPanes();
      scheduleRender();
    } else if (e.key === "h" || e.key === "H") {
      state.showHud = !state.showHud;
      syncToggleButtons();
      scheduleRender();
    } else if ((e.key === "c" || e.key === "C") && state.layout === "hud") {
      state.showCamInHud = !state.showCamInHud;
      syncToggleButtons();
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

  // Expose controlled handle for pan/zoom frame-timing verification & layout controls
  const handle = {
    setSlice,
    showLoading,
    setZoom,
    setLayout(next) {
      if (next !== "hud" && next !== "grid") return;
      state.layout = next;
      const btns = layoutControl.querySelectorAll(".segmented-btn");
      for (const b of btns) {
        const match = b.dataset.val === next;
        b.classList.toggle("is-active", match);
        b.setAttribute("aria-pressed", match ? "true" : "false");
      }
      syncToggleButtons();
      rebuildPanes();
      scheduleRender();
    },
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
