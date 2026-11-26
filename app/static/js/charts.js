/* ==========================================================================
   NeuroScan AI — Zero-Library Native SVG Chart Builders
   Accessible (<title>, <desc>, role="img"), labelled axes with units,
   tabular numbers, and a "View as table" toggle wrapper for every chart.
   ========================================================================== */

import { clearChildren, createButton, createDataTable, el } from "/static/js/ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";

export const CHART_COLORS = [
  "#0F5C7A", // primary accent slate-teal
  "#A15C07", // muted clinical amber
  "#1E7B4F", // muted forest green
  "#6A4C93", // muted violet
  "#A32A2A", // muted brick red
  "#4F5D6B", // neutral slate
];

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) {
    node.textContent = String(text);
  }
  return node;
}

let uidCounter = 0;
function nextId(prefix) {
  uidCounter += 1;
  return `${prefix}-${uidCounter}`;
}

function makeBaseSvg(w, h, titleText, descText) {
  const tId = nextId("svg-title");
  const dId = nextId("svg-desc");
  const svg = svgEl("svg", {
    viewBox: `0 0 ${w} ${h}`,
    class: "svg-chart",
    role: "img",
    "aria-labelledby": `${tId} ${dId}`,
  });
  svg.appendChild(svgEl("title", { id: tId }, titleText));
  svg.appendChild(svgEl("desc", { id: dId }, descText));
  return svg;
}

/**
 * Wraps an SVG chart in a .figure-box with a keyboard-accessible
 * "View as table" / "View as chart" toggle button.
 */
export function createChartFigure({ title, caption, svg, tableConfig, extraActions = [] }) {
  let showingTable = false;
  const stage = el("div", null, [svg]);
  const toggleBtn = createButton({
    label: "View as table",
    variant: "secondary",
    size: "sm",
    onClick: () => {
      showingTable = !showingTable;
      toggleBtn.querySelector("span").textContent = showingTable ? "View as chart" : "View as table";
      toggleBtn.setAttribute("aria-pressed", showingTable ? "true" : "false");
      clearChildren(stage);
      if (showingTable) {
        stage.appendChild(createDataTable({ sortable: false, ...tableConfig }));
      } else {
        stage.appendChild(svg);
      }
    },
  });
  toggleBtn.setAttribute("aria-pressed", "false");

  const actions = [...extraActions, toggleBtn];
  const children = [
    el("div", { className: "figure-head" }, [
      el("h3", { text: title }),
      el("div", { className: "btn-group no-print" }, actions),
    ]),
    stage,
  ];
  if (caption) {
    children.push(el("figcaption", { text: caption }));
  }
  return el("figure", { className: "figure-box" }, children);
}

/**
 * Grouped bar chart with 95% CI whisker error bars.
 * groups: [{ label, items: [{ series, value, lower, upper }] }]
 */
export function barWithErrorBars({
  title,
  desc,
  groups,
  seriesNames,
  yLabel = "Score (%)",
  yMin = 0,
  yMax = 100,
  yFmt = (v) => `${v.toFixed(0)}%`,
}) {
  const W = 680;
  const H = 290;
  const m = { top: 34, right: 20, bottom: 52, left: 58 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;

  const svg = makeBaseSvg(W, H, title, desc);
  const yScale = (v) => m.top + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  // Grid & Y ticks
  const ticks = 5;
  for (let i = 0; i <= ticks; i++) {
    const val = yMin + ((yMax - yMin) * i) / ticks;
    const y = yScale(val);
    svg.appendChild(svgEl("line", { x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: "#E4E7EB", "stroke-width": 1 }));
    svg.appendChild(
      svgEl("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#4F5D6B" }, yFmt(val))
    );
  }

  // Axes
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top + ph, x2: W - m.right, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));

  // Y axis label
  svg.appendChild(
    svgEl(
      "text",
      {
        x: 16,
        y: m.top + ph / 2,
        transform: `rotate(-90 16 ${m.top + ph / 2})`,
        "text-anchor": "middle",
        "font-size": 11,
        fill: "#4F5D6B",
      },
      yLabel
    )
  );

  // Legend
  let lx = m.left;
  seriesNames.forEach((sName, idx) => {
    const col = CHART_COLORS[idx % CHART_COLORS.length];
    svg.appendChild(svgEl("rect", { x: lx, y: 10, width: 12, height: 10, fill: col, rx: 1 }));
    svg.appendChild(svgEl("text", { x: lx + 16, y: 19, "font-size": 11, fill: "#16202A" }, sName));
    lx += Math.max(96, sName.length * 7 + 32);
  });

  // Bars + CI whiskers
  const groupW = pw / Math.max(1, groups.length);
  const innerPad = 14;
  const barGap = 6;
  const nSeries = Math.max(1, seriesNames.length);
  const barW = Math.min(46, Math.max(14, (groupW - innerPad * 2 - barGap * (nSeries - 1)) / nSeries));

  groups.forEach((g, gi) => {
    const gx = m.left + gi * groupW;
    const totalBarsW = nSeries * barW + (nSeries - 1) * barGap;
    const startX = gx + (groupW - totalBarsW) / 2;

    g.items.forEach((item, si) => {
      const bx = startX + si * (barW + barGap);
      const by = yScale(item.value);
      const bh = Math.max(0, m.top + ph - by);
      const col = CHART_COLORS[si % CHART_COLORS.length];

      svg.appendChild(svgEl("rect", { x: bx, y: by, width: barW, height: bh, fill: col, rx: 1 }));

      if (item.lower !== null && item.lower !== undefined && item.upper !== null && item.upper !== undefined) {
        const yLo = yScale(Math.max(yMin, item.lower));
        const yHi = yScale(Math.min(yMax, item.upper));
        const cx = bx + barW / 2;
        svg.appendChild(svgEl("line", { x1: cx, y1: yLo, x2: cx, y2: yHi, stroke: "#16202A", "stroke-width": 1.4 }));
        svg.appendChild(svgEl("line", { x1: cx - 5, y1: yLo, x2: cx + 5, y2: yLo, stroke: "#16202A", "stroke-width": 1.4 }));
        svg.appendChild(svgEl("line", { x1: cx - 5, y1: yHi, x2: cx + 5, y2: yHi, stroke: "#16202A", "stroke-width": 1.4 }));
      }

      svg.appendChild(
        svgEl(
          "text",
          {
            x: bx + barW / 2,
            y: Math.max(m.top + 10, (item.upper !== undefined && item.upper !== null ? yScale(Math.min(yMax, item.upper)) : by) - 6),
            "text-anchor": "middle",
            "font-size": 10.5,
            "font-weight": 600,
            fill: "#16202A",
          },
          `${item.value.toFixed(1)}%`
        )
      );
    });

    svg.appendChild(
      svgEl(
        "text",
        { x: gx + groupW / 2, y: m.top + ph + 20, "text-anchor": "middle", "font-size": 11.5, fill: "#16202A" },
        g.label
      )
    );
  });

  return svg;
}

/**
 * Multi-series line chart with optional confidence bands and vertical marker.
 * series: [{ name, color?, dashed?, points: [{ x, y, yLow?, yHigh? }] }]
 */
export function lineChart({
  title,
  desc,
  series,
  xLabel = "",
  yLabel = "",
  xMin = null,
  xMax = null,
  yMin = 0,
  yMax = 1,
  xFmt = (v) => String(v),
  yFmt = (v) => v.toFixed(2),
  vLine = null,
  compact = false,
  xTicksOverride = null,
}) {
  const W = compact ? 360 : 620;
  const H = compact ? 220 : 280;
  const m = compact ? { top: 30, right: 14, bottom: 42, left: 48 } : { top: 36, right: 20, bottom: 48, left: 58 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;

  const allX = [];
  for (const s of series) {
    for (const pt of s.points || []) allX.push(Number(pt.x));
  }
  const minX = xMin !== null ? xMin : allX.length ? Math.min(...allX) : 0;
  const maxX = xMax !== null ? xMax : allX.length ? Math.max(...allX) : 1;
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, yMax - yMin);

  const sx = (x) => m.left + ((x - minX) / spanX) * pw;
  const sy = (y) => m.top + ph - ((y - yMin) / spanY) * ph;

  const svg = makeBaseSvg(W, H, title, desc);

  // Y grid & ticks
  const yTicks = compact ? 4 : 5;
  for (let i = 0; i <= yTicks; i++) {
    const val = yMin + (spanY * i) / yTicks;
    const y = sy(val);
    svg.appendChild(svgEl("line", { x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: "#E4E7EB", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: m.left - 6, y: y + 3.5, "text-anchor": "end", "font-size": compact ? 10 : 11, fill: "#4F5D6B" }, yFmt(val)));
  }

  // X ticks
  const xTickVals =
    Array.isArray(xTicksOverride) && xTicksOverride.length
      ? xTicksOverride
      : Array.from({ length: compact ? 4 : 5 }, (_, i) => minX + (spanX * i) / (compact ? 3 : 4));

  for (const xv of xTickVals) {
    const x = sx(xv);
    svg.appendChild(svgEl("line", { x1: x, y1: m.top + ph, x2: x, y2: m.top + ph + 4, stroke: "#B9C1C9", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x, y: m.top + ph + 16, "text-anchor": "middle", "font-size": compact ? 10 : 11, fill: "#4F5D6B" }, xFmt(xv)));
  }

  // Axes
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top + ph, x2: W - m.right, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));

  if (xLabel) {
    svg.appendChild(
      svgEl("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": compact ? 10.5 : 11.5, fill: "#4F5D6B" }, xLabel)
    );
  }
  if (yLabel) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: 13,
          y: m.top + ph / 2,
          transform: `rotate(-90 13 ${m.top + ph / 2})`,
          "text-anchor": "middle",
          "font-size": compact ? 10.5 : 11.5,
          fill: "#4F5D6B",
        },
        yLabel
      )
    );
  }

  // Optional vertical threshold marker
  if (vLine && vLine.x !== null && vLine.x !== undefined) {
    const vx = sx(vLine.x);
    svg.appendChild(
      svgEl("line", { x1: vx, y1: m.top, x2: vx, y2: m.top + ph, stroke: "#A32A2A", "stroke-width": 1.2, "stroke-dasharray": "4 3" })
    );
    if (vLine.label) {
      svg.appendChild(
        svgEl("text", { x: Math.min(W - m.right - 4, vx + 4), y: m.top + 12, "font-size": 10, fill: "#A32A2A", "font-weight": 600 }, vLine.label)
      );
    }
  }

  // Confidence bands + lines
  series.forEach((s, idx) => {
    const col = s.color || CHART_COLORS[idx % CHART_COLORS.length];
    const pts = (s.points || []).filter((p) => p.y !== null && p.y !== undefined);
    if (!pts.length) return;

    // Optional shaded confidence band
    const hasBand = pts.every((p) => p.yLow !== undefined && p.yHigh !== undefined);
    if (hasBand) {
      const upper = pts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.yHigh).toFixed(1)}`).join(" ");
      const lower = [...pts].reverse().map((p) => `${sx(p.x).toFixed(1)},${sy(p.yLow).toFixed(1)}`).join(" ");
      svg.appendChild(svgEl("polygon", { points: `${upper} ${lower}`, fill: col, "fill-opacity": 0.14 }));
    }

    const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join(" ");
    svg.appendChild(
      svgEl("path", {
        d,
        fill: "none",
        stroke: col,
        "stroke-width": compact ? 1.8 : 2,
        "stroke-dasharray": s.dashed ? "5 3" : null,
      })
    );

    if (pts.length <= 12) {
      for (const p of pts) {
        svg.appendChild(svgEl("circle", { cx: sx(p.x), cy: sy(p.y), r: compact ? 2.8 : 3.2, fill: col }));
      }
    }
  });

  // Compact top legend
  let lx = m.left;
  let ly = 14;
  series.forEach((s, idx) => {
    const col = s.color || CHART_COLORS[idx % CHART_COLORS.length];
    const labelW = Math.max(66, s.name.length * 6.2 + 22);
    if (lx + labelW > W - m.right && lx > m.left) {
      lx = m.left;
      ly += 13;
    }
    svg.appendChild(svgEl("line", { x1: lx, y1: ly - 3, x2: lx + 12, y2: ly - 3, stroke: col, "stroke-width": 2.2, "stroke-dasharray": s.dashed ? "4 2" : null }));
    svg.appendChild(svgEl("text", { x: lx + 16, y: ly, "font-size": compact ? 10 : 10.5, fill: "#16202A" }, s.name));
    lx += labelW;
  });

  return svg;
}

/**
 * Box plot with overlaid individual fold points.
 * series: [{ label, values: [number, ...] }] (values in 0..100%)
 */
export function boxPlot({ title, desc, series, yLabel = "Accuracy / F1 (%)", yMin = 50, yMax = 100 }) {
  const W = 620;
  const H = 260;
  const m = { top: 24, right: 20, bottom: 44, left: 56 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;

  const svg = makeBaseSvg(W, H, title, desc);
  const sy = (v) => m.top + ph - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  for (let i = 0; i <= 5; i++) {
    const val = yMin + ((yMax - yMin) * i) / 5;
    const y = sy(val);
    svg.appendChild(svgEl("line", { x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: "#E4E7EB", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#4F5D6B" }, `${val.toFixed(0)}%`));
  }

  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top + ph, x2: W - m.right, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(
    svgEl("text", { x: 15, y: m.top + ph / 2, transform: `rotate(-90 15 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11, fill: "#4F5D6B" }, yLabel)
  );

  function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    if (sorted[base + 1] !== undefined) return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
    return sorted[base];
  }

  const slotW = pw / Math.max(1, series.length);
  const boxW = Math.min(54, slotW * 0.42);

  series.forEach((s, idx) => {
    const vals = [...s.values].sort((a, b) => a - b);
    if (!vals.length) return;
    const cx = m.left + idx * slotW + slotW / 2;
    const col = CHART_COLORS[idx % CHART_COLORS.length];

    const vMin = vals[0];
    const vMax = vals[vals.length - 1];
    const q1 = quantile(vals, 0.25);
    const med = quantile(vals, 0.5);
    const q3 = quantile(vals, 0.75);

    // Whisker line + caps
    svg.appendChild(svgEl("line", { x1: cx, y1: sy(vMin), x2: cx, y2: sy(vMax), stroke: col, "stroke-width": 1.5 }));
    svg.appendChild(svgEl("line", { x1: cx - 10, y1: sy(vMin), x2: cx + 10, y2: sy(vMin), stroke: col, "stroke-width": 1.5 }));
    svg.appendChild(svgEl("line", { x1: cx - 10, y1: sy(vMax), x2: cx + 10, y2: sy(vMax), stroke: col, "stroke-width": 1.5 }));

    // IQR box
    const yTop = sy(q3);
    const yBot = sy(q1);
    svg.appendChild(
      svgEl("rect", {
        x: cx - boxW / 2,
        y: yTop,
        width: boxW,
        height: Math.max(2, yBot - yTop),
        fill: "#EAF3F7",
        stroke: col,
        "stroke-width": 1.6,
        rx: 2,
      })
    );

    // Median line
    svg.appendChild(svgEl("line", { x1: cx - boxW / 2, y1: sy(med), x2: cx + boxW / 2, y2: sy(med), stroke: "#16202A", "stroke-width": 2 }));

    // Individual fold points (slight deterministic horizontal spread)
    vals.forEach((v, vi) => {
      const jitter = ((vi % 3) - 1) * 7;
      svg.appendChild(svgEl("circle", { cx: cx + jitter, cy: sy(v), r: 3.5, fill: col, stroke: "#FFFFFF", "stroke-width": 1 }));
    });

    svg.appendChild(svgEl("text", { x: cx, y: m.top + ph + 20, "text-anchor": "middle", "font-size": 11.5, fill: "#16202A" }, s.label));
  });

  return svg;
}

/**
 * Confusion Matrix Heat-Matrix SVG (counts or row-normalized %).
 */
export function heatMatrix({ title, desc, labels, matrix, normalized = false }) {
  const n = labels.length;
  const cell = 76;
  const m = { top: 38, left: 108, right: 20, bottom: 38 };
  const W = m.left + n * cell + m.right;
  const H = m.top + n * cell + m.bottom;

  const svg = makeBaseSvg(W, H, title, desc);

  // Header labels
  svg.appendChild(
    svgEl("text", { x: m.left + (n * cell) / 2, y: 16, "text-anchor": "middle", "font-size": 11.5, "font-weight": 600, fill: "#4F5D6B" }, "Predicted class")
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: 16,
        y: m.top + (n * cell) / 2,
        transform: `rotate(-90 16 ${m.top + (n * cell) / 2})`,
        "text-anchor": "middle",
        "font-size": 11.5,
        "font-weight": 600,
        fill: "#4F5D6B",
      },
      "True class"
    )
  );

  for (let c = 0; c < n; c++) {
    svg.appendChild(
      svgEl("text", { x: m.left + c * cell + cell / 2, y: m.top - 8, "text-anchor": "middle", "font-size": 11.5, fill: "#16202A" }, labels[c])
    );
  }

  for (let r = 0; r < n; r++) {
    const rowSum = matrix[r].reduce((a, b) => a + Number(b), 0) || 1;
    svg.appendChild(
      svgEl("text", { x: m.left - 10, y: m.top + r * cell + cell / 2 + 4, "text-anchor": "end", "font-size": 11.5, fill: "#16202A" }, labels[r])
    );

    for (let c = 0; c < n; c++) {
      const rawVal = Number(matrix[r][c]);
      const frac = normalized ? rawVal : rawVal / rowSum;
      // Interpolate white (#F4F7FA) to clinical accent (#0F5C7A)
      const t = Math.max(0, Math.min(1, frac));
      const rr = Math.round(244 + (15 - 244) * t);
      const gg = Math.round(247 + (92 - 247) * t);
      const bb = Math.round(250 + (122 - 250) * t);
      const fill = `rgb(${rr},${gg},${bb})`;
      const ink = t > 0.52 ? "#FFFFFF" : "#16202A";

      const x = m.left + c * cell;
      const y = m.top + r * cell;
      svg.appendChild(svgEl("rect", { x, y, width: cell - 2, height: cell - 2, fill, stroke: "#D9DDE1", "stroke-width": 1, rx: 2 }));

      const mainText = normalized ? `${(rawVal * 100).toFixed(1)}%` : String(rawVal);
      svg.appendChild(
        svgEl("text", { x: x + (cell - 2) / 2, y: y + (cell - 2) / 2 + 5, "text-anchor": "middle", "font-size": 14, "font-weight": 600, fill: ink }, mainText)
      );
    }
  }

  return svg;
}

/**
 * Reliability Diagram (Before vs After temperature scaling, with y=x diagonal).
 */
export function reliabilityDiagram({ title, desc, binsBefore, binsAfter }) {
  const W = 620;
  const H = 290;
  const m = { top: 34, right: 20, bottom: 48, left: 56 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;

  const svg = makeBaseSvg(W, H, title, desc);
  const sx = (v) => m.left + v * pw;
  const sy = (v) => m.top + ph - v * ph;

  for (let i = 0; i <= 5; i++) {
    const v = i / 5;
    svg.appendChild(svgEl("line", { x1: m.left, y1: sy(v), x2: W - m.right, y2: sy(v), stroke: "#E4E7EB", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: m.left - 8, y: sy(v) + 4, "text-anchor": "end", "font-size": 11, fill: "#4F5D6B" }, `${Math.round(v * 100)}%`));
    svg.appendChild(svgEl("text", { x: sx(v), y: m.top + ph + 16, "text-anchor": "middle", "font-size": 11, fill: "#4F5D6B" }, `${Math.round(v * 100)}%`));
  }

  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top + ph, x2: W - m.right, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));

  // Diagonal perfect calibration line
  svg.appendChild(svgEl("line", { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: "#4F5D6B", "stroke-width": 1.3, "stroke-dasharray": "5 4" }));

  // Bars per bin (before = amber/outline, after = teal solid)
  const nBins = Math.max(binsBefore.length, binsAfter.length, 1);
  const binW = pw / nBins;
  const subW = Math.max(4, binW * 0.42);

  for (let i = 0; i < nBins; i++) {
    const b0 = binsBefore[i];
    const b1 = binsAfter[i];
    const bx = m.left + i * binW + binW * 0.08;
    if (b0 && b0.count > 0 && b0.accuracy !== null) {
      const y = sy(b0.accuracy);
      svg.appendChild(svgEl("rect", { x: bx, y, width: subW, height: Math.max(0, m.top + ph - y), fill: "#A15C07", "fill-opacity": 0.72, rx: 1 }));
    }
    if (b1 && b1.count > 0 && b1.accuracy !== null) {
      const y = sy(b1.accuracy);
      svg.appendChild(svgEl("rect", { x: bx + subW + 1, y, width: subW, height: Math.max(0, m.top + ph - y), fill: "#0F5C7A", rx: 1 }));
    }
  }

  // Labels & Legend
  svg.appendChild(svgEl("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11.5, fill: "#4F5D6B" }, "Predicted confidence bin (%)"));
  svg.appendChild(
    svgEl("text", { x: 15, y: m.top + ph / 2, transform: `rotate(-90 15 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11.5, fill: "#4F5D6B" }, "Empirical accuracy (%)")
  );

  svg.appendChild(svgEl("rect", { x: m.left, y: 10, width: 12, height: 10, fill: "#A15C07", "fill-opacity": 0.72, rx: 1 }));
  svg.appendChild(svgEl("text", { x: m.left + 16, y: 19, "font-size": 11, fill: "#16202A" }, "Before scaling"));
  svg.appendChild(svgEl("rect", { x: m.left + 124, y: 10, width: 12, height: 10, fill: "#0F5C7A", rx: 1 }));
  svg.appendChild(svgEl("text", { x: m.left + 140, y: 19, "font-size": 11, fill: "#16202A" }, "After temperature scaling"));
  svg.appendChild(svgEl("line", { x1: m.left + 306, y1: 15, x2: m.left + 324, y2: 15, stroke: "#4F5D6B", "stroke-width": 1.3, "stroke-dasharray": "4 3" }));
  svg.appendChild(svgEl("text", { x: m.left + 328, y: 19, "font-size": 11, fill: "#16202A" }, "Perfect calibration"));

  return svg;
}

/**
 * Dual-series Histogram SVG for OOD Gate Mahalanobis distances.
 */
export function histogramChart({ title, desc, bins, threshold, thresholdLabel = "Val threshold", xLabel = "Mahalanobis distance", yLabel = "Sample count" }) {
  const W = 620;
  const H = 260;
  const m = { top: 34, right: 20, bottom: 48, left: 56 };
  const pw = W - m.left - m.right;
  const ph = H - m.top - m.bottom;

  const svg = makeBaseSvg(W, H, title, desc);
  const maxCount = Math.max(1, ...bins.map((b) => Math.max(b.id_count || 0, b.ood_count || 0)));
  const maxX = bins.length ? Math.max(...bins.map((b) => Number(b.bin_upper))) : 100;
  const minX = bins.length ? Math.min(...bins.map((b) => Number(b.bin_lower))) : 0;

  const sx = (v) => m.left + ((v - minX) / Math.max(1e-6, maxX - minX)) * pw;
  const sy = (c) => m.top + ph - (c / maxCount) * ph;

  for (let i = 0; i <= 4; i++) {
    const cVal = Math.round((maxCount * i) / 4);
    const y = sy(cVal);
    svg.appendChild(svgEl("line", { x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: "#E4E7EB", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: m.left - 8, y: y + 4, "text-anchor": "end", "font-size": 11, fill: "#4F5D6B" }, String(cVal)));
  }

  for (let i = 0; i <= 4; i++) {
    const xv = minX + ((maxX - minX) * i) / 4;
    svg.appendChild(svgEl("text", { x: sx(xv), y: m.top + ph + 16, "text-anchor": "middle", "font-size": 11, fill: "#4F5D6B" }, Math.round(xv).toLocaleString()));
  }

  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top, x2: m.left, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));
  svg.appendChild(svgEl("line", { x1: m.left, y1: m.top + ph, x2: W - m.right, y2: m.top + ph, stroke: "#B9C1C9", "stroke-width": 1 }));

  bins.forEach((b) => {
    const x1 = sx(b.bin_lower);
    const x2 = sx(b.bin_upper);
    const bw = Math.max(2, x2 - x1 - 2);
    if (b.id_count > 0) {
      const y = sy(b.id_count);
      svg.appendChild(svgEl("rect", { x: x1 + 1, y, width: bw * 0.5, height: Math.max(0, m.top + ph - y), fill: "#0F5C7A", rx: 1 }));
    }
    if (b.ood_count > 0) {
      const y = sy(b.ood_count);
      svg.appendChild(svgEl("rect", { x: x1 + 1 + bw * 0.5, y, width: bw * 0.5, height: Math.max(0, m.top + ph - y), fill: "#A32A2A", "fill-opacity": 0.8, rx: 1 }));
    }
  });

  if (threshold !== null && threshold !== undefined) {
    const tx = sx(Math.max(minX, Math.min(maxX, threshold)));
    svg.appendChild(svgEl("line", { x1: tx, y1: m.top, x2: tx, y2: m.top + ph, stroke: "#A15C07", "stroke-width": 1.6, "stroke-dasharray": "4 3" }));
    svg.appendChild(svgEl("text", { x: tx + 5, y: m.top + 12, "font-size": 10.5, "font-weight": 600, fill: "#7F4704" }, thresholdLabel));
  }

  svg.appendChild(svgEl("text", { x: m.left + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 11.5, fill: "#4F5D6B" }, xLabel));
  svg.appendChild(
    svgEl("text", { x: 15, y: m.top + ph / 2, transform: `rotate(-90 15 ${m.top + ph / 2})`, "text-anchor": "middle", "font-size": 11.5, fill: "#4F5D6B" }, yLabel)
  );

  // Legend
  svg.appendChild(svgEl("rect", { x: m.left, y: 10, width: 12, height: 10, fill: "#0F5C7A", rx: 1 }));
  svg.appendChild(svgEl("text", { x: m.left + 16, y: 19, "font-size": 11, fill: "#16202A" }, "Unseen test MRI (ID)"));
  svg.appendChild(svgEl("rect", { x: m.left + 158, y: 10, width: 12, height: 10, fill: "#A32A2A", "fill-opacity": 0.8, rx: 1 }));
  svg.appendChild(svgEl("text", { x: m.left + 174, y: 19, "font-size": 11, fill: "#16202A" }, "Non-MRI OOD samples"));

  return svg;
}
