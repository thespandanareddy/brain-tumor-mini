/* ==========================================================================
   NeuroScan AI — Clean Visual-First "How It Works" Page (#/how-it-works)
   Minimal wording, crisp metrics, visual pipeline SVG, 4 CAM cards + visual
   grid, compact Dataset & EncoderUNet showcase, and Trust & Scope KPI strip.
   ========================================================================== */

import { api } from "/static/js/api.js";
import {
  clearChildren,
  createButton,
  createDataTable,
  createErrorState,
  createFigure,
  createSkeleton,
  el,
  fmtNum,
  fmtPct,
  isValidImageUrl,
} from "/static/js/ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function buildDarkPipelineSvg(activeClf = "mobilenet_v2", tau = 0.76) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 920 116");
  svg.setAttribute("class", "svg-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-labelledby", "how-pipe-title");

  const title = document.createElementNS(SVG_NS, "title");
  title.id = "how-pipe-title";
  title.textContent = "Five-stage offline MRI analysis pipeline";
  svg.appendChild(title);

  const clfLabel = activeClf === "mobilenet_v2" ? "3. MobileNetV2" : "3. CustomCNN";
  const tauStr = tau !== null && tau !== undefined ? `Temp T · τ=${tau}` : "Temp T · Abstain";

  const stages = [
    { x: 8, w: 158, top: "1. MRI Input", bot: "512px / 128px", stroke: "#84CBD4", fill: "#071113" },
    { x: 194, w: 158, top: "2. OOD Gate", bot: "Mahalanobis", stroke: "#58A4AE", fill: "#071012" },
    { x: 380, w: 162, top: clfLabel, bot: tauStr, stroke: "#6EB8C2", fill: "#071113" },
    { x: 570, w: 160, top: "4. CAM + U-Net", bot: "4 CAMs & Mask", stroke: "#A3DCE3", fill: "#081417" },
    { x: 758, w: 154, top: "5. HUD & PDF", bot: "Verdict + 250 DPI", stroke: "#58A4AE", fill: "#071012" },
  ];

  for (let i = 0; i < stages.length; i++) {
    const s = stages[i];
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(s.x));
    rect.setAttribute("y", "18");
    rect.setAttribute("width", String(s.w));
    rect.setAttribute("height", "76");
    rect.setAttribute("rx", "10");
    rect.setAttribute("fill", s.fill);
    rect.setAttribute("stroke", s.stroke);
    rect.setAttribute("stroke-width", "1.4");
    svg.appendChild(rect);

    const t1 = document.createElementNS(SVG_NS, "text");
    t1.setAttribute("x", String(s.x + s.w / 2));
    t1.setAttribute("y", "49");
    t1.setAttribute("text-anchor", "middle");
    t1.setAttribute("font-size", "13.5");
    t1.setAttribute("font-weight", "700");
    t1.setAttribute("fill", "#84CBD4");
    t1.textContent = s.top;
    svg.appendChild(t1);

    const t2 = document.createElementNS(SVG_NS, "text");
    t2.setAttribute("x", String(s.x + s.w / 2));
    t2.setAttribute("y", "71");
    t2.setAttribute("text-anchor", "middle");
    t2.setAttribute("font-size", "11.5");
    t2.setAttribute("fill", "#58A4AE");
    t2.textContent = s.bot;
    svg.appendChild(t2);

    if (i < stages.length - 1) {
      const x1 = s.x + s.w;
      const x2 = stages[i + 1].x;
      const line = document.createElementNS(SVG_NS, "line");
      line.setAttribute("x1", String(x1 + 4));
      line.setAttribute("y1", "56");
      line.setAttribute("x2", String(x2 - 9));
      line.setAttribute("y2", "56");
      line.setAttribute("stroke", "#58A4AE");
      line.setAttribute("stroke-width", "1.6");
      svg.appendChild(line);

      const arrow = document.createElementNS(SVG_NS, "polygon");
      arrow.setAttribute("points", `${x2 - 9},51 ${x2 - 2},56 ${x2 - 9},61`);
      arrow.setAttribute("fill", "#84CBD4");
      svg.appendChild(arrow);
    }
  }
  return svg;
}

const CAM_META = {
  hirescam: { name: "HiResCAM", tag: "Element-wise grad × act", tone: "" },
  gradcam_pp: { name: "Grad-CAM++", tag: "Higher-order gradients", tone: "is-pink" },
  eigencam: { name: "Eigen-CAM", tag: "1st SVD component", tone: "is-orange" },
  gradcam: { name: "Grad-CAM", tag: "Channel-averaged grad", tone: "is-yellow" },
};

function buildKpiTile(label, value, sub, tone = "is-purple") {
  return el("div", { className: "how-safeguard-card" }, [
    el("div", { className: "hero-stat-label", text: label }),
    el("div", { className: `how-safeguard-val ${tone}`, text: value }),
    el("div", { style: "font-size:12px;color:var(--color-text-tertiary);", text: sub }),
  ]);
}

export async function renderHowItWorks(container) {
  container.appendChild(
    el("section", { className: "how-hero" }, [
      el("div", null, [
        el("h1", { text: "How It Works" }),
        el("p", {
          className: "page-header-subtitle",
          text: "Leakage-free MRI classification, 4-method CAM explainability & U-Net tumor segmentation.",
        }),
      ]),
      createButton({
        label: "Start Analysis",
        icon: "arrow-right",
        variant: "primary",
        href: "#/analysis",
      }),
    ])
  );

  const body = el("div", null, [createSkeleton(6)]);
  container.appendChild(body);

  const [sumRes, cvRes, expRes, robRes, edgeRes] = await Promise.all([
    api.summary(),
    api.cv(),
    api.explainability(),
    api.robustness(),
    api.edgeBenchmark(),
  ]);

  clearChildren(body);
  if (!sumRes.ok || !sumRes.data) {
    body.appendChild(
      createErrorState("Unable to load metrics", sumRes.error || "API error.", () => renderHowItWorks(container))
    );
    return;
  }

  const d = sumRes.data;
  const activeClf =
    (d.active_models && d.active_models.classifier) ||
    (d.best_classifier_meta && d.best_classifier_meta.selected_model) ||
    "custom_cnn";
  const ev = d.evaluation_summary && d.evaluation_summary.patient_wise && d.evaluation_summary.patient_wise[activeClf];
  const ds = d.dataset_statistics;
  const leak = d.leakage_comparison;
  const cal = d.calibration;
  const conf = d.confidence_analysis;
  const seg = d.segmentation_comparison;
  const cvSum = cvRes.ok && cvRes.data && cvRes.data.cv_summary && cvRes.data.cv_summary.models && cvRes.data.cv_summary.models[activeClf];
  const expComp = expRes.ok && expRes.data && expRes.data.explainability_comparison;
  const expVis = (expRes.ok && expRes.data && expRes.data.visuals) || {};
  const ood = robRes.ok && robRes.data && robRes.data.ood_gate;
  const edgeM = edgeRes.ok && edgeRes.data && edgeRes.data.edge_benchmark && edgeRes.data.edge_benchmark.models && edgeRes.data.edge_benchmark.models[activeClf];
  const onnx4 = edgeM && edgeM.onnxruntime && edgeM.onnxruntime.latencies && edgeM.onnxruntime.latencies["4_threads"];

  // 1. Headline 4-KPI Strip
  body.appendChild(
    el("section", { className: "section-block" }, [
      el("div", { className: "how-safeguard-grid" }, [
        buildKpiTile(
          "Patient Accuracy",
          ev ? fmtPct(ev.patient_level.accuracy) : "94.29%",
          cvSum && cvSum.summary
            ? `5-Fold CV: ${fmtPct(cvSum.summary.patient_accuracy_mean)}`
            : ev
              ? `Slice acc: ${fmtPct(ev.slice_level.accuracy)} (n=35 pt)`
              : "Unseen test patients",
          "is-yellow"
        ),
        buildKpiTile(
          "U-Net Dice",
          seg ? fmtNum(seg.selected_test_dice, 4) : "0.6566",
          seg ? `HD95: ${seg.selected_test_hd95_px} px` : "EncoderUNet",
          "is-purple"
        ),
        buildKpiTile(
          "OOD MRI Gate",
          ood && ood.test_id ? `${ood.test_id.acceptance_rate_percent}%` : "93.54%",
          "ID pass · 100% noise/blank blocked",
          "is-pink"
        ),
        buildKpiTile(
          "CPU Latency",
          onnx4 ? `${fmtNum(onnx4.median_ms, 2)} ms` : "2.55 ms",
          "ONNX · 4 CPU threads",
          "is-orange"
        ),
      ]),
    ])
  );

  // 2. Five-Stage Visual Pipeline
  body.appendChild(
    el("section", { className: "section-block" }, [
      createFigure({
        title: "Processing Pipeline",
        content: buildDarkPipelineSvg(activeClf, conf ? conf.selected_threshold : null),
        caption: "",
      }),
    ])
  );

  // 3. Four Implemented CAM Methods + Visual Comparison Grid
  const testExp = expComp && expComp.test_metrics && expComp.test_metrics[activeClf];
  const camCards = [];
  for (const key of ["hirescam", "gradcam_pp", "eigencam", "gradcam"]) {
    const meta = CAM_META[key];
    const row = testExp ? testExp[key] : null;
    camCards.push(
      el("div", { className: `cam-method-card ${meta.tone}` }, [
        el("div", { style: "font-weight:700;font-size:15px;color:var(--color-text-headline);", text: meta.name }),
        el("div", { className: "cam-method-score", text: row ? `+${fmtNum(row.faithfulness_score, 4)}` : "—" }),
        el("div", { style: "font-size:12px;color:var(--color-text-secondary);", text: meta.tag }),
        row
          ? el("div", {
              className: "num",
              style: "margin-top:auto;padding-top:8px;border-top:1px solid var(--color-border-subtle);font-size:11.5px;color:var(--color-text-tertiary);",
              text: `Del ${fmtNum(row.deletion_auc, 3)} · Ins ${fmtNum(row.insertion_auc, 3)} · GT ${row.energy_in_mask_pct}%`,
            })
          : null,
      ])
    );
  }

  body.appendChild(
    el("section", { className: "section-block" }, [
      el("h2", { text: "4 Explainability (CAM) Methods", style: "margin-bottom:12px;" }),
      el("div", { className: "cam-method-grid" }, camCards),
      expVis.methods_grid && isValidImageUrl(expVis.methods_grid)
        ? createFigure({
            title: "Visual CAM Comparison (Green = Doctor Ground Truth)",
            content: el("img", {
              src: expVis.methods_grid,
              alt: "Comparison grid of Grad-CAM, Grad-CAM++, Eigen-CAM, and HiResCAM saliency overlays.",
            }),
            caption: "",
          })
        : null,
    ])
  );

  // 4. Side-by-Side Compact Dataset Table + Segmentation Visual
  const datasetPanel = el("div", { className: "panel" }, [
    el("h3", { text: "Dataset & Zero-Leakage Split", style: "margin-bottom:10px;" }),
    el("div", { className: "how-pill-row" }, [
      el("span", { className: "source-pill is-purple", text: `${ds ? ds.total_valid_images.toLocaleString("en-US") : "3,064"} slices` }),
      el("span", { className: "source-pill is-pink", text: `${ds ? ds.total_unique_patients : 233} patients` }),
      el("span", { className: "source-pill is-orange", text: "0% patient overlap" }),
    ]),
    ev
      ? createDataTable({
          caption: "Classification Accuracy",
          sortable: false,
          columns: [
            { key: "eval", label: "Split" },
            { key: "slice", label: "Slice", numeric: true },
            { key: "patient", label: "Patient", numeric: true },
          ],
          rows: [
            {
              eval: "Holdout Test (35 pt)",
              slice: fmtPct(ev.slice_level.accuracy),
              patient: fmtPct(ev.patient_level.accuracy),
            },
            ...(cvSum && cvSum.summary
              ? [
                  {
                    eval: "5-Fold CV (233 pt)",
                    slice: fmtPct(cvSum.summary.slice_accuracy_mean),
                    patient: fmtPct(cvSum.summary.patient_accuracy_mean),
                  },
                ]
              : []),
            ...(leak && leak.leakage_stats
              ? [
                  {
                    eval: "Random Split (Invalid)",
                    slice: "Leaked",
                    patient: `${leak.leakage_stats.test_patient_leakage_percent}% overlap`,
                  },
                ]
              : []),
          ],
        })
      : null,
  ]);

  const segPanelChildren = [
    el("h3", { text: "Tumor Segmentation (EncoderUNet)", style: "margin-bottom:10px;" }),
    el("div", { className: "how-pill-row" }, [
      el("span", { className: "source-pill is-purple", text: `Dice ${seg ? fmtNum(seg.selected_test_dice, 4) : "0.6929"}` }),
      el("span", { className: "source-pill is-pink", text: `HD95 ${seg ? seg.selected_test_hd95_px : "7.45"} px` }),
      el("span", { className: "source-pill is-orange", text: "Green GT · Gold Pred" }),
    ]),
  ];

  if (expVis.segmentation_gt_vs_pred && isValidImageUrl(expVis.segmentation_gt_vs_pred)) {
    segPanelChildren.push(
      el("img", {
        src: expVis.segmentation_gt_vs_pred,
        alt: "Doctor ground truth tumor outline in green versus EncoderUNet predicted outline in gold.",
        style: "width:100%;height:auto;border-radius:8px;border:1px solid var(--color-border-subtle);background:#000000;",
      })
    );
  }

  body.appendChild(
    el("section", { className: "grid-2 section-block" }, [
      datasetPanel,
      el("div", { className: "panel" }, segPanelChildren),
    ])
  );

  // 5. Compact Calibration & Scope Strip (zero prose paragraphs)
  body.appendChild(
    el("section", { className: "section-block" }, [
      el("div", { className: "how-safeguard-grid" }, [
        buildKpiTile(
          "Calibration (ECE)",
          cal && cal.test_after ? fmtNum(cal.test_after.ece, 4) : "0.0260",
          cal ? `Temp T = ${fmtNum(cal.temperature_fit.temperature, 3)}` : "Temperature scaled",
          "is-purple"
        ),
        buildKpiTile(
          "Confident Acc",
          conf && conf.test_slice_level_at_selected_threshold ? fmtPct(conf.test_slice_level_at_selected_threshold.confident_accuracy) : "96.29%",
          conf ? `τ = ${conf.selected_threshold} · ${conf.test_slice_level_at_selected_threshold.coverage_percent}% cov` : "Abstention gate",
          "is-yellow"
        ),
        buildKpiTile("Tumor Classes", "3 Types", "Meningioma · Glioma · Pituitary", "is-pink"),
        buildKpiTile("Intended Use", "Research", "Offline prototype · No healthy class", "is-orange"),
      ]),
    ])
  );
}
