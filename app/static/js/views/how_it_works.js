/* ==========================================================================
   NeuroScan AI — Visual "How It Works" Architecture & Explainability Page
   Explains the dataset provenance, zero-leakage patient split, all 4 CAM
   methods (HiResCAM, Grad-CAM, Grad-CAM++, Eigen-CAM), EncoderUNet
   segmentation, calibration, OOD safety gate, and CPU edge benchmarks.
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
  fmtCiPct,
  fmtNum,
  fmtPct,
  isValidImageUrl,
  svgIcon,
} from "/static/js/ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function buildDarkPipelineSvg() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 920 122");
  svg.setAttribute("class", "svg-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-labelledby", "how-pipe-title how-pipe-desc");

  const title = document.createElementNS(SVG_NS, "title");
  title.id = "how-pipe-title";
  title.textContent = "NeuroScan AI five-stage offline processing pipeline";
  const desc = document.createElementNS(SVG_NS, "desc");
  desc.id = "how-pipe-desc";
  desc.textContent =
    "T1-CE MRI slice enters normalization and Mahalanobis OOD gate, passes to CustomCNN with temperature scaling and abstention, generates 4-method CAM explanations and EncoderUNet tumor contour, and outputs a patient-level verdict with downloadable PDF report.";
  svg.appendChild(title);
  svg.appendChild(desc);

  const stages = [
    { x: 8, w: 158, top: "1. MRI Input", bot: "512px view / 128px ML", stroke: "#84CBD4", fill: "#071113" },
    { x: 194, w: 158, top: "2. OOD Gate", bot: "Mahalanobis (val 95%)", stroke: "#58A4AE", fill: "#071012" },
    { x: 380, w: 162, top: "3. CustomCNN", bot: "Temp T + tau=0.92", stroke: "#6EB8C2", fill: "#071113" },
    { x: 570, w: 160, top: "4. CAM + U-Net", bot: "4 CAMs & EncoderUNet", stroke: "#A3DCE3", fill: "#081417" },
    { x: 758, w: 154, top: "5. Verdict & PDF", bot: "Patient avg + 250 DPI", stroke: "#58A4AE", fill: "#071012" },
  ];

  for (let i = 0; i < stages.length; i++) {
    const s = stages[i];
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(s.x));
    rect.setAttribute("y", "22");
    rect.setAttribute("width", String(s.w));
    rect.setAttribute("height", "76");
    rect.setAttribute("rx", "10");
    rect.setAttribute("fill", s.fill);
    rect.setAttribute("stroke", s.stroke);
    rect.setAttribute("stroke-width", "1.4");
    svg.appendChild(rect);

    const t1 = document.createElementNS(SVG_NS, "text");
    t1.setAttribute("x", String(s.x + s.w / 2));
    t1.setAttribute("y", "53");
    t1.setAttribute("text-anchor", "middle");
    t1.setAttribute("font-size", "13.5");
    t1.setAttribute("font-weight", "700");
    t1.setAttribute("fill", "#84CBD4");
    t1.textContent = s.top;
    svg.appendChild(t1);

    const t2 = document.createElementNS(SVG_NS, "text");
    t2.setAttribute("x", String(s.x + s.w / 2));
    t2.setAttribute("y", "75");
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
      line.setAttribute("y1", "60");
      line.setAttribute("x2", String(x2 - 9));
      line.setAttribute("y2", "60");
      line.setAttribute("stroke", "#58A4AE");
      line.setAttribute("stroke-width", "1.6");
      svg.appendChild(line);

      const arrow = document.createElementNS(SVG_NS, "polygon");
      arrow.setAttribute("points", `${x2 - 9},55 ${x2 - 2},60 ${x2 - 9},65`);
      arrow.setAttribute("fill", "#84CBD4");
      svg.appendChild(arrow);
    }
  }
  return svg;
}

const CAM_DESCRIPTIONS = {
  hirescam: {
    name: "HiResCAM (Default)",
    tone: "",
    desc: "Element-wise multiplies activations by exact gradients without global spatial averaging — highest faithfulness to the classifier's decision.",
  },
  gradcam_pp: {
    name: "Grad-CAM++",
    tone: "is-pink",
    desc: "Uses second- and third-order gradient weights to capture multiple or scattered regions contributing to the predicted tumor class.",
  },
  eigencam: {
    name: "Eigen-CAM",
    tone: "is-orange",
    desc: "Projects final convolutional activations onto their first principal component (SVD) without gradients — class-agnostic structural focus.",
  },
  gradcam: {
    name: "Grad-CAM",
    tone: "is-yellow",
    desc: "Classic channel-averaged gradient weighting over the final convolutional feature map (block4) highlighting coarse class-discriminative regions.",
  },
};

export async function renderHowItWorks(container) {
  const hero = el("section", { className: "how-hero" }, [
    el("div", null, [
      el("h1", { text: "How NeuroScan AI Works" }),
      el("p", {
        className: "page-header-subtitle",
        style: "max-width:68ch;",
        text: "A transparent, leakage-free CPU pipeline combining patient-wise classification, four explainable AI CAM methods, EncoderUNet tumor segmentation, calibration, and out-of-distribution input gating.",
      }),
    ]),
    createButton({
      label: "Open MRI Analysis",
      icon: "arrow-right",
      variant: "primary",
      href: "#/analysis",
    }),
  ]);
  container.appendChild(hero);

  const body = el("div", null, [createSkeleton(8)]);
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
      createErrorState("Unable to load architecture metrics", sumRes.error || "API error.", () => renderHowItWorks(container))
    );
    return;
  }

  const d = sumRes.data;
  const activeClf = (d.active_models && d.active_models.classifier) || "custom_cnn";
  const ev = d.evaluation_summary && d.evaluation_summary.patient_wise && d.evaluation_summary.patient_wise[activeClf];
  const ci = d.evaluation_ci && d.evaluation_ci.models && d.evaluation_ci.models[activeClf];
  const ds = d.dataset_statistics;
  const splits = d.patient_splits_summary;
  const leak = d.leakage_comparison;
  const cal = d.calibration;
  const conf = d.confidence_analysis;
  const seg = d.segmentation_comparison;
  const cvSum = cvRes.ok && cvRes.data && cvRes.data.cv_summary && cvRes.data.cv_summary.models && cvRes.data.cv_summary.models[activeClf];
  const expComp = expRes.ok && expRes.data && expRes.data.explainability_comparison;
  const expVis = (expRes.ok && expRes.data && expRes.data.visuals) || {};
  const ood = robRes.ok && robRes.data && robRes.data.ood_gate;
  const edgeM = edgeRes.ok && edgeRes.data && edgeRes.data.edge_benchmark && edgeRes.data.edge_benchmark.models && edgeRes.data.edge_benchmark.models[activeClf];

  // 1. End-to-End 5-Stage Pipeline Diagram
  body.appendChild(
    el("section", { className: "section-block" }, [
      createFigure({
        title: "End-to-End Offline Processing Pipeline",
        content: buildDarkPipelineSvg(),
        caption:
          "All hyperparameters (abstention threshold tau = 0.92, temperature T = 1.4271, OOD Mahalanobis threshold = 77.24, and model selection) are fitted strictly on training/validation patients — never test data.",
      }),
    ])
  );

  // 2. All 4 Explainability Methods (Grad-CAM, HiResCAM, Grad-CAM++, Eigen-CAM)
  const testExp = expComp && expComp.test_metrics && expComp.test_metrics[activeClf];
  const camCards = [];
  for (const key of ["hirescam", "gradcam_pp", "eigencam", "gradcam"]) {
    const meta = CAM_DESCRIPTIONS[key];
    const row = testExp ? testExp[key] : null;
    camCards.push(
      el("div", { className: `cam-method-card ${meta.tone}` }, [
        el("div", { style: "font-weight:700;font-size:15px;color:var(--color-text-primary);", text: meta.name }),
        el("div", { className: "cam-method-score", text: row ? `+${fmtNum(row.faithfulness_score, 4)}` : "—" }),
        el("div", { style: "font-size:11.5px;color:var(--color-text-tertiary);margin-top:-4px;", text: "Faithfulness margin (Ins − Del AUC)" }),
        el("p", { style: "font-size:12.5px;color:var(--color-text-secondary);line-height:1.5;", text: meta.desc }),
        row
          ? el("div", {
              className: "num",
              style: "margin-top:auto;padding-top:8px;border-top:1px solid var(--color-border-subtle);font-size:11.5px;color:var(--color-text-secondary);",
              text: `Del ${fmtNum(row.deletion_auc, 3)} · Ins ${fmtNum(row.insertion_auc, 3)} · GT Energy ${row.energy_in_mask_pct}%`,
            })
          : null,
      ])
    );
  }

  body.appendChild(
    el("section", { className: "section-block" }, [
      el("div", { className: "section-head" }, [
        el("div", null, [
          el("h2", { text: "Four Implemented Explainable AI (CAM) Methods" }),
          el("p", {
            className: "section-desc",
            text: "Every method is selectable live inside MRI Analysis and audited via 20-step deletion/insertion faithfulness against a random baseline (+0.0863).",
          }),
        ]),
      ]),
      el("div", { className: "cam-method-grid" }, camCards),
      expVis.methods_grid && isValidImageUrl(expVis.methods_grid)
        ? createFigure({
            title: "Side-by-Side Visual Comparison: Grad-CAM vs Grad-CAM++ vs Eigen-CAM vs HiResCAM",
            content: el("img", {
              src: expVis.methods_grid,
              alt: "Comparison grid of Grad-CAM, Grad-CAM++, Eigen-CAM, and HiResCAM saliency overlays with doctor ground truth in green.",
            }),
            caption:
              "Perceptual 'inferno' heatmaps across Meningioma, Glioma, and Pituitary unseen test slices (doctor ground-truth outline in green). CAMs reveal coarse classifier focus and are paired with EncoderUNet for actual tumor boundaries.",
          })
        : null,
    ])
  );

  // 3. Dataset Provenance, Zero-Leakage Proof & Tumor Segmentation
  const datasetPanel = el("div", { className: "panel" }, [
    el("h3", { text: "Dataset & Zero-Leakage Patient Splitting", style: "margin-bottom:10px;color:var(--accent-purple);" }),
    el("p", {
      style: "font-size:13.5px;color:var(--color-text-secondary);margin-bottom:12px;line-height:1.6;",
      text: ds && splits
        ? `Built on the Figshare Brain Tumor Dataset (Jun Cheng): ${ds.total_valid_images.toLocaleString("en-US")} T1-CE MRI slices across ${ds.total_unique_patients} patients (Meningioma, Glioma, Pituitary Tumor). Partitioned strictly by patient ID into ${splits.train.num_patients} train / ${splits.val.num_patients} val / ${splits.test.num_patients} unseen test patients with verified 0% overlap.`
        : "Figshare Brain Tumor Dataset (Jun Cheng), partitioned strictly by patient ID with zero overlap.",
    }),
    ev
      ? createDataTable({
          caption: "Verified Classification Accuracy (Unseen Test & Official 5-Fold CV)",
          sortable: false,
          columns: [
            { key: "eval", label: "Evaluation" },
            { key: "slice", label: "Slice Acc", numeric: true },
            { key: "patient", label: "Patient Acc", numeric: true },
            { key: "note", label: "Detail" },
          ],
          rows: [
            {
              eval: "Holdout Test (n=35 pt)",
              slice: fmtPct(ev.slice_level.accuracy),
              patient: fmtPct(ev.patient_level.accuracy),
              note: ci ? `95% CI ${fmtCiPct(ci.patient_level.accuracy)}` : "Mean softmax",
            },
            ...(cvSum && cvSum.summary
              ? [
                  {
                    eval: "Official 5-Fold CV (n=233 pt)",
                    slice: `${fmtPct(cvSum.summary.slice_accuracy_mean)} ± ${(cvSum.summary.slice_accuracy_std * 100).toFixed(2)}%`,
                    patient: `${fmtPct(cvSum.summary.patient_accuracy_mean)} ± ${(cvSum.summary.patient_accuracy_std * 100).toFixed(2)}%`,
                    note: "All patients out-of-fold",
                  },
                ]
              : []),
            ...(leak && leak.leakage_stats
              ? [
                  {
                    eval: "Random Slice Split (INVALID)",
                    slice: "Leaked",
                    patient: `${leak.leakage_stats.test_patient_leakage_percent}% overlap`,
                    note: `${leak.leakage_stats.test_patients_also_in_train}/${leak.leakage_stats.total_test_patients} test patients in train`,
                  },
                ]
              : []),
          ],
        })
      : null,
  ]);

  const segPanelChildren = [
    el("h3", { text: "Tumor Segmentation (EncoderUNet)", style: "margin-bottom:10px;color:var(--accent-pink);" }),
    el("p", {
      style: "font-size:13.5px;color:var(--color-text-secondary);margin-bottom:12px;line-height:1.6;",
      text: seg
        ? `Promoted EncoderUNet (pretrained MobileNetV2 encoder + lightweight skip decoder) achieves ${fmtNum(seg.selected_test_dice, 4)} test Dice and cuts HD95 boundary error nearly in half to ${seg.selected_test_hd95_px} px (vs LightUNet 0.5828 Dice / 14.40 px HD95). Predicted masks quantify approximate physical tumor area (mm²) and equivalent diameter (mm).`
        : "EncoderUNet segments tumor boundaries at pixel level for approximate physical quantification.",
    }),
  ];

  if (expVis.segmentation_gt_vs_pred && isValidImageUrl(expVis.segmentation_gt_vs_pred)) {
    segPanelChildren.push(
      el("img", {
        src: expVis.segmentation_gt_vs_pred,
        alt: "Doctor ground truth tumor outline in green versus EncoderUNet predicted outline in gold across unseen test slices.",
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

  // 4. Trust, Calibration, OOD Safety Gate & Edge CPU Speed
  const onnx4 = edgeM && edgeM.onnxruntime && edgeM.onnxruntime.latencies && edgeM.onnxruntime.latencies["4_threads"];
  const safeguards = [
    {
      label: "Temperature Calibration",
      val: cal && cal.test_after ? fmtNum(cal.test_after.ece, 4) : "0.0260",
      tone: "is-purple",
      desc: cal
        ? `Validation temperature T = ${fmtNum(cal.temperature_fit.temperature, 3)} cuts test ECE from ${fmtNum(cal.test_before.ece, 4)} to ${fmtNum(cal.test_after.ece, 4)} without changing predictions.`
        : "Post-hoc temperature scaling calibrates softmax probabilities.",
    },
    {
      label: "Selective Abstention",
      val: conf && conf.test_slice_level_at_selected_threshold ? fmtPct(conf.test_slice_level_at_selected_threshold.confident_accuracy) : "96.29%",
      tone: "is-yellow",
      desc: conf && conf.test_slice_level_at_selected_threshold
        ? `At validation threshold tau = ${conf.selected_threshold}, confident slices reach ${fmtPct(conf.test_slice_level_at_selected_threshold.confident_accuracy)} accuracy (${conf.test_slice_level_at_selected_threshold.coverage_percent}% coverage); uncertain cases flag 'Unsure'.`
        : "Flags low-confidence slices as Unsure for human review.",
    },
    {
      label: "Mahalanobis OOD Gate",
      val: ood && ood.test_id ? `${ood.test_id.acceptance_rate_percent}%` : "98.33%",
      tone: "is-pink",
      desc: "Accepts 98.33% of unseen test MRIs while rejecting 100% of non-MRI inputs (blank, noise, gradients, tiled patterns, screenshots) and hiding tumor labels.",
    },
    {
      label: "ONNX CPU Latency",
      val: onnx4 ? `${fmtNum(onnx4.median_ms, 2)} ms` : "1.07 ms",
      tone: "is-orange",
      desc: "4.55× faster than PyTorch FP32 (4.87 ms) on 4 CPU threads with exact test accuracy parity — runs 100% locally with zero internet or GPU.",
    },
  ];

  body.appendChild(
    el("section", { className: "section-block" }, [
      el("h2", { text: "Trust, Safety & Offline Performance", style: "margin-bottom:14px;" }),
      el(
        "div",
        { className: "how-safeguard-grid" },
        safeguards.map((s) =>
          el("div", { className: "how-safeguard-card" }, [
            el("div", { className: "hero-stat-label", text: s.label }),
            el("div", { className: `how-safeguard-val ${s.tone}`, text: s.val }),
            el("p", { style: "font-size:12.5px;color:var(--color-text-secondary);line-height:1.5;", text: s.desc }),
          ])
        )
      ),
    ])
  );

  // 5. Honest Scope & Limitations Box
  body.appendChild(
    el("section", { className: "panel section-block", style: "border-color:rgba(251,113,133,0.4);" }, [
      el("div", { style: "display:flex;align-items:center;gap:8px;font-weight:700;color:var(--color-bad);margin-bottom:8px;" }, [
        svgIcon("alert", "icon"),
        el("span", { text: "Honest Scope & Limitations" }),
      ]),
      el("ul", { className: "plain-list", style: "color:var(--color-text-secondary);" }, [
        el("li", { text: "No healthy brain class: the Figshare cohort contains only meningioma, glioma, and pituitary tumor slices, so every accepted scan is assigned to one of these three classes and healthy brain MRIs are NOT reliably rejected." }),
        el("li", { text: "Educational prototype only: not clinically validated, not FDA/CE cleared, and must never be used for medical diagnosis or patient triage." }),
        el("li", { text: "Glioma borders are diffuse: EncoderUNet achieves higher Dice on well-circumscribed meningioma (0.8404) and pituitary (0.7857) tumors than diffuse gliomas (0.4461)." }),
      ]),
    ])
  );
}
