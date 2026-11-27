/* ==========================================================================
   NeuroScan AI — Overview Page (#/overview)
   Study summary composed strictly from /api/summary JSON. Zero hard-coded numbers.
   ========================================================================== */

import { api } from "/static/js/api.js";
import {
  clearChildren,
  createButton,
  createDataTable,
  createEmptyState,
  createErrorState,
  createFigure,
  createPageHeader,
  createSkeleton,
  el,
  fmtCiPct,
  fmtNum,
  fmtPct,
} from "/static/js/ui.js";

const SVG_NS = "http://www.w3.org/2000/svg";

function buildPipelineSvg() {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("viewBox", "0 0 920 116");
  svg.setAttribute("class", "svg-chart");
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-labelledby", "pipe-title pipe-desc");

  const title = document.createElementNS(SVG_NS, "title");
  title.id = "pipe-title";
  title.textContent = "NeuroScan AI processing pipeline";
  const desc = document.createElementNS(SVG_NS, "desc");
  desc.id = "pipe-desc";
  desc.textContent =
    "Horizontal flow from Figshare T1-CE MRI slice through normalization and OOD input gate, classifier with validation temperature scaling, CAM explanation and EncoderUNet segmentation, to patient-level verdict and A4 PDF report.";
  svg.appendChild(title);
  svg.appendChild(desc);

  const stages = [
    { x: 8, w: 158, top: "MRI Slice Input", bot: "128x128 min-max" },
    { x: 194, w: 158, top: "Quality & OOD Gate", bot: "Mahalanobis (val 95%)" },
    { x: 380, w: 162, top: "3-Class Classifier", bot: "Temp scaling + tau" },
    { x: 570, w: 160, top: "CAM & U-Net", bot: "HiResCAM + EncoderUNet" },
    { x: 758, w: 154, top: "Verdict & Report", bot: "Slice/Patient + PDF" },
  ];

  for (let i = 0; i < stages.length; i++) {
    const s = stages[i];
    const rect = document.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(s.x));
    rect.setAttribute("y", "22");
    rect.setAttribute("width", String(s.w));
    rect.setAttribute("height", "72");
    rect.setAttribute("rx", "8");
    rect.setAttribute("fill", i === 2 || i === 3 ? "var(--color-accent-tint)" : "var(--color-surface-elevated)");
    rect.setAttribute("stroke", i === 2 || i === 3 ? "var(--color-accent)" : "var(--color-border-strong)");
    rect.setAttribute("stroke-width", "1.2");
    svg.appendChild(rect);

    const t1 = document.createElementNS(SVG_NS, "text");
    t1.setAttribute("x", String(s.x + s.w / 2));
    t1.setAttribute("y", "52");
    t1.setAttribute("text-anchor", "middle");
    t1.setAttribute("font-size", "13");
    t1.setAttribute("font-weight", "600");
    t1.setAttribute("fill", "var(--color-text-primary)");
    t1.textContent = s.top;
    svg.appendChild(t1);

    const t2 = document.createElementNS(SVG_NS, "text");
    t2.setAttribute("x", String(s.x + s.w / 2));
    t2.setAttribute("y", "72");
    t2.setAttribute("text-anchor", "middle");
    t2.setAttribute("font-size", "11.5");
    t2.setAttribute("fill", "var(--color-text-secondary)");
    t2.textContent = s.bot;
    svg.appendChild(t2);

    if (i < stages.length - 1) {
      const x1 = s.x + s.w;
      const x2 = stages[i + 1].x;
      const line = document.createElementNS(SVG_NS, "line");
      line.setAttribute("x1", String(x1 + 3));
      line.setAttribute("y1", "58");
      line.setAttribute("x2", String(x2 - 8));
      line.setAttribute("y2", "58");
      line.setAttribute("stroke", "var(--color-text-secondary)");
      line.setAttribute("stroke-width", "1.5");
      svg.appendChild(line);

      const arrow = document.createElementNS(SVG_NS, "polygon");
      arrow.setAttribute("points", `${x2 - 8},53 ${x2 - 2},58 ${x2 - 8},63`);
      arrow.setAttribute("fill", "var(--color-text-secondary)");
      svg.appendChild(arrow);
    }
  }
  return svg;
}

export async function renderOverview(container) {
  container.appendChild(
    createPageHeader(
      "Study summary",
      "Patient-level evaluation, probability calibration, explainability audit, and tumor segmentation on T1-CE brain MRI.",
      [
        createButton({
          label: "Open analysis workstation",
          variant: "primary",
          icon: "grid",
          href: "#/analysis",
        }),
        createButton({
          label: "Print summary",
          variant: "secondary",
          icon: "printer",
          onClick: () => window.print(),
        }),
      ]
    )
  );

  const body = el("div", null, [createSkeleton(6)]);
  container.appendChild(body);

  const res = await api.summary();
  clearChildren(body);
  if (!res.ok || !res.data) {
    body.appendChild(
      createErrorState("Unable to load study summary", res.error || "Unknown API error.", () => renderOverview(container))
    );
    return;
  }

  const d = res.data;
  const ds = d.dataset_statistics;
  const splits = d.patient_splits_summary;
  const evalSum = d.evaluation_summary;
  const evalCi = d.evaluation_ci;
  const conf = d.confidence_analysis;
  const cal = d.calibration;
  const seg = d.segmentation_comparison;
  const expChoice = d.explainability_summary;
  const expComp = d.explainability_comparison;
  const leak = d.leakage_comparison;
  const activeClf = (d.active_models && d.active_models.classifier) || "custom_cnn";

  // 1. Four-sentence dynamic abstract (Mona Sans 28px line-height prose, zero hard-coded numbers)
  const sentences = [];
  if (ds && splits) {
    sentences.push(
      `This study evaluates offline CPU-only brain tumor MRI classification and segmentation on the Figshare Jun Cheng cohort (${ds.total_valid_images} T1-CE slices across ${ds.total_unique_patients} patients and three tumor classes), strictly partitioned by patient into ${splits.train.num_patients} training, ${splits.val.num_patients} validation, and ${splits.test.num_patients} unseen test patients with zero patient overlap.`
    );
  }
  if (evalSum && evalSum.patient_wise && evalSum.patient_wise[activeClf]) {
    const sl = evalSum.patient_wise[activeClf].slice_level;
    const pt = evalSum.patient_wise[activeClf].patient_level;
    const ciPt = evalCi && evalCi.models && evalCi.models[activeClf] ? evalCi.models[activeClf].patient_level.accuracy : null;
    sentences.push(
      `On unseen test patients, the selected ${activeClf} classifier reaches ${fmtPct(sl.accuracy)} slice accuracy (n = ${sl.num_samples}) and ${fmtPct(pt.accuracy)} patient-level accuracy${ciPt ? ` (95% CI ${fmtCiPct(ciPt)})` : ""} across n = ${pt.num_samples} patients via mean softmax aggregation.`
    );
  }
  if (conf && cal && cal.test_before && cal.test_after) {
    const tSl = conf.test_slice_level_at_selected_threshold;
    sentences.push(
      `Validation-tuned selective abstention (threshold ${conf.selected_threshold}) raises test slice accuracy to ${fmtPct(tSl.confident_accuracy)} at ${tSl.coverage_percent}% coverage, while post-hoc temperature scaling (T = ${fmtNum(cal.temperature_fit.temperature, 3)}) lowers test ECE from ${fmtNum(cal.test_before.ece, 4)} to ${fmtNum(cal.test_after.ece, 4)}.`
    );
  }
  if (seg && expChoice && expComp) {
    const bestM = expChoice.active_classifier_best_method || expChoice.selected_method;
    const expRow = expComp.test_metrics && expComp.test_metrics[activeClf] ? expComp.test_metrics[activeClf][bestM] : null;
    sentences.push(
      `For localization, the validation-selected ${seg.selected_variant} reaches ${fmtNum(seg.selected_test_dice, 4)} test Dice and ${seg.selected_test_hd95_px} px HD95, whereas ${bestM} explanations achieve ${expRow ? `${expRow.energy_in_mask_pct}%` : "low"} energy inside ground-truth masks and ${expRow ? fmtNum(expRow.faithfulness_score, 4) : "—"} faithfulness margin.`
    );
  }

  if (sentences.length) {
    body.appendChild(
      el("section", { className: "panel section-block" }, [
        el("h2", { text: "Abstract", style: "margin-bottom:8px;" }),
        el("p", { className: "serif-prose", text: sentences.join(" ") }),
      ])
    );
  } else {
    body.appendChild(createEmptyState("Metrics not generated yet", "Run the training and evaluation pipeline to populate study numbers.", ".\\run_all.ps1"));
  }

  // 2. Grouped results table (Metric, Value, 95% CI, n, Level)
  const tableRows = [];
  if (evalSum && evalSum.patient_wise && evalSum.patient_wise[activeClf]) {
    const sl = evalSum.patient_wise[activeClf].slice_level;
    const pt = evalSum.patient_wise[activeClf].patient_level;
    const ciM = evalCi && evalCi.models ? evalCi.models[activeClf] : null;
    tableRows.push({ _groupHeader: `Classification (${activeClf}, unseen patient-wise test)` });
    tableRows.push({
      metric: "Slice accuracy",
      value: fmtPct(sl.accuracy),
      ci: ciM ? fmtCiPct(ciM.slice_level.accuracy) : "—",
      n: sl.num_samples,
      level: "Slice",
    });
    tableRows.push({
      metric: "Slice macro-F1",
      value: fmtPct(sl.macro_f1),
      ci: ciM ? fmtCiPct(ciM.slice_level.macro_f1) : "—",
      n: sl.num_samples,
      level: "Slice",
    });
    tableRows.push({
      metric: "Patient accuracy (mean softmax)",
      value: fmtPct(pt.accuracy),
      ci: ciM ? fmtCiPct(ciM.patient_level.accuracy) : "—",
      n: pt.num_samples,
      level: "Patient",
    });
    tableRows.push({
      metric: "Patient macro-F1",
      value: fmtPct(pt.macro_f1),
      ci: ciM ? fmtCiPct(ciM.patient_level.macro_f1) : "—",
      n: pt.num_samples,
      level: "Patient",
    });
  }

  if (conf && conf.test_slice_level_at_selected_threshold) {
    const cs = conf.test_slice_level_at_selected_threshold;
    const cp = conf.test_patient_level_at_selected_threshold;
    tableRows.push({ _groupHeader: `Selective prediction (validation threshold ${conf.selected_threshold})` });
    tableRows.push({
      metric: "Confident slice accuracy",
      value: `${fmtPct(cs.confident_accuracy)} at ${cs.coverage_percent}% coverage`,
      ci: "—",
      n: cs.accepted_count,
      level: "Slice",
    });
    tableRows.push({
      metric: "Unsure slice subset accuracy",
      value: `${fmtPct(cs.unsure_subset_accuracy)} (${cs.unsure_percent}% abstained)`,
      ci: "—",
      n: cs.unsure_count,
      level: "Slice",
    });
    if (cp) {
      tableRows.push({
        metric: "Confident patient accuracy",
        value: `${fmtPct(cp.confident_accuracy)} at ${cp.coverage_percent}% coverage`,
        ci: "—",
        n: cp.accepted_count,
        level: "Patient",
      });
    }
  }

  if (cal && cal.test_before && cal.test_after) {
    tableRows.push({ _groupHeader: `Calibration (temperature T = ${fmtNum(cal.temperature_fit.temperature, 3)} on validation logits)` });
    tableRows.push({
      metric: "Expected calibration error (ECE, 15 bins)",
      value: `${fmtNum(cal.test_before.ece, 4)} to ${fmtNum(cal.test_after.ece, 4)}`,
      ci: "—",
      n: cal.test_after.n_samples,
      level: "Slice",
    });
    tableRows.push({
      metric: "Negative log-likelihood (NLL)",
      value: `${fmtNum(cal.test_before.nll, 4)} to ${fmtNum(cal.test_after.nll, 4)}`,
      ci: "—",
      n: cal.test_after.n_samples,
      level: "Slice",
    });
    tableRows.push({
      metric: "Multi-class Brier score",
      value: `${fmtNum(cal.test_before.brier_score, 4)} to ${fmtNum(cal.test_after.brier_score, 4)}`,
      ci: "—",
      n: cal.test_after.n_samples,
      level: "Slice",
    });
  }

  if (seg) {
    const win = seg.variants && seg.variants[seg.selected_variant];
    const ov = win ? win.test.overall : null;
    tableRows.push({ _groupHeader: `Segmentation (${seg.selected_variant}, selected by validation Dice)` });
    tableRows.push({
      metric: "Mean Dice similarity coefficient",
      value: fmtNum(seg.selected_test_dice, 4),
      ci: "—",
      n: ov ? ov.num_slices : "—",
      level: "Slice",
    });
    tableRows.push({
      metric: "Mean IoU",
      value: fmtNum(seg.selected_test_iou, 4),
      ci: "—",
      n: ov ? ov.num_slices : "—",
      level: "Slice",
    });
    tableRows.push({
      metric: "Mean HD95 boundary distance",
      value: seg.selected_test_hd95_px !== null ? `${seg.selected_test_hd95_px} px` : "—",
      ci: "—",
      n: ov ? ov.hd95_valid_count : "—",
      level: "Slice",
    });
  }

  if (expComp && expComp.test_metrics && expComp.test_metrics[activeClf]) {
    const bestM = (expChoice && expChoice.active_classifier_best_method) || "hirescam";
    const row = expComp.test_metrics[activeClf][bestM];
    const rand = expComp.test_metrics[activeClf].random_baseline;
    if (row) {
      tableRows.push({ _groupHeader: `Explainability (${activeClf}, ${bestM} vs random baseline)` });
      tableRows.push({
        metric: "Energy inside ground-truth tumor mask",
        value: `${row.energy_in_mask_pct}% (random ${rand ? `${rand.energy_in_mask_pct}%` : "—"})`,
        ci: "—",
        n: row.n_slices,
        level: "Slice",
      });
      tableRows.push({
        metric: "Faithfulness margin (Insertion minus Deletion AUC)",
        value: `${fmtNum(row.faithfulness_score, 4)} (random ${rand ? fmtNum(rand.faithfulness_score, 4) : "—"})`,
        ci: "—",
        n: row.n_faithfulness_slices || row.n_slices,
        level: "Slice",
      });
    }
  }

  if (!evalSum || !evalSum.patient_wise || !evalSum.patient_wise[activeClf]) {
    tableRows.push({ _groupHeader: "Classification" });
    tableRows.push({ metric: "Not computed yet", value: "Run evaluate.py", ci: "—", n: "—", level: "Slice / Patient" });
  }
  if (!conf || !conf.test_slice_level_at_selected_threshold) {
    tableRows.push({ _groupHeader: "Selective prediction" });
    tableRows.push({ metric: "Not computed yet", value: "Run confidence.py", ci: "—", n: "—", level: "Slice / Patient" });
  }
  if (!cal || !cal.test_before || !cal.test_after) {
    tableRows.push({ _groupHeader: "Calibration" });
    tableRows.push({ metric: "Not computed yet", value: "Run calibrate.py", ci: "—", n: "—", level: "Slice" });
  }
  if (!seg) {
    tableRows.push({ _groupHeader: "Segmentation" });
    tableRows.push({ metric: "Not computed yet", value: "Run train_unet.py", ci: "—", n: "—", level: "Slice" });
  }
  if (!expComp || !expComp.test_metrics || !expComp.test_metrics[activeClf]) {
    tableRows.push({ _groupHeader: "Explainability" });
    tableRows.push({ metric: "Not computed yet", value: "Run explain.py", ci: "—", n: "—", level: "Slice" });
  }

  if (tableRows.length) {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createDataTable({
          caption: "Summary of unseen-test study metrics (loaded directly from results/metrics)",
          sortable: false,
          columns: [
            { key: "metric", label: "Metric" },
            { key: "value", label: "Value", numeric: true },
            { key: "ci", label: "95% CI", numeric: true },
            { key: "n", label: "n", numeric: true },
            { key: "level", label: "Level" },
          ],
          rows: tableRows,
        }),
      ])
    );
  }

  // 3. Clean SVG Pipeline Figure
  body.appendChild(
    el("section", { className: "section-block" }, [
      createFigure({
        title: "End-to-end processing pipeline",
        content: buildPipelineSvg(),
        caption:
          "All thresholds (abstention tau, calibration temperature T, OOD Mahalanobis gate, and model selection) are fitted exclusively on training/validation patients.",
      }),
    ])
  );

  // 4. Two-column bottom: How to read these numbers + Leakage table | Limitations
  const medSlices =
    ds && ds.slices_per_patient_summary && ds.slices_per_patient_summary.median !== undefined
      ? Math.round(ds.slices_per_patient_summary.median)
      : null;
  const testPatCount = splits && splits.test ? splits.test.num_patients : null;
  const guideChildren = [
    el("h3", { text: "How to read these numbers", style: "margin-bottom:8px;" }),
    el("p", {
      style: "font-size:13px;margin-bottom:8px;",
      text: `A patient contributes multiple adjacent 2D MRI slices${medSlices ? ` (median ${medSlices} slices per patient)` : ""}. Slice-level accuracy counts every slice independently, whereas patient-level evaluation averages class probabilities across a patient's slices before taking argmax—reducing single-slice variance and reflecting real per-patient generalization.`,
    }),
    el("p", {
      style: "font-size:13px;margin-bottom:12px;",
      text: leak && leak.leakage_stats
        ? `When slices are split randomly without grouping by patient ID, ${leak.leakage_stats.test_patients_also_in_train} of ${leak.leakage_stats.total_test_patients} test patients (${leak.leakage_stats.test_patient_leakage_percent}%) also appear in training, letting high-capacity backbones memorize cranial geometry instead of tumor pathology.`
        : "Random slice-wise splitting leaks adjacent slices of the same patient between train and test sets.",
    }),
  ];

  if (leak && leak.models) {
    const leakRows = Object.entries(leak.models).map(([m, v]) => ({
      model: m,
      patient_wise: fmtPct(v.patient_wise_slice_accuracy),
      random_leaked: fmtPct(v.random_slice_accuracy_leaked),
      delta: `${v.accuracy_inflation_due_to_leakage >= 0 ? "+" : ""}${(v.accuracy_inflation_due_to_leakage * 100).toFixed(2)}%`,
    }));
    guideChildren.push(
      createDataTable({
        caption: "Patient-wise (valid) vs random slice-wise (leaked) test slice accuracy",
        sortable: false,
        columns: [
          { key: "model", label: "Model" },
          { key: "patient_wise", label: "Patient-wise", numeric: true },
          { key: "random_leaked", label: "Random leaked", numeric: true },
          { key: "delta", label: "Difference", numeric: true },
        ],
        rows: leakRows,
      })
    );
  } else {
    guideChildren.push(
      createEmptyState("Leakage comparison not computed yet", "Run the leakage demonstration to compare patient-wise vs random slice splits.", ".\\venv\\Scripts\\python.exe leakage_demo.py")
    );
  }

  const limitsList = el("ul", { className: "plain-list" }, [
    el("li", { text: "No healthy/no-tumor class: every accepted input is assigned to meningioma, glioma, or pituitary tumor. Healthy brain MRIs are not reliably rejected by the OOD gate." }),
    el("li", { text: `Single-split test cohort has ${testPatCount ? `n = ${testPatCount}` : "a small number of"} patients, producing wide 95% confidence intervals; see the Performance page for full 5-fold cross-validation dispersion.` }),
    el("li", { text: "Resizing slices to 128x128 discards 3D volumetric context and fine sub-millimetre borders; mm² tumor areas are approximate based on the dataset README spacing." }),
    el("li", { text: "CAM saliency maps show coarse classifier focus and are not clinical tumor boundaries; glioma segmentation Dice remains lower than meningioma and pituitary." }),
    el("li", { text: "Heavy Gaussian noise and exposure shifts degrade accuracy sharply while raw softmax probabilities can remain overconfident." }),
  ]);

  body.appendChild(
    el("section", { className: "grid-2 section-block" }, [
      el("div", { className: "panel" }, guideChildren),
      el("div", { className: "panel" }, [
        el("h3", { text: "Key limitations", style: "margin-bottom:8px;" }),
        limitsList,
      ]),
    ])
  );

  body.appendChild(
    el("div", {
      className: "print-only-disclaimer",
      text: `${d.disclaimer || "Educational project. Not for medical diagnosis."} | Config SHA-256: ${d.config_hash || "N/A"}`,
    })
  );
}
