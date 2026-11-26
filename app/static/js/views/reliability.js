/* ==========================================================================
   NeuroScan AI — Reliability Page (#/reliability)
   Calibration (Reliability Diagram + ECE/Brier/NLL), Risk-Coverage & AURC,
   6 Perturbation Robustness Small Multiples, and Mahalanobis OOD Input Gate.
   ========================================================================== */

import { api } from "/static/js/api.js";
import { createChartFigure, histogramChart, lineChart, reliabilityDiagram } from "/static/js/charts.js";
import {
  clearChildren,
  createDataTable,
  createEmptyState,
  createErrorState,
  createPageHeader,
  createSegmentedControl,
  createSkeleton,
  el,
  fmtNum,
  fmtPct,
  svgIcon,
} from "/static/js/ui.js";

const PERT_TITLES = {
  gaussian_noise: { title: "Gaussian noise", xLabel: "Noise std (sigma)" },
  gaussian_blur: { title: "Gaussian blur", xLabel: "Blur sigma (px)" },
  brightness_shift: { title: "Brightness shift", xLabel: "Additive shift" },
  contrast_scale: { title: "Contrast scaling", xLabel: "Contrast factor" },
  rotation: { title: "In-plane rotation", xLabel: "Degrees" },
  jpeg_compression: { title: "JPEG compression", xLabel: "JPEG quality" },
};

const SIGNAL_LABELS = {
  max_softmax: "Max softmax",
  calibrated_max_softmax: "Calibrated softmax",
  predictive_entropy: "Neg. entropy",
  mc_dropout_mean_conf: "MC-Dropout conf",
  mc_dropout_mutual_info: "MC-Dropout MI",
};

export async function renderReliability(container) {
  container.appendChild(
    createPageHeader(
      "Reliability & safety audit",
      "Post-hoc temperature scaling, selective prediction risk-coverage curves, perturbation stress tests, and OOD input gate."
    )
  );

  const body = el("div", null, [createSkeleton(7)]);
  container.appendChild(body);

  const [calRes, robRes] = await Promise.all([api.calibration(), api.robustness()]);
  clearChildren(body);

  if (!calRes.ok && !robRes.ok) {
    body.appendChild(
      createErrorState("Unable to load reliability metrics", calRes.error || robRes.error || "API error.", () => renderReliability(container))
    );
    return;
  }

  const calPayload = calRes.ok && calRes.data ? calRes.data : {};
  const robPayload = robRes.ok && robRes.data ? robRes.data : {};
  const cal = calPayload.calibration;
  const unc = calPayload.uncertainty_comparison;
  const conf = calPayload.confidence_analysis;
  const rob = robPayload.robustness;
  const ood = robPayload.ood_gate;

  // 1. Calibration Section (Reliability diagram + ECE/Brier/NLL table)
  if (cal && cal.test_before && cal.test_after) {
    const temp = cal.temperature_fit ? cal.temperature_fit.temperature : null;
    const relSvg = reliabilityDiagram({
      title: "Reliability diagram before and after temperature scaling",
      desc: "Empirical accuracy versus predicted confidence across 15 equal-width bins on unseen test slices before and after validation-fitted temperature scaling.",
      binsBefore: cal.test_before.reliability_bins || [],
      binsAfter: cal.test_after.reliability_bins || [],
    });

    const binTableRows = (cal.test_after.reliability_bins || [])
      .map((b, i) => {
        const b0 = (cal.test_before.reliability_bins || [])[i];
        if ((!b || b.count === 0) && (!b0 || b0.count === 0)) return null;
        return {
          range: `${(b.bin_lower * 100).toFixed(0)}% to ${(b.bin_upper * 100).toFixed(0)}%`,
          n_before: b0 ? b0.count : 0,
          acc_before: b0 && b0.accuracy !== null ? fmtPct(b0.accuracy, 1) : "—",
          n_after: b.count,
          acc_after: b.accuracy !== null ? fmtPct(b.accuracy, 1) : "—",
        };
      })
      .filter(Boolean);

    const calMetricsTable = createDataTable({
      caption: `Calibration summary (${cal.active_model}, T = ${fmtNum(temp, 4)} fitted on validation logits only)`,
      sortable: false,
      columns: [
        { key: "split", label: "Split & state" },
        { key: "ece", label: "ECE (15 bins)", numeric: true },
        { key: "brier", label: "Brier score", numeric: true },
        { key: "nll", label: "NLL", numeric: true },
        { key: "n", label: "n", numeric: true },
      ],
      rows: [
        {
          split: "Validation before",
          ece: fmtNum(cal.validation_before.ece, 5),
          brier: fmtNum(cal.validation_before.brier_score, 5),
          nll: fmtNum(cal.validation_before.nll, 5),
          n: cal.validation_before.n_samples,
        },
        {
          split: "Validation after",
          ece: fmtNum(cal.validation_after.ece, 5),
          brier: fmtNum(cal.validation_after.brier_score, 5),
          nll: fmtNum(cal.validation_after.nll, 5),
          n: cal.validation_after.n_samples,
        },
        {
          split: "Unseen test before",
          ece: fmtNum(cal.test_before.ece, 5),
          brier: fmtNum(cal.test_before.brier_score, 5),
          nll: fmtNum(cal.test_before.nll, 5),
          n: cal.test_before.n_samples,
        },
        {
          split: "Unseen test after",
          ece: fmtNum(cal.test_after.ece, 5),
          brier: fmtNum(cal.test_after.brier_score, 5),
          nll: fmtNum(cal.test_after.nll, 5),
          n: cal.test_after.n_samples,
        },
      ],
    });

    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: "Probability calibration (temperature scaling)" }),
            el("p", {
              className: "section-desc",
              text: `Single scalar temperature T = ${fmtNum(temp, 4)} reduces unseen test ECE from ${fmtNum(cal.test_before.ece, 5)} to ${fmtNum(cal.test_after.ece, 5)} without altering predicted classes.`,
            }),
          ]),
        ]),
        el("div", { className: "grid-2" }, [
          createChartFigure({
            title: "Test reliability diagram (15 bins)",
            caption: "Bars closer to the dashed diagonal indicate better-calibrated probabilities.",
            svg: relSvg,
            tableConfig: {
              caption: "Non-empty test reliability bins",
              columns: [
                { key: "range", label: "Confidence bin" },
                { key: "n_before", label: "n (before)", numeric: true },
                { key: "acc_before", label: "Acc (before)", numeric: true },
                { key: "n_after", label: "n (after)", numeric: true },
                { key: "acc_after", label: "Acc (after)", numeric: true },
              ],
              rows: binTableRows,
            },
          }),
          el("div", null, [calMetricsTable]),
        ]),
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("Calibration not computed yet", "Run calibrate.py to fit validation temperature scaling.", ".\\venv\\Scripts\\python.exe calibrate.py"),
      ])
    );
  }

  // 2. Selective Prediction Risk-Coverage Curves & AURC Table
  if (unc && unc.test_slice_risk_coverage) {
    let rcLevel = "slice";
    const rcHost = el("div");

    function renderRiskCov() {
      clearChildren(rcHost);
      const rcMap = rcLevel === "slice" ? unc.test_slice_risk_coverage : unc.test_patient_risk_coverage || {};
      const valMap = unc.validation_risk_coverage || {};
      const sigKeys = Object.keys(rcMap);

      const selCov =
        rcLevel === "slice" && conf && conf.test_slice_level_at_selected_threshold
          ? conf.test_slice_level_at_selected_threshold.coverage_percent
          : rcLevel === "patient" && conf && conf.test_patient_level_at_selected_threshold
          ? conf.test_patient_level_at_selected_threshold.coverage_percent
          : null;

      const series = sigKeys.map((k) => ({
        name: SIGNAL_LABELS[k] || k,
        points: (rcMap[k].curve || []).map((pt) => ({
          x: Number(pt.coverage) * 100,
          y: Number(pt.risk) * 100,
        })),
      }));

      const maxRisk = Math.max(15, ...series.flatMap((s) => s.points.map((p) => p.y)));
      const yCeiling = Math.min(100, Math.ceil(maxRisk / 5) * 5);

      const svg = lineChart({
        title: `Risk-coverage curves (${rcLevel} level)`,
        desc: "Selective error rate (risk %) versus accepted fraction (coverage %) for each uncertainty signal.",
        series,
        xLabel: "Coverage (% accepted)",
        yLabel: "Selective risk (% error)",
        xMin: 0,
        xMax: 100,
        yMin: 0,
        yMax: yCeiling,
        xFmt: (v) => `${Math.round(v)}%`,
        yFmt: (v) => `${Math.round(v)}%`,
        vLine: selCov !== null ? { x: selCov, label: `tau=${unc.default_threshold} (${selCov}%)` } : null,
      });

      const aurcRows = sigKeys.map((k) => {
        const t = rcMap[k];
        const v = valMap[k];
        return {
          signal: (SIGNAL_LABELS[k] || k) + (k === unc.best_signal_by_val_aurc ? " (best val)" : ""),
          val_aurc: v ? fmtNum(v.aurc, 5) : "—",
          test_aurc: fmtNum(t.aurc, 5),
          acc70: t.accuracy_at_coverage && t.accuracy_at_coverage["70%"] !== undefined ? fmtPct(t.accuracy_at_coverage["70%"]) : "—",
          acc80: t.accuracy_at_coverage && t.accuracy_at_coverage["80%"] !== undefined ? fmtPct(t.accuracy_at_coverage["80%"]) : "—",
          n: t.n_samples,
        };
      });

      rcHost.appendChild(
        el("div", { className: "grid-2" }, [
          createChartFigure({
            title: `Selective risk vs coverage (${rcLevel} level)`,
            caption:
              rcLevel === "patient" && unc.patient_level_note
                ? unc.patient_level_note
                : `Lower curve and lower AURC are better. Dashed vertical line marks validation-selected threshold tau = ${unc.default_threshold}.`,
            svg,
            tableConfig: {
              caption: "Risk-coverage AURC and accuracy at fixed coverages",
              columns: [
                { key: "signal", label: "Uncertainty signal" },
                { key: "test_aurc", label: "Test AURC", numeric: true },
                { key: "acc70", label: "Acc @ 70%", numeric: true },
                { key: "acc80", label: "Acc @ 80%", numeric: true },
              ],
              rows: aurcRows,
            },
          }),
          createDataTable({
            caption: `Uncertainty signal AURC comparison (${rcLevel} level, MC-Dropout passes = ${unc.mc_dropout_passes || 0})`,
            columns: [
              { key: "signal", label: "Signal" },
              { key: "val_aurc", label: "Val AURC", numeric: true },
              { key: "test_aurc", label: "Test AURC", numeric: true },
              { key: "acc70", label: "Acc@70%", numeric: true },
              { key: "acc80", label: "Acc@80%", numeric: true },
              { key: "n", label: "n", numeric: true },
            ],
            rows: aurcRows,
          }),
        ])
      );
    }

    renderRiskCov();
    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: "Selective prediction & uncertainty signals" }),
            el("p", {
              className: "section-desc",
              text: "Comparing raw max softmax, calibrated softmax, predictive entropy, and MC-Dropout (20 stochastic passes) by Area Under the Risk-Coverage curve (AURC).",
            }),
          ]),
          createSegmentedControl(
            [
              { value: "slice", label: "Slice (n=480)" },
              { value: "patient", label: "Patient (n=35)" },
            ],
            "slice",
            (v) => {
              rcLevel = v;
              renderRiskCov();
            },
            "Risk-coverage evaluation level"
          ),
        ]),
        rcHost,
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("Uncertainty comparison not computed yet", "Run calibrate.py to compute risk-coverage curves and AURC.", ".\\venv\\Scripts\\python.exe calibrate.py"),
      ])
    );
  }

  // 3. Robustness Small Multiples (6 Perturbation Families)
  if (rob && rob.models) {
    const modelNames = Object.keys(rob.models);
    const pertNames = Object.keys(rob.perturbation_specs || {});
    const grid = el("div", { className: "grid-3" });

    for (const pName of pertNames) {
      const meta = PERT_TITLES[pName] || { title: pName, xLabel: "Severity" };
      const series = modelNames.map((m) => {
        const list = (rob.models[m].perturbations && rob.models[m].perturbations[pName]) || [];
        return {
          name: m,
          points: list.map((r) => ({ x: Number(r.severity), y: Number(r.slice_accuracy) * 100 })),
        };
      });

      const severities = (rob.perturbation_specs[pName] || []).map(Number);
      const svg = lineChart({
        title: `${meta.title} robustness`,
        desc: `Test slice accuracy under ${meta.title} across severities for each classifier.`,
        series,
        xLabel: meta.xLabel,
        yLabel: "Slice acc (%)",
        xMin: Math.min(...severities),
        xMax: Math.max(...severities),
        yMin: 0,
        yMax: 100,
        xFmt: (v) => String(v),
        yFmt: (v) => `${Math.round(v)}%`,
        compact: true,
        xTicksOverride: severities,
      });

      const tblRows = severities.map((sev, idx) => {
        const row = { severity: String(sev) };
        for (const m of modelNames) {
          const item = ((rob.models[m].perturbations && rob.models[m].perturbations[pName]) || [])[idx];
          row[m] = item ? fmtPct(item.slice_accuracy) : "—";
        }
        return row;
      });

      grid.appendChild(
        createChartFigure({
          title: meta.title,
          caption: `Clean slice accuracy: ${modelNames.map((m) => `${m} ${fmtPct(rob.models[m].clean.slice_accuracy)}`).join(", ")}.`,
          svg,
          tableConfig: {
            caption: `${meta.title} slice accuracy by severity`,
            columns: [
              { key: "severity", label: meta.xLabel, numeric: true },
              ...modelNames.map((m) => ({ key: m, label: m, numeric: true })),
            ],
            rows: tblRows,
          },
        })
      );
    }

    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: "Perturbation robustness stress tests" }),
            el("p", {
              className: "section-desc",
              text: `Evaluated across all n = ${rob.n_test_slices} unseen test slices. Severe Gaussian noise and exposure shifts reduce accuracy sharply while raw softmax can stay overconfident.`,
            }),
          ]),
        ]),
        grid,
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("Robustness tests not computed yet", "Run robustness.py to evaluate all 6 perturbation families.", ".\\venv\\Scripts\\python.exe robustness.py"),
      ])
    );
  }

  // 4. OOD Input Gate Section
  if (ood && ood.ood_sets) {
    const oodRows = [
      {
        dataset: "Validation MRI (ID)",
        n: ood.validation_id.n_slices,
        behavior: `${ood.validation_id.acceptance_rate_percent}% accepted`,
        energy: "—",
        mean_d: fmtNum(ood.validation_id.mean_mahalanobis, 1),
      },
      {
        dataset: "Unseen test MRI (ID)",
        n: ood.test_id.n_slices,
        behavior: `${ood.test_id.acceptance_rate_percent}% accepted`,
        energy: `${ood.test_id.energy_acceptance_rate_percent}% accepted`,
        mean_d: fmtNum(ood.test_id.mean_mahalanobis, 1),
      },
      ...Object.entries(ood.ood_sets).map(([name, info]) => ({
        dataset: `OOD: ${name.replace(/_/g, " ")}`,
        n: info.n_samples,
        behavior: `${info.rejection_rate_percent}% rejected`,
        energy: `${info.energy_rejection_rate_percent}% rejected`,
        mean_d: info.mean_mahalanobis !== null ? fmtNum(info.mean_mahalanobis, 1) : "Quality gate",
      })),
    ];

    const histSvg = histogramChart({
      title: "OOD input gate Mahalanobis distance histogram",
      desc: "Distribution of class-conditional Mahalanobis distances for unseen test MRI slices vs synthetic OOD images with validation threshold marked.",
      bins: ood.histogram_bins || [],
      threshold: ood.mahalanobis_threshold,
      thresholdLabel: `tau = ${fmtNum(ood.mahalanobis_threshold, 1)}`,
    });

    const histTableRows = (ood.histogram_bins || [])
      .filter((b) => b.id_count > 0 || b.ood_count > 0)
      .map((b) => ({
        range: `${Math.round(b.bin_lower)} to ${Math.round(b.bin_upper)}`,
        id_count: b.id_count,
        ood_count: b.ood_count,
      }));

    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: "Out-of-distribution (OOD) input gate" }),
            el("p", {
              className: "section-desc",
              text: `Class-conditional Mahalanobis distance in penultimate feature space (fitted on training features, threshold ${fmtNum(ood.mahalanobis_threshold, 2)} set for 95% validation acceptance) plus image quality checks.`,
            }),
          ]),
        ]),
        el("div", { className: "grid-2" }, [
          createDataTable({
            caption: "ID acceptance and OOD rejection rates (Mahalanobis gate vs logit energy baseline)",
            sortable: false,
            columns: [
              { key: "dataset", label: "Evaluation set" },
              { key: "n", label: "n", numeric: true },
              { key: "behavior", label: "Mahalanobis gate", numeric: true },
              { key: "energy", label: "Energy baseline", numeric: true },
              { key: "mean_d", label: "Mean Mahalanobis", numeric: true },
            ],
            rows: oodRows,
          }),
          createChartFigure({
            title: "Mahalanobis distance separation (ID vs OOD)",
            caption: `Threshold ${fmtNum(ood.mahalanobis_threshold, 2)} accepts ${ood.test_id.acceptance_rate_percent}% of unseen test MRIs while rejecting 100% of tested non-MRI OOD sets. Logit energy rejected 0.0% of those OOD sets.`,
            svg: histSvg,
            tableConfig: {
              caption: "Mahalanobis histogram bin counts",
              columns: [
                { key: "range", label: "Distance bin" },
                { key: "id_count", label: "Test MRI (ID)", numeric: true },
                { key: "ood_count", label: "Non-MRI (OOD)", numeric: true },
              ],
              rows: histTableRows,
            },
          }),
        ]),
        el("div", { className: "state-box is-error", style: "margin-top:16px;" }, [
          el("div", { className: "state-box-title" }, [
            svgIcon("alert"),
            el("span", { text: "Important limitation: healthy brain MRIs are not covered" }),
          ]),
          el("p", {
            text: "The Figshare Jun Cheng training cohort contains ONLY meningioma, glioma, and pituitary tumor slices and ZERO tumor-free healthy brain MRIs. Because a healthy brain MRI shares almost identical cranial anatomy with tumor-bearing slices, this input gate cannot reliably reject healthy brains. Never use this tool to screen healthy scans.",
          }),
        ]),
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("OOD input gate not computed yet", "Run ood_gate.py to fit and evaluate the Mahalanobis input gate.", ".\\venv\\Scripts\\python.exe ood_gate.py"),
      ])
    );
  }
}
