/* ==========================================================================
   NeuroScan AI — Performance Page (#/performance)
   Holdout CIs, Per-Class Breakdown, Switchable Confusion Matrix, 5-Fold CV,
   Patient-Wise vs Random Split Leakage Demo, and McNemar Paired Test.
   ========================================================================== */

import { api } from "/static/js/api.js";
import { barWithErrorBars, boxPlot, createChartFigure, heatMatrix } from "/static/js/charts.js";
import {
  clearChildren,
  createDataTable,
  createEmptyState,
  createErrorState,
  createPageHeader,
  createSegmentedControl,
  createSkeleton,
  el,
  fmtCiPct,
  fmtNum,
  fmtPct,
} from "/static/js/ui.js";

const CLASS_LABELS = ["Meningioma", "Glioma", "Pituitary"];
const CLASS_KEYS = ["meningioma", "glioma", "pituitary"];

function rowNormalizeMatrix(mat) {
  return mat.map((row) => {
    const sum = row.reduce((a, b) => a + Number(b), 0) || 1;
    return row.map((v) => Number(v) / sum);
  });
}

export async function renderPerformance(container) {
  container.appendChild(
    createPageHeader(
      "Model performance",
      "Patient-clustered 95% confidence intervals, official 5-fold cross-validation, leakage demonstration, and paired significance testing."
    )
  );

  const body = el("div", null, [createSkeleton(7)]);
  container.appendChild(body);

  const [sumRes, cvRes] = await Promise.all([api.summary(), api.cv()]);
  clearChildren(body);

  if (!sumRes.ok || !sumRes.data) {
    body.appendChild(
      createErrorState("Unable to load performance metrics", sumRes.error || "API error.", () => renderPerformance(container))
    );
    return;
  }

  const d = sumRes.data;
  const evalSum = d.evaluation_summary;
  const evalCi = d.evaluation_ci;
  const leak = d.leakage_comparison;
  const mcn = d.mcnemar;
  const activeClf = (d.active_models && d.active_models.classifier) || "custom_cnn";

  // 1. Holdout Models Table + Bar Chart with 95% CI error bars
  if (evalSum && evalSum.patient_wise) {
    const modelKeys = Object.keys(evalSum.patient_wise);
    const modelRows = [];
    for (const m of modelKeys) {
      const pw = evalSum.patient_wise[m];
      const ci = evalCi && evalCi.models ? evalCi.models[m] : null;
      modelRows.push({
        model: m === activeClf ? `${m} (active)` : m,
        slice_acc: fmtPct(pw.slice_level.accuracy),
        slice_acc_ci: ci ? fmtCiPct(ci.slice_level.accuracy) : "—",
        slice_f1: fmtPct(pw.slice_level.macro_f1),
        slice_f1_ci: ci ? fmtCiPct(ci.slice_level.macro_f1) : "—",
        pat_acc: fmtPct(pw.patient_level.accuracy),
        pat_acc_ci: ci ? fmtCiPct(ci.patient_level.accuracy) : "—",
        pat_f1: fmtPct(pw.patient_level.macro_f1),
        pat_f1_ci: ci ? fmtCiPct(ci.patient_level.macro_f1) : "—",
        n: `${pw.slice_level.num_samples} / ${pw.patient_level.num_samples}`,
      });
    }

    const chartGroups = [
      { label: "Slice accuracy", metric: ["slice_level", "accuracy"] },
      { label: "Slice macro-F1", metric: ["slice_level", "macro_f1"] },
      { label: "Patient accuracy", metric: ["patient_level", "accuracy"] },
      { label: "Patient macro-F1", metric: ["patient_level", "macro_f1"] },
    ].map((g) => ({
      label: g.label,
      items: modelKeys.map((m) => {
        const val = evalSum.patient_wise[m][g.metric[0]][g.metric[1]] * 100;
        const ciObj = evalCi && evalCi.models && evalCi.models[m] ? evalCi.models[m][g.metric[0]][g.metric[1]] : null;
        return {
          series: m,
          value: val,
          lower: ciObj ? ciObj.lower * 100 : null,
          upper: ciObj ? ciObj.upper * 100 : null,
        };
      }),
    }));

    const barSvg = barWithErrorBars({
      title: "Holdout test classification metrics with 95% patient-clustered CIs",
      desc: "Grouped bars comparing custom_cnn and mobilenet_v2 on slice and patient accuracy and macro-F1 with 95% confidence whiskers.",
      groups: chartGroups,
      seriesNames: modelKeys,
      yLabel: "Score (%)",
      yMin: 60,
      yMax: 100,
    });

    const barTableRows = chartGroups.flatMap((g) =>
      g.items.map((it) => ({
        metric: g.label,
        model: it.series,
        value: `${it.value.toFixed(2)}%`,
        ci: it.lower !== null ? `${it.lower.toFixed(1)}% to ${it.upper.toFixed(1)}%` : "—",
      }))
    );

    body.appendChild(
      el("section", { className: "section-block" }, [
        createDataTable({
          caption: "Holdout unseen-test comparison (n = slices / patients; 95% patient-clustered bootstrap CIs)",
          columns: [
            { key: "model", label: "Model" },
            { key: "slice_acc", label: "Slice acc", numeric: true },
            { key: "slice_acc_ci", label: "Slice acc 95% CI", numeric: true },
            { key: "slice_f1", label: "Slice F1", numeric: true },
            { key: "pat_acc", label: "Patient acc", numeric: true },
            { key: "pat_acc_ci", label: "Patient acc 95% CI", numeric: true },
            { key: "pat_f1", label: "Patient F1", numeric: true },
            { key: "n", label: "n (sl/pt)", numeric: true },
          ],
          rows: modelRows,
        }),
      ])
    );

    body.appendChild(
      el("section", { className: "section-block" }, [
        createChartFigure({
          title: "Holdout model comparison with 95% confidence intervals",
          caption: evalCi ? `${evalCi.method} (${evalCi.n_boot} replicates).` : "Holdout test metrics.",
          svg: barSvg,
          tableConfig: {
            caption: "Holdout comparison values with 95% CIs",
            columns: [
              { key: "metric", label: "Metric" },
              { key: "model", label: "Model" },
              { key: "value", label: "Point estimate", numeric: true },
              { key: "ci", label: "95% CI", numeric: true },
            ],
            rows: barTableRows,
          },
        }),
      ])
    );
  } else {
    body.appendChild(
      createEmptyState("Holdout evaluation not computed yet", "Run evaluate.py to compute patient-wise test metrics and bootstrap CIs.", ".\\venv\\Scripts\\python.exe evaluate.py")
    );
  }

  // 2. Per-Class Performance + Interactive Confusion Matrix (side-by-side)
  if (evalSum && evalSum.patient_wise && evalSum.patient_wise[activeClf]) {
    const activeData = evalSum.patient_wise[activeClf];
    let pcLevel = "slice_level";
    let cmLevel = "slice_level";
    let cmNorm = false;

    const pcHost = el("div");
    const cmHost = el("div");

    function renderPerClass() {
      clearChildren(pcHost);
      const pc = activeData[pcLevel].per_class || {};
      const rows = CLASS_KEYS.map((k, idx) => {
        const c = pc[k] || {};
        return {
          cls: CLASS_LABELS[idx],
          precision: fmtPct(c.precision),
          recall: fmtPct(c.recall),
          f1: fmtPct(c.f1),
          support: c.support ?? "—",
        };
      });
      pcHost.appendChild(
        createDataTable({
          caption: `Per-class test breakdown for ${activeClf} (${pcLevel === "slice_level" ? "slice level" : "patient level"})`,
          columns: [
            { key: "cls", label: "Tumor class" },
            { key: "precision", label: "Precision", numeric: true },
            { key: "recall", label: "Recall", numeric: true },
            { key: "f1", label: "F1", numeric: true },
            { key: "support", label: "Support (n)", numeric: true },
          ],
          rows,
        })
      );
    }

    function renderCm() {
      clearChildren(cmHost);
      const rawMat = activeData[cmLevel].confusion_matrix;
      if (!rawMat) return;
      const mat = cmNorm ? rowNormalizeMatrix(rawMat) : rawMat;
      const svg = heatMatrix({
        title: `Confusion matrix (${cmLevel === "slice_level" ? "slice" : "patient"}, ${cmNorm ? "row-normalized" : "counts"})`,
        desc: `3x3 confusion matrix across meningioma, glioma, and pituitary for ${activeClf}.`,
        labels: CLASS_LABELS,
        matrix: mat,
        normalized: cmNorm,
      });

      const tblRows = CLASS_LABELS.map((lbl, r) => ({
        true_cls: lbl,
        men: cmNorm ? `${(mat[r][0] * 100).toFixed(1)}%` : String(mat[r][0]),
        gli: cmNorm ? `${(mat[r][1] * 100).toFixed(1)}%` : String(mat[r][1]),
        pit: cmNorm ? `${(mat[r][2] * 100).toFixed(1)}%` : String(mat[r][2]),
      }));

      cmHost.appendChild(
        createChartFigure({
          title: `Confusion matrix (${activeClf})`,
          caption: `Showing ${cmLevel === "slice_level" ? "unseen test slices (n = 480)" : "unseen test patients (n = 35)"} as ${cmNorm ? "row-normalized percentages" : "raw counts"}.`,
          svg,
          tableConfig: {
            caption: "Confusion matrix tabular view",
            columns: [
              { key: "true_cls", label: "True \\ Pred" },
              { key: "men", label: "Meningioma", numeric: true },
              { key: "gli", label: "Glioma", numeric: true },
              { key: "pit", label: "Pituitary", numeric: true },
            ],
            rows: tblRows,
          },
        })
      );
    }

    const pcPanel = el("div", { className: "panel" }, [
      el("div", { className: "section-head" }, [
        el("h2", { text: `Per-class metrics (${activeClf})` }),
        createSegmentedControl(
          [
            { value: "slice_level", label: "Slice" },
            { value: "patient_level", label: "Patient" },
          ],
          "slice_level",
          (v) => {
            pcLevel = v;
            renderPerClass();
          },
          "Per-class evaluation level"
        ),
      ]),
      pcHost,
    ]);

    const cmPanel = el("div", { className: "panel" }, [
      el("div", { className: "section-head" }, [
        el("h2", { text: "Confusion matrix" }),
        el("div", { className: "btn-group" }, [
          createSegmentedControl(
            [
              { value: "slice_level", label: "Slice" },
              { value: "patient_level", label: "Patient" },
            ],
            "slice_level",
            (v) => {
              cmLevel = v;
              renderCm();
            },
            "Confusion matrix level"
          ),
          createSegmentedControl(
            [
              { value: "counts", label: "Counts" },
              { value: "pct", label: "Row %" },
            ],
            "counts",
            (v) => {
              cmNorm = v === "pct";
              renderCm();
            },
            "Confusion matrix display mode"
          ),
        ]),
      ]),
      cmHost,
    ]);

    renderPerClass();
    renderCm();
    body.appendChild(el("section", { className: "grid-2 section-block" }, [pcPanel, cmPanel]));
  }

  // 3. Official 5-Fold Patient-Wise Cross-Validation
  const cvData = cvRes.ok && cvRes.data ? cvRes.data.cv_summary : null;
  if (cvData && cvData.models && cvData.models[activeClf]) {
    const cvM = cvData.models[activeClf];
    const sum = cvM.summary;
    const folds = cvM.folds || [];

    const foldRows = folds.map((f) => ({
      fold: `Fold ${f.fold}`,
      test_sl: f.n_test_slices,
      test_pt: f.n_test_patients,
      sl_acc: fmtPct(f.slice_level.accuracy),
      sl_f1: fmtPct(f.slice_level.macro_f1),
      pt_acc: fmtPct(f.patient_level.accuracy),
      pt_f1: fmtPct(f.patient_level.macro_f1),
    }));
    foldRows.push({
      fold: "Mean +/- SD",
      test_sl: cvM.pooled_oof ? cvM.pooled_oof.slice_level.num_samples : "—",
      test_pt: cvM.pooled_oof ? cvM.pooled_oof.patient_level.num_samples : "—",
      sl_acc: `${fmtPct(sum.slice_accuracy_mean)} +/- ${(sum.slice_accuracy_std * 100).toFixed(2)}%`,
      sl_f1: `${fmtPct(sum.slice_macro_f1_mean)} +/- ${(sum.slice_macro_f1_std * 100).toFixed(2)}%`,
      pt_acc: `${fmtPct(sum.patient_accuracy_mean)} +/- ${(sum.patient_accuracy_std * 100).toFixed(2)}%`,
      pt_f1: `${fmtPct(sum.patient_macro_f1_mean)} +/- ${(sum.patient_macro_f1_std * 100).toFixed(2)}%`,
    });

    const boxSeries = [
      { label: "Slice acc", values: folds.map((f) => f.slice_level.accuracy * 100) },
      { label: "Slice macro-F1", values: folds.map((f) => f.slice_level.macro_f1 * 100) },
      { label: "Patient acc", values: folds.map((f) => f.patient_level.accuracy * 100) },
      { label: "Patient macro-F1", values: folds.map((f) => f.patient_level.macro_f1 * 100) },
    ];

    const cvBoxSvg = boxPlot({
      title: `5-fold patient-wise CV fold dispersion (${activeClf})`,
      desc: "Box plots with overlaid per-fold points showing slice and patient accuracy and macro-F1 across 5 patient-disjoint folds.",
      series: boxSeries,
      yLabel: "Score (%)",
      yMin: 60,
      yMax: 100,
    });

    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: `Official 5-fold patient-wise cross-validation (${activeClf})` }),
            el("p", {
              className: "section-desc",
              text: `Fold source: ${cvData.fold_source}. Mean patient accuracy ${fmtPct(sum.patient_accuracy_mean)} (+/- ${(sum.patient_accuracy_std * 100).toFixed(2)}%), slice accuracy ${fmtPct(sum.slice_accuracy_mean)} (+/- ${(sum.slice_accuracy_std * 100).toFixed(2)}%). Multi-fold CV provides a more conservative estimate than the single seed-77 holdout split.`,
            }),
          ]),
        ]),
        el("div", { className: "grid-2" }, [
          createDataTable({
            caption: "Per-fold unseen test results (every patient evaluated once out-of-fold)",
            sortable: false,
            columns: [
              { key: "fold", label: "Fold" },
              { key: "test_sl", label: "Slices", numeric: true },
              { key: "test_pt", label: "Patients", numeric: true },
              { key: "sl_acc", label: "Slice acc", numeric: true },
              { key: "sl_f1", label: "Slice F1", numeric: true },
              { key: "pt_acc", label: "Patient acc", numeric: true },
              { key: "pt_f1", label: "Patient F1", numeric: true },
            ],
            rows: foldRows,
          }),
          createChartFigure({
            title: "Fold-to-fold dispersion",
            caption: `Distribution across ${folds.length} official cvind.mat folds (dots show individual folds).`,
            svg: cvBoxSvg,
            tableConfig: {
              caption: "Per-fold CV summary",
              columns: [
                { key: "fold", label: "Fold" },
                { key: "sl_acc", label: "Slice acc", numeric: true },
                { key: "pt_acc", label: "Patient acc", numeric: true },
              ],
              rows: foldRows,
            },
          }),
        ]),
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState(
          "5-fold cross-validation not computed yet",
          "Run cross_validate.py to evaluate patient-disjoint folds from cvind.mat.",
          (cvRes.data && cvRes.data.command) || ".\\venv\\Scripts\\python.exe cross_validate.py"
        ),
      ])
    );
  }

  // 4. Bottom Grid: Data Leakage Demonstration + McNemar Paired Test
  const leakCard = el("div", { className: "panel" });
  leakCard.appendChild(el("h2", { text: "Data leakage demonstration", style: "margin-bottom:8px;" }));
  if (leak && leak.models && leak.leakage_stats) {
    const ls = leak.leakage_stats;
    leakCard.appendChild(
      el("p", {
        style: "font-size:13px;margin-bottom:10px;",
        text: `Splitting 2D MRI slices randomly puts ${ls.test_patients_also_in_train} of ${ls.total_test_patients} test patients (${ls.test_patient_leakage_percent}%) into the training set simultaneously. Adjacent slices from the same skull let higher-capacity models memorize patient anatomy rather than tumor pathology, artificially inflating apparent test accuracy.`,
      })
    );
    const lRows = Object.entries(leak.models).map(([m, v]) => ({
      model: m,
      pw: fmtPct(v.patient_wise_slice_accuracy),
      rnd: fmtPct(v.random_slice_accuracy_leaked),
      diff: `${v.accuracy_inflation_due_to_leakage >= 0 ? "+" : ""}${(v.accuracy_inflation_due_to_leakage * 100).toFixed(2)}%`,
    }));
    leakCard.appendChild(
      createDataTable({
        caption: `Patient-wise (0% overlap) vs random slice-wise (${ls.test_patient_leakage_percent}% test-patient overlap)`,
        sortable: false,
        columns: [
          { key: "model", label: "Model" },
          { key: "pw", label: "Patient-wise", numeric: true },
          { key: "rnd", label: "Random leaked", numeric: true },
          { key: "diff", label: "Inflation", numeric: true },
        ],
        rows: lRows,
      })
    );
  } else {
    leakCard.appendChild(
      createEmptyState("Leakage demo not computed yet", "Run leakage_demo.py to measure patient overlap.", ".\\venv\\Scripts\\python.exe leakage_demo.py")
    );
  }

  const mcnCard = el("div", { className: "panel" });
  mcnCard.appendChild(el("h2", { text: "McNemar paired significance test", style: "margin-bottom:8px;" }));
  if (mcn && mcn.slice_level && mcn.patient_level) {
    const ms = mcn.slice_level;
    const mp = mcn.patient_level;
    mcnCard.appendChild(
      el("p", {
        style: "font-size:13px;margin-bottom:10px;",
        text: `Exact binomial McNemar's test comparing ${mcn.model_a} against ${mcn.model_b} finds no statistically significant accuracy difference at either slice level (p = ${fmtNum(ms.p_value, 4)}, ${ms.discordant} discordant of ${ms.n_samples}) or patient level (p = ${fmtNum(mp.p_value, 4)}, both models misclassify the exact same ${mp.both_wrong} test patients).`,
      })
    );
    mcnCard.appendChild(
      createDataTable({
        caption: `2x2 paired contingency table (${mcn.model_a} vs ${mcn.model_b})`,
        sortable: false,
        columns: [
          { key: "level", label: "Level" },
          { key: "both_ok", label: "Both right", numeric: true },
          { key: "a_only", label: `${mcn.model_a} only`, numeric: true },
          { key: "b_only", label: `${mcn.model_b} only`, numeric: true },
          { key: "both_err", label: "Both wrong", numeric: true },
          { key: "p", label: "Exact p", numeric: true },
        ],
        rows: [
          {
            level: `Slice (n=${ms.n_samples})`,
            both_ok: ms.both_correct,
            a_only: ms.a_only_correct,
            b_only: ms.b_only_correct,
            both_err: ms.both_wrong,
            p: fmtNum(ms.p_value, 4),
          },
          {
            level: `Patient (n=${mp.n_samples})`,
            both_ok: mp.both_correct,
            a_only: mp.a_only_correct,
            b_only: mp.b_only_correct,
            both_err: mp.both_wrong,
            p: fmtNum(mp.p_value, 4),
          },
        ],
      })
    );
  } else {
    mcnCard.appendChild(
      createEmptyState("McNemar test not computed yet", "Run evaluate.py to compute paired significance.", ".\\venv\\Scripts\\python.exe evaluate.py")
    );
  }

  body.appendChild(el("section", { className: "grid-2 section-block" }, [leakCard, mcnCard]));
}
