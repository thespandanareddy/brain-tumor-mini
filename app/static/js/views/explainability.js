/* ==========================================================================
   NeuroScan AI — Explainability Page (#/explainability)
   CAM Method Comparison (with Random Baseline), Deletion/Insertion Curves,
   CAM-U-Net Spatial Agreement v2 with 95% Patient-Clustered CIs, and Gallery.
   ========================================================================== */

import { api } from "/static/js/api.js";
import { createChartFigure, lineChart } from "/static/js/charts.js";
import {
  clearChildren,
  createDataTable,
  createEmptyState,
  createErrorState,
  createFigure,
  createPageHeader,
  createSegmentedControl,
  createSkeleton,
  el,
  fmtCiPct,
  fmtNum,
  fmtPct,
  isValidImageUrl,
} from "/static/js/ui.js";

const METHOD_NAMES = {
  hirescam: "HiResCAM",
  gradcam_pp: "Grad-CAM++",
  eigencam: "Eigen-CAM",
  gradcam: "Grad-CAM",
  random_baseline: "Random baseline",
};

export async function renderExplainability(container) {
  container.appendChild(
    createPageHeader(
      "Explainability & spatial audit",
      "Localization against doctor-marked masks, deletion/insertion faithfulness versus a random baseline, and CAM–U-Net agreement."
    )
  );

  const body = el("div", null, [createSkeleton(7)]);
  container.appendChild(body);

  const res = await api.explainability();
  clearChildren(body);

  if (!res.ok || !res.data) {
    body.appendChild(
      createErrorState("Unable to load explainability audit", res.error || "API error.", () => renderExplainability(container))
    );
    return;
  }

  const d = res.data;
  const comp = d.explainability_comparison;
  const choice = d.explain_choice;
  const agreeV2 = d.agreement_v2;
  const visuals = d.visuals || {};

  // 1. Multi-CAM Method Comparison + Deletion/Insertion Faithfulness Curves
  if (comp && comp.test_metrics) {
    const modelKeys = Object.keys(comp.test_metrics);
    let selectedModel = (choice && choice.active_classifier) || modelKeys[0] || "custom_cnn";
    const bestM = (choice && choice.active_classifier_best_method) || "hirescam";

    const compHost = el("div");

    function renderCompForModel() {
      clearChildren(compHost);
      const mData = comp.test_metrics[selectedModel] || {};
      const methodOrder = ["hirescam", "gradcam_pp", "eigencam", "gradcam", "random_baseline"].filter((m) => mData[m]);

      const rows = methodOrder.map((m) => {
        const r = mData[m];
        const tag = selectedModel === (choice && choice.active_classifier) && m === bestM ? " (selected)" : "";
        return {
          method: (METHOD_NAMES[m] || m) + tag,
          iou: fmtNum(r.mean_iou, 4),
          pg: fmtPct(r.pointing_game_hit_rate),
          energy: `${r.energy_in_mask_pct}%`,
          del_auc: fmtNum(r.deletion_auc, 4),
          ins_auc: fmtNum(r.insertion_auc, 4),
          faith: fmtNum(r.faithfulness_score, 4),
          n: `${r.n_slices} / ${r.n_faithfulness_slices || r.n_slices}`,
        };
      });

      const delSeries = methodOrder.map((m) => {
        const r = mData[m];
        const fracs = r.fractions || [];
        return {
          name: METHOD_NAMES[m] || m,
          dashed: m === "random_baseline",
          points: fracs.map((f, i) => ({ x: Number(f) * 100, y: Number((r.mean_deletion_curve || [])[i] ?? 0) })),
        };
      });

      const insSeries = methodOrder.map((m) => {
        const r = mData[m];
        const fracs = r.fractions || [];
        return {
          name: METHOD_NAMES[m] || m,
          dashed: m === "random_baseline",
          points: fracs.map((f, i) => ({ x: Number(f) * 100, y: Number((r.mean_insertion_curve || [])[i] ?? 0) })),
        };
      });

      const delSvg = lineChart({
        title: `Deletion faithfulness curves (${selectedModel})`,
        desc: "Predicted class probability as top-attributed pixels are progressively replaced with per-slice mean grey. Steeper drop (lower AUC) indicates more faithful attribution.",
        series: delSeries,
        xLabel: "Pixels deleted (%)",
        yLabel: "Target class probability",
        xMin: 0,
        xMax: 100,
        yMin: 0,
        yMax: 1,
        xFmt: (v) => `${Math.round(v)}%`,
        yFmt: (v) => v.toFixed(2),
      });

      const insSvg = lineChart({
        title: `Insertion faithfulness curves (${selectedModel})`,
        desc: "Predicted class probability as top-attributed pixels are progressively revealed over a blurred baseline. Faster rise (higher AUC) indicates more faithful attribution.",
        series: insSeries,
        xLabel: "Pixels inserted (%)",
        yLabel: "Target class probability",
        xMin: 0,
        xMax: 100,
        yMin: 0,
        yMax: 1,
        xFmt: (v) => `${Math.round(v)}%`,
        yFmt: (v) => v.toFixed(2),
      });

      const faithTableRows = rows.map((r) => ({
        method: r.method,
        del_auc: r.del_auc,
        ins_auc: r.ins_auc,
        faith: r.faith,
      }));

      compHost.appendChild(
        el("div", { className: "section-block" }, [
          createDataTable({
            caption: `Unseen test CAM comparison for ${selectedModel} (localization n = ${comp.localization_slices_evaluated}; faithfulness n = ${comp.faithfulness_slices_evaluated} patient-stratified slices)`,
            columns: [
              { key: "method", label: "Method" },
              { key: "iou", label: "Mean IoU", numeric: true },
              { key: "pg", label: "Pointing game", numeric: true },
              { key: "energy", label: "Energy in mask", numeric: true },
              { key: "del_auc", label: "Deletion AUC (low)", numeric: true },
              { key: "ins_auc", label: "Insertion AUC (high)", numeric: true },
              { key: "faith", label: "Faithfulness margin", numeric: true },
              { key: "n", label: "n (loc/faith)", numeric: true },
            ],
            rows,
          }),
        ])
      );

      compHost.appendChild(
        el("div", { className: "grid-2" }, [
          createChartFigure({
            title: "Deletion curve (lower AUC is better)",
            caption: `Baseline: ${comp.deletion_baseline || "per-slice mean grey"}. Replacing top-ranked pixels drops target probability faster for faithful CAMs than random masking.`,
            svg: delSvg,
            tableConfig: {
              caption: "Deletion and faithfulness AUCs",
              columns: [
                { key: "method", label: "Method" },
                { key: "del_auc", label: "Deletion AUC", numeric: true },
                { key: "faith", label: "Faithfulness margin", numeric: true },
              ],
              rows: faithTableRows,
            },
          }),
          createChartFigure({
            title: "Insertion curve (higher AUC is better)",
            caption: `Baseline: ${comp.insertion_baseline || "Gaussian blur"}. Revealing top-ranked pixels restores target probability rapidly compared with random pixels.`,
            svg: insSvg,
            tableConfig: {
              caption: "Insertion and faithfulness AUCs",
              columns: [
                { key: "method", label: "Method" },
                { key: "ins_auc", label: "Insertion AUC", numeric: true },
                { key: "faith", label: "Faithfulness margin", numeric: true },
              ],
              rows: faithTableRows,
            },
          }),
        ])
      );
    }

    renderCompForModel();
    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("div", { className: "section-head" }, [
          el("div", null, [
            el("h2", { text: "CAM methods vs random baseline" }),
            el("p", {
              className: "section-desc",
              text: `Selected strictly on validation faithfulness: ${choice ? `${choice.active_classifier} with ${choice.active_classifier_best_method} (val margin ${fmtNum(choice.active_classifier_val_faithfulness_score, 4)})` : "HiResCAM"}. Note that all coarse CAM methods achieve low pixel IoU against fine doctor-marked masks while still strongly outperforming random masking on deletion/insertion faithfulness.`,
            }),
          ]),
          modelKeys.length > 1
            ? createSegmentedControl(
                modelKeys.map((m) => ({ value: m, label: m })),
                selectedModel,
                (v) => {
                  selectedModel = v;
                  renderCompForModel();
                },
                "Select classifier for explainability comparison"
              )
            : el("span"),
        ]),
        compHost,
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("Explainability comparison not computed yet", "Run explain.py to compare CAM methods against random baseline.", d.command || ".\\venv\\Scripts\\python.exe explain.py"),
      ])
    );
  }

  // 2. CAM-U-Net Spatial Agreement v2 (Honest negative finding with 95% CIs)
  if (agreeV2 && agreeV2.test_energy_summary && agreeV2.validation_energy_summary) {
    const valA = agreeV2.validation_energy_summary;
    const tstA = agreeV2.test_energy_summary;

    const agreeRows = [
      {
        split: "Validation (threshold fit)",
        agree_n: `${valA.agree_count} (${valA.agree_percent}%)`,
        acc_agree: `${fmtPct(valA.accuracy_when_agree)} (${fmtCiPct(valA.accuracy_when_agree_ci)})`,
        disagree_n: `${valA.disagree_count} (${valA.disagree_percent}%)`,
        acc_disagree: `${fmtPct(valA.accuracy_when_disagree)} (${fmtCiPct(valA.accuracy_when_disagree_ci)})`,
        ratio: `${fmtNum(valA.error_rate_ratio, 2)}x (${fmtNum(valA.error_rate_ratio_ci.lower, 2)} to ${fmtNum(valA.error_rate_ratio_ci.upper, 2)})`,
      },
      {
        split: "Unseen test (n = 480)",
        agree_n: `${tstA.agree_count} (${tstA.agree_percent}%)`,
        acc_agree: `${fmtPct(tstA.accuracy_when_agree)} (${fmtCiPct(tstA.accuracy_when_agree_ci)})`,
        disagree_n: `${tstA.disagree_count} (${tstA.disagree_percent}%)`,
        acc_disagree: `${fmtPct(tstA.accuracy_when_disagree)} (${fmtCiPct(tstA.accuracy_when_disagree_ci)})`,
        ratio: `${fmtNum(tstA.error_rate_ratio, 2)}x (${fmtNum(tstA.error_rate_ratio_ci.lower, 2)} to ${fmtNum(tstA.error_rate_ratio_ci.upper, 2)})`,
      },
    ];

    body.appendChild(
      el("section", { className: "section-block panel" }, [
        el("h2", { text: "CAM and U-Net spatial agreement audit", style: "margin-bottom:6px;" }),
        el("p", {
          style: "font-size:13px;color:var(--ink-muted);margin-bottom:12px;",
          text: `Primary metric: fraction of ${agreeV2.cam_method_used} saliency energy falling inside the promoted U-Net predicted tumor mask (threshold tau = ${agreeV2.energy_threshold} fitted on validation errors via Youden's J).`,
        }),
        createDataTable({
          caption: "Classification accuracy when CAM energy and U-Net mask agree vs disagree (95% patient-clustered CIs)",
          sortable: false,
          columns: [
            { key: "split", label: "Split" },
            { key: "agree_n", label: "Agree slices", numeric: true },
            { key: "acc_agree", label: "Acc when agree (95% CI)", numeric: true },
            { key: "disagree_n", label: "Disagree slices", numeric: true },
            { key: "acc_disagree", label: "Acc when disagree (95% CI)", numeric: true },
            { key: "ratio", label: "Error-rate ratio (95% CI)", numeric: true },
          ],
          rows: agreeRows,
        }),
        el("div", { className: "evidence-note", style: "margin-top:12px;" }, [
          el("strong", { text: "Honest negative finding: " }),
          agreeV2.earlier_4_2x_finding_check || agreeV2.disclaimer || "",
        ]),
      ])
    );
  } else {
    body.appendChild(
      el("section", { className: "section-block" }, [
        createEmptyState("Agreement v2 audit not computed yet", "Run agreement.py to evaluate CAM energy inside U-Net masks.", ".\\venv\\Scripts\\python.exe agreement.py"),
      ])
    );
  }

  // 3. Visual Gallery: Example Slices x Methods + Segmentation GT vs Pred
  const galleryItems = [];
  if (visuals.methods_grid && isValidImageUrl(visuals.methods_grid)) {
    galleryItems.push(
      createFigure({
        title: "Example unseen test slices across CAM methods",
        content: el("img", {
          src: visuals.methods_grid,
          alt: "Grid comparing original MRI with doctor-marked mask, Grad-CAM, Grad-CAM++, Eigen-CAM, and HiResCAM in inferno colormap.",
        }),
        caption: "Perceptual inferno colormap overlays across unseen test slices from meningioma, glioma, and pituitary cases. Coarse feature-map resolution explains why CAM hotspots are broader than fine U-Net tumor masks.",
      })
    );
  }
  if (visuals.segmentation_gt_vs_pred && isValidImageUrl(visuals.segmentation_gt_vs_pred)) {
    galleryItems.push(
      createFigure({
        title: "U-Net segmentation vs doctor-marked ground truth",
        content: el("img", {
          src: visuals.segmentation_gt_vs_pred,
          alt: "Side-by-side comparison of MRI, doctor-marked tumor contour, and EncoderUNet predicted contour across unseen test slices.",
        }),
        caption: "Promoted U-Net predicted contours compared against doctor-marked masks across unseen test slices. Well-circumscribed meningioma and pituitary tumors achieve higher Dice than diffuse gliomas (see Performance for exact per-class metrics).",
      })
    );
  }

  if (galleryItems.length) {
    body.appendChild(el("section", { className: "grid-2 section-block" }, galleryItems));
  }
}
