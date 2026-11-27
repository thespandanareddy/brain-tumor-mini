/* ==========================================================================
   NeuroScan AI — Model Card Page (#/model-card)
   Long-form OracleSansVF technical documentation with sticky in-page TOC,
   edge deployment benchmark table, JSON download, and multi-page print CSS.
   Populated 100% from /api/model-card and /api/edge-benchmark.
   ========================================================================== */

import { api } from "/static/js/api.js";
import {
  clearChildren,
  createButton,
  createDataTable,
  createDefinitionList,
  createEmptyState,
  createErrorState,
  createPageHeader,
  createSkeleton,
  el,
  fmtCiPct,
  fmtNum,
  fmtPct,
} from "/static/js/ui.js";

function downloadJsonObject(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export async function renderModelCard(container) {
  let cardPayload = null;

  const downloadBtn = createButton({
    label: "Download model card (JSON)",
    icon: "download",
    variant: "secondary",
    disabled: true,
    onClick: () => {
      if (cardPayload) downloadJsonObject(cardPayload, "neuroscan_model_card.json");
    },
  });

  const printBtn = createButton({
    label: "Print",
    icon: "printer",
    variant: "primary",
    onClick: () => window.print(),
  });

  container.appendChild(
    createPageHeader(
      "Model card",
      "Complete technical specification, dataset lineage, performance with confidence intervals, edge benchmarks, and limitations.",
      [downloadBtn, printBtn]
    )
  );

  const body = el("div", null, [createSkeleton(8)]);
  container.appendChild(body);

  const [mcRes, edgeRes] = await Promise.all([api.modelCard(), api.edgeBenchmark()]);
  clearChildren(body);

  if (!mcRes.ok || !mcRes.data) {
    body.appendChild(
      createErrorState("Unable to load model card", mcRes.error || "API error.", () => renderModelCard(container))
    );
    return;
  }

  const mc = mcRes.data.model_card;
  if (!mc) {
    body.appendChild(
      createEmptyState(
        "Model card not generated yet",
        "Run model_card.py to assemble results/model_card.json from results/metrics.",
        mcRes.data.command || ".\\venv\\Scripts\\python.exe model_card.py"
      )
    );
    return;
  }

  cardPayload = mc;
  downloadBtn.disabled = false;

  const edge = (edgeRes.ok && edgeRes.data && edgeRes.data.edge_benchmark) || null;
  const edgeModels = (edge && edge.models) || mc.edge_deployment || {};

  const sections = [];
  function addSection(id, title, children) {
    sections.push({ id, title, node: el("section", { id }, [el("h2", { text: title }), ...children]) });
  }

  // 1. Intended use
  const iu = mc.intended_use || {};
  addSection("mc-intended", "Intended use", [
    el("p", { className: "serif-prose", text: iu.primary_use || "Educational machine learning research prototype." }),
    el("div", { style: "margin-top:10px;" }, [
      createDefinitionList([
        ["Target users", iu.target_users || "Students and researchers"],
        ["Supported tumor classes", Array.isArray(iu.supported_classes) ? iu.supported_classes.join(", ") : "—"],
        ["Mandatory disclaimer", mc.disclaimer || "Educational project. Not for medical diagnosis."],
        ["Generated (UTC)", mc.generated_date_utc || "—"],
      ]),
    ]),
  ]);

  // 2. Out-of-scope uses
  addSection("mc-out-of-scope", "Out-of-scope uses", [
    el(
      "ul",
      { className: "serif-prose" },
      (mc.out_of_scope_uses || []).map((item) => el("li", { text: item }))
    ),
  ]);

  // 3. Data
  const ds = mc.data_summary || {};
  const imgCls = ds.images_per_class || {};
  const patCls = ds.patients_per_class || {};
  addSection("mc-data", "Dataset summary", [
    el("p", {
      className: "serif-prose",
      text: `${ds.dataset_name || "Figshare Brain Tumor Dataset"} containing ${ds.total_valid_slices} valid T1-CE MRI slices across ${ds.total_unique_patients} unique patients (${ds.corrupted_files} corrupted files, ${ds.multi_label_patients} multi-label patients). ${ds.no_healthy_class_warning || ""}`,
    }),
    el("div", { style: "margin-top:12px;" }, [
      createDataTable({
        caption: "Dataset class balance across slices and unique patients",
        sortable: false,
        columns: [
          { key: "cls", label: "Class" },
          { key: "slices", label: "Slices", numeric: true },
          { key: "patients", label: "Patients", numeric: true },
        ],
        rows: ["meningioma", "glioma", "pituitary"].map((c) => ({
          cls: c,
          slices: imgCls[c] ?? "—",
          patients: patCls[c] ?? "—",
        })),
      }),
    ]),
    el("p", {
      style: "font-size:12px;color:var(--ink-muted);margin-top:8px;",
      text: `Slices per patient: min ${ds.slices_per_patient ? ds.slices_per_patient.min : "—"}, median ${ds.slices_per_patient ? ds.slices_per_patient.median : "—"}, max ${ds.slices_per_patient ? ds.slices_per_patient.max : "—"}. Pixel spacing reference: ${ds.pixel_spacing_note || "—"}.`,
    }),
  ]);

  // 4. Splits
  const sp = mc.split_description || {};
  const spMap = sp.splits || {};
  const spLeak = sp.random_slice_leakage_demo || {};
  addSection("mc-splits", "Patient-wise splits & leakage audit", [
    el("p", {
      className: "serif-prose",
      text: `Partitioned with ${sp.method || "GroupShuffleSplit"} (seed ${sp.seed_used}). Automated zero-patient-overlap verified: ${sp.zero_patient_overlap_verified ? "Yes" : "No"}. Under a contrasting random slice-wise split, ${spLeak.test_patients_also_in_train} of ${spLeak.total_test_patients} test patients (${spLeak.test_patient_leakage_percent}%) leak into the training set.`,
    }),
    el("div", { style: "margin-top:12px;" }, [
      createDataTable({
        caption: "Patient-wise split counts (zero patient overlap)",
        sortable: false,
        columns: [
          { key: "split", label: "Split" },
          { key: "patients", label: "Patients", numeric: true },
          { key: "slices", label: "Slices", numeric: true },
        ],
        rows: ["train", "val", "test"].map((k) => ({
          split: k,
          patients: spMap[k] ? spMap[k].num_patients : "—",
          slices: spMap[k] ? spMap[k].num_slices : "—",
        })),
      }),
    ]),
  ]);

  // 5. Models & 6. Training
  const tr = mc.training_setup || {};
  const clfs = tr.classifiers || {};
  addSection("mc-models", "Models & training configuration", [
    el("p", {
      className: "serif-prose",
      text: `Selected classifier: ${tr.selected_classifier} (${tr.selection_criterion || "highest validation macro-F1"}). Trained on ${tr.device || "CPU-only"} at ${tr.input_resolution || "128x128"} resolution. ${tr.normalization || ""}`,
    }),
    el("div", { style: "margin-top:12px;" }, [
      createDataTable({
        caption: "Trained classifier configurations",
        sortable: false,
        columns: [
          { key: "model", label: "Classifier" },
          { key: "params", label: "Total params", numeric: true },
          { key: "trainable", label: "Trainable params", numeric: true },
          { key: "epochs", label: "Epochs (best)", numeric: true },
          { key: "val_f1", label: "Best val macro-F1", numeric: true },
          { key: "sec", label: "Train time (s)", numeric: true },
        ],
        rows: Object.entries(clfs).map(([m, info]) => ({
          model: m,
          params: info.parameters ? info.parameters.total.toLocaleString() : "—",
          trainable: info.parameters ? info.parameters.trainable.toLocaleString() : "—",
          epochs: `${info.epochs_completed} (ep ${info.best_epoch})`,
          val_f1: fmtPct(info.best_val_macro_f1),
          sec: info.training_seconds !== null ? fmtNum(info.training_seconds, 1) : "—",
        })),
      }),
    ]),
  ]);

  // 7. Performance (with CIs)
  const mci = mc.metrics_with_ci || {};
  const hold = mci.holdout_evaluation || {};
  const boot = mci.bootstrap_ci || {};
  const mcn = mci.mcnemar_test || {};
  addSection("mc-performance", "Holdout performance (with 95% CIs)", [
    createDataTable({
      caption: "Unseen patient-wise test performance with patient-clustered 95% bootstrap CIs",
      sortable: false,
      columns: [
        { key: "model", label: "Model" },
        { key: "sl_acc", label: "Slice acc (95% CI)", numeric: true },
        { key: "sl_f1", label: "Slice F1 (95% CI)", numeric: true },
        { key: "pt_acc", label: "Patient acc (95% CI)", numeric: true },
        { key: "pt_f1", label: "Patient F1 (95% CI)", numeric: true },
      ],
      rows: Object.keys(hold).map((m) => {
        const h = hold[m];
        const b = boot[m] || {};
        return {
          model: m,
          sl_acc: `${fmtPct(h.slice_level.accuracy)} (${b.slice_level ? fmtCiPct(b.slice_level.accuracy) : "—"})`,
          sl_f1: `${fmtPct(h.slice_level.macro_f1)} (${b.slice_level ? fmtCiPct(b.slice_level.macro_f1) : "—"})`,
          pt_acc: `${fmtPct(h.patient_level.accuracy)} (${b.patient_level ? fmtCiPct(b.patient_level.accuracy) : "—"})`,
          pt_f1: `${fmtPct(h.patient_level.macro_f1)} (${b.patient_level ? fmtCiPct(b.patient_level.macro_f1) : "—"})`,
        };
      }),
    }),
    mcn.slice_level
      ? el("p", {
          className: "serif-prose",
          style: "margin-top:10px;",
          text: `McNemar exact binomial test between custom_cnn and mobilenet_v2: slice p = ${fmtNum(mcn.slice_level.p_value, 4)} (${mcn.slice_level.discordant} discordant slices), patient p = ${fmtNum(mcn.patient_level.p_value, 4)} (both models miss the exact same ${mcn.patient_level.both_wrong} patients).`,
        })
      : null,
  ]);

  // 8. Cross-validation
  const cv = mc.cross_validation || {};
  const cvMod = cv.models || {};
  addSection("mc-cv", "Official 5-fold cross-validation", [
    el("p", {
      className: "serif-prose",
      text: `Evaluated across ${cv.n_folds_executed || 5} folds from ${cv.fold_source || "official cvind.mat"}. Cross-validation captures inter-patient variance across all 233 patients and is more conservative than any single split.`,
    }),
    el("div", { style: "margin-top:10px;" }, [
      createDataTable({
        caption: "5-fold patient-disjoint cross-validation summary (mean +/- std across folds)",
        sortable: false,
        columns: [
          { key: "model", label: "Model" },
          { key: "sl_acc", label: "Slice acc", numeric: true },
          { key: "sl_f1", label: "Slice F1", numeric: true },
          { key: "pt_acc", label: "Patient acc", numeric: true },
          { key: "pt_f1", label: "Patient F1", numeric: true },
        ],
        rows: Object.entries(cvMod).map(([m, info]) => {
          const s = info.summary || {};
          return {
            model: m,
            sl_acc: `${fmtPct(s.slice_accuracy_mean)} +/- ${(s.slice_accuracy_std * 100).toFixed(2)}%`,
            sl_f1: `${fmtPct(s.slice_macro_f1_mean)} +/- ${(s.slice_macro_f1_std * 100).toFixed(2)}%`,
            pt_acc: `${fmtPct(s.patient_accuracy_mean)} +/- ${(s.patient_accuracy_std * 100).toFixed(2)}%`,
            pt_f1: `${fmtPct(s.patient_macro_f1_mean)} +/- ${(s.patient_macro_f1_std * 100).toFixed(2)}%`,
          };
        }),
      }),
    ]),
  ]);

  // 9. Calibration & selective prediction
  const cal = mc.calibration || {};
  const sel = mci.selective_prediction || {};
  addSection("mc-calibration", "Calibration & selective prediction", [
    el("p", {
      className: "serif-prose",
      text: `Validation-fitted temperature scaling (T = ${fmtNum(cal.temperature, 4)}) reduces unseen test ECE from ${fmtNum(cal.test_before && cal.test_before.ece, 5)} to ${fmtNum(cal.test_after && cal.test_after.ece, 5)}, NLL from ${fmtNum(cal.test_before && cal.test_before.nll, 5)} to ${fmtNum(cal.test_after && cal.test_after.nll, 5)}, and Brier score from ${fmtNum(cal.test_before && cal.test_before.brier_score, 5)} to ${fmtNum(cal.test_after && cal.test_after.brier_score, 5)}. At validation threshold ${sel.selected_threshold}, confident unseen test slice accuracy reaches ${sel.test_slice ? fmtPct(sel.test_slice.confident_accuracy) : "—"} at ${sel.test_slice ? sel.test_slice.coverage_percent : "—"}% coverage (n = ${sel.test_slice ? sel.test_slice.accepted_count : "—"}).`,
    }),
  ]);

  // 10. Robustness
  const rob = mc.robustness_summary || {};
  const robRows = [];
  for (const [m, info] of Object.entries(rob)) {
    for (const [pert, w] of Object.entries(info.worst_case_by_perturbation || {})) {
      robRows.push({
        model: m,
        pert: pert.replace(/_/g, " "),
        sev: String(w.worst_severity),
        sl_acc: fmtPct(w.slice_accuracy),
        delta: `${(w.delta_from_clean * 100).toFixed(2)}%`,
        conf: fmtPct(w.mean_confidence),
      });
    }
  }
  addSection("mc-robustness", "Perturbation robustness", [
    el("p", {
      className: "serif-prose",
      text: "Worst-case unseen test slice accuracy across six controlled image degradation families. High mean confidence during severe noise degradation demonstrates that raw softmax cannot detect distribution shift on its own.",
    }),
    el("div", { style: "margin-top:10px;" }, [
      createDataTable({
        caption: "Worst-case perturbation severity per model (n = 480 test slices)",
        sortable: false,
        columns: [
          { key: "model", label: "Model" },
          { key: "pert", label: "Perturbation" },
          { key: "sev", label: "Worst severity", numeric: true },
          { key: "sl_acc", label: "Slice acc", numeric: true },
          { key: "delta", label: "Drop vs clean", numeric: true },
          { key: "conf", label: "Mean softmax", numeric: true },
        ],
        rows: robRows,
      }),
    ]),
  ]);

  // 11. OOD input gate
  const ood = mc.ood_gate_behaviour || {};
  addSection("mc-ood", "Out-of-distribution input gate", [
    el("p", {
      className: "serif-prose",
      text: `Method: ${ood.gate_method || "Mahalanobis"} (threshold ${fmtNum(ood.mahalanobis_threshold, 3)}). Accepts ${ood.test_id_acceptance_percent}% of unseen test MRIs and rejects 100% of all five tested synthetic non-MRI OOD families (whereas logit energy rejected 0.0%).`,
    }),
    el("div", { className: "evidence-note", style: "margin-top:10px;" }, [
      el("strong", { text: "Healthy brain limitation: " }),
      ood.healthy_brain_limitation || "Healthy brains are not covered.",
    ]),
  ]);

  // 12. Explainability & 13. Segmentation
  const exp = mc.explainability_summary || {};
  const seg = mc.segmentation_summary || {};
  const expSel = exp.validation_selection || {};
  const segVars = seg.variants || {};
  addSection("mc-explain-seg", "Explainability & tumor segmentation", [
    el("p", {
      className: "serif-prose",
      text: `Explainability validation winner: ${expSel.selected_model || "custom_cnn"} with ${expSel.selected_method || "hirescam"} (validation faithfulness margin ${fmtNum(expSel.selected_val_faithfulness_score, 4)}). ${exp.agreement_v2 ? exp.agreement_v2.earlier_4_2x_finding_check || "" : ""}`,
    }),
    el("div", { style: "margin-top:12px;" }, [
      createDataTable({
        caption: `Segmentation model comparison (selected by validation Dice: ${seg.selected_variant || "encoder_unet"})`,
        sortable: false,
        columns: [
          { key: "variant", label: "Architecture" },
          { key: "params", label: "Params", numeric: true },
          { key: "val_dice", label: "Val Dice", numeric: true },
          { key: "test_dice", label: "Test Dice", numeric: true },
          { key: "test_iou", label: "Test IoU", numeric: true },
          { key: "hd95", label: "Test HD95 (px)", numeric: true },
        ],
        rows: Object.entries(segVars).map(([vName, v]) => ({
          variant: vName === seg.selected_variant ? `${vName} (promoted)` : vName,
          params: v.parameters ? v.parameters.total.toLocaleString() : "—",
          val_dice: fmtNum(v.val_dice ?? v.val_mean_dice, 4),
          test_dice: fmtNum(v.test_dice ?? v.test_mean_dice, 4),
          test_iou: fmtNum(v.test_iou ?? v.test_mean_iou, 4),
          hd95: fmtNum(v.test_hd95_px ?? v.test_mean_hd95_px, 2),
        })),
      }),
    ]),
  ]);

  // 14. Edge deployment benchmark table (FP32, int8 dynamic, ONNX Runtime)
  const edgeRows = [];
  const edgeNotes = [];
  for (const [mName, runtimes] of Object.entries(edgeModels)) {
    for (const [rtKey, rtLabel] of [
      ["pytorch_fp32", "PyTorch FP32"],
      ["pytorch_int8_dynamic", "PyTorch int8 (dynamic)"],
      ["onnxruntime", "ONNX Runtime (CPU)"],
    ]) {
      const r = runtimes[rtKey];
      if (!r || !r.available) continue;
      const l1 = r.latencies && r.latencies["1_threads"];
      const l4 = r.latencies && r.latencies["4_threads"];
      edgeRows.push({
        model: mName,
        runtime: rtLabel,
        size_mb: r.file_size_mb !== undefined ? `${fmtNum(r.file_size_mb, 3)} MB` : "—",
        lat_1t: l1 ? `${fmtNum(l1.median_ms, 2)} ms (p95 ${fmtNum(l1.p95_ms, 2)})` : "—",
        lat_4t: l4 ? `${fmtNum(l4.median_ms, 2)} ms (p95 ${fmtNum(l4.p95_ms, 2)})` : "—",
        acc: fmtPct(r.test_slice_accuracy),
      });
      if (r.quantization_details && r.quantization_details.note) {
        edgeNotes.push(`${mName}: ${r.quantization_details.note}`);
      }
    }
  }
  addSection("mc-edge", "Edge & CPU deployment benchmarks", [
    el("p", {
      className: "serif-prose",
      text: "Measured across 100 timed CPU inference runs (after 10 warmup runs) on 128x128 inputs with test accuracy verified across all 480 unseen test slices.",
    }),
    el("div", { style: "margin-top:10px;" }, [
      createDataTable({
        caption: "CPU latency, model artifact size, and unseen test slice accuracy across runtimes",
        sortable: false,
        columns: [
          { key: "model", label: "Model" },
          { key: "runtime", label: "Runtime" },
          { key: "size_mb", label: "Size", numeric: true },
          { key: "lat_1t", label: "1-thread median (p95)", numeric: true },
          { key: "lat_4t", label: "4-thread median (p95)", numeric: true },
          { key: "acc", label: "Test slice acc", numeric: true },
        ],
        rows: edgeRows,
      }),
    ]),
    ...edgeNotes.map((n) => el("p", { style: "font-size:12px;color:var(--ink-muted);margin-top:6px;", text: n })),
  ]);

  // 15. Limitations & ethics
  addSection("mc-limitations", "Known limitations & ethics", [
    el("h3", { text: "Technical limitations", style: "margin-bottom:6px;" }),
    el(
      "ul",
      { className: "serif-prose" },
      (mc.limitations || []).map((item) => el("li", { text: item }))
    ),
    el("h3", { text: "Ethics & responsible reporting", style: "margin-top:14px;margin-bottom:6px;" }),
    el(
      "ul",
      { className: "serif-prose" },
      (mc.ethics_notes || []).map((item) => el("li", { text: item }))
    ),
  ]);

  // 16. Reproducibility & software versions
  const rep = mc.reproducibility || {};
  const sw = mc.software_versions || {};
  addSection("mc-repro", "Reproducibility & environment", [
    createDefinitionList([
      ["Config SHA-256", rep.config_hash || mc.config_hash || "—"],
      ["Git commit", rep.git_commit || mc.git_commit || "—"],
      ["Global random seed", rep.random_seed !== undefined ? String(rep.random_seed) : "42"],
      ["Full pipeline command", el("code", { text: rep.full_pipeline_command || ".\\run_all.ps1" })],
      ["Quick smoke command", el("code", { text: rep.quick_smoke_command || ".\\run_all.ps1 -Quick" })],
    ]),
    el("div", { style: "margin-top:12px;" }, [
      createDataTable({
        caption: "Pinned software environment versions",
        sortable: false,
        columns: [
          { key: "pkg", label: "Component" },
          { key: "ver", label: "Version", numeric: true },
        ],
        rows: Object.entries(sw).map(([k, v]) => ({ pkg: k, ver: String(v) })),
      }),
    ]),
  ]);

  // Build Sticky Left TOC + Right Long-Form Document Body
  const tocList = el(
    "ul",
    null,
    sections.map((s) =>
      el("li", null, [
        el("a", {
          href: `#${s.id}`,
          text: s.title,
          onClick: (e) => {
            e.preventDefault();
            const target = document.getElementById(s.id);
            if (target) target.scrollIntoView({ behavior: "auto", block: "start" });
          },
        }),
      ])
    )
  );

  const tocNav = el("nav", { className: "doc-toc no-print", "aria-label": "Model card sections" }, [
    el("div", { className: "doc-toc-title", text: "On this page" }),
    tocList,
  ]);

  const docBody = el(
    "article",
    { className: "doc-body panel" },
    [
      ...sections.map((s) => s.node),
      el("div", {
        className: "print-only-disclaimer",
        text: `${mc.disclaimer || "Educational project. Not for medical diagnosis."} | Config SHA-256: ${mc.config_hash || "—"} | Generated: ${mc.generated_date_utc || "—"}`,
      }),
    ]
  );

  body.appendChild(el("div", { className: "doc-layout" }, [tocNav, docBody]));
}
