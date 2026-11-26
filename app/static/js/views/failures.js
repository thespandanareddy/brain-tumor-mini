/* ==========================================================================
   NeuroScan AI — Failures Audit Page (#/failures)
   Complete unseen test misclassification audit (patients + slices).
   Filterable, sortable list + sticky side inspector with saved 4-panel PNG.
   ========================================================================== */

import { api } from "/static/js/api.js";
import {
  clearChildren,
  createDataTable,
  createDefinitionList,
  createEmptyState,
  createErrorState,
  createFigure,
  createPageHeader,
  createSkeleton,
  createStatusTag,
  el,
  fmtPct,
  isValidImageUrl,
} from "/static/js/ui.js";

const CLASS_DISPLAY = {
  meningioma: "Meningioma",
  glioma: "Glioma",
  pituitary: "Pituitary",
};

function clsText(c) {
  return CLASS_DISPLAY[c] || String(c || "—");
}

export async function renderFailures(container) {
  container.appendChild(
    createPageHeader(
      "Failure analysis",
      "Every misclassified unseen test patient and slice, with saved visual overlays and factual case metrics."
    )
  );

  const body = el("div", null, [createSkeleton(7)]);
  container.appendChild(body);

  const res = await api.failures();
  clearChildren(body);

  if (!res.ok || !res.data) {
    body.appendChild(
      createErrorState("Unable to load failure audit", res.error || "API error.", () => renderFailures(container))
    );
    return;
  }

  const fc = res.data.failure_cases;
  if (!fc) {
    body.appendChild(
      createEmptyState(
        "Failure analysis not computed yet",
        "Run error_analysis.py to audit misclassified test patients and slices.",
        res.data.command || ".\\venv\\Scripts\\python.exe error_analysis.py"
      )
    );
    return;
  }

  const summary = fc.summary || {};
  const allCases = [
    ...(fc.misclassified_patients || []),
    ...(fc.misclassified_slices || []),
  ];

  // Neutral, factual summary strip
  const topPairs = (summary.top_confused_pairs_slice || [])
    .slice(0, 3)
    .map((p) => `${clsText(p.true_class)} predicted as ${clsText(p.predicted_class)} (${p.count})`)
    .join("; ");

  const patPairs = (summary.top_confused_pairs_patient || [])
    .map((p) => `${clsText(p.true_class)} predicted as ${clsText(p.predicted_class)} (${p.count})`)
    .join("; ");

  body.appendChild(
    el("section", { className: "panel section-block" }, [
      el("p", {
        style: "font-size:14px;font-weight:500;",
        text: `Unseen test misclassifications (${fc.model_name}): ${summary.misclassified_patient_count} of ${summary.total_test_patients} patients (${fmtPct(summary.patient_accuracy)} patient accuracy) and ${summary.misclassified_slice_count} of ${summary.total_test_slices} slices (${fmtPct(summary.slice_accuracy)} slice accuracy).`,
      }),
      el("p", {
        style: "font-size:13px;color:var(--ink-muted);margin-top:6px;",
        text: `Patient errors: ${patPairs || "none"}. Most frequent slice confusions: ${topPairs || "none"}.`,
      }),
    ])
  );

  const filterState = {
    level: "all",
    trueClass: "all",
    predClass: "all",
    unsureFilter: "all",
    selectedId: allCases.length ? allCases[0].case_id : null,
  };

  // Filter controls
  const levelSelect = el(
    "select",
    {
      className: "select",
      id: "failLevel",
      onChange: () => {
        filterState.level = levelSelect.value;
        refreshList();
      },
    },
    [
      el("option", { value: "all", text: `All levels (${allCases.length})` }),
      el("option", { value: "patient", text: `Patients only (${(fc.misclassified_patients || []).length})` }),
      el("option", { value: "slice", text: `Slices only (${(fc.misclassified_slices || []).length})` }),
    ]
  );

  const trueSelect = el(
    "select",
    {
      className: "select",
      id: "failTrue",
      onChange: () => {
        filterState.trueClass = trueSelect.value;
        refreshList();
      },
    },
    [
      el("option", { value: "all", text: "Any true class" }),
      el("option", { value: "meningioma", text: "Meningioma" }),
      el("option", { value: "glioma", text: "Glioma" }),
      el("option", { value: "pituitary", text: "Pituitary" }),
    ]
  );

  const predSelect = el(
    "select",
    {
      className: "select",
      id: "failPred",
      onChange: () => {
        filterState.predClass = predSelect.value;
        refreshList();
      },
    },
    [
      el("option", { value: "all", text: "Any predicted class" }),
      el("option", { value: "meningioma", text: "Meningioma" }),
      el("option", { value: "glioma", text: "Glioma" }),
      el("option", { value: "pituitary", text: "Pituitary" }),
    ]
  );

  const unsureSelect = el(
    "select",
    {
      className: "select",
      id: "failUnsure",
      onChange: () => {
        filterState.unsureFilter = unsureSelect.value;
        refreshList();
      },
    },
    [
      el("option", { value: "all", text: "All confidence states" }),
      el("option", { value: "unsure", text: "Flagged Unsure only" }),
      el("option", { value: "confident", text: "High-confidence errors only" }),
    ]
  );

  const countLabel = el("span", { style: "font-size:12px;color:var(--ink-muted);align-self:center;" });

  const filterBar = el("div", { className: "filter-bar" }, [
    el("label", { className: "field", for: "failLevel" }, [el("span", { className: "field-label", text: "Level" }), levelSelect]),
    el("label", { className: "field", for: "failTrue" }, [el("span", { className: "field-label", text: "True class" }), trueSelect]),
    el("label", { className: "field", for: "failPred" }, [el("span", { className: "field-label", text: "Predicted class" }), predSelect]),
    el("label", { className: "field", for: "failUnsure" }, [el("span", { className: "field-label", text: "Abstention state" }), unsureSelect]),
    countLabel,
  ]);

  const listHost = el("div");
  const inspectorHost = el("aside", { className: "panel inspector-panel", "aria-label": "Selected failure case details" });

  function getFilteredCases() {
    return allCases.filter((item) => {
      if (filterState.level !== "all" && item.level !== filterState.level) return false;
      if (filterState.trueClass !== "all" && item.true_class !== filterState.trueClass) return false;
      if (filterState.predClass !== "all" && item.predicted_class !== filterState.predClass) return false;
      if (filterState.unsureFilter === "unsure" && !item.unsure) return false;
      if (filterState.unsureFilter === "confident" && item.unsure) return false;
      return true;
    });
  }

  function renderInspector(selectedItem) {
    clearChildren(inspectorHost);
    if (!selectedItem) {
      inspectorHost.appendChild(
        createEmptyState("No case selected", "Select a misclassified patient or slice from the table to inspect its saved overlay figure.")
      );
      return;
    }

    const head = el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;" }, [
      el("div", null, [
        el("h2", { style: "font-size:16px;", text: `${selectedItem.case_id} (${selectedItem.patient_case_id})` }),
        el("div", {
          style: "font-size:12px;color:var(--ink-muted);",
          text: `${selectedItem.level === "patient" ? "Patient-level error" : "Slice-level error"}: true ${clsText(selectedItem.true_class)}, predicted ${clsText(selectedItem.predicted_class)}`,
        }),
      ]),
      createStatusTag(selectedItem.unsure ? "unsure" : "rejected", selectedItem.unsure ? "Unsure" : "High-conf error"),
    ]);

    inspectorHost.appendChild(head);

    if (selectedItem.figure_url && isValidImageUrl(selectedItem.figure_url)) {
      inspectorHost.appendChild(
        createFigure({
          content: el("img", {
            src: selectedItem.figure_url,
            alt: `4-panel failure visual for ${selectedItem.case_id}: MRI, ${fc.cam_method_used} heatmap, predicted U-Net outline, and ground truth outline.`,
          }),
          caption: `Saved 4-panel figure: original MRI, ${String(fc.cam_method_used || "CAM").toUpperCase()} explanation, predicted U-Net outline, and doctor-marked tumor mask.`,
        })
      );
    }

    inspectorHost.appendChild(
      el("div", { className: "evidence-note", style: "margin-top:12px;margin-bottom:12px;" }, [
        el("strong", { text: "Factual observation: " }),
        selectedItem.factual_note || "No additional note recorded.",
      ])
    );

    const details = [
      ["True class", clsText(selectedItem.true_class)],
      ["Predicted class", clsText(selectedItem.predicted_class)],
      ["Raw confidence", fmtPct(selectedItem.confidence, 2)],
      ["Calibrated confidence", selectedItem.calibrated_confidence !== null ? fmtPct(selectedItem.calibrated_confidence, 2) : "—"],
      ["Tumor area (% slice)", selectedItem.tumor_area_percent !== null ? `${selectedItem.tumor_area_percent}%` : "—"],
      ["CAM-U-Net agreement", selectedItem.agreement_score !== null ? `${(selectedItem.agreement_score * 100).toFixed(2)}% energy` : "—"],
    ];
    if (selectedItem.level === "patient") {
      details.unshift(["Slices correct", `${selectedItem.slices_correct} / ${selectedItem.n_slices}`]);
    }
    inspectorHost.appendChild(createDefinitionList(details));
  }

  function refreshList() {
    clearChildren(listHost);
    const filtered = getFilteredCases();
    countLabel.textContent = `Showing ${filtered.length} of ${allCases.length} error cases`;

    if (!filtered.length) {
      listHost.appendChild(createEmptyState("No matching failure cases", "Adjust one or more filters above to view misclassified cases."));
      renderInspector(null);
      return;
    }

    if (!filtered.some((x) => x.case_id === filterState.selectedId)) {
      filterState.selectedId = filtered[0].case_id;
    }
    const activeObj = filtered.find((x) => x.case_id === filterState.selectedId) || filtered[0];

    listHost.appendChild(
      createDataTable({
        caption: "Misclassified unseen test cases (click any row or press Enter to inspect)",
        sortable: true,
        selectedKey: filterState.selectedId,
        rowKeyFn: (r) => r.case_id,
        onRowClick: (r) => {
          filterState.selectedId = r.case_id;
          refreshList();
        },
        columns: [
          { key: "case_id", label: "Case ID" },
          { key: "patient_case_id", label: "Patient" },
          { key: "level", label: "Level" },
          { key: "true_class", label: "True", render: (r) => clsText(r.true_class) },
          { key: "predicted_class", label: "Predicted", render: (r) => clsText(r.predicted_class) },
          {
            key: "confidence",
            label: "Raw conf",
            numeric: true,
            sortValue: (r) => Number(r.confidence ?? 0),
            render: (r) => fmtPct(r.confidence, 1),
          },
          {
            key: "unsure",
            label: "State",
            sortValue: (r) => (r.unsure ? 1 : 0),
            render: (r) => createStatusTag(r.unsure ? "unsure" : "rejected", r.unsure ? "Unsure" : "Confident"),
          },
          {
            key: "tumor_area_percent",
            label: "Area %",
            numeric: true,
            sortValue: (r) => Number(r.tumor_area_percent ?? 0),
            render: (r) => (r.tumor_area_percent !== null ? `${r.tumor_area_percent}%` : "—"),
          },
        ],
        rows: filtered,
      })
    );

    renderInspector(activeObj);
  }

  const leftCol = el("div", null, [filterBar, listHost]);
  body.appendChild(el("section", { className: "failures-layout section-block" }, [leftCol, inspectorHost]));

  // Subgroup breakdown table (tumor size tertiles + honest orientation note)
  if (fc.subgroups && fc.subgroups.by_tumor_size_tertile) {
    const tert = fc.subgroups.by_tumor_size_tertile;
    const cuts = fc.subgroups.tumor_size_tertile_cutoffs_pct || {};
    const subRows = [
      {
        subgroup: `Small tumors (<= ${cuts.small_max ?? "?"}% of slice)`,
        n: tert.small ? tert.small.n_slices : "—",
        acc: tert.small ? fmtPct(tert.small.accuracy) : "—",
      },
      {
        subgroup: `Medium tumors (${cuts.small_max ?? "?"}% to ${cuts.medium_max ?? "?"}% of slice)`,
        n: tert.medium ? tert.medium.n_slices : "—",
        acc: tert.medium ? fmtPct(tert.medium.accuracy) : "—",
      },
      {
        subgroup: `Large tumors (> ${cuts.medium_max ?? "?"}% of slice)`,
        n: tert.large ? tert.large.n_slices : "—",
        acc: tert.large ? fmtPct(tert.large.accuracy) : "—",
      },
    ];

    body.appendChild(
      el("section", { className: "panel section-block" }, [
        el("h2", { text: "Subgroup accuracy by tumor size tertile", style: "margin-bottom:8px;" }),
        createDataTable({
          caption: "Unseen test slice accuracy stratified by ground-truth tumor area tertiles",
          sortable: false,
          columns: [
            { key: "subgroup", label: "Subgroup" },
            { key: "n", label: "n slices", numeric: true },
            { key: "acc", label: "Slice accuracy", numeric: true },
          ],
          rows: subRows,
        }),
        fc.subgroups.slice_orientation_note
          ? el("p", { style: "font-size:12px;color:var(--ink-muted);margin-top:8px;", text: fc.subgroups.slice_orientation_note })
          : null,
      ])
    );
  }

  refreshList();
}
