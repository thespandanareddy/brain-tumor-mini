/* ==========================================================================
   NeuroScan AI — Clean Minimal-Text MRI Analysis Workstation (#/analysis)
   Three-region layout: Study Sources | Pure-Black PACS Viewer | KPI Findings
   Supports Curated Test Patients, Curated Slices, Single/Multi-Slice Upload,
   all 4 CAM Methods, OOD Safety Rejection, and PDF/JSON Report Downloads.
   ========================================================================== */

import { api } from "/static/js/api.js";
import {
  clearChildren,
  createButton,
  createDefinitionList,
  createEmptyState,
  createErrorState,
  createSkeleton,
  createStatusTag,
  el,
  fmtNum,
  fmtPct,
  isValidImageUrl,
  showToast,
  svgIcon,
} from "/static/js/ui.js";
import { createRadiologyViewer } from "/static/js/viewer.js";

const MAX_SINGLE_BYTES = 5 * 1024 * 1024;
const MAX_CASE_BYTES = 60 * 1024 * 1024;
const CLASS_DISPLAY = {
  meningioma: "Meningioma",
  glioma: "Glioma",
  pituitary: "Pituitary Tumor",
};

function labelDisplay(cls) {
  return CLASS_DISPLAY[String(cls || "").toLowerCase()] || String(cls || "Unknown");
}

function buildProbBars(rawProbs, calProbs) {
  if (!rawProbs) return null;
  const classes = ["meningioma", "glioma", "pituitary"];
  const list = el("div", { className: "prob-list" });
  for (const c of classes) {
    const rawVal = Number(rawProbs[c] ?? 0);
    const calVal = calProbs && calProbs[c] !== undefined ? Number(calProbs[c]) : null;
    const primaryVal = calVal !== null ? calVal : rawVal;
    const widthPct = Math.max(0, Math.min(100, primaryVal * 100));

    const fill = el("div", { className: "prob-fill" });
    fill.style.width = `${widthPct.toFixed(1)}%`;

    list.appendChild(
      el("div", { className: "prob-row is-compact" }, [
        el("span", { text: labelDisplay(c) }),
        el("div", { className: "prob-track", role: "presentation" }, [fill]),
        el("span", {
          className: "num",
          style: "font-size:12px;font-weight:600;text-align:right;white-space:nowrap;",
          text: `${(primaryVal * 100).toFixed(1)}%`,
        }),
      ])
    );
  }
  return list;
}

function buildMiniKpi(label, value, tone = "") {
  return el("div", { className: "kpi-mini-card" }, [
    el("span", { className: "kpi-mini-label", text: label }),
    el("span", { className: `kpi-mini-val${tone ? ` ${tone}` : ""}`, text: value }),
  ]);
}

export async function renderAnalysis(container) {
  container.appendChild(el("h1", { className: "sr-only", text: "MRI Analysis" }));

  const ws = el("div", { className: "workstation" });
  const leftPanel = el("aside", { className: "study-panel", "aria-label": "Study source selector" });
  const centerWrap = el("section", { className: "viewer-column", "aria-label": "Radiological slice viewer" });
  const rightPanel = el("aside", { className: "findings-panel", "aria-label": "Analysis findings" });

  ws.appendChild(leftPanel);
  ws.appendChild(centerWrap);
  ws.appendChild(rightPanel);
  container.appendChild(ws);

  const state = {
    sourceTab: "patients", // "patients" | "slices" | "upload"
    camMethod: "hirescam",
    patientCases: [],
    samples: [],
    activeSource: null,
    activeItemKey: null,
    result: null,
    selectedSliceIdx: 0,
    busy: false,
    uploadErrors: [],
  };

  // Viewer + Slice Strip in centre column
  const viewerHost = el("div");
  const sliceStripHost = el("div", { className: "slice-strip-bar hidden" });
  centerWrap.appendChild(viewerHost);
  centerWrap.appendChild(sliceStripHost);

  const viewer = createRadiologyViewer(viewerHost, {
    onSliceNav: (delta) => {
      if (!state.result || !state.result.is_patient_case || !Array.isArray(state.result.slices)) return;
      const n = state.result.slices.length;
      if (n <= 1) return;
      const next = Math.max(0, Math.min(n - 1, state.selectedSliceIdx + delta));
      if (next !== state.selectedSliceIdx) {
        selectCaseSlice(next);
      }
    },
  });

  // Left Panel — clean controls without text clutter
  const camSelect = el(
    "select",
    {
      className: "select",
      id: "camMethodSelect",
      "aria-label": "Explanation CAM method",
      onChange: () => {
        state.camMethod = camSelect.value;
        if (state.activeSource && !state.busy) {
          reRunActiveSource();
        }
      },
    },
    [
      el("option", { value: "hirescam", text: "HiResCAM (Default)" }),
      el("option", { value: "gradcam", text: "Grad-CAM" }),
      el("option", { value: "gradcam_pp", text: "Grad-CAM++" }),
      el("option", { value: "eigencam", text: "Eigen-CAM" }),
    ]
  );

  const tabStrip = el("div", { className: "tab-strip", role: "tablist", "aria-label": "Input source type" });
  const sourceBody = el("div");

  leftPanel.appendChild(el("h2", { style: "font-size:16px;", text: "Study Source" }));
  leftPanel.appendChild(
    el("label", { className: "field", for: "camMethodSelect" }, [
      el("span", { className: "field-label", text: "CAM Method" }),
      camSelect,
    ])
  );
  leftPanel.appendChild(tabStrip);
  leftPanel.appendChild(sourceBody);

  const tabDefs = [
    { id: "patients", label: "Patients" },
    { id: "slices", label: "Slices" },
    { id: "upload", label: "Upload" },
  ];

  function renderTabs() {
    clearChildren(tabStrip);
    for (const t of tabDefs) {
      const isAct = state.sourceTab === t.id;
      tabStrip.appendChild(
        el("button", {
          type: "button",
          role: "tab",
          className: `tab-btn${isAct ? " is-active" : ""}`,
          "aria-selected": isAct ? "true" : "false",
          text: t.label,
          onClick: () => {
            state.sourceTab = t.id;
            renderTabs();
            renderSourceBody();
          },
        })
      );
    }
  }

  function renderSourceBody() {
    clearChildren(sourceBody);

    if (state.sourceTab === "patients") {
      if (!state.patientCases.length) {
        sourceBody.appendChild(createEmptyState("No patient studies", "Dataset cache not found."));
        return;
      }
      const list = el("div", { className: "study-list", role: "list" });
      for (const c of state.patientCases) {
        const key = `patient:${c.case_id}`;
        const thumb = isValidImageUrl(c.thumbnail_image)
          ? el("img", { className: "study-thumb", src: c.thumbnail_image, alt: `${c.display_title} preview` })
          : el("div", { className: "study-thumb", "aria-hidden": "true" });

        list.appendChild(
          el(
            "button",
            {
              type: "button",
              className: `study-item${state.activeItemKey === key ? " is-active" : ""}`,
              disabled: state.busy,
              onClick: () => runCuratedPatient(c),
            },
            [
              thumb,
              el("div", null, [
                el("div", { className: "study-title", text: c.display_title }),
                el("div", { className: "study-meta", text: `${c.n_slices} slices` }),
              ]),
            ]
          )
        );
      }
      sourceBody.appendChild(list);
      return;
    }

    if (state.sourceTab === "slices") {
      if (!state.samples.length) {
        sourceBody.appendChild(createEmptyState("No test slices", "Dataset cache not found."));
        return;
      }
      const list = el("div", { className: "study-list", role: "list" });
      for (const s of state.samples) {
        const key = `sample:${s.sample_id}`;
        const thumb = isValidImageUrl(s.thumbnail_image)
          ? el("img", { className: "study-thumb", src: s.thumbnail_image, alt: `${s.display_title} preview` })
          : el("div", { className: "study-thumb", "aria-hidden": "true" });

        list.appendChild(
          el(
            "button",
            {
              type: "button",
              className: `study-item${state.activeItemKey === key ? " is-active" : ""}`,
              disabled: state.busy,
              onClick: () => runCuratedSlice(s),
            },
            [
              thumb,
              el("div", null, [
                el("div", { className: "study-title", text: s.display_title }),
                el("div", { className: "study-meta", text: s.true_label_display || "MRI slice" }),
              ]),
            ]
          )
        );
      }
      sourceBody.appendChild(list);
      return;
    }

    // Upload tab
    const uploadStack = el("div", { style: "display:flex;flex-direction:column;gap:12px;" });

    const singleInput = el("input", {
      type: "file",
      accept: ".png,.jpg,.jpeg,.bmp,.tif,.tiff,.mat",
      className: "sr-only",
      id: "singleUploadInput",
      onChange: () => {
        const f = singleInput.files && singleInput.files[0];
        if (f) handleSingleFile(f);
        singleInput.value = "";
      },
    });

    const singleDrop = el(
      "div",
      {
        className: "dropzone",
        tabindex: "0",
        role: "button",
        "aria-label": "Upload a single MRI slice image or .mat file",
        onClick: () => singleInput.click(),
        onKeydown: (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            singleInput.click();
          }
        },
      },
      [
        svgIcon("upload"),
        el("div", { className: "dropzone-title", text: "Single MRI Slice" }),
        el("div", { className: "dropzone-hint", text: "PNG, JPG, BMP, TIF, .mat · ≤5 MB" }),
      ]
    );
    bindDropzone(singleDrop, (files) => {
      if (files.length === 1) handleSingleFile(files[0]);
      else if (files.length >= 2) handlePatientFiles(files);
    });

    const multiInput = el("input", {
      type: "file",
      accept: ".png,.jpg,.jpeg,.bmp,.tif,.tiff,.mat",
      multiple: true,
      className: "sr-only",
      id: "multiUploadInput",
      onChange: () => {
        const fl = multiInput.files ? Array.from(multiInput.files) : [];
        if (fl.length) handlePatientFiles(fl);
        multiInput.value = "";
      },
    });

    const multiDrop = el(
      "div",
      {
        className: "dropzone",
        tabindex: "0",
        role: "button",
        "aria-label": "Upload 2 to 40 MRI slices as a patient study",
        onClick: () => multiInput.click(),
        onKeydown: (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            multiInput.click();
          }
        },
      },
      [
        svgIcon("layers"),
        el("div", { className: "dropzone-title", text: "Patient Case (2–40)" }),
        el("div", { className: "dropzone-hint", text: "Multi-slice upload · ≤60 MB" }),
      ]
    );
    bindDropzone(multiDrop, (files) => {
      if (files.length === 1) handleSingleFile(files[0]);
      else if (files.length >= 2) handlePatientFiles(files);
    });

    uploadStack.appendChild(singleInput);
    uploadStack.appendChild(singleDrop);
    uploadStack.appendChild(multiInput);
    uploadStack.appendChild(multiDrop);

    if (state.uploadErrors.length) {
      uploadStack.appendChild(
        el("div", { className: "state-box is-error", style: "padding:10px;" }, [
          el("div", { className: "state-box-title" }, [svgIcon("alert", "icon-sm"), el("span", { text: "Upload notices" })]),
          el("ul", { className: "upload-errors-list" }, state.uploadErrors.map((msg) => el("li", { text: msg }))),
        ])
      );
    }

    sourceBody.appendChild(uploadStack);
  }

  function bindDropzone(zoneEl, onFiles) {
    zoneEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      zoneEl.classList.add("is-dragover");
    });
    zoneEl.addEventListener("dragleave", () => {
      zoneEl.classList.remove("is-dragover");
    });
    zoneEl.addEventListener("drop", (e) => {
      e.preventDefault();
      zoneEl.classList.remove("is-dragover");
      const files = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
      if (files.length) onFiles(files);
    });
  }

  function setLoadingState(msg) {
    state.busy = true;
    renderSourceBody();
    viewer.showLoading(msg);
    sliceStripHost.classList.add("hidden");
    clearChildren(rightPanel);
    rightPanel.appendChild(
      el("div", null, [
        el("h2", { style: "font-size:16px;margin-bottom:10px;", text: "Findings" }),
        createSkeleton(6),
      ])
    );
  }

  function showApiFailure(title, message, retryFn) {
    state.busy = false;
    renderSourceBody();
    viewer.setSlice(null);
    sliceStripHost.classList.add("hidden");
    clearChildren(rightPanel);
    rightPanel.appendChild(createErrorState(title, message, retryFn));
  }

  async function handleSingleFile(file) {
    state.uploadErrors = [];
    if (file.size > MAX_SINGLE_BYTES) {
      state.uploadErrors = [`${file.name}: exceeds 5 MB limit.`];
      renderSourceBody();
      showToast("File exceeds 5 MB limit.", true);
      return;
    }
    state.activeSource = { kind: "upload_single", file };
    state.activeItemKey = null;
    setLoadingState(`Scanning ${file.name}...`);

    const res = await api.predictSlice(file, state.camMethod);
    if (!res.ok || !res.data) {
      state.uploadErrors = [res.error || "Upload prediction failed."];
      showApiFailure("Analysis failed", res.error || "Unable to process file.", () => handleSingleFile(file));
      return;
    }
    state.busy = false;
    state.result = res.data;
    state.selectedSliceIdx = 0;
    renderSourceBody();
    await viewer.setSlice(res.data);
    renderSliceStrip();
    renderFindings();
  }

  async function handlePatientFiles(files) {
    state.uploadErrors = [];
    if (files.length < 2) {
      state.uploadErrors = ["Select 2 to 40 slices for a patient case."];
      renderSourceBody();
      return;
    }
    if (files.length > 40) {
      state.uploadErrors = [`Maximum 40 slices per study (selected ${files.length}).`];
      renderSourceBody();
      return;
    }
    const totalBytes = files.reduce((acc, f) => acc + f.size, 0);
    if (totalBytes > MAX_CASE_BYTES) {
      state.uploadErrors = ["Total upload exceeds 60 MB limit."];
      renderSourceBody();
      return;
    }

    state.activeSource = { kind: "upload_case", files };
    state.activeItemKey = null;
    setLoadingState(`Scanning ${files.length} slices...`);

    const res = await api.predictPatientCase(files, state.camMethod);
    if (!res.ok || !res.data) {
      state.uploadErrors = [res.error || "Patient study upload failed."];
      showApiFailure("Study failed", res.error || "Unable to process study.", () => handlePatientFiles(files));
      return;
    }

    state.uploadErrors = (res.data.slices || [])
      .filter((s) => s.status === "error")
      .map((s) => `${s.filename}: ${s.error}`);
    state.busy = false;
    state.result = res.data;
    state.selectedSliceIdx = 0;
    renderSourceBody();
    await selectCaseSlice(0);
  }

  async function runCuratedPatient(c) {
    state.uploadErrors = [];
    state.activeSource = { kind: "patient", caseObj: c };
    state.activeItemKey = `patient:${c.case_id}`;
    setLoadingState(`Scanning ${c.display_title}...`);

    const res = await api.analyzePatientCaseCurated(c.case_id, state.camMethod);
    if (!res.ok || !res.data) {
      showApiFailure("Study failed", res.error || "Server error.", () => runCuratedPatient(c));
      return;
    }
    state.busy = false;
    state.result = res.data;
    state.selectedSliceIdx = 0;
    renderSourceBody();
    await selectCaseSlice(0);
  }

  async function runCuratedSlice(s) {
    state.uploadErrors = [];
    state.activeSource = { kind: "sample", sampleObj: s };
    state.activeItemKey = `sample:${s.sample_id}`;
    setLoadingState(`Scanning ${s.display_title}...`);

    const res = await api.analyzeSample(s.sample_id, state.camMethod);
    if (!res.ok || !res.data) {
      showApiFailure("Analysis failed", res.error || "Server error.", () => runCuratedSlice(s));
      return;
    }
    state.busy = false;
    state.result = res.data;
    state.selectedSliceIdx = 0;
    renderSourceBody();
    await viewer.setSlice(res.data);
    renderSliceStrip();
    renderFindings();
  }

  function reRunActiveSource() {
    if (!state.activeSource) return;
    if (state.activeSource.kind === "patient") runCuratedPatient(state.activeSource.caseObj);
    else if (state.activeSource.kind === "sample") runCuratedSlice(state.activeSource.sampleObj);
    else if (state.activeSource.kind === "upload_single") handleSingleFile(state.activeSource.file);
    else if (state.activeSource.kind === "upload_case") handlePatientFiles(state.activeSource.files);
  }

  async function selectCaseSlice(idx) {
    if (!state.result || !state.result.is_patient_case) return;
    const slices = state.result.slices || [];
    if (!slices.length) return;
    state.selectedSliceIdx = Math.max(0, Math.min(slices.length - 1, idx));
    const current = slices[state.selectedSliceIdx];
    await viewer.setSlice(current, { sliceIndex: state.selectedSliceIdx, totalSlices: slices.length });
    renderSliceStrip();
    renderFindings();
  }

  function renderSliceStrip() {
    clearChildren(sliceStripHost);
    if (!state.result || !state.result.is_patient_case || !Array.isArray(state.result.slices)) {
      sliceStripHost.classList.add("hidden");
      return;
    }
    sliceStripHost.classList.remove("hidden");
    const slices = state.result.slices;
    const total = slices.length;

    const head = el("div", { className: "slice-strip-head" }, [
      el("span", { className: "num", text: `Slice ${state.selectedSliceIdx + 1} / ${total}` }),
      el("div", { className: "btn-group" }, [
        createButton({
          label: "Prev",
          icon: "chevron-left",
          size: "sm",
          variant: "secondary",
          disabled: state.selectedSliceIdx <= 0,
          onClick: () => selectCaseSlice(state.selectedSliceIdx - 1),
        }),
        createButton({
          label: "Next",
          icon: "chevron-right",
          size: "sm",
          variant: "secondary",
          disabled: state.selectedSliceIdx >= total - 1,
          onClick: () => selectCaseSlice(state.selectedSliceIdx + 1),
        }),
      ]),
    ]);

    const strip = el("div", { className: "slice-strip", role: "listbox", "aria-label": "Patient study slices" });
    for (let i = 0; i < total; i++) {
      const sl = slices[i];
      const isAct = i === state.selectedSliceIdx;
      let barCls = "slice-chip-bar";
      let shortTag = `#${i + 1}`;
      if (sl.status === "rejected" || sl.status === "error") {
        barCls += " is-rejected";
        shortTag = `#${i + 1} Rej`;
      } else if (sl.unsure || sl.status === "unsure") {
        barCls += " is-unsure";
        shortTag = `#${i + 1} ?`;
      } else if (sl.label) {
        barCls += ` cls-${sl.label}`;
      }

      const thumbUrl = sl.thumbnail_image || sl.original_image;
      const thumbNode = isValidImageUrl(thumbUrl)
        ? el("img", { src: thumbUrl, alt: `Slice ${i + 1}` })
        : el("div", { style: "width:56px;height:56px;background:var(--viewer-bg);display:flex;align-items:center;justify-content:center;color:var(--viewer-muted);font-size:10px;", text: "Err" });

      strip.appendChild(
        el(
          "button",
          {
            type: "button",
            role: "option",
            "aria-selected": isAct ? "true" : "false",
            className: `slice-chip${isAct ? " is-active" : ""}`,
            onClick: () => selectCaseSlice(i),
          },
          [
            thumbNode,
            el("span", { className: barCls }),
            el("span", { className: "slice-chip-label", text: shortTag }),
          ]
        )
      );
    }

    sliceStripHost.appendChild(head);
    sliceStripHost.appendChild(strip);
  }

  function buildExportBlock(analysisId) {
    return el("div", { className: "finding-block no-print" }, [
      el("div", { className: "btn-group" }, [
        createButton({
          label: "Download PDF Report",
          icon: "download",
          variant: "primary",
          size: "sm",
          href: `/report/${encodeURIComponent(analysisId)}`,
        }),
        createButton({
          label: "JSON",
          icon: "file",
          variant: "secondary",
          size: "sm",
          href: `/report/${encodeURIComponent(analysisId)}.json`,
        }),
      ]),
    ]);
  }

  function buildSliceStatsSection(slice, patientCtx = null) {
    const frag = document.createDocumentFragment();

    // Error slice
    if (slice.status === "error") {
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          createStatusTag("rejected", "Invalid file"),
          el("p", { style: "font-size:12.5px;color:var(--bad);margin-top:8px;", text: slice.error || "Unable to decode file." }),
        ])
      );
      return frag;
    }

    // Rejected input state (STRICT: NEVER display any tumor class label!)
    if (slice.status === "rejected") {
      const gate = slice.gate || {};
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;" }, [
            el("span", { className: "finding-title", style: "margin:0;", text: "OOD Input Gate" }),
            createStatusTag("rejected", "Rejected"),
          ]),
          el("p", {
            style: "font-size:12.5px;margin-top:8px;color:var(--bad);",
            text: "Non-MRI input rejected — no tumor label shown.",
          }),
          el("div", { style: "margin-top:10px;" }, [
            createDefinitionList([
              ["Reason", gate.reason || "out_of_distribution"],
              ["Mahalanobis", gate.score !== null && gate.score !== undefined ? fmtNum(gate.score, 2) : "—"],
              ["Threshold", gate.threshold !== null && gate.threshold !== undefined ? fmtNum(gate.threshold, 2) : "—"],
            ]),
          ]),
        ])
      );
      return frag;
    }

    // Clean 2x2 Key Metrics Grid
    const calConf =
      slice.calibrated_confidence !== null && slice.calibrated_confidence !== undefined
        ? slice.calibrated_confidence
        : slice.confidence;
    const hud = slice.hud;
    const q = slice.quantification;
    const ag = slice.agreement;

    const areaStr =
      hud && hud.area_cm2 !== null && hud.area_cm2 !== undefined
        ? hud.area_cm2 >= 0.1
          ? `${Number(hud.area_cm2).toFixed(2)} cm²`
          : `${Number(hud.area_mm2).toFixed(0)} mm²`
        : q && q.area_mm2_approx !== null
          ? `${q.area_mm2_approx} mm²`
          : "—";

    const diamStr =
      hud && hud.major_axis && hud.major_axis.length_mm !== null
        ? `${Number(hud.major_axis.length_mm).toFixed(1)} mm`
        : q && q.equivalent_diameter_mm_approx !== null
          ? `${q.equivalent_diameter_mm_approx} mm`
          : "—";

    const overlapStr = ag
      ? `${ag.disagree ? "Low" : "Aligned"} · ${ag.energy_in_mask_pct ?? "—"}%`
      : "—";

    frag.appendChild(
      el("div", { className: "finding-block" }, [
        el("div", { className: "kpi-mini-grid" }, [
          buildMiniKpi("Confidence", calConf !== null && calConf !== undefined ? fmtPct(calConf, 1) : "—"),
          buildMiniKpi("Tumor Area", areaStr),
          buildMiniKpi("Major Axis", diamStr),
          buildMiniKpi("CAM Overlap", overlapStr, ag && ag.disagree ? "is-warn" : ""),
        ]),
      ])
    );

    // Compact Class Probabilities
    const probBars = buildProbBars(slice.probabilities, slice.calibrated_probabilities);
    if (probBars) {
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { className: "finding-title", text: "Class Probabilities" }),
          probBars,
        ])
      );
    }

    // Single Collapsible Technical Details Disclosure (keeps UI ultra-neat)
    const u = slice.uncertainty || {};
    const mv = slice.model_versions || {};
    const rows = [
      ["Raw softmax", slice.confidence !== null && slice.confidence !== undefined ? fmtPct(slice.confidence, 2) : "—"],
      ["Calibrated", calConf !== null && calConf !== undefined ? fmtPct(calConf, 2) : "—"],
      ["Entropy", u.predictive_entropy !== undefined ? `${fmtNum(u.predictive_entropy, 3)} nats` : "—"],
      ["Temp T", u.temperature !== null && u.temperature !== undefined ? fmtNum(u.temperature, 3) : "—"],
    ];
    if (q) {
      rows.push(["Slice share", `${q.area_percent}% (${q.area_px} px)`]);
      rows.push(["Region", q.coarse_location || "—"]);
    }
    if (patientCtx) {
      const v = patientCtx.slice_vote_counts || {};
      rows.push(["Slice votes", `M:${v.meningioma ?? 0} · G:${v.glioma ?? 0} · P:${v.pituitary ?? 0}`]);
      rows.push(["Accepted", `${patientCtx.accepted_count} / ${patientCtx.total_slices}`]);
    }
    rows.push(["CAM method", String(slice.explanation_method || "hirescam").toUpperCase()]);
    rows.push(["Models", `${mv.classifier || "custom_cnn"} + ${mv.segmentation || "encoder_unet"}`]);
    rows.push(["Latency", slice.inference_ms !== undefined ? `${slice.inference_ms} ms` : "—"]);

    frag.appendChild(
      el("details", { className: "tech-disclosure" }, [
        el("summary", { text: "More statistics & model info" }),
        el("div", { style: "margin-top:8px;" }, [createDefinitionList(rows)]),
      ])
    );

    return frag;
  }

  function renderFindings() {
    clearChildren(rightPanel);
    if (!state.result) {
      rightPanel.appendChild(
        el("div", null, [
          el("h2", { style: "font-size:16px;margin-bottom:8px;", text: "Findings" }),
          createEmptyState("No scan selected", "Pick a study or upload an MRI scan on the left."),
        ])
      );
      return;
    }

    if (state.result.is_patient_case) {
      const pc = state.result;
      const isRej = pc.status === "rejected";
      const isUnsure = pc.status === "unsure" || Boolean(pc.unsure);
      const curSlice = (pc.slices || [])[state.selectedSliceIdx];

      const topChildren = [
        el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;" }, [
          el("span", { className: "finding-title", style: "margin:0;", text: pc.case_title || "Patient Verdict" }),
          createStatusTag(pc.status, isRej ? "Rejected" : isUnsure ? "Unsure" : "Confident"),
        ]),
      ];

      if (!isRej && pc.label) {
        topChildren.push(el("div", { className: "verdict-class", text: labelDisplay(pc.label) }));
      } else {
        topChildren.push(
          el("p", {
            style: "font-size:12.5px;color:var(--bad);margin-top:6px;",
            text: "All slices rejected by OOD gate.",
          })
        );
      }

      if (pc.is_sample && pc.true_label && !isRej) {
        const ok = pc.true_label === pc.label;
        topChildren.push(
          el("div", {
            style: `font-size:12px;margin-top:4px;color:${ok ? "var(--ok)" : "var(--bad)"};`,
            text: `GT: ${labelDisplay(pc.true_label)} ${ok ? "✓" : "✕"} · Slice ${state.selectedSliceIdx + 1}/${pc.total_slices}`,
          })
        );
      } else if (!isRej) {
        topChildren.push(
          el("div", {
            style: "font-size:12px;color:var(--ink-muted);margin-top:4px;",
            text: `Slice ${state.selectedSliceIdx + 1} / ${pc.total_slices}`,
          })
        );
      }

      rightPanel.appendChild(el("div", { className: "finding-block" }, topChildren));
      if (pc.analysis_id) rightPanel.appendChild(buildExportBlock(pc.analysis_id));
      if (curSlice) rightPanel.appendChild(buildSliceStatsSection(curSlice, pc));
      return;
    }

    // Single slice findings
    const sl = state.result;
    const isRej = sl.status === "rejected";
    const isUnsure = sl.status === "unsure" || Boolean(sl.unsure);

    if (!isRej && sl.status !== "error") {
      const topChildren = [
        el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;" }, [
          el("span", { className: "finding-title", style: "margin:0;", text: "Prediction" }),
          createStatusTag(isUnsure ? "unsure" : "confident", isUnsure ? "Unsure" : "Confident"),
        ]),
        el("div", { className: "verdict-class", text: labelDisplay(sl.label) }),
      ];
      if (sl.is_sample && sl.true_label) {
        const ok = sl.true_label === sl.label;
        topChildren.push(
          el("div", {
            style: `font-size:12px;margin-top:4px;color:${ok ? "var(--ok)" : "var(--bad)"};`,
            text: `GT: ${labelDisplay(sl.true_label)} ${ok ? "✓" : "✕"}`,
          })
        );
      }
      rightPanel.appendChild(el("div", { className: "finding-block" }, topChildren));
    }

    if (sl.analysis_id) rightPanel.appendChild(buildExportBlock(sl.analysis_id));
    rightPanel.appendChild(buildSliceStatsSection(sl, null));
  }

  // Initial render & parallel metadata load
  renderTabs();
  renderFindings();
  sourceBody.appendChild(createSkeleton(5));

  const [pcRes, sampRes] = await Promise.all([api.patientCases(), api.samples()]);
  if (pcRes.ok && pcRes.data && Array.isArray(pcRes.data.cases)) {
    state.patientCases = pcRes.data.cases;
  }
  if (sampRes.ok && sampRes.data && Array.isArray(sampRes.data.samples)) {
    state.samples = sampRes.data.samples;
  }
  renderSourceBody();

  return () => {
    viewer.destroy();
  };
}
