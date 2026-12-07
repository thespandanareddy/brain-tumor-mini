/* ==========================================================================
   NeuroScan AI — Analysis Workstation (#/analysis)
   Three-region layout: 280px Study Sources | Dark Canvas Viewer | 340px Findings
   Supports Curated Test Patients, Curated Slices, Single Upload, Multi-Slice
   Patient Case Upload, CAM Method Selection, OOD Rejection, PDF/JSON Export.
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
  pituitary: "Pituitary tumor",
};

const CAM_EXPLAINERS = {
  hirescam: "HiResCAM (val default): element-wise activation × exact gradient map. Highest deletion/insertion faithfulness (+0.5959) to the classifier decision.",
  gradcam_pp: "Grad-CAM++: higher-order gradient weighting highlighting multiple or scattered tumor regions driving the prediction (+0.3830 faithfulness).",
  gradcam: "Grad-CAM: classic channel-averaged gradient map over the final conv layer showing coarse class-discriminative attention (+0.2085 faithfulness).",
  eigencam: "Eigen-CAM: first principal component (SVD) of final conv features without gradients — class-agnostic structural focus (+0.3598 faithfulness).",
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

    const valText =
      calVal !== null
        ? `${(calVal * 100).toFixed(1)}% cal (${(rawVal * 100).toFixed(1)}% raw)`
        : `${(rawVal * 100).toFixed(1)}% raw`;

    const fill = el("div", { className: "prob-fill" });
    fill.style.width = `${widthPct.toFixed(1)}%`;

    list.appendChild(
      el("div", { className: "prob-row" }, [
        el("span", { text: labelDisplay(c) }),
        el("div", { className: "prob-track", role: "presentation" }, [fill]),
        el("span", { className: "num", style: "font-size:11px;text-align:right;white-space:nowrap;", text: valText }),
      ])
    );
  }
  return list;
}

function computeConfidenceEvidence(confidenceVal, thresholdVal, confAnalysis) {
  if (confidenceVal === null || confidenceVal === undefined || !confAnalysis) return null;
  const c = Number(confidenceVal);
  const thr = Number(thresholdVal ?? confAnalysis.selected_threshold ?? 0.92);
  const table = confAnalysis.test_accuracy_vs_coverage_table;
  const selTest = confAnalysis.test_slice_level_at_selected_threshold;

  if (c < thr && selTest) {
    return `Below the ${(thr * 100).toFixed(0)}% threshold: on unseen test slices marked Unsure, accuracy dropped to ${(selTest.unsure_subset_accuracy * 100).toFixed(1)}% (n = ${selTest.unsure_count} slices).`;
  }
  if (Array.isArray(table) && table.length) {
    // Pick highest threshold row <= c that still has accepted samples
    let matched = table[0];
    for (const row of table) {
      if (Number(row.threshold) <= c + 1e-6 && Number(row.accepted_count) > 0) {
        matched = row;
      }
    }
    const accPct = (Number(matched.confident_accuracy) * 100).toFixed(1);
    const thrPct = (Number(matched.threshold) * 100).toFixed(0);
    return `Empirical test evidence: among unseen test slices with confidence at least ${thrPct}%, ${accPct}% were classified correctly (n = ${matched.accepted_count}).`;
  }
  return null;
}

function buildAgreementSection(agreement, camMethod) {
  if (!agreement) return null;
  const isDisagree = Boolean(agreement.disagree);
  const energyPct = agreement.energy_in_mask_pct !== undefined ? `${agreement.energy_in_mask_pct}%` : "—";
  const plain = isDisagree
    ? `Low overlap between ${(camMethod || "CAM").toUpperCase()} attention and the predicted U-Net tumor region (${energyPct} of saliency energy inside mask). Inspect both panels carefully.`
    : `${(camMethod || "CAM").toUpperCase()} saliency overlaps the predicted U-Net tumor region (${energyPct} of saliency energy inside mask).`;

  const techDl = createDefinitionList([
    ["CAM energy in U-Net mask", energyPct],
    ["Energy threshold (val)", agreement.energy_threshold !== undefined ? `${(agreement.energy_threshold * 100).toFixed(2)}%` : "—"],
    ["Legacy binary IoU", fmtNum(agreement.iou, 4)],
    ["CAM method", String(camMethod || "hirescam").toUpperCase()],
  ]);

  const details = el("details", { className: "tech-disclosure" }, [
    el("summary", { text: "Technical agreement details" }),
    el("div", { style: "margin-top:8px;" }, [
      techDl,
      el("p", {
        style: "font-size:12px;color:var(--ink-muted);margin-top:6px;",
        text: "Spatial agreement between CAM attention and U-Net segmentation does not prove clinical correctness; see the Explainability audit for patient-clustered CIs.",
      }),
    ]),
  ]);

  return el("div", { className: "finding-block" }, [
    el("div", { className: "finding-title" }, [
      el("span", { text: "Explanation and segmentation check " }),
      createStatusTag(isDisagree ? "disagree" : "agree", isDisagree ? "Low overlap" : "Aligned"),
    ]),
    el("p", { style: "font-size:13px;", text: plain }),
    details,
  ]);
}

export async function renderAnalysis(container) {
  // Contextual intro banner: what this workstation does & dataset provenance
  const introBanner = el("section", { className: "analysis-intro", "aria-label": "Workstation overview and dataset provenance" }, [
    el("div", null, [
      el("h1", { className: "analysis-intro-title", text: "Brain Tumor MRI Analysis Workstation" }),
      el("p", {
        className: "analysis-intro-meta",
        text: "Classifies T1-CE brain MRI scans into Meningioma, Glioma, or Pituitary Tumor, explains predictions with all 4 CAM methods (HiResCAM, Grad-CAM, Grad-CAM++, Eigen-CAM), segments tumors with EncoderUNet, and checks inputs with a Mahalanobis OOD gate.",
      }),
    ]),
    el("div", { className: "analysis-source-pills" }, [
      el("span", { className: "source-pill is-purple", text: "Dataset: Figshare Jun Cheng (3,064 slices)" }),
      el("span", { className: "source-pill is-pink", text: "4 CAM Methods + EncoderUNet" }),
      el("span", { className: "source-pill is-orange", text: "Offline CPU · Educational Only" }),
    ]),
  ]);
  container.appendChild(introBanner);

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
    calibrationData: null,
    activeSource: null, // { kind: "patient"|"sample"|"upload_single"|"upload_case", id?, files? }
    activeItemKey: null,
    result: null, // single slice result OR patient case payload
    selectedSliceIdx: 0,
    busy: false,
    uploadErrors: [],
  };

  // Viewer + Slice Strip + 4-Panel Explainer Guide in centre column
  const viewerHost = el("div");
  const sliceStripHost = el("div", { className: "slice-strip-bar hidden" });
  const panelGuide = el("div", { className: "panel-guide-bar", "aria-label": "Guide to the PACS HUD annotations and viewer panels" }, [
    el("div", { className: "panel-guide-head", text: "What the PACS HUD annotations & viewer panels show" }),
    el("div", { className: "panel-guide-grid" }, [
      el("div", { className: "panel-guide-item" }, [
        el("div", { className: "panel-guide-title" }, [
          el("span", { className: "landing-dot is-yellow", "aria-hidden": "true" }),
          el("span", { text: "Yellow Box & Arrow" }),
        ]),
        el("div", { text: "Flat yellow detection box and arrow point directly to the tumor with its predicted type and confidence." }),
      ]),
      el("div", { className: "panel-guide-item" }, [
        el("div", { className: "panel-guide-title" }, [
          el("span", { className: "landing-dot is-orange", "aria-hidden": "true" }),
          el("span", { text: "Orange ROI & Coral Contour" }),
        ]),
        el("div", { text: "Orange ROI frame and coral-red polygon outline the EncoderUNet tumor boundary with area (cm²)." }),
      ]),
      el("div", { className: "panel-guide-item" }, [
        el("div", { className: "panel-guide-title" }, [
          el("span", { className: "landing-dot", style: "background:#1FC8E3;", "aria-hidden": "true" }),
          el("span", { text: "Cyan & Green Calipers" }),
        ]),
        el("div", { text: "Cyan linear ruler, green double-ended caliper (mm), and green V-angle (°) show live measurements." }),
      ]),
      el("div", { className: "panel-guide-item" }, [
        el("div", { className: "panel-guide-title" }, [
          el("span", { className: "landing-dot is-purple", "aria-hidden": "true" }),
          el("span", { text: "CAM Heat & 4-Panel Grid" }),
        ]),
        el("div", { text: "Toggle CAM Heat (HiResCAM, Grad-CAM, Grad-CAM++, Eigen-CAM) or switch to 4-Panel Grid anytime." }),
      ]),
    ]),
  ]);
  centerWrap.appendChild(viewerHost);
  centerWrap.appendChild(sliceStripHost);
  centerWrap.appendChild(panelGuide);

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

  // Left Panel Structure
  const camExplainEl = el("div", {
    className: "cam-explain-note",
    text: CAM_EXPLAINERS.hirescam,
  });

  const camSelect = el(
    "select",
    {
      className: "select",
      id: "camMethodSelect",
      "aria-label": "Explanation CAM method",
      onChange: () => {
        state.camMethod = camSelect.value;
        camExplainEl.textContent = CAM_EXPLAINERS[state.camMethod] || "";
        if (state.activeSource && !state.busy) {
          reRunActiveSource();
        }
      },
    },
    [
      el("option", { value: "hirescam", text: "HiResCAM (val default)" }),
      el("option", { value: "gradcam", text: "Grad-CAM" }),
      el("option", { value: "gradcam_pp", text: "Grad-CAM++" }),
      el("option", { value: "eigencam", text: "Eigen-CAM" }),
    ]
  );

  const tabStrip = el("div", { className: "tab-strip", role: "tablist", "aria-label": "Input source type" });
  const sourceBody = el("div");

  leftPanel.appendChild(
    el("div", null, [
      el("h2", { style: "font-size:16px;", text: "Study source" }),
      el("p", { style: "font-size:12px;color:var(--ink-muted);margin-top:2px;", text: "Unseen Figshare test studies or local uploads." }),
    ])
  );
  leftPanel.appendChild(
    el("label", { className: "field", for: "camMethodSelect" }, [
      el("span", { className: "field-label", text: "Explanation method (4 CAMs)" }),
      camSelect,
    ])
  );
  leftPanel.appendChild(camExplainEl);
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
        sourceBody.appendChild(
          createEmptyState("No curated patient studies found", "Ensure processed_dataset.npz and patient_splits.json exist.")
        );
        return;
      }
      const list = el("div", { className: "study-list", role: "list" });
      for (const c of state.patientCases) {
        const key = `patient:${c.case_id}`;
        const thumb = isValidImageUrl(c.thumbnail_image)
          ? el("img", { className: "study-thumb", src: c.thumbnail_image, alt: `${c.display_title} preview` })
          : el("div", { className: "study-thumb", "aria-hidden": "true" });

        const btn = el(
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
              el("div", { className: "study-meta", text: `${c.n_slices} unseen test slices` }),
            ]),
          ]
        );
        list.appendChild(btn);
      }
      sourceBody.appendChild(list);
      return;
    }

    if (state.sourceTab === "slices") {
      if (!state.samples.length) {
        sourceBody.appendChild(
          createEmptyState("No curated test slices found", "Ensure processed_dataset.npz and patient_splits.json exist.")
        );
        return;
      }
      const list = el("div", { className: "study-list", role: "list" });
      for (const s of state.samples) {
        const key = `sample:${s.sample_id}`;
        const thumb = isValidImageUrl(s.thumbnail_image)
          ? el("img", { className: "study-thumb", src: s.thumbnail_image, alt: `${s.display_title} preview` })
          : el("div", { className: "study-thumb", "aria-hidden": "true" });

        const btn = el(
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
              el("div", { className: "study-meta", text: s.patient_tag || "Unseen test slice" }),
            ]),
          ]
        );
        list.appendChild(btn);
      }
      sourceBody.appendChild(list);
      return;
    }

    // Upload tab (Single Slice + Multi-Slice Patient Study)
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
        el("div", { className: "dropzone-title", text: "Single MRI slice" }),
        el("div", { className: "dropzone-hint", text: "Drop or pick PNG, JPG, BMP, TIF, or .mat (max 5 MB)" }),
      ]
    );
    bindDropzone(singleDrop, (files) => {
      if (files.length === 1) {
        handleSingleFile(files[0]);
      } else if (files.length >= 2) {
        handlePatientFiles(files);
      }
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
        el("div", { className: "dropzone-title", text: "Patient case (2 to 40 slices)" }),
        el("div", { className: "dropzone-hint", text: "Multi-file upload (max 5 MB per slice, 60 MB total)" }),
      ]
    );
    bindDropzone(multiDrop, (files) => {
      if (files.length === 1) {
        handleSingleFile(files[0]);
      } else if (files.length >= 2) {
        handlePatientFiles(files);
      }
    });

    uploadStack.appendChild(singleInput);
    uploadStack.appendChild(singleDrop);
    uploadStack.appendChild(multiInput);
    uploadStack.appendChild(multiDrop);

    if (state.uploadErrors.length) {
      const errBox = el("div", { className: "state-box is-error", style: "padding:10px;" }, [
        el("div", { className: "state-box-title" }, [svgIcon("alert", "icon-sm"), el("span", { text: "Upload validation notices" })]),
        el(
          "ul",
          { className: "upload-errors-list" },
          state.uploadErrors.map((msg) => el("li", { text: msg }))
        ),
      ]);
      uploadStack.appendChild(errBox);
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
        el("p", { style: "font-size:12px;color:var(--ink-muted);margin-bottom:12px;", text: msg }),
        createSkeleton(7),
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
      state.uploadErrors = [`${file.name}: exceeds the 5 MB single-slice upload limit.`];
      renderSourceBody();
      showToast("File exceeds 5 MB limit.", true);
      return;
    }
    state.activeSource = { kind: "upload_single", file };
    state.activeItemKey = null;
    setLoadingState(`Analyzing uploaded slice: ${file.name}`);

    const res = await api.predictSlice(file, state.camMethod);
    if (!res.ok || !res.data) {
      state.uploadErrors = [res.error || "Upload prediction failed."];
      showApiFailure("Slice analysis failed", res.error || "Unable to process file.", () => handleSingleFile(file));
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
      state.uploadErrors = ["Patient case upload requires 2 to 40 slice files. Use Single MRI slice for one file."];
      renderSourceBody();
      return;
    }
    if (files.length > 40) {
      state.uploadErrors = [`Selected ${files.length} files. Maximum allowed per patient case is 40 slices.`];
      renderSourceBody();
      return;
    }
    const totalBytes = files.reduce((acc, f) => acc + f.size, 0);
    if (totalBytes > MAX_CASE_BYTES) {
      state.uploadErrors = ["Total upload size exceeds the 60 MB patient case limit."];
      renderSourceBody();
      return;
    }

    state.activeSource = { kind: "upload_case", files };
    state.activeItemKey = null;
    setLoadingState(`Analyzing patient study (${files.length} slices)...`);

    const res = await api.predictPatientCase(files, state.camMethod);
    if (!res.ok || !res.data) {
      state.uploadErrors = [res.error || "Patient case upload failed."];
      showApiFailure("Patient case failed", res.error || "Unable to process uploaded study.", () => handlePatientFiles(files));
      return;
    }

    const perFileErrs = (res.data.slices || [])
      .filter((s) => s.status === "error")
      .map((s) => `${s.filename}: ${s.error}`);
    state.uploadErrors = perFileErrs;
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
    setLoadingState(`Analyzing ${c.display_title} (${c.n_slices} slices)...`);

    const res = await api.analyzePatientCaseCurated(c.case_id, state.camMethod);
    if (!res.ok || !res.data) {
      showApiFailure("Could not analyze patient study", res.error || "Server error.", () => runCuratedPatient(c));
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
    setLoadingState(`Analyzing ${s.display_title}...`);

    const res = await api.analyzeSample(s.sample_id, state.camMethod);
    if (!res.ok || !res.data) {
      showApiFailure("Could not analyze sample slice", res.error || "Server error.", () => runCuratedSlice(s));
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
      el("span", {
        text: `Patient slice strip: slice ${state.selectedSliceIdx + 1} of ${total} (${state.result.accepted_count} accepted, ${state.result.rejected_count} rejected${state.result.error_count ? `, ${state.result.error_count} invalid` : ""})`,
      }),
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

    const strip = el("div", { className: "slice-strip", role: "listbox", "aria-label": "Patient MRI slices" });
    for (let i = 0; i < slices.length; i++) {
      const sl = slices[i];
      const isAct = i === state.selectedSliceIdx;
      let barCls = "slice-chip-bar";
      let shortTag = `#${sl.slice_index || i + 1}`;
      if (sl.status === "rejected" || sl.status === "error") {
        barCls += " is-rejected";
        shortTag = `#${i + 1} Rej`;
      } else if (sl.status === "unsure") {
        barCls += " is-unsure";
        shortTag = `#${i + 1} Unsure`;
      } else if (sl.label) {
        barCls += ` cls-${sl.label}`;
      }

      const thumbUrl = sl.thumbnail_image || sl.original_image;
      const thumbNode = isValidImageUrl(thumbUrl)
        ? el("img", { src: thumbUrl, alt: `Slice ${i + 1}` })
        : el("div", { style: "width:56px;height:56px;background:var(--viewer-bg);display:flex;align-items:center;justify-content:center;color:var(--viewer-muted);font-size:10px;", text: "Err" });

      const chip = el(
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
      );
      strip.appendChild(chip);
    }

    sliceStripHost.appendChild(head);
    sliceStripHost.appendChild(strip);
  }

  function renderSliceDetails(slice, includeDownloads) {
    const frag = document.createDocumentFragment();

    // Error slice (inside batch)
    if (slice.status === "error") {
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { className: "finding-title", text: `Slice file error (${slice.filename || ""})` }),
          createStatusTag("rejected", "Invalid file"),
          el("p", { style: "font-size:13px;color:var(--bad);margin-top:8px;", text: slice.error || "File could not be decoded." }),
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
            el("span", { className: "finding-title", style: "margin:0;", text: "Input quality & OOD gate" }),
            createStatusTag("rejected", "Input rejected"),
          ]),
          el("p", {
            style: "font-size:13px;margin-top:8px;font-weight:500;",
            text: "No tumor classification is shown because this input failed the pre-inference input gate.",
          }),
          el("p", {
            style: "font-size:12px;color:var(--ink-muted);margin-top:6px;",
            text: gate.detail || "Image falls outside the distribution of T1-CE brain tumor slices.",
          }),
          el("div", { style: "margin-top:10px;" }, [
            createDefinitionList([
              ["Rejection reason", gate.reason || "out_of_distribution"],
              ["Mahalanobis distance", gate.score !== null && gate.score !== undefined ? fmtNum(gate.score, 2) : "Quality check failed"],
              ["Validation threshold", gate.threshold !== null && gate.threshold !== undefined ? fmtNum(gate.threshold, 2) : "—"],
            ]),
          ]),
        ])
      );
      if (includeDownloads && slice.analysis_id) {
        frag.appendChild(buildExportBlock(slice.analysis_id));
      }
      return frag;
    }

    // Confident or Unsure slice
    const isUnsure = slice.status === "unsure" || Boolean(slice.unsure);
    const verdictBlockChildren = [
      el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;" }, [
        el("span", { className: "finding-title", style: "margin:0;", text: "Slice classification" }),
        createStatusTag(isUnsure ? "unsure" : "confident", isUnsure ? "Unsure" : "Confident"),
      ]),
      el("div", { className: "verdict-class", text: labelDisplay(slice.label) }),
    ];

    if (slice.is_sample && slice.true_label) {
      const match = slice.true_label === slice.label;
      verdictBlockChildren.push(
        el("p", {
          style: `font-size:12px;margin-top:4px;color:${match ? "var(--ok)" : "var(--bad)"};`,
          text: `Doctor-marked ground truth: ${labelDisplay(slice.true_label)} (${match ? "matches prediction" : "misclassified slice"})`,
        })
      );
    }

    if (isUnsure) {
      verdictBlockChildren.push(
        el("p", {
          style: "font-size:12px;color:var(--warn-ink);margin-top:6px;",
          text: `Raw softmax confidence (${fmtPct(slice.confidence, 1)}) is below the validation-tuned abstention threshold (${fmtPct(slice.confidence_threshold, 0)}). Treat as uncertain.`,
        })
      );
    }

    const confAnalysis = state.calibrationData && state.calibrationData.confidence_analysis;
    const evText = computeConfidenceEvidence(slice.confidence, slice.confidence_threshold, confAnalysis);
    if (evText) {
      verdictBlockChildren.push(el("div", { className: "evidence-note", text: evText }));
    }

    frag.appendChild(el("div", { className: "finding-block" }, verdictBlockChildren));

    if (includeDownloads && slice.analysis_id) {
      frag.appendChild(buildExportBlock(slice.analysis_id));
    }

    // Class probabilities (Calibrated and Raw)
    const probBars = buildProbBars(slice.probabilities, slice.calibrated_probabilities);
    if (probBars) {
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { className: "finding-title", text: "Class probabilities (calibrated and raw)" }),
          probBars,
        ])
      );
    }

    // Uncertainty signals
    if (slice.uncertainty) {
      const u = slice.uncertainty;
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { className: "finding-title", text: "Uncertainty signals" }),
          createDefinitionList([
            ["Raw max softmax", fmtPct(u.max_softmax, 2)],
            ["Calibrated confidence", u.calibrated_max_softmax !== null ? fmtPct(u.calibrated_max_softmax, 2) : "—"],
            ["Predictive entropy", `${fmtNum(u.predictive_entropy, 4)} / ${fmtNum(u.max_possible_entropy, 4)} nats`],
            ["Calibration T (val)", u.temperature !== null ? fmtNum(u.temperature, 4) : "Not fitted"],
          ]),
        ])
      );
    }

    // Tumor quantification table
    if (slice.quantification) {
      const q = slice.quantification;
      const centText = q.centroid_px ? `(${q.centroid_px.x}, ${q.centroid_px.y}) px` : "No mask predicted";
      frag.appendChild(
        el("div", { className: "finding-block" }, [
          el("div", { className: "finding-title", text: "Tumor quantification (U-Net mask)" }),
          createDefinitionList([
            ["Area (pixels)", `${q.area_px} px (of ${q.slice_pixels})`],
            ["Area (mm² approx)", q.area_mm2_approx !== null ? `${q.area_mm2_approx} mm²` : "—"],
            ["Share of slice", `${q.area_percent}%`],
            ["Centroid (128 grid)", centText],
            ["Coarse location", q.coarse_location || "None detected"],
          ]),
          el("p", {
            style: "font-size:11px;color:var(--ink-muted);margin-top:6px;",
            text: "Millimetre estimates are approximate (derived from Figshare README 0.49 mm at 512x512). External scanner pixel spacing is unknown.",
          }),
        ])
      );
    }

    // Explanation-U-Net agreement check
    const agreeNode = buildAgreementSection(slice.agreement, slice.explanation_method);
    if (agreeNode) frag.appendChild(agreeNode);

    // Model versions & inference latency
    const mv = slice.model_versions || {};
    frag.appendChild(
      el("div", { className: "finding-block" }, [
        el("div", { className: "finding-title", text: "Model & audit metadata" }),
        createDefinitionList([
          ["Classifier", mv.classifier || slice.model_name || "—"],
          ["Segmentation", mv.segmentation || "—"],
          ["Explanation", String(slice.explanation_method || mv.explanation_method || "—").toUpperCase()],
          ["Inference latency", slice.inference_ms !== undefined ? `${slice.inference_ms} ms (CPU)` : "—"],
          ["Config SHA-256", slice.config_hash ? String(slice.config_hash).slice(0, 12) : "—"],
        ]),
      ])
    );

    return frag;
  }

  function buildExportBlock(analysisId) {
    return el("div", { className: "finding-block no-print" }, [
      el("div", { className: "finding-title", text: "Download report" }),
      el("div", { className: "btn-group" }, [
        createButton({
          label: "Download PDF Report",
          icon: "download",
          variant: "primary",
          size: "sm",
          href: `/report/${encodeURIComponent(analysisId)}`,
        }),
        createButton({
          label: "Download JSON",
          icon: "file",
          variant: "secondary",
          size: "sm",
          href: `/report/${encodeURIComponent(analysisId)}.json`,
        }),
      ]),
    ]);
  }

  function renderFindings() {
    clearChildren(rightPanel);
    if (!state.result) {
      rightPanel.appendChild(
        el("div", null, [
          el("h2", { style: "font-size:16px;margin-bottom:8px;", text: "Findings" }),
          createEmptyState(
            "No active study",
            "Choose a curated test patient or slice on the left, or upload local MRI files to run offline CPU analysis."
          ),
        ])
      );
      return;
    }

    if (state.result.is_patient_case) {
      const pc = state.result;
      const isRej = pc.status === "rejected";
      const isUnsure = pc.status === "unsure" || Boolean(pc.unsure);
      const summaryChildren = [
        el("div", { style: "display:flex;align-items:center;justify-content:space-between;gap:8px;" }, [
          el("span", { className: "finding-title", style: "margin:0;", text: "Patient-level verdict" }),
          createStatusTag(pc.status, isRej ? "All rejected" : isUnsure ? "Unsure" : "Confident"),
        ]),
        el("div", {
          style: "font-size:12px;color:var(--ink-muted);margin-top:2px;",
          text: pc.case_title || "Patient study",
        }),
      ];

      if (!isRej && pc.label) {
        summaryChildren.push(el("div", { className: "verdict-class", text: labelDisplay(pc.label) }));
      } else {
        summaryChildren.push(
          el("p", {
            style: "font-size:13px;color:var(--bad);margin-top:8px;",
            text: "No patient verdict is shown because zero slices passed the input quality and OOD gate.",
          })
        );
      }

      if (pc.is_sample && pc.true_label && !isRej) {
        const ok = pc.true_label === pc.label;
        summaryChildren.push(
          el("p", {
            style: `font-size:12px;margin-top:4px;color:${ok ? "var(--ok)" : "var(--bad)"};`,
            text: `Doctor-marked patient ground truth: ${labelDisplay(pc.true_label)} (${ok ? "correct" : "misclassified"})`,
          })
        );
      }

      if (!isRej && isUnsure) {
        summaryChildren.push(
          el("p", {
            style: "font-size:12px;color:var(--warn-ink);margin-top:6px;",
            text: `Aggregated patient confidence (${fmtPct(pc.confidence, 1)}) is below the ${(pc.confidence_threshold * 100).toFixed(0)}% threshold. Slice predictions vary across this study; review individual slices below.`,
          })
        );
      }

      if (!isRej && pc.probabilities) {
        summaryChildren.push(el("div", { style: "margin-top:10px;" }, [buildProbBars(pc.probabilities, pc.calibrated_probabilities)]));
      }

      const votes = pc.slice_vote_counts || {};
      summaryChildren.push(
        el("div", { style: "margin-top:10px;" }, [
          createDefinitionList([
            ["Patient confidence", pc.confidence !== null ? `${fmtPct(pc.confidence, 2)} raw${pc.calibrated_confidence !== null ? ` (${fmtPct(pc.calibrated_confidence, 2)} cal)` : ""}` : "—"],
            ["Slice counts", `${pc.accepted_count} accepted, ${pc.rejected_count} rejected${pc.error_count ? `, ${pc.error_count} invalid` : ""}`],
            ["Slice votes", `Men ${votes.meningioma ?? 0}, Gli ${votes.glioma ?? 0}, Pit ${votes.pituitary ?? 0}`],
          ]),
        ])
      );

      rightPanel.appendChild(el("div", { className: "finding-block" }, summaryChildren));
      if (pc.analysis_id) {
        rightPanel.appendChild(buildExportBlock(pc.analysis_id));
      }

      const curSlice = (pc.slices || [])[state.selectedSliceIdx];
      if (curSlice) {
        rightPanel.appendChild(
          el("div", {
            style: "font-size:12px;font-weight:600;color:var(--accent);padding-top:4px;",
            text: `Selected slice ${state.selectedSliceIdx + 1} of ${pc.slices.length}`,
          })
        );
        rightPanel.appendChild(renderSliceDetails(curSlice, false));
      }
      return;
    }

    // Single slice findings
    rightPanel.appendChild(renderSliceDetails(state.result, true));
  }

  // Initial render & parallel metadata load
  renderTabs();
  renderFindings();
  sourceBody.appendChild(createSkeleton(5));

  const [pcRes, sampRes, calRes] = await Promise.all([
    api.patientCases(),
    api.samples(),
    api.calibration(),
  ]);

  if (pcRes.ok && pcRes.data && Array.isArray(pcRes.data.cases)) {
    state.patientCases = pcRes.data.cases;
  }
  if (sampRes.ok && sampRes.data && Array.isArray(sampRes.data.samples)) {
    state.samples = sampRes.data.samples;
  }
  if (calRes.ok && calRes.data) {
    state.calibrationData = calRes.data;
  }
  renderSourceBody();

  return () => {
    viewer.destroy();
  };
}
