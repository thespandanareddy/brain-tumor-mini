"use strict";

(function () {
  const MAX_BYTES = 5 * 1024 * 1024;
  const ALLOWED_EXTS = new Set(["png", "jpg", "jpeg", "bmp", "tif", "tiff", "mat"]);
  const CLASS_LABELS = {
    meningioma: "Meningioma",
    glioma: "Glioma",
    pituitary: "Pituitary Tumor",
  };
  const MODEL_LABELS = {
    custom_cnn: "Custom CNN",
    mobilenet_v2: "MobileNetV2 (ImageNet)",
  };

  // Sidebar & Navigation Elements
  const sidebar = document.getElementById("sidebar");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");
  const sidebarStatusDot = document.getElementById("sidebarStatusDot");
  const sidebarStatusText = document.getElementById("sidebarStatusText");
  const headerStatusDot = document.getElementById("headerStatusDot");
  const headerStatusLabel = document.getElementById("headerStatusLabel");

  const navItems = [
    { key: "overview", btn: document.getElementById("navOverview"), panel: document.getElementById("sectionOverview") },
    { key: "workstation", btn: document.getElementById("navWorkstation"), panel: document.getElementById("sectionWorkstation") },
    { key: "performance", btn: document.getElementById("navPerformance"), panel: document.getElementById("sectionPerformance") },
    { key: "modelInfo", btn: document.getElementById("navModelInfo"), panel: document.getElementById("sectionModelInfo") },
  ];

  // Overview Elements
  const overviewGoAnalyzeBtn = document.getElementById("overviewGoAnalyzeBtn");
  const overviewGoPerfBtn = document.getElementById("overviewGoPerfBtn");
  const overviewKpiGrid = document.getElementById("overviewKpiGrid");
  const overviewDistChartWrap = document.getElementById("overviewDistChartWrap");
  const overviewHighlightsList = document.getElementById("overviewHighlightsList");

  // Workstation Upload & Sample Elements
  const resetWorkstationBtn = document.getElementById("resetWorkstationBtn");
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const selectFileBtn = document.getElementById("selectFileBtn");
  const selectedFileName = document.getElementById("selectedFileName");
  const previewContainer = document.getElementById("previewContainer");
  const previewImage = document.getElementById("previewImage");
  const matPreviewNote = document.getElementById("matPreviewNote");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");
  const loadingIndicator = document.getElementById("loadingIndicator");
  const errorBanner = document.getElementById("errorBanner");
  const sampleGrid = document.getElementById("sampleGrid");

  // Verdict, Prediction, Evidence, Agreement & Print Elements
  const printMetaLine = document.getElementById("printMetaLine");
  const verdictBanner = document.getElementById("verdictBanner");
  const verdictMessage = document.getElementById("verdictMessage");
  const sampleGtBadge = document.getElementById("sampleGtBadge");

  const resultsEmptyCard = document.getElementById("resultsEmptyCard");
  const predictionCard = document.getElementById("predictionCard");
  const statusBadge = document.getElementById("statusBadge");
  const predictedLabel = document.getElementById("predictedLabel");
  const sampleTrueLabelLine = document.getElementById("sampleTrueLabelLine");
  const confidencePercent = document.getElementById("confidencePercent");
  const confidenceRaw = document.getElementById("confidenceRaw");
  const confidenceBar = document.getElementById("confidenceBar");
  const metaModelName = document.getElementById("metaModelName");
  const metaThresholdVal = document.getElementById("metaThresholdVal");
  const confidenceEvidenceText = document.getElementById("confidenceEvidenceText");
  const downloadReportBtn = document.getElementById("downloadReportBtn");
  const printReportBtn = document.getElementById("printReportBtn");
  const reportStatusMsg = document.getElementById("reportStatusMsg");

  const agreementCard = document.getElementById("agreementCard");
  const agreementBadge = document.getElementById("agreementBadge");
  const agreementPlainText = document.getElementById("agreementPlainText");
  const agreementTechDetails = document.getElementById("agreementTechDetails");
  const agreementIouVal = document.getElementById("agreementIouVal");
  const agreementThreshVal = document.getElementById("agreementThreshVal");
  const agreementAreaVal = document.getElementById("agreementAreaVal");

  // Viewer Elements
  const modeCompareBtn = document.getElementById("modeCompareBtn");
  const modeSingleBtn = document.getElementById("modeSingleBtn");
  const singleTabsRow = document.getElementById("singleTabsRow");
  const tabOriginal = document.getElementById("tabOriginal");
  const tabGradcam = document.getElementById("tabGradcam");
  const tabUnet = document.getElementById("tabUnet");
  const tabGroundTruth = document.getElementById("tabGroundTruth");

  const zoomOutBtn = document.getElementById("zoomOutBtn");
  const zoomInBtn = document.getElementById("zoomInBtn");
  const resetZoomBtn = document.getElementById("resetZoomBtn");
  const zoomReadout = document.getElementById("zoomReadout");
  const opacitySlider = document.getElementById("opacitySlider");
  const opacityValue = document.getElementById("opacityValue");

  const viewerPlaceholder = document.getElementById("viewerPlaceholder");
  const compareViewerStage = document.getElementById("compareViewerStage");
  const singleViewerStage = document.getElementById("singleViewerStage");

  const cmpOriginalImg = document.getElementById("cmpOriginalImg");
  const cmpGradcamBase = document.getElementById("cmpGradcamBase");
  const cmpGradcamOverlay = document.getElementById("cmpGradcamOverlay");
  const cmpUnetTransform = document.getElementById("cmpUnetTransform");
  const cmpUnetBase = document.getElementById("cmpUnetBase");
  const cmpUnetOverlay = document.getElementById("cmpUnetOverlay");
  const cmpUnetUnavailable = document.getElementById("cmpUnetUnavailable");
  const cmpGtPanel = document.getElementById("cmpGtPanel");
  const cmpGtBase = document.getElementById("cmpGtBase");
  const cmpGtOverlay = document.getElementById("cmpGtOverlay");
  const legendGtKey = document.getElementById("legendGtKey");

  const singleTransform = document.getElementById("singleTransform");
  const singleBaseImg = document.getElementById("singleBaseImg");
  const singleOverlayImg = document.getElementById("singleOverlayImg");
  const singleUnetUnavailable = document.getElementById("singleUnetUnavailable");
  const singleCaption = document.getElementById("singleCaption");
  const singleTag = document.getElementById("singleTag");

  // Performance Dashboard Elements
  const perfSummaryKpis = document.getElementById("perfSummaryKpis");
  const perfModelComparisonContainer = document.getElementById("perfModelComparisonContainer");
  const perfModelComparisonChartWrap = document.getElementById("perfModelComparisonChartWrap");
  const perfModelComparisonChart = document.getElementById("perfModelComparisonChart");
  const cmLevelSliceBtn = document.getElementById("cmLevelSliceBtn");
  const cmLevelPatientBtn = document.getElementById("cmLevelPatientBtn");
  const perfConfusionMatricesContainer = document.getElementById("perfConfusionMatricesContainer");
  const perfPerClassContainer = document.getElementById("perfPerClassContainer");
  const perfTrainingCurvesContainer = document.getElementById("perfTrainingCurvesContainer");
  const perfSegmentationKpis = document.getElementById("perfSegmentationKpis");
  const perfSegmentationTable = document.getElementById("perfSegmentationTable");
  const perfSegmentationVisuals = document.getElementById("perfSegmentationVisuals");
  const perfConfidenceKpis = document.getElementById("perfConfidenceKpis");
  const perfConfidenceChartWrap = document.getElementById("perfConfidenceChartWrap");
  const perfConfidenceChart = document.getElementById("perfConfidenceChart");
  const perfPatientEvalContainer = document.getElementById("perfPatientEvalContainer");
  const perfGradcamAuditContainer = document.getElementById("perfGradcamAuditContainer");
  const infoDatasetDynamic = document.getElementById("infoDatasetDynamic");

  // Application State
  let selectedFile = null;
  let activeSampleId = null;
  let previewObjectUrl = null;
  let lastPrediction = null;
  let cachedInfo = null;
  let viewerMode = "compare"; // "compare" | "single"
  let activeSingleTab = "gradcam"; // "original" | "gradcam" | "unet" | "ground_truth"
  let cmDisplayLevel = "slice_level"; // "slice_level" | "patient_level"

  // Synchronized Zoom & Pan State
  let zoomScale = 1.0;
  let panXPct = 0.0;
  let panYPct = 0.0;
  let isPanning = false;
  let panStartX = 0;
  let panStartY = 0;
  let panOriginXPct = 0;
  let panOriginYPct = 0;
  let activeViewport = null;

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------

  function isValidDataImageUrl(url) {
    return typeof url === "string" && /^data:image\/(png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=]+$/.test(url);
  }

  function isValidResultChartUrl(url) {
    return typeof url === "string" && /^\/results\/(charts|visualizations)\/[A-Za-z0-9_.\-/]+\.png$/.test(url);
  }

  function clearChildren(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function formatSoftmaxPct(prob) {
    const p = Math.max(0, Math.min(1, Number(prob || 0)));
    if (p >= 0.99995) {
      return ">99.99%";
    }
    return (p * 100).toFixed(2) + "%";
  }

  function formatMetricPct(val) {
    if (val === undefined || val === null || Number.isNaN(Number(val))) {
      return "N/A";
    }
    return (Number(val) * 100).toFixed(2) + "%";
  }

  function formatSeconds(sec) {
    if (sec === undefined || sec === null || Number.isNaN(Number(sec))) {
      return "N/A";
    }
    const s = Number(sec);
    if (s < 60) {
      return s.toFixed(1) + " s";
    }
    const mins = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return mins + "m " + rem + "s";
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function getFileExtension(name) {
    const idx = name.lastIndexOf(".");
    return idx >= 0 ? name.slice(idx + 1).toLowerCase() : "";
  }

  // ---------------------------------------------------------------------------
  // Sidebar & Navigation
  // ---------------------------------------------------------------------------

  function closeMobileSidebar() {
    sidebar.classList.remove("is-open");
    sidebarBackdrop.classList.add("hidden");
    mobileMenuBtn.setAttribute("aria-expanded", "false");
  }

  function switchView(targetKey) {
    navItems.forEach(function (item) {
      const isActive = item.key === targetKey;
      item.btn.classList.toggle("active", isActive);
      item.btn.setAttribute("aria-selected", String(isActive));
      item.panel.classList.toggle("hidden", !isActive);
    });
    closeMobileSidebar();
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  navItems.forEach(function (item) {
    item.btn.addEventListener("click", function () {
      switchView(item.key);
    });
  });

  mobileMenuBtn.addEventListener("click", function () {
    const willOpen = !sidebar.classList.contains("is-open");
    sidebar.classList.toggle("is-open", willOpen);
    sidebarBackdrop.classList.toggle("hidden", !willOpen);
    mobileMenuBtn.setAttribute("aria-expanded", String(willOpen));
  });

  sidebarBackdrop.addEventListener("click", closeMobileSidebar);
  overviewGoAnalyzeBtn.addEventListener("click", function () {
    switchView("workstation");
  });
  overviewGoPerfBtn.addEventListener("click", function () {
    switchView("performance");
  });

  // ---------------------------------------------------------------------------
  // Synchronized Zoom & Pan
  // ---------------------------------------------------------------------------

  function clampPan() {
    if (zoomScale <= 1.001) {
      panXPct = 0;
      panYPct = 0;
      return;
    }
    const maxOffset = ((zoomScale - 1.0) / 2.0) * 100.0;
    panXPct = Math.max(-maxOffset, Math.min(maxOffset, panXPct));
    panYPct = Math.max(-maxOffset, Math.min(maxOffset, panYPct));
  }

  function applyTransformToAllViewports() {
    clampPan();
    const transformStr =
      "translate(" + panXPct.toFixed(2) + "%, " + panYPct.toFixed(2) + "%) scale(" + zoomScale.toFixed(2) + ")";
    document.querySelectorAll(".mri-transform-layer").forEach(function (layer) {
      layer.style.transform = transformStr;
    });
    document.querySelectorAll(".mri-viewport").forEach(function (vp) {
      vp.classList.toggle("is-pannable", Boolean(lastPrediction) && zoomScale > 1.0);
    });

    zoomReadout.textContent = Math.round(zoomScale * 100) + "%";
    const enabled = Boolean(lastPrediction);
    zoomInBtn.disabled = !enabled || zoomScale >= 4.0;
    zoomOutBtn.disabled = !enabled || zoomScale <= 1.0;
    resetZoomBtn.disabled = !enabled || (zoomScale === 1.0 && panXPct === 0 && panYPct === 0);
  }

  function setZoom(nextScale) {
    zoomScale = Math.max(1.0, Math.min(4.0, Math.round(nextScale * 4) / 4));
    applyTransformToAllViewports();
  }

  function resetZoomPan() {
    zoomScale = 1.0;
    panXPct = 0.0;
    panYPct = 0.0;
    applyTransformToAllViewports();
  }

  function bindViewportZoomPan() {
    document.querySelectorAll('[data-viewport="true"]').forEach(function (vp) {
      vp.addEventListener(
        "wheel",
        function (e) {
          if (!lastPrediction) {
            return;
          }
          e.preventDefault();
          setZoom(zoomScale + (e.deltaY < 0 ? 0.25 : -0.25));
        },
        { passive: false }
      );

      vp.addEventListener("pointerdown", function (e) {
        if (!lastPrediction || zoomScale <= 1.0) {
          return;
        }
        isPanning = true;
        activeViewport = vp;
        panStartX = e.clientX;
        panStartY = e.clientY;
        panOriginXPct = panXPct;
        panOriginYPct = panYPct;
        vp.classList.add("is-panning");
        if (vp.setPointerCapture) {
          vp.setPointerCapture(e.pointerId);
        }
      });

      vp.addEventListener("pointermove", function (e) {
        if (!isPanning || activeViewport !== vp) {
          return;
        }
        const rect = vp.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) {
          return;
        }
        panXPct = panOriginXPct + ((e.clientX - panStartX) / rect.width) * 100.0;
        panYPct = panOriginYPct + ((e.clientY - panStartY) / rect.height) * 100.0;
        applyTransformToAllViewports();
      });

      function endPan(e) {
        if (isPanning && activeViewport === vp) {
          isPanning = false;
          activeViewport = null;
          vp.classList.remove("is-panning");
          if (vp.releasePointerCapture && e.pointerId !== undefined) {
            try {
              vp.releasePointerCapture(e.pointerId);
            } catch (_ignore) {
              // ignore
            }
          }
        }
      }

      vp.addEventListener("pointerup", endPan);
      vp.addEventListener("pointercancel", endPan);
    });
  }

  zoomInBtn.addEventListener("click", function () {
    setZoom(zoomScale + 0.25);
  });
  zoomOutBtn.addEventListener("click", function () {
    setZoom(zoomScale - 0.25);
  });
  resetZoomBtn.addEventListener("click", resetZoomPan);

  // ---------------------------------------------------------------------------
  // Upload, Sample Selection & Reset
  // ---------------------------------------------------------------------------

  function highlightActiveSampleTile(sampleId) {
    activeSampleId = sampleId;
    document.querySelectorAll(".sample-tile").forEach(function (tile) {
      tile.classList.toggle("active", tile.dataset.sampleId === sampleId);
    });
  }

  function clearSelectedFile() {
    selectedFile = null;
    fileInput.value = "";
    selectedFileName.textContent = "No file selected";
    analyzeBtn.disabled = true;
    previewContainer.classList.add("hidden");
    previewImage.removeAttribute("src");
    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }
    clearError();
  }

  function resetWorkstation() {
    clearSelectedFile();
    highlightActiveSampleTile(null);
    lastPrediction = null;
    resetZoomPan();
    verdictBanner.classList.add("hidden");
    predictionCard.classList.add("hidden");
    agreementCard.classList.add("hidden");
    resultsEmptyCard.classList.remove("hidden");
    downloadReportBtn.disabled = true;
    printReportBtn.disabled = true;
    reportStatusMsg.classList.add("hidden");
    renderViewer();
  }

  function handleFileSelection(file) {
    clearError();
    if (!file) {
      return;
    }
    const ext = getFileExtension(file.name);
    if (!ALLOWED_EXTS.has(ext)) {
      showError(
        "Unsupported file format '." +
          ext +
          "'. Accepted formats: PNG, JPG, JPEG, BMP, TIF, TIFF, or Figshare .mat."
      );
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("File exceeds the 5 MB limit. Please choose a smaller MRI slice.");
      return;
    }

    highlightActiveSampleTile(null);
    selectedFile = file;
    selectedFileName.textContent = file.name + " (" + (file.size / 1024).toFixed(1) + " KB)";
    analyzeBtn.disabled = false;

    if (previewObjectUrl) {
      URL.revokeObjectURL(previewObjectUrl);
      previewObjectUrl = null;
    }

    previewContainer.classList.remove("hidden");
    if (ext === "mat") {
      previewImage.classList.add("hidden");
      previewImage.removeAttribute("src");
      matPreviewNote.classList.remove("hidden");
    } else {
      matPreviewNote.classList.add("hidden");
      previewImage.classList.remove("hidden");
      previewObjectUrl = URL.createObjectURL(file);
      previewImage.src = previewObjectUrl;
    }
  }

  async function loadCuratedSamples() {
    try {
      const resp = await fetch("/api/samples");
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status);
      }
      const payload = await resp.json();
      const samples = Array.isArray(payload.samples) ? payload.samples : [];
      clearChildren(sampleGrid);

      if (samples.length === 0) {
        sampleGrid.appendChild(el("p", "empty-state", "Test-patient sample previews are not available yet."));
        return;
      }

      samples.forEach(function (s) {
        const btn = el("button", "sample-tile");
        btn.type = "button";
        btn.dataset.sampleId = s.sample_id;

        const thumbWrap = el("div", "sample-thumb-wrap");
        if (isValidDataImageUrl(s.thumbnail_image)) {
          const img = document.createElement("img");
          img.src = s.thumbnail_image;
          img.alt = s.display_title + " MRI thumbnail";
          thumbWrap.appendChild(img);
        }
        btn.appendChild(thumbWrap);
        btn.appendChild(el("span", "sample-tile-title", s.display_title));
        btn.appendChild(el("span", "sample-tile-sub", s.patient_tag));

        btn.addEventListener("click", function () {
          runSampleAnalysis(s.sample_id);
        });
        sampleGrid.appendChild(btn);
      });
    } catch (_err) {
      clearChildren(sampleGrid);
      sampleGrid.appendChild(el("p", "empty-state", "Unable to load test-patient samples."));
    }
  }

  async function runSampleAnalysis(sampleId) {
    clearError();
    clearSelectedFile();
    highlightActiveSampleTile(sampleId);
    loadingIndicator.classList.remove("hidden");
    downloadReportBtn.disabled = true;
    printReportBtn.disabled = true;

    try {
      const resp = await fetch("/api/samples/" + encodeURIComponent(sampleId) + "/analyze", {
        method: "POST",
      });
      const payload = await resp.json().catch(function () {
        return { error: "Server returned a non-JSON response (HTTP " + resp.status + ")." };
      });
      if (!resp.ok) {
        showError(payload.error || "Sample analysis failed (HTTP " + resp.status + ").");
        return;
      }
      if (!isValidDataImageUrl(payload.heatmap_image)) {
        showError("Received an invalid visualization image from the server.");
        return;
      }
      renderPrediction(payload);
    } catch (err) {
      showError("Network error communicating with local Flask server: " + err.message);
    } finally {
      loadingIndicator.classList.add("hidden");
    }
  }

  async function submitUploadAnalysis() {
    if (!selectedFile) {
      return;
    }
    clearError();
    highlightActiveSampleTile(null);
    analyzeBtn.disabled = true;
    downloadReportBtn.disabled = true;
    printReportBtn.disabled = true;
    loadingIndicator.classList.remove("hidden");

    const formData = new FormData();
    formData.append("image", selectedFile);

    try {
      const resp = await fetch("/predict", {
        method: "POST",
        body: formData,
      });
      const payload = await resp.json().catch(function () {
        return { error: "Server returned a non-JSON response (HTTP " + resp.status + ")." };
      });
      if (!resp.ok) {
        showError(payload.error || "Analysis failed (HTTP " + resp.status + ").");
        return;
      }
      if (!isValidDataImageUrl(payload.heatmap_image)) {
        showError("Received an invalid visualization image from the server.");
        return;
      }
      renderPrediction(payload);
    } catch (err) {
      showError("Network error communicating with local Flask server: " + err.message);
    } finally {
      loadingIndicator.classList.add("hidden");
      analyzeBtn.disabled = !selectedFile;
    }
  }

  // ---------------------------------------------------------------------------
  // Overall Verdict, Confidence Evidence, Spatial Agreement & Viewer Rendering
  // ---------------------------------------------------------------------------

  function computeConfidenceEvidence(confidenceVal) {
    const ca = cachedInfo && cachedInfo.confidence_analysis;
    const table = ca && Array.isArray(ca.test_accuracy_vs_coverage_table) ? ca.test_accuracy_vs_coverage_table : null;
    if (!table || table.length === 0) {
      return "Confidence evidence not available yet.";
    }

    // Match the highest saved threshold <= current confidence with accepted_count > 0
    const eligible = table.filter(function (row) {
      return Number(row.threshold) <= confidenceVal + 1e-6 && Number(row.accepted_count) > 0;
    });
    const matched = eligible.length > 0 ? eligible[eligible.length - 1] : table[0];
    if (!matched || Number(matched.accepted_count) <= 0) {
      return "Confidence evidence not available yet.";
    }

    const accPct = (Number(matched.confident_accuracy) * 100.0).toFixed(1);
    const nSlices = Number(matched.accepted_count);
    const thrPct = Math.round(Number(matched.threshold) * 100);
    return (
      "Among test slices at this confidence level (≥" +
      thrPct +
      "%) or above, " +
      accPct +
      "% were correct (n=" +
      nSlices +
      ")."
    );
  }

  function renderVerdictBanner(data) {
    const isUnsure = Boolean(data.unsure);
    const hasAgreement = data.agreement && typeof data.agreement === "object";
    const isDisagree = hasAgreement && Boolean(data.agreement.disagree);

    verdictBanner.classList.remove("hidden", "verdict-success", "verdict-warning", "verdict-danger", "verdict-neutral");

    if (isUnsure) {
      verdictBanner.classList.add("verdict-warning");
      verdictMessage.textContent = "Unsure. Please review this image with an expert.";
    } else if (!hasAgreement) {
      verdictBanner.classList.add("verdict-neutral");
      verdictMessage.textContent =
        "Confident prediction. Spatial agreement could not be assessed because the optional U-Net segmentation model is unavailable.";
    } else if (isDisagree) {
      verdictBanner.classList.add("verdict-danger");
      verdictMessage.textContent =
        "Confident prediction, but the model's focus does not match the predicted tumor outline. Review recommended.";
    } else {
      verdictBanner.classList.add("verdict-success");
      verdictMessage.textContent = "Confident prediction. Model focus and outline agree.";
    }

    if (data.is_sample && data.true_label_display) {
      sampleGtBadge.textContent = "Test Sample · Ground Truth: " + data.true_label_display;
      sampleGtBadge.classList.remove("hidden");
    } else {
      sampleGtBadge.classList.add("hidden");
    }
  }

  function renderAgreementCard(data) {
    agreementCard.classList.remove("hidden", "is-agree", "is-disagree");
    const agr = data.agreement;

    if (!agr || typeof agr !== "object") {
      agreementBadge.textContent = "Unavailable";
      agreementBadge.className = "status-pill pill-neutral";
      agreementPlainText.textContent =
        "Spatial agreement could not be assessed because the optional U-Net segmentation model is not loaded.";
      agreementTechDetails.classList.add("hidden");
      return;
    }

    agreementTechDetails.classList.remove("hidden");
    const isDisagree = Boolean(agr.disagree);
    if (isDisagree) {
      agreementCard.classList.add("is-disagree");
      agreementBadge.textContent = "Low Overlap";
      agreementBadge.className = "status-pill pill-danger";
      agreementPlainText.textContent =
        "The area the model focused on and the predicted tumor outline do not overlap.";
    } else {
      agreementCard.classList.add("is-agree");
      agreementBadge.textContent = "Aligned";
      agreementBadge.className = "status-pill pill-success";
      agreementPlainText.textContent =
        "The area the model focused on overlaps with the predicted tumor outline.";
    }

    agreementIouVal.textContent = Number(agr.iou || 0).toFixed(4);
    agreementThreshVal.textContent = Number(agr.threshold || 0).toFixed(4);
    agreementAreaVal.textContent = Number(agr.tumor_area_percent || 0).toFixed(2) + "% of slice";
  }

  function updateOpacity() {
    const val = Number(opacitySlider.value);
    opacityValue.textContent = val + "%";
    const alpha = (val / 100).toFixed(2);
    cmpGradcamOverlay.style.opacity = alpha;
    cmpUnetOverlay.style.opacity = alpha;
    cmpGtOverlay.style.opacity = alpha;
    singleOverlayImg.style.opacity = activeSingleTab === "original" ? "0" : alpha;
  }

  function renderViewer() {
    if (!lastPrediction) {
      viewerPlaceholder.classList.remove("hidden");
      compareViewerStage.classList.add("hidden");
      singleViewerStage.classList.add("hidden");
      singleTabsRow.classList.add("hidden");
      legendGtKey.classList.add("hidden");
      applyTransformToAllViewports();
      return;
    }

    viewerPlaceholder.classList.add("hidden");
    const hasUnet = isValidDataImageUrl(lastPrediction.outline_image);
    const hasGt = Boolean(lastPrediction.is_sample) && isValidDataImageUrl(lastPrediction.ground_truth_image);

    const baseSrc = isValidDataImageUrl(lastPrediction.original_image)
      ? lastPrediction.original_image
      : lastPrediction.heatmap_image;
    const gradcamLayerSrc = isValidDataImageUrl(lastPrediction.heatmap_rgba)
      ? lastPrediction.heatmap_rgba
      : lastPrediction.heatmap_image;
    const unetLayerSrc = isValidDataImageUrl(lastPrediction.outline_rgba)
      ? lastPrediction.outline_rgba
      : lastPrediction.outline_image;
    const gtLayerSrc = isValidDataImageUrl(lastPrediction.ground_truth_rgba)
      ? lastPrediction.ground_truth_rgba
      : lastPrediction.ground_truth_image;

    legendGtKey.classList.toggle("hidden", !hasGt);
    tabGroundTruth.classList.toggle("hidden", !hasGt);
    if (!hasGt && activeSingleTab === "ground_truth") {
      activeSingleTab = "gradcam";
    }

    if (viewerMode === "compare") {
      singleTabsRow.classList.add("hidden");
      singleViewerStage.classList.add("hidden");
      compareViewerStage.classList.remove("hidden");
      compareViewerStage.classList.toggle("cols-4", hasGt);
      compareViewerStage.classList.toggle("cols-3", !hasGt);

      cmpOriginalImg.src = baseSrc;
      cmpGradcamBase.src = baseSrc;
      cmpGradcamOverlay.src = gradcamLayerSrc;

      if (hasUnet) {
        cmpUnetTransform.classList.remove("hidden");
        cmpUnetUnavailable.classList.add("hidden");
        cmpUnetBase.src = baseSrc;
        cmpUnetOverlay.src = unetLayerSrc;
      } else {
        cmpUnetTransform.classList.add("hidden");
        cmpUnetUnavailable.classList.remove("hidden");
      }

      if (hasGt) {
        cmpGtPanel.classList.remove("hidden");
        cmpGtBase.src = baseSrc;
        cmpGtOverlay.src = gtLayerSrc;
      } else {
        cmpGtPanel.classList.add("hidden");
      }
    } else {
      singleTabsRow.classList.remove("hidden");
      compareViewerStage.classList.add("hidden");
      singleViewerStage.classList.remove("hidden");

      if (activeSingleTab === "unet" && !hasUnet) {
        singleTransform.classList.add("hidden");
        singleUnetUnavailable.classList.remove("hidden");
        singleCaption.textContent = "3. U-Net Predicted Segmentation";
        singleTag.textContent = "Unavailable";
        singleTag.className = "mri-panel-tag";
      } else {
        singleTransform.classList.remove("hidden");
        singleUnetUnavailable.classList.add("hidden");
        singleBaseImg.src = baseSrc;

        if (activeSingleTab === "original") {
          singleOverlayImg.classList.add("hidden");
          singleOverlayImg.removeAttribute("src");
          singleCaption.textContent = "1. Original MRI";
          singleTag.textContent = "Input 128×128";
          singleTag.className = "mri-panel-tag";
        } else if (activeSingleTab === "gradcam") {
          singleOverlayImg.classList.remove("hidden");
          singleOverlayImg.src = gradcamLayerSrc;
          singleCaption.textContent = "2. Grad-CAM Attention Heatmap";
          singleTag.textContent = "Model Focus";
          singleTag.className = "mri-panel-tag";
        } else if (activeSingleTab === "unet") {
          singleOverlayImg.classList.remove("hidden");
          singleOverlayImg.src = unetLayerSrc;
          singleCaption.textContent = "3. U-Net Predicted Segmentation";
          singleTag.textContent = "Predicted Outline";
          singleTag.className = "mri-panel-tag tag-predicted";
        } else if (activeSingleTab === "ground_truth" && hasGt) {
          singleOverlayImg.classList.remove("hidden");
          singleOverlayImg.src = gtLayerSrc;
          singleCaption.textContent = "4. Doctor-Marked Tumor (Ground Truth)";
          singleTag.textContent = "Reference Mask";
          singleTag.className = "mri-panel-tag tag-gt";
        }
      }
    }

    tabOriginal.classList.toggle("active", activeSingleTab === "original");
    tabOriginal.setAttribute("aria-selected", String(activeSingleTab === "original"));
    tabGradcam.classList.toggle("active", activeSingleTab === "gradcam");
    tabGradcam.setAttribute("aria-selected", String(activeSingleTab === "gradcam"));
    tabUnet.classList.toggle("active", activeSingleTab === "unet");
    tabUnet.setAttribute("aria-selected", String(activeSingleTab === "unet"));
    tabGroundTruth.classList.toggle("active", activeSingleTab === "ground_truth");
    tabGroundTruth.setAttribute("aria-selected", String(activeSingleTab === "ground_truth"));

    updateOpacity();
    applyTransformToAllViewports();
  }

  function renderPrediction(data) {
    lastPrediction = data;
    resetZoomPan();
    resultsEmptyCard.classList.add("hidden");
    predictionCard.classList.remove("hidden");
    reportStatusMsg.classList.add("hidden");
    reportStatusMsg.textContent = "";

    renderVerdictBanner(data);
    renderAgreementCard(data);

    const labelKey = String(data.label || "").toLowerCase();
    const displayLabel = CLASS_LABELS[labelKey] || String(data.label || "Unknown");
    predictedLabel.textContent = data.unsure ? displayLabel + " (Unsure)" : displayLabel;

    if (data.is_sample && data.true_label_display) {
      sampleTrueLabelLine.textContent = "Doctor Ground Truth Category: " + data.true_label_display;
      sampleTrueLabelLine.classList.remove("hidden");
    } else {
      sampleTrueLabelLine.classList.add("hidden");
    }

    const confVal = Math.max(0, Math.min(1, Number(data.confidence || 0)));
    confidencePercent.textContent = formatSoftmaxPct(confVal);
    confidencePercent.classList.toggle("is-unsure", Boolean(data.unsure));
    confidenceRaw.textContent = "raw softmax: " + confVal.toFixed(4);
    confidenceBar.style.width = (confVal * 100).toFixed(2) + "%";
    confidenceBar.classList.toggle("is-unsure", Boolean(data.unsure));

    if (data.unsure) {
      statusBadge.textContent = "Unsure";
      statusBadge.className = "status-pill pill-warning";
    } else {
      statusBadge.textContent = "Confident";
      statusBadge.className = "status-pill pill-success";
    }

    metaModelName.textContent = MODEL_LABELS[data.model_name] || String(data.model_name || "Classifier");
    metaThresholdVal.textContent = (Number(data.confidence_threshold || 0.92) * 100).toFixed(0) + "% (" + Number(data.confidence_threshold || 0.92).toFixed(2) + ")";

    const probs = data.probabilities || {};
    ["meningioma", "glioma", "pituitary"].forEach(function (cls) {
      const pRaw = Math.max(0, Math.min(1, Number(probs[cls] || 0)));
      const valEl = document.getElementById("probVal-" + cls);
      const barEl = document.getElementById("probBar-" + cls);
      if (valEl) {
        valEl.textContent = formatSoftmaxPct(pRaw);
      }
      if (barEl) {
        barEl.style.width = (pRaw * 100).toFixed(2) + "%";
      }
    });

    confidenceEvidenceText.textContent = computeConfidenceEvidence(confVal);

    printMetaLine.textContent =
      "Educational project. Not for medical diagnosis.  |  Input: " +
      String(data.filename || "MRI Slice") +
      "  |  Generated: " +
      String(data.timestamp || "");

    downloadReportBtn.disabled = !data.analysis_id;
    printReportBtn.disabled = false;
    renderViewer();
  }

  async function downloadPdfReport() {
    if (!lastPrediction || !lastPrediction.analysis_id) {
      return;
    }
    downloadReportBtn.disabled = true;
    reportStatusMsg.classList.remove("hidden");
    reportStatusMsg.textContent = "Generating local PDF report...";

    try {
      const resp = await fetch("/report/" + encodeURIComponent(lastPrediction.analysis_id));
      if (!resp.ok) {
        const errData = await resp.json().catch(function () {
          return { error: "Could not generate report (HTTP " + resp.status + ")." };
        });
        reportStatusMsg.textContent = errData.error || "Report generation failed.";
        return;
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const safeCls = String(lastPrediction.label || "analysis").toLowerCase().replace(/[^a-z0-9_]/g, "_");
      a.download = "brain_tumor_mri_report_" + safeCls + ".pdf";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      reportStatusMsg.textContent = "PDF analysis report downloaded.";
    } catch (err) {
      reportStatusMsg.textContent = "Error downloading report: " + err.message;
    } finally {
      downloadReportBtn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Overview & Model Performance Dashboard Rendering (Dynamic from results/)
  // ---------------------------------------------------------------------------

  function createEmptyNotice(text) {
    return el("p", "empty-state", text || "Results not available yet.");
  }

  function createKpiCard(label, value, sub) {
    const card = el("div", "kpi-card");
    card.appendChild(el("div", "kpi-label", label));
    card.appendChild(el("div", "kpi-value", value));
    if (sub) {
      card.appendChild(el("div", "kpi-sub", sub));
    }
    return card;
  }

  function createChartBox(title, chartUrl, altText) {
    const box = el("div", "chart-box");
    box.appendChild(el("h4", "chart-box-title", title));
    if (isValidResultChartUrl(chartUrl)) {
      const img = document.createElement("img");
      img.src = chartUrl;
      img.alt = altText || title;
      box.appendChild(img);
    } else {
      box.appendChild(createEmptyNotice("Results not available yet."));
    }
    return box;
  }

  function renderOverviewPage(info) {
    clearChildren(overviewKpiGrid);
    clearChildren(overviewDistChartWrap);
    clearChildren(overviewHighlightsList);

    const ds = info.dataset_statistics;
    const activeClf = info.active_models && info.active_models.classifier;
    const pw = info.evaluation_summary && info.evaluation_summary.patient_wise;
    const activeEval = pw && activeClf ? pw[activeClf] : null;
    const conf = info.confidence_analysis && info.confidence_analysis.test_slice;
    const unet = info.unet_metrics && info.unet_metrics.test_overall;

    overviewKpiGrid.appendChild(
      createKpiCard(
        "Verified MRI Dataset",
        ds ? Number(ds.total_valid_images).toLocaleString() + " Slices" : "N/A",
        ds ? ds.total_unique_patients + " unique patients · 3 tumor classes" : "Results not available yet."
      )
    );
    overviewKpiGrid.appendChild(
      createKpiCard(
        "Unseen Patient-Level Acc",
        activeEval && activeEval.patient_level ? formatMetricPct(activeEval.patient_level.accuracy) : "N/A",
        activeEval && activeEval.patient_level
          ? "Macro F1 " + formatMetricPct(activeEval.patient_level.macro_f1) + " (n=" + activeEval.patient_level.num_samples + " patients)"
          : "Results not available yet."
      )
    );
    overviewKpiGrid.appendChild(
      createKpiCard(
        "Selective Confident Acc",
        conf ? formatMetricPct(conf.confident_accuracy) : "N/A",
        conf ? "At " + Number(conf.coverage_percent).toFixed(1) + "% coverage (τ=" + Number(info.confidence_analysis.selected_threshold).toFixed(2) + ")" : "Results not available yet."
      )
    );
    overviewKpiGrid.appendChild(
      createKpiCard(
        "U-Net Segmentation Dice",
        unet ? Number(unet.mean_dice).toFixed(4) : "Unavailable",
        unet ? "Mean IoU " + Number(unet.mean_iou).toFixed(4) + " (n=" + unet.num_test_slices + " slices)" : "Optional extension not loaded"
      )
    );

    const distUrl = info.available_charts && info.available_charts.class_distribution;
    if (isValidResultChartUrl(distUrl)) {
      const img = document.createElement("img");
      img.src = distUrl;
      img.alt = "Figshare brain tumor dataset class distribution";
      overviewDistChartWrap.appendChild(img);
    } else {
      overviewDistChartWrap.appendChild(createEmptyNotice("Results not available yet."));
    }

    const bullets = [];
    if (info.slice_splits_leakage) {
      bullets.push(
        "Patient-wise splitting prevented " +
          info.slice_splits_leakage.test_patient_leakage_percent +
          "% test-patient leakage observed in random slice splitting."
      );
    }
    if (activeEval && activeEval.slice_level && activeEval.patient_level) {
      bullets.push(
        "Aggregating slice probabilities per patient improved unseen accuracy from " +
          formatMetricPct(activeEval.slice_level.accuracy) +
          " (n=" +
          activeEval.slice_level.num_samples +
          " slices) to " +
          formatMetricPct(activeEval.patient_level.accuracy) +
          " (n=" +
          activeEval.patient_level.num_samples +
          " patients)."
      );
    }
    if (conf) {
      bullets.push(
        "Validation-selected abstention (τ=" +
          Number(info.confidence_analysis.selected_threshold).toFixed(2) +
          ") raised unseen test slice accuracy to " +
          formatMetricPct(conf.confident_accuracy) +
          " while flagging " +
          Number(conf.unsure_percent).toFixed(1) +
          "% uncertain slices."
      );
    }
    if (info.unet_metrics && info.unet_metrics.test_per_class) {
      const pc = info.unet_metrics.test_per_class;
      bullets.push(
        "Lightweight CPU U-Net achieved Meningioma Dice " +
          Number(pc.meningioma.mean_dice).toFixed(4) +
          ", Pituitary Dice " +
          Number(pc.pituitary.mean_dice).toFixed(4) +
          ", and Glioma Dice " +
          Number(pc.glioma.mean_dice).toFixed(4) +
          "."
      );
    }
    if (info.agreement_metrics && info.agreement_metrics.test_summary) {
      const ag = info.agreement_metrics.test_summary;
      bullets.push(
        "When Grad-CAM and U-Net spatially agreed, unseen test accuracy was " +
          formatMetricPct(ag.accuracy_when_agree) +
          " vs. " +
          formatMetricPct(ag.accuracy_when_disagree) +
          " when they disagreed."
      );
    }
    if (bullets.length === 0) {
      bullets.push("Run evaluation scripts to populate experimental highlights.");
    }
    bullets.forEach(function (txt) {
      overviewHighlightsList.appendChild(el("li", "", txt));
    });
  }

  function renderModelComparisonSection(info) {
    clearChildren(perfSummaryKpis);
    clearChildren(perfModelComparisonContainer);
    const pw = info.evaluation_summary && info.evaluation_summary.patient_wise;
    const hists = info.training_histories || {};
    const activeClf = info.active_models && info.active_models.classifier;

    if (!pw || (!pw.custom_cnn && !pw.mobilenet_v2)) {
      perfModelComparisonContainer.appendChild(createEmptyNotice("Results not available yet."));
      perfModelComparisonChartWrap.classList.add("hidden");
      return;
    }

    if (pw.custom_cnn) {
      perfSummaryKpis.appendChild(
        createKpiCard(
          "Custom CNN — Slice Acc",
          formatMetricPct(pw.custom_cnn.slice_level.accuracy),
          "Macro F1 " + formatMetricPct(pw.custom_cnn.slice_level.macro_f1) + " (n=" + pw.custom_cnn.slice_level.num_samples + " slices)"
        )
      );
      perfSummaryKpis.appendChild(
        createKpiCard(
          "Custom CNN — Patient Acc",
          formatMetricPct(pw.custom_cnn.patient_level.accuracy),
          "Macro F1 " + formatMetricPct(pw.custom_cnn.patient_level.macro_f1) + " (n=" + pw.custom_cnn.patient_level.num_samples + " patients)"
        )
      );
    }
    if (pw.mobilenet_v2) {
      perfSummaryKpis.appendChild(
        createKpiCard(
          "MobileNetV2 — Slice Acc",
          formatMetricPct(pw.mobilenet_v2.slice_level.accuracy),
          "Macro F1 " + formatMetricPct(pw.mobilenet_v2.slice_level.macro_f1) + " (n=" + pw.mobilenet_v2.slice_level.num_samples + " slices)"
        )
      );
      perfSummaryKpis.appendChild(
        createKpiCard(
          "MobileNetV2 — Patient Acc",
          formatMetricPct(pw.mobilenet_v2.patient_level.accuracy),
          "Macro F1 " + formatMetricPct(pw.mobilenet_v2.patient_level.macro_f1) + " (n=" + pw.mobilenet_v2.patient_level.num_samples + " patients)"
        )
      );
    }

    const table = el("table", "data-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    [
      "Model",
      "Evaluation Level",
      "Count",
      "Accuracy",
      "Macro Precision",
      "Macro Recall",
      "Macro F1",
      "CPU Training Time",
    ].forEach(function (h, idx) {
      hr.appendChild(el("th", idx >= 2 ? "num" : "", h));
    });
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    ["custom_cnn", "mobilenet_v2"].forEach(function (mKey) {
      if (!pw[mKey]) {
        return;
      }
      const mData = pw[mKey];
      const hData = hists[mKey];
      const trainTimeStr = hData ? formatSeconds(hData.total_training_seconds) : "N/A";
      const displayName = (MODEL_LABELS[mKey] || mKey) + (mKey === activeClf ? " (Active)" : "");

      [
        { key: "slice_level", label: "Slice-Level", suffix: " slices" },
        { key: "patient_level", label: "Patient-Level (Aggregated)", suffix: " patients" },
      ].forEach(function (unit, uIdx) {
        const met = mData[unit.key];
        if (!met) {
          return;
        }
        const tr = document.createElement("tr");
        if (unit.key === "patient_level") {
          tr.className = "row-highlight";
        }
        tr.appendChild(el("td", "", displayName));
        tr.appendChild(el("td", "", unit.label));
        tr.appendChild(el("td", "num", met.num_samples + unit.suffix));
        tr.appendChild(el("td", "num", formatMetricPct(met.accuracy)));
        tr.appendChild(el("td", "num", formatMetricPct(met.macro_precision)));
        tr.appendChild(el("td", "num", formatMetricPct(met.macro_recall)));
        tr.appendChild(el("td", "num", formatMetricPct(met.macro_f1)));
        tr.appendChild(el("td", "num", uIdx === 0 ? trainTimeStr : "—"));
        tbody.appendChild(tr);
      });
    });

    table.appendChild(tbody);
    perfModelComparisonContainer.appendChild(table);

    const chartUrl = info.available_charts && info.available_charts.model_comparison;
    if (isValidResultChartUrl(chartUrl)) {
      perfModelComparisonChart.src = chartUrl;
      perfModelComparisonChartWrap.classList.remove("hidden");
    } else {
      perfModelComparisonChartWrap.classList.add("hidden");
    }
  }

  function buildConfusionMatrixBox(title, cm, classNames) {
    const box = el("div", "chart-box");
    box.appendChild(el("h4", "chart-box-title", title));

    if (!Array.isArray(cm) || cm.length === 0) {
      box.appendChild(createEmptyNotice("Results not available yet."));
      return box;
    }

    const wrap = el("div", "table-wrap");
    const table = el("table", "cm-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    hr.appendChild(el("th", "", "True \\ Predicted"));
    classNames.forEach(function (c) {
      hr.appendChild(el("th", "", CLASS_LABELS[c] || c));
    });
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    cm.forEach(function (row, rIdx) {
      const tr = document.createElement("tr");
      const rowTotal = row.reduce(function (acc, v) {
        return acc + Number(v || 0);
      }, 0);
      tr.appendChild(el("th", "", CLASS_LABELS[classNames[rIdx]] || classNames[rIdx]));
      row.forEach(function (val, cIdx) {
        const num = Number(val || 0);
        const pct = rowTotal > 0 ? ((num / rowTotal) * 100).toFixed(1) + "%" : "0.0%";
        const cls = rIdx === cIdx ? "cm-diag" : num > 0 ? "cm-off-nonzero" : "";
        tr.appendChild(el("td", cls, num + " (" + pct + ")"));
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    wrap.appendChild(table);
    box.appendChild(wrap);
    return box;
  }

  function renderConfusionMatricesSection(info) {
    clearChildren(perfConfusionMatricesContainer);
    const pw = info.evaluation_summary && info.evaluation_summary.patient_wise;
    const classNames = info.class_names || ["meningioma", "glioma", "pituitary"];

    if (!pw) {
      perfConfusionMatricesContainer.appendChild(createEmptyNotice("Results not available yet."));
      return;
    }

    ["custom_cnn", "mobilenet_v2"].forEach(function (mKey) {
      const mData = pw[mKey];
      const block = mData && mData[cmDisplayLevel];
      const countStr = block
        ? cmDisplayLevel === "patient_level"
          ? "Patient-Level (n=" + block.num_samples + " patients)"
          : "Slice-Level (n=" + block.num_samples + " slices)"
        : cmDisplayLevel;
      perfConfusionMatricesContainer.appendChild(
        buildConfusionMatrixBox(
          (MODEL_LABELS[mKey] || mKey) + " — " + countStr,
          block ? block.confusion_matrix : null,
          classNames
        )
      );
    });
  }

  function renderPerClassSection(info) {
    clearChildren(perfPerClassContainer);
    const pw = info.evaluation_summary && info.evaluation_summary.patient_wise;
    const classNames = info.class_names || ["meningioma", "glioma", "pituitary"];

    if (!pw) {
      perfPerClassContainer.appendChild(createEmptyNotice("Results not available yet."));
      return;
    }

    const table = el("table", "data-table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    [
      "Model",
      "Tumor Category",
      "Slice Precision",
      "Slice Recall",
      "Slice F1",
      "Slice Support",
      "Patient F1",
      "Patient Support",
    ].forEach(function (h, idx) {
      hr.appendChild(el("th", idx >= 2 ? "num" : "", h));
    });
    thead.appendChild(hr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    ["custom_cnn", "mobilenet_v2"].forEach(function (mKey) {
      if (!pw[mKey]) {
        return;
      }
      const sl = pw[mKey].slice_level && pw[mKey].slice_level.per_class;
      const pl = pw[mKey].patient_level && pw[mKey].patient_level.per_class;
      classNames.forEach(function (cls) {
        const sMet = sl && sl[cls];
        const pMet = pl && pl[cls];
        if (!sMet) {
          return;
        }
        const tr = document.createElement("tr");
        tr.appendChild(el("td", "", MODEL_LABELS[mKey] || mKey));
        tr.appendChild(el("td", "", CLASS_LABELS[cls] || cls));
        tr.appendChild(el("td", "num", formatMetricPct(sMet.precision)));
        tr.appendChild(el("td", "num", formatMetricPct(sMet.recall)));
        tr.appendChild(el("td", "num", formatMetricPct(sMet.f1)));
        tr.appendChild(el("td", "num", sMet.support + " slices"));
        tr.appendChild(el("td", "num", pMet ? formatMetricPct(pMet.f1) : "N/A"));
        tr.appendChild(el("td", "num", pMet ? pMet.support + " patients" : "N/A"));
        tbody.appendChild(tr);
      });
    });
    table.appendChild(tbody);
    perfPerClassContainer.appendChild(table);
  }

  function renderTrainingCurvesSection(info) {
    clearChildren(perfTrainingCurvesContainer);
    const charts = info.available_charts || {};
    const hists = info.training_histories || {};

    const cnnMeta = hists.custom_cnn
      ? " (" + hists.custom_cnn.epochs_completed + " epochs, best ep " + hists.custom_cnn.best_epoch + ", " + formatSeconds(hists.custom_cnn.total_training_seconds) + ")"
      : "";
    const mnv2Meta = hists.mobilenet_v2
      ? " (" + hists.mobilenet_v2.epochs_completed + " epochs, best ep " + hists.mobilenet_v2.best_epoch + ", " + formatSeconds(hists.mobilenet_v2.total_training_seconds) + ")"
      : "";

    perfTrainingCurvesContainer.appendChild(
      createChartBox("Custom CNN Training & Validation Curves" + cnnMeta, charts.custom_cnn_curves, "Custom CNN training curves")
    );
    perfTrainingCurvesContainer.appendChild(
      createChartBox("MobileNetV2 Training & Validation Curves" + mnv2Meta, charts.mobilenet_v2_curves, "MobileNetV2 training curves")
    );
  }

  function renderSegmentationSection(info) {
    clearChildren(perfSegmentationKpis);
    clearChildren(perfSegmentationTable);
    clearChildren(perfSegmentationVisuals);

    const u = info.unet_metrics;
    const charts = info.available_charts || {};
    if (!u || !u.test_overall) {
      perfSegmentationKpis.appendChild(createEmptyNotice("Results not available yet."));
      return;
    }

    const ov = u.test_overall;
    perfSegmentationKpis.appendChild(
      createKpiCard("Mean Dice Score", Number(ov.mean_dice).toFixed(4), "Median Dice: " + Number(ov.median_dice).toFixed(4))
    );
    perfSegmentationKpis.appendChild(
      createKpiCard("Mean IoU Score", Number(ov.mean_iou).toFixed(4), "Median IoU: " + Number(ov.median_iou).toFixed(4))
    );
    perfSegmentationKpis.appendChild(
      createKpiCard("Unseen Test Slices", String(ov.num_test_slices), "35 unseen test patients")
    );
    perfSegmentationKpis.appendChild(
      createKpiCard(
        "LightUNet Size",
        u.parameters ? Number(u.parameters.total).toLocaleString() + " params" : "LightUNet",
        "CPU time: " + formatSeconds(u.total_training_seconds)
      )
    );

    if (u.test_per_class) {
      const table = el("table", "data-table");
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      ["Tumor Category", "Unseen Test Slices", "Mean Dice", "Mean IoU"].forEach(function (h, i) {
        hr.appendChild(el("th", i >= 1 ? "num" : "", h));
      });
      thead.appendChild(hr);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      ["meningioma", "glioma", "pituitary"].forEach(function (cls) {
        const pc = u.test_per_class[cls];
        if (!pc) {
          return;
        }
        const tr = document.createElement("tr");
        tr.appendChild(el("td", "", CLASS_LABELS[cls] || cls));
        tr.appendChild(el("td", "num", pc.num_slices));
        tr.appendChild(el("td", "num", Number(pc.mean_dice).toFixed(4)));
        tr.appendChild(el("td", "num", Number(pc.mean_iou).toFixed(4)));
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      perfSegmentationTable.appendChild(table);
    }

    perfSegmentationVisuals.appendChild(
      createChartBox("Ground-Truth vs. Predicted Segmentation Comparisons (Unseen Test Patients)", charts.unet_samples, "U-Net segmentation samples")
    );
    perfSegmentationVisuals.appendChild(
      createChartBox("U-Net Training Loss & Validation Dice/IoU Curves", charts.unet_curves, "U-Net training curves")
    );
  }

  function renderConfidenceSection(info) {
    clearChildren(perfConfidenceKpis);
    const c = info.confidence_analysis;
    const charts = info.available_charts || {};

    if (!c || !c.test_slice) {
      perfConfidenceKpis.appendChild(createEmptyNotice("Results not available yet."));
      perfConfidenceChartWrap.classList.add("hidden");
      return;
    }

    const ts = c.test_slice;
    const tp = c.test_patient;
    perfConfidenceKpis.appendChild(
      createKpiCard("Validation Threshold (τ)", Number(c.selected_threshold).toFixed(2), "Selected strictly on validation patients")
    );
    perfConfidenceKpis.appendChild(
      createKpiCard(
        "Accepted Test Accuracy",
        formatMetricPct(ts.confident_accuracy),
        "vs. " + formatMetricPct(ts.overall_unfiltered_accuracy) + " unfiltered (n=" + ts.accepted_count + " slices)"
      )
    );
    perfConfidenceKpis.appendChild(
      createKpiCard("Coverage (Accepted)", Number(ts.coverage_percent).toFixed(2) + "%", ts.accepted_count + " / " + ts.total_samples + " test slices")
    );
    perfConfidenceKpis.appendChild(
      createKpiCard(
        "Marked Unsure",
        Number(ts.unsure_percent).toFixed(2) + "%",
        "Unsure subset acc: " + formatMetricPct(ts.unsure_subset_accuracy)
      )
    );
    if (tp) {
      perfConfidenceKpis.appendChild(
        createKpiCard(
          "Patient-Level Accepted Acc",
          formatMetricPct(tp.confident_accuracy),
          tp.accepted_count + " / " + tp.total_samples + " unseen patients (" + Number(tp.coverage_percent).toFixed(1) + "%)"
        )
      );
    }

    if (isValidResultChartUrl(charts.accuracy_vs_coverage)) {
      perfConfidenceChart.src = charts.accuracy_vs_coverage;
      perfConfidenceChartWrap.classList.remove("hidden");
    } else {
      perfConfidenceChartWrap.classList.add("hidden");
    }
  }

  function renderPatientEvalAndGradcamAudit(info) {
    clearChildren(perfPatientEvalContainer);
    clearChildren(perfGradcamAuditContainer);

    const charts = info.available_charts || {};
    const sp = info.patient_splits_summary;
    const leak = info.slice_splits_leakage;

    const leftBox = el("div", "chart-box");
    leftBox.appendChild(el("h4", "chart-box-title", "Patient-Wise Split & Patient-Level Aggregation"));
    leftBox.appendChild(
      el(
        "p",
        "body-muted",
        "How patient-level predictions work: For each unseen test patient, our evaluation pipeline collects the predicted 3-class softmax probability vectors from every MRI slice belonging to that patient, averages those probability vectors, and assigns the class with the highest mean probability."
      )
    );

    if (sp) {
      const wrap = el("div", "table-wrap");
      const table = el("table", "data-table");
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      ["Split", "Unique Patients", "MRI Slices", "Meningioma / Glioma / Pituitary"].forEach(function (h, i) {
        hr.appendChild(el("th", i >= 1 && i <= 2 ? "num" : "", h));
      });
      thead.appendChild(hr);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      ["train", "val", "test"].forEach(function (k) {
        const s = sp[k];
        if (!s) {
          return;
        }
        const tr = document.createElement("tr");
        tr.appendChild(el("td", "", k.toUpperCase()));
        tr.appendChild(el("td", "num", s.num_patients + " patients"));
        tr.appendChild(el("td", "num", s.num_slices + " slices"));
        const sc = s.slices_per_class || {};
        tr.appendChild(
          el("td", "", (sc.meningioma || 0) + " / " + (sc.glioma || 0) + " / " + (sc.pituitary || 0))
        );
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);
      leftBox.appendChild(wrap);
    } else {
      leftBox.appendChild(createEmptyNotice("Results not available yet."));
    }

    if (leak) {
      leftBox.appendChild(
        el(
          "p",
          "small-note",
          "Data leakage demonstration: Randomly splitting slices leaked " +
            leak.test_patients_also_in_train +
            " of " +
            leak.total_test_patients +
            " test patients (" +
            leak.test_patient_leakage_percent +
            "%) into training. Patient-wise splitting guarantees zero patient overlap."
        )
      );
    }
    perfPatientEvalContainer.appendChild(leftBox);

    perfPatientEvalContainer.appendChild(
      createChartBox("Patient-Wise vs. Random Slice Leakage Comparison", charts.leakage_comparison, "Leakage comparison chart")
    );

    // Honest Grad-CAM Audit
    const gc = info.gradcam_metrics;
    const diag = info.gradcam_diagnostic;
    perfGradcamAuditContainer.appendChild(
      el("h4", "audit-title", "Grad-CAM Explainability Audit (Honest Technical Diagnostic)")
    );

    if (!gc || !gc.overall) {
      perfGradcamAuditContainer.appendChild(createEmptyNotice("Results not available yet."));
      return;
    }

    perfGradcamAuditContainer.appendChild(
      el(
        "p",
        "body-muted",
        "Saved experimental Grad-CAM results (" +
          (MODEL_LABELS[gc.model_used] || gc.model_used) +
          ", threshold ≥ " +
          gc.gradcam_threshold +
          ", n=" +
          gc.num_test_slices_evaluated +
          " unseen test slices): Overall Mean IoU = " +
          Number(gc.overall.mean_iou).toFixed(4) +
          ", Intensity inside GT tumor = " +
          Number(gc.overall.mean_intensity_inside_tumor_pct).toFixed(2) +
          "%. Grad-CAM provides approximate model focus, not a verified tumor boundary."
      )
    );

    if (diag && diag.checks) {
      const wrap = el("div", "table-wrap");
      const table = el("table", "data-table");
      const thead = document.createElement("thead");
      const hr = document.createElement("tr");
      [
        "Diagnostic Check (480 Unseen Test Slices)",
        "Feature Map",
        "Mean IoU",
        "IoU if Transposed",
        "Intensity in Tumor",
        "Tumor Recall",
      ].forEach(function (h, i) {
        hr.appendChild(el("th", i >= 2 ? "num" : "", h));
      });
      thead.appendChild(hr);
      table.appendChild(thead);

      const tbody = document.createElement("tbody");
      [
        { key: "custom_cnn_block4_relu_gradcam_thr05", label: "Custom CNN block4 ReLU — Standard Grad-CAM (saved)" },
        { key: "custom_cnn_block4_relu_hirescam_thr05", label: "Custom CNN block4 ReLU — Elementwise HiResCAM" },
        { key: "custom_cnn_block4_maxpool_hirescam_thr05", label: "Custom CNN block4 MaxPool — Elementwise HiResCAM" },
        { key: "mobilenet_v2_final_conv_gradcam_thr05", label: "MobileNetV2 Final Conv (GAP 1×1) — Standard Grad-CAM" },
      ].forEach(function (spec) {
        const r = diag.checks[spec.key];
        if (!r) {
          return;
        }
        const tr = document.createElement("tr");
        tr.appendChild(el("td", "", spec.label));
        tr.appendChild(el("td", "", Array.isArray(r.feature_map_shape) ? r.feature_map_shape.slice(2).join("×") : "—"));
        tr.appendChild(el("td", "num", Number(r.mean_iou).toFixed(4)));
        tr.appendChild(el("td", "num", Number(r.mean_iou_if_transposed).toFixed(4)));
        tr.appendChild(el("td", "num", Number(r.mean_intensity_inside_tumor_pct).toFixed(2) + "%"));
        tr.appendChild(el("td", "num", Number(r.mean_tumor_recall_by_cam_pct).toFixed(2) + "%"));
        tbody.appendChild(tr);
      });
      table.appendChild(tbody);
      wrap.appendChild(table);
      perfGradcamAuditContainer.appendChild(wrap);
    }

    if (isValidResultChartUrl(charts.gradcam_overlap)) {
      const fig = el("div", "chart-figure-wide");
      const img = document.createElement("img");
      img.src = charts.gradcam_overlap;
      img.alt = "Grad-CAM overlap by tumor category";
      fig.appendChild(img);
      perfGradcamAuditContainer.appendChild(fig);
    }
  }

  function populateModelInfoDynamic(info) {
    const ds = info.dataset_statistics;
    if (ds) {
      infoDatasetDynamic.textContent =
        ds.dataset_name +
        ": " +
        ds.total_valid_images +
        " verified 2D T1-CE MRI slices across " +
        ds.total_unique_patients +
        " unique patients (Meningioma: " +
        ds.images_per_class.meningioma +
        " slices / " +
        ds.patients_per_class.meningioma +
        " patients; Glioma: " +
        ds.images_per_class.glioma +
        " slices / " +
        ds.patients_per_class.glioma +
        " patients; Pituitary: " +
        ds.images_per_class.pituitary +
        " slices / " +
        ds.patients_per_class.pituitary +
        " patients). Ground-truth tumor masks exist for 100% of slices (mean tumor area: " +
        ds.segmentation_masks.mean_tumor_area_percent +
        "%).";
    } else {
      infoDatasetDynamic.textContent = "Results not available yet.";
    }
  }

  async function loadSystemInfo() {
    try {
      const resp = await fetch("/api/info");
      if (!resp.ok) {
        throw new Error("HTTP " + resp.status);
      }
      cachedInfo = await resp.json();
      const active = cachedInfo.active_models || {};

      if (active.classifier_loaded) {
        sidebarStatusDot.className = "status-dot status-dot-ok";
        sidebarStatusText.textContent = active.unet_loaded
          ? "Models Active · Offline"
          : "Classifier Active · Offline";
        if (headerStatusDot && headerStatusLabel) {
          headerStatusDot.className = "status-dot status-dot-ok";
          headerStatusLabel.textContent = active.unet_loaded
            ? "System Active · Offline"
            : "Classifier Active · Offline";
        }
      } else {
        sidebarStatusDot.className = "status-dot status-dot-err";
        sidebarStatusText.textContent = "No trained classifier loaded";
        if (headerStatusDot && headerStatusLabel) {
          headerStatusDot.className = "status-dot status-dot-err";
          headerStatusLabel.textContent = "Models Not Loaded";
        }
      }

      renderOverviewPage(cachedInfo);
      renderModelComparisonSection(cachedInfo);
      renderConfusionMatricesSection(cachedInfo);
      renderPerClassSection(cachedInfo);
      renderTrainingCurvesSection(cachedInfo);
      renderSegmentationSection(cachedInfo);
      renderConfidenceSection(cachedInfo);
      renderPatientEvalAndGradcamAudit(cachedInfo);
      populateModelInfoDynamic(cachedInfo);

      // Update confidence evidence if a prediction is already shown
      if (lastPrediction) {
        confidenceEvidenceText.textContent = computeConfidenceEvidence(Number(lastPrediction.confidence || 0));
      }
    } catch (_err) {
      sidebarStatusDot.className = "status-dot status-dot-err";
      sidebarStatusText.textContent = "Local server unreachable";
      clearChildren(perfModelComparisonContainer);
      perfModelComparisonContainer.appendChild(createEmptyNotice("Unable to load results from local Flask server."));
      infoDatasetDynamic.textContent = "Unable to load dataset statistics.";
    }
  }

  // ---------------------------------------------------------------------------
  // Event Bindings
  // ---------------------------------------------------------------------------

  selectFileBtn.addEventListener("click", function (e) {
    e.stopPropagation();
    fileInput.click();
  });

  dropZone.addEventListener("click", function () {
    fileInput.click();
  });

  dropZone.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  dropZone.addEventListener("dragover", function (e) {
    e.preventDefault();
    dropZone.classList.add("drag-active");
  });

  dropZone.addEventListener("dragleave", function () {
    dropZone.classList.remove("drag-active");
  });

  dropZone.addEventListener("drop", function (e) {
    e.preventDefault();
    dropZone.classList.remove("drag-active");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", function () {
    if (fileInput.files && fileInput.files.length > 0) {
      handleFileSelection(fileInput.files[0]);
    }
  });

  clearFileBtn.addEventListener("click", clearSelectedFile);
  resetWorkstationBtn.addEventListener("click", resetWorkstation);
  analyzeBtn.addEventListener("click", submitUploadAnalysis);
  downloadReportBtn.addEventListener("click", downloadPdfReport);
  printReportBtn.addEventListener("click", function () {
    window.print();
  });

  modeCompareBtn.addEventListener("click", function () {
    viewerMode = "compare";
    modeCompareBtn.classList.add("active");
    modeSingleBtn.classList.remove("active");
    renderViewer();
  });

  modeSingleBtn.addEventListener("click", function () {
    viewerMode = "single";
    modeSingleBtn.classList.add("active");
    modeCompareBtn.classList.remove("active");
    renderViewer();
  });

  tabOriginal.addEventListener("click", function () {
    activeSingleTab = "original";
    renderViewer();
  });
  tabGradcam.addEventListener("click", function () {
    activeSingleTab = "gradcam";
    renderViewer();
  });
  tabUnet.addEventListener("click", function () {
    activeSingleTab = "unet";
    renderViewer();
  });
  tabGroundTruth.addEventListener("click", function () {
    activeSingleTab = "ground_truth";
    renderViewer();
  });

  opacitySlider.addEventListener("input", updateOpacity);

  cmLevelSliceBtn.addEventListener("click", function () {
    cmDisplayLevel = "slice_level";
    cmLevelSliceBtn.classList.add("active");
    cmLevelPatientBtn.classList.remove("active");
    if (cachedInfo) {
      renderConfusionMatricesSection(cachedInfo);
    }
  });

  cmLevelPatientBtn.addEventListener("click", function () {
    cmDisplayLevel = "patient_level";
    cmLevelPatientBtn.classList.add("active");
    cmLevelSliceBtn.classList.remove("active");
    if (cachedInfo) {
      renderConfusionMatricesSection(cachedInfo);
    }
  });

  // Initialize Workstation
  bindViewportZoomPan();
  applyTransformToAllViewports();
  loadSystemInfo();
  loadCuratedSamples();
})();
