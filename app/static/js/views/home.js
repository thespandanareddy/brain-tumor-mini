/* ==========================================================================
   NeuroScan AI — Full-Screen Black Aesthetic Landing Page (#/home)
   Left: Brand name (upper left), big "Brain Tumor Analysis" headline,
         project overview & feature highlights, Start Analysis CTA (lower left).
   Right: Crisp 512x512 random unseen brain MRI scan + live fancy stat cards
          (Accuracy, Samples, Latency) in Purple, Pink, Orange, and Yellow.
   ========================================================================== */

import { api } from "/static/js/api.js";
import { clearChildren, el, fmtNum, fmtPct, isValidImageUrl, svgIcon } from "/static/js/ui.js";

export async function renderHome(container) {
  const shell = el("div", { className: "landing-shell" });
  const grid = el("div", { className: "landing-grid" });

  // ---- LEFT SIDE: Brand + Giant Headline + Project Explanation + Start CTA ----
  const brandBar = el("div", { className: "landing-brand-bar" }, [
    el("a", { className: "landing-brand-mark", href: "#/home" }, [
      el("span", { className: "landing-brand-icon", "aria-hidden": "true" }, [svgIcon("activity", "icon")]),
      el("span", { text: "NeuroScan AI" }),
    ]),
    el("span", { className: "landing-brand-pill", text: "Offline Medical AI Workstation" }),
  ]);

  const copyBlock = el("div", { className: "landing-copy" }, [
    el("h1", { className: "landing-title", text: "Brain Tumor Analysis" }),
    el("div", {
      className: "landing-title-sub",
      text: "Leakage-free MRI classification, visual explainability & tumor segmentation.",
    }),
    el("p", {
      className: "landing-lead",
      text: "NeuroScan AI analyzes T1-weighted contrast-enhanced brain MRI slices across three tumor classes — Meningioma, Glioma, and Pituitary Tumor — built on the Figshare Jun Cheng 233-patient cohort with strict zero-overlap patient splitting, probability calibration, four explainable AI CAM methods, U-Net tumor boundary segmentation, and non-MRI safety gating.",
    }),
    el("div", { className: "landing-highlights" }, [
      el("div", { className: "landing-highlight-item" }, [
        el("span", { className: "landing-dot is-purple", "aria-hidden": "true" }),
        el("span", { text: "4 Explainability CAMs: HiResCAM, Grad-CAM, Grad-CAM++ & Eigen-CAM" }),
      ]),
      el("div", { className: "landing-highlight-item" }, [
        el("span", { className: "landing-dot is-pink", "aria-hidden": "true" }),
        el("span", { text: "EncoderUNet segmentation with approximate mm² tumor area & diameter" }),
      ]),
      el("div", { className: "landing-highlight-item" }, [
        el("span", { className: "landing-dot is-orange", "aria-hidden": "true" }),
        el("span", { text: "Temperature-calibrated confidence, Unsure abstention & OOD input gate" }),
      ]),
      el("div", { className: "landing-highlight-item" }, [
        el("span", { className: "landing-dot is-yellow", "aria-hidden": "true" }),
        el("span", { text: "100% local offline CPU engine with downloadable 250-DPI A4 PDF reports" }),
      ]),
    ]),
  ]);

  const startBtn = el("a", { className: "btn-hero", href: "#/analysis" }, [
    el("span", { text: "Start Analysis" }),
    svgIcon("arrow-right", "icon"),
  ]);

  const howBtn = el("a", { className: "btn-hero-secondary", href: "#/how-it-works" }, [
    svgIcon("info", "icon-sm"),
    el("span", { text: "How It Works" }),
  ]);

  const ctaArea = el("div", { className: "landing-cta-area" }, [
    el("div", { className: "landing-cta-row" }, [startBtn, howBtn]),
    el("p", {
      className: "landing-footnote",
      text: "Educational research prototype — not a medical device and not for clinical diagnosis. Trained strictly on 3 tumor classes (no healthy brain class).",
    }),
  ]);

  const leftCol = el("section", { className: "landing-left", "aria-label": "Project introduction" }, [
    brandBar,
    copyBlock,
    ctaArea,
  ]);

  // ---- RIGHT SIDE: Random High-Res Brain MRI + Fancy Live Stat Cards ----
  let currentSampleId = "";
  const scanBadgeText = el("span", { className: "hero-mri-badge", text: "Loading sample MRI..." });
  const scanSubText = el("span", { className: "hero-mri-badge-sub", text: "Figshare T1-CE · Unseen Test Cohort" });
  const mriFrame = el("div", { className: "hero-mri-frame" }, [
    el("span", { className: "muted", style: "font-size:13px;", text: "Loading native 512×512 MRI..." }),
  ]);

  const shuffleBtn = el(
    "button",
    {
      type: "button",
      className: "hero-shuffle-btn",
      "aria-label": "Load another random brain MRI sample",
      onClick: () => loadRandomHero(currentSampleId),
    },
    [svgIcon("reset", "icon-sm"), el("span", { text: "Shuffle scan" })]
  );

  const mriCard = el("div", { className: "hero-mri-card" }, [
    el("div", { className: "hero-mri-top" }, [
      el("div", null, [scanBadgeText, el("div", null, [scanSubText])]),
      shuffleBtn,
    ]),
    mriFrame,
  ]);

  // Fancy stat cards populated dynamically from /api/summary and /api/edge-benchmark
  const accVal = el("div", { className: "hero-stat-value", text: "—" });
  const accSub = el("div", { className: "hero-stat-sub", text: "Patient-level unseen test" });

  const sampleVal = el("div", { className: "hero-stat-value", text: "—" });
  const sampleSub = el("div", { className: "hero-stat-sub", text: "Figshare T1-CE MRI slices" });

  const latVal = el("div", { className: "hero-stat-value", text: "—" });
  const latSub = el("div", { className: "hero-stat-sub", text: "CPU inference speed" });

  const statsGrid = el("div", { className: "hero-stats-grid", "aria-label": "Key benchmark metrics" }, [
    el("div", { className: "hero-stat-card is-yellow" }, [
      el("div", { className: "hero-stat-label", text: "Accuracy" }),
      accVal,
      accSub,
    ]),
    el("div", { className: "hero-stat-card is-pink" }, [
      el("div", { className: "hero-stat-label", text: "Samples" }),
      sampleVal,
      sampleSub,
    ]),
    el("div", { className: "hero-stat-card is-orange" }, [
      el("div", { className: "hero-stat-label", text: "Latency" }),
      latVal,
      latSub,
    ]),
  ]);

  const rightCol = el("section", { className: "landing-right", "aria-label": "Sample brain MRI and headline statistics" }, [
    mriCard,
    statsGrid,
  ]);

  grid.appendChild(leftCol);
  grid.appendChild(rightCol);
  shell.appendChild(grid);
  container.appendChild(shell);

  let disposed = false;

  async function loadRandomHero(excludeId = "") {
    shuffleBtn.disabled = true;
    const res = await api.heroSample(excludeId);
    if (disposed) return;
    shuffleBtn.disabled = false;
    if (!res.ok || !res.data || !res.data.sample) {
      scanBadgeText.textContent = "Sample MRI unavailable";
      return;
    }
    const s = res.data.sample;
    currentSampleId = s.sample_id || "";
    scanBadgeText.textContent = `${s.true_label_display || "Brain MRI"} · ${s.display_title || "Sample"}`;
    scanSubText.textContent = `${s.patient_tag || "Unseen Test Patient"} · Native 512×512 T1-CE MRI`;

    clearChildren(mriFrame);
    if (isValidImageUrl(s.hero_image)) {
      mriFrame.appendChild(
        el("img", {
          className: "hero-mri-img",
          src: s.hero_image,
          alt: `${s.display_title || "Sample brain MRI"} from unseen Figshare test cohort`,
        })
      );
    }
  }

  // Fetch random hero MRI, summary stats, and CPU edge latency in parallel
  const [, sumRes, edgeRes] = await Promise.all([
    loadRandomHero(""),
    api.summary(),
    api.edgeBenchmark(),
  ]);
  if (disposed) return;

  if (sumRes.ok && sumRes.data) {
    const d = sumRes.data;
    const activeClf = (d.active_models && d.active_models.classifier) || "custom_cnn";
    const ev = d.evaluation_summary && d.evaluation_summary.patient_wise && d.evaluation_summary.patient_wise[activeClf];
    if (ev && ev.patient_level && ev.slice_level) {
      accVal.textContent = fmtPct(ev.patient_level.accuracy);
      accSub.textContent = `Patient acc (${fmtPct(ev.slice_level.accuracy)} slice)`;
    }
    const ds = d.dataset_statistics;
    if (ds) {
      const totalSlices = Number(ds.total_valid_images || 0);
      sampleVal.textContent = totalSlices ? totalSlices.toLocaleString("en-US") : "—";
      sampleSub.textContent = `${ds.total_unique_patients || 233} patients · 3 tumor types`;
    }
  }

  if (edgeRes.ok && edgeRes.data && edgeRes.data.edge_benchmark) {
    const eb = edgeRes.data.edge_benchmark;
    const m = eb.models && eb.models.custom_cnn;
    const onnx4 = m && m.onnxruntime && m.onnxruntime.latencies && m.onnxruntime.latencies["4_threads"];
    const pt4 = m && m.pytorch_fp32 && m.pytorch_fp32.latencies && m.pytorch_fp32.latencies["4_threads"];
    if (onnx4 && onnx4.median_ms !== undefined) {
      latVal.textContent = `${fmtNum(onnx4.median_ms, 2)} ms`;
      latSub.textContent = pt4 ? `ONNX CPU (${fmtNum(pt4.median_ms, 2)} ms PyTorch)` : "ONNX Runtime (4 threads)";
    } else if (pt4 && pt4.median_ms !== undefined) {
      latVal.textContent = `${fmtNum(pt4.median_ms, 2)} ms`;
      latSub.textContent = "PyTorch FP32 CPU";
    }
  }

  return () => {
    disposed = true;
  };
}
