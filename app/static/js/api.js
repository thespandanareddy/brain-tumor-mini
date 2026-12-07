/* ==========================================================================
   NeuroScan AI — Stateless Fetch Wrapper with Timeouts & Normalized Responses
   Returns { ok: boolean, status: number, data: any, error: string | null }
   ========================================================================== */

export async function requestJson(url, options = {}, timeoutMs = 20000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    let payload = null;
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      try {
        payload = await resp.json();
      } catch (_e) {
        payload = null;
      }
    }
    if (!resp.ok) {
      const msg =
        (payload && payload.error) ||
        `Request to ${url} failed with HTTP ${resp.status}.`;
      return { ok: false, status: resp.status, data: null, error: msg };
    }
    return { ok: true, status: resp.status, data: payload, error: null };
  } catch (err) {
    if (err && err.name === "AbortError") {
      return {
        ok: false,
        status: 0,
        data: null,
        error: `Request to ${url} timed out after ${Math.round(timeoutMs / 1000)}s.`,
      };
    }
    return {
      ok: false,
      status: 0,
      data: null,
      error: "Cannot reach local server on 127.0.0.1. Ensure python app.py is running.",
    };
  } finally {
    clearTimeout(timer);
  }
}

export const api = {
  health: () => requestJson("/api/health", {}, 5000),
  summary: () => requestJson("/api/summary"),
  cv: () => requestJson("/api/cv"),
  calibration: () => requestJson("/api/calibration"),
  explainability: () => requestJson("/api/explainability"),
  robustness: () => requestJson("/api/robustness"),
  edgeBenchmark: () => requestJson("/api/edge-benchmark"),
  heroSample: (excludeId = "") =>
    requestJson(excludeId ? `/api/hero-sample?exclude=${encodeURIComponent(excludeId)}` : "/api/hero-sample"),
  samples: () => requestJson("/api/samples"),
  patientCases: () => requestJson("/api/patient-cases"),
  analyzeSample: (id, method = null) => {
    const q = method ? `?method=${encodeURIComponent(method)}` : "";
    return requestJson(`/api/samples/${encodeURIComponent(id)}/analyze${q}`, { method: "POST" }, 30000);
  },
  analyzePatientCaseCurated: (id, method = null) => {
    const q = method ? `?method=${encodeURIComponent(method)}` : "";
    return requestJson(`/api/patient-cases/${encodeURIComponent(id)}/analyze${q}`, { method: "POST" }, 90000);
  },
  predictSlice: (file, method = null) => {
    const fd = new FormData();
    fd.append("image", file);
    if (method) fd.append("method", method);
    return requestJson("/predict", { method: "POST", body: fd }, 45000);
  },
  predictPatientCase: (files, method = null) => {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    if (method) fd.append("method", method);
    return requestJson("/api/patient-case", { method: "POST", body: fd }, 120000);
  },
};
