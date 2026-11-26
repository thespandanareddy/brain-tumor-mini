/* ==========================================================================
   NeuroScan AI — Application Bootstrap (Top Bar Health, Disclaimer, Router)
   ========================================================================== */

import { api } from "/static/js/api.js";
import { createRouter } from "/static/js/router.js";
import { createStore } from "/static/js/store.js";
import { createEmptyState, createPageHeader } from "/static/js/ui.js";
import { renderOverview } from "/static/js/views/overview.js";
import { renderAnalysis } from "/static/js/views/analysis.js";

export const appStore = createStore({
  health: null,
  activeRoute: "/overview",
});

function placeholderView(title, subtitle) {
  return async (container) => {
    container.appendChild(createPageHeader(title, subtitle));
    container.appendChild(
      createEmptyState(
        `${title} module pending`,
        "This view is wired in the application shell and will populate in the next phase."
      )
    );
  };
}

function setupDisclaimerPopover() {
  const toggleBtn = document.getElementById("disclaimerToggle");
  const popover = document.getElementById("disclaimerPopover");
  if (!toggleBtn || !popover) return;

  function setOpen(open) {
    popover.classList.toggle("hidden", !open);
    toggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  toggleBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const currentlyOpen = !popover.classList.contains("hidden");
    setOpen(!currentlyOpen);
  });

  document.addEventListener("click", (e) => {
    if (popover.classList.contains("hidden")) return;
    if (!popover.contains(e.target) && !toggleBtn.contains(e.target)) {
      setOpen(false);
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !popover.classList.contains("hidden")) {
      setOpen(false);
      toggleBtn.focus();
    }
  });
}

function setupHealthPing() {
  const badge = document.getElementById("healthBadge");
  const textEl = document.getElementById("healthText");
  if (!badge || !textEl) return;

  async function checkHealth() {
    const res = await api.health();
    if (!res.ok || !res.data) {
      badge.className = "health-indicator is-bad";
      textEl.textContent = "Server offline";
      appStore.set({ health: null });
      return;
    }
    const h = res.data;
    appStore.set({ health: h });
    if (h.classifier_loaded) {
      badge.className = "health-indicator is-ok";
      textEl.textContent = "Offline CPU ready";
    } else {
      badge.className = "health-indicator is-bad";
      textEl.textContent = "Classifier not loaded";
    }
  }

  checkHealth();
  window.setInterval(checkHealth, 30000);
}

function initApp() {
  setupDisclaimerPopover();
  setupHealthPing();

  const mainEl = document.getElementById("app-main");
  const navLinks = Array.from(document.querySelectorAll(".topbar-nav .nav-tab"));

  const router = createRouter({
    defaultRoute: "/overview",
    mainEl,
    navLinks,
    routes: {
      "/overview": {
        title: "Overview",
        wide: false,
        render: renderOverview,
      },
      "/analysis": {
        title: "MRI Analysis",
        wide: true,
        render: renderAnalysis,
      },
      "/performance": {
        title: "Performance",
        wide: false,
        render: placeholderView("Performance", "Holdout CIs, 5-fold cross-validation, leakage, and McNemar audit."),
      },
      "/reliability": {
        title: "Reliability",
        wide: false,
        render: placeholderView("Reliability", "Calibration, selective prediction, robustness, and OOD gate."),
      },
      "/explainability": {
        title: "Explainability",
        wide: false,
        render: placeholderView("Explainability", "CAM methods, faithfulness curves, and U-Net spatial agreement."),
      },
      "/failures": {
        title: "Failures",
        wide: false,
        render: placeholderView("Failures", "Complete unseen test misclassification audit."),
      },
      "/model-card": {
        title: "Model card",
        wide: false,
        render: placeholderView("Model card", "Structured technical documentation and edge benchmarks."),
      },
    },
  });

  router.start();
}

document.addEventListener("DOMContentLoaded", initApp);
