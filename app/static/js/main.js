/* ==========================================================================
   NeuroScan AI — Application Bootstrap (Router & View Wiring)
   All 6 workstation views wired: Overview, Analysis, Performance,
   Reliability, Explainability, and Model Card.
   ========================================================================== */

import { createRouter } from "/static/js/router.js";
import { createStore } from "/static/js/store.js";
import { renderOverview } from "/static/js/views/overview.js";
import { renderAnalysis } from "/static/js/views/analysis.js";
import { renderPerformance } from "/static/js/views/performance.js";
import { renderReliability } from "/static/js/views/reliability.js";
import { renderExplainability } from "/static/js/views/explainability.js";
import { renderModelCard } from "/static/js/views/model_card.js";

export const appStore = createStore({
  activeRoute: "/overview",
});

function initApp() {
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
        render: renderPerformance,
      },
      "/reliability": {
        title: "Reliability",
        wide: false,
        render: renderReliability,
      },
      "/explainability": {
        title: "Explainability",
        wide: false,
        render: renderExplainability,
      },
      "/model-card": {
        title: "Model card",
        wide: false,
        render: renderModelCard,
      },
    },
  });

  router.start();
}

document.addEventListener("DOMContentLoaded", initApp);
