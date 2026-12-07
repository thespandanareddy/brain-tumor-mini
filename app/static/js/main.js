/* ==========================================================================
   NeuroScan AI — Application Bootstrap (Router & View Wiring)
   3 Focused Dark-Theme Views: Home Landing, MRI Analysis, and How It Works.
   ========================================================================== */

import { createRouter } from "/static/js/router.js";
import { createStore } from "/static/js/store.js";
import { renderHome } from "/static/js/views/home.js";
import { renderAnalysis } from "/static/js/views/analysis.js";
import { renderHowItWorks } from "/static/js/views/how_it_works.js";

export const appStore = createStore({
  activeRoute: "/home",
});

function initApp() {
  const mainEl = document.getElementById("app-main");
  const navLinks = Array.from(document.querySelectorAll(".topbar-nav .nav-tab"));

  const router = createRouter({
    defaultRoute: "/home",
    mainEl,
    navLinks,
    routes: {
      "/home": {
        title: "Brain Tumor Analysis",
        landing: true,
        wide: false,
        render: renderHome,
      },
      "/analysis": {
        title: "MRI Analysis",
        landing: false,
        wide: true,
        render: renderAnalysis,
      },
      "/how-it-works": {
        title: "How It Works",
        landing: false,
        wide: false,
        render: renderHowItWorks,
      },
    },
  });

  router.start();
}

document.addEventListener("DOMContentLoaded", initApp);
