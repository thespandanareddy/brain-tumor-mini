/* ==========================================================================
   NeuroScan AI — Hash Router with Landing Mode, Focus & Document Title Updates
   Routes: #/home, #/analysis, #/how-it-works
   ========================================================================== */

export function createRouter({ routes, defaultRoute = "/home", mainEl, navLinks }) {
  let currentCleanup = null;

  function parseRoute() {
    const raw = window.location.hash || "";
    const cleaned = raw.replace(/^#/, "") || defaultRoute;
    const path = cleaned.startsWith("/") ? cleaned : `/${cleaned}`;
    return routes[path] ? path : defaultRoute;
  }

  async function render(shouldFocus = false) {
    const path = parseRoute();
    const route = routes[path];
    if (!route) return;

    if (typeof currentCleanup === "function") {
      try {
        currentCleanup();
      } catch (_e) {
        // Ignore cleanup errors
      }
      currentCleanup = null;
    }

    document.title = `${route.title} — NeuroScan AI`;
    document.body.classList.toggle("is-landing", Boolean(route.landing));

    for (const link of navLinks) {
      const target = link.getAttribute("href") || "";
      const isMatch = target === `#${path}`;
      link.classList.toggle("is-active", isMatch);
      if (isMatch) {
        link.setAttribute("aria-current", "page");
      } else {
        link.removeAttribute("aria-current");
      }
    }

    if (route.landing) {
      mainEl.className = "page-wrap is-landing";
    } else if (route.wide) {
      mainEl.className = "page-wrap is-wide";
    } else {
      mainEl.className = "page-wrap";
    }

    while (mainEl.firstChild) mainEl.removeChild(mainEl.firstChild);

    const cleanup = await route.render(mainEl);
    if (typeof cleanup === "function") {
      currentCleanup = cleanup;
    }

    if (shouldFocus) {
      mainEl.focus({ preventScroll: true });
      window.scrollTo({ top: 0 });
    }
  }

  window.addEventListener("hashchange", () => {
    render(true);
  });

  return {
    start() {
      if (!window.location.hash) {
        window.history.replaceState(null, "", `#${defaultRoute}`);
      }
      render(false);
    },
    navigate(path) {
      window.location.hash = `#${path}`;
    },
  };
}
