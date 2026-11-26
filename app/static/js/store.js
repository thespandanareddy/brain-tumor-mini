/* ==========================================================================
   NeuroScan AI — Minimal In-Memory Reactive Store
   ========================================================================== */

export function createStore(initialState = {}) {
  let state = { ...initialState };
  const listeners = new Set();

  return {
    getState() {
      return state;
    },
    setState(patch) {
      const next = typeof patch === "function" ? patch(state) : patch;
      state = { ...state, ...next };
      for (const fn of listeners) {
        try {
          fn(state);
        } catch (_err) {
          // Keep store subscriptions isolated
        }
      }
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}
