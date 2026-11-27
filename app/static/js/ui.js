/* ==========================================================================
   NeuroScan AI — Safe DOM Component Builders (createElement only, zero frameworks)
   ========================================================================== */

const SVG_NS = "http://www.w3.org/2000/svg";
const XLINK_NS = "http://www.w3.org/1999/xlink";

export const DATA_IMAGE_URL_RE = /^data:image\/(png|jpeg|jpg|webp);base64,[A-Za-z0-9+/=]+$/;
export const SAFE_LOCAL_IMG_RE = /^\/(results\/(charts|visualizations)\/[A-Za-z0-9_.\-/]+\.png|api\/failures\/[A-Za-z0-9_-]+\/figure)$/;

export function isValidImageUrl(url) {
  return typeof url === "string" && (DATA_IMAGE_URL_RE.test(url) || SAFE_LOCAL_IMG_RE.test(url));
}

export function clearChildren(node) {
  while (node && node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

export function el(tag, attrs = null, children = null) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null || val === false) continue;
      if (key === "className") {
        node.className = String(val);
      } else if (key === "text") {
        node.textContent = String(val);
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          node.dataset[dk] = String(dv);
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else if (val === true) {
        node.setAttribute(key, "");
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  if (children !== null && children !== undefined) {
    appendContent(node, children);
  }
  return node;
}

export function appendContent(parent, content) {
  if (content === null || content === undefined || content === false) return;
  if (Array.isArray(content)) {
    for (const item of content) appendContent(parent, item);
  } else if (content instanceof Node) {
    parent.appendChild(content);
  } else {
    parent.appendChild(document.createTextNode(String(content)));
  }
}

export function svgIcon(name, sizeClass = "") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", sizeClass ? `icon ${sizeClass}` : "icon");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const use = document.createElementNS(SVG_NS, "use");
  const href = `/static/icons/sprite.svg#icon-${name}`;
  use.setAttribute("href", href);
  use.setAttributeNS(XLINK_NS, "xlink:href", href);
  svg.appendChild(use);
  return svg;
}

export function createButton({
  label,
  variant = "secondary",
  size = "",
  icon = null,
  onClick = null,
  type = "button",
  disabled = false,
  ariaLabel = null,
  href = null,
  download = null,
}) {
  const classes = ["btn", `btn-${variant}`];
  if (size) classes.push(`btn-${size}`);
  const children = [];
  if (icon) children.push(svgIcon(icon, size === "sm" ? "icon-sm" : ""));
  if (label) children.push(el("span", { text: label }));

  if (href) {
    return el(
      "a",
      {
        className: classes.join(" "),
        href,
        download: download || undefined,
        "aria-label": ariaLabel || undefined,
      },
      children
    );
  }
  return el(
    "button",
    {
      type,
      className: classes.join(" "),
      disabled,
      "aria-label": ariaLabel || undefined,
      onClick,
    },
    children
  );
}

export function createStatusTag(status, customLabel = null) {
  const s = String(status || "neutral").toLowerCase();
  const map = {
    confident: { cls: "is-confident", icon: "check", text: "Confident" },
    unsure: { cls: "is-unsure", icon: "alert", text: "Unsure" },
    rejected: { cls: "is-rejected", icon: "x", text: "Rejected" },
    agree: { cls: "is-confident", icon: "check", text: "Agree" },
    disagree: { cls: "is-rejected", icon: "alert", text: "Disagree" },
    neutral: { cls: "is-neutral", icon: "info", text: "Pending" },
  };
  const cfg = map[s] || map.neutral;
  return el("span", { className: `status-tag ${cfg.cls}` }, [
    svgIcon(cfg.icon, "icon-sm"),
    el("span", { text: customLabel || cfg.text }),
  ]);
}

export function createPageHeader(title, subtitle, actions = []) {
  const left = el("div", null, [
    el("h1", { text: title }),
    subtitle ? el("p", { className: "page-header-subtitle", text: subtitle }) : null,
  ]);
  const right = actions.length ? el("div", { className: "page-header-actions no-print" }, actions) : null;
  return el("header", { className: "page-header" }, [left, right]);
}

export function createSegmentedControl(options, activeValue, onChange, ariaLabel = "Options") {
  const group = el("div", { className: "segmented", role: "group", "aria-label": ariaLabel });
  const btns = [];
  for (const opt of options) {
    const isActive = opt.value === activeValue;
    const btn = el("button", {
      type: "button",
      className: `segmented-btn${isActive ? " is-active" : ""}`,
      "aria-pressed": isActive ? "true" : "false",
      text: opt.label,
      onClick: () => {
        for (const b of btns) {
          const match = b.dataset.val === opt.value;
          b.classList.toggle("is-active", match);
          b.setAttribute("aria-pressed", match ? "true" : "false");
        }
        onChange(opt.value);
      },
      dataset: { val: opt.value },
    });
    btns.push(btn);
    group.appendChild(btn);
  }
  return group;
}

export function createDefinitionList(items) {
  const dl = el("dl", { className: "def-list" });
  for (const [term, val] of items) {
    dl.appendChild(el("dt", { text: term }));
    const dd = el("dd");
    appendContent(dd, val === null || val === undefined ? "—" : val);
    dl.appendChild(dd);
  }
  return dl;
}

export function createDataTable({
  caption = null,
  columns,
  rows,
  sortable = true,
  onRowClick = null,
  selectedKey = null,
  rowKeyFn = null,
}) {
  let sortCol = null;
  let sortAsc = true;
  const wrap = el("div", { className: "table-scroll" });
  const table = el("table", { className: "data-table" });
  if (caption) {
    table.appendChild(el("caption", { text: caption }));
  }

  const thead = el("thead");
  const tbody = el("tbody");
  table.appendChild(thead);
  table.appendChild(tbody);
  wrap.appendChild(table);

  function renderHead() {
    clearChildren(thead);
    const tr = el("tr");
    for (const col of columns) {
      const th = el("th", {
        scope: "col",
        className: col.numeric ? "num" : "",
        "aria-sort": sortCol === col.key ? (sortAsc ? "ascending" : "descending") : "none",
      });
      if (sortable && col.sortable !== false) {
        const indicator = sortCol === col.key ? (sortAsc ? " (asc)" : " (desc)") : "";
        const btn = el("button", {
          type: "button",
          className: "sort-btn",
          text: `${col.label}${indicator}`,
          onClick: () => {
            if (sortCol === col.key) {
              sortAsc = !sortAsc;
            } else {
              sortCol = col.key;
              sortAsc = !col.numeric;
            }
            renderHead();
            renderBody();
          },
        });
        th.appendChild(btn);
      } else {
        th.textContent = col.label;
      }
      tr.appendChild(th);
    }
    thead.appendChild(tr);
  }

  function renderBody() {
    clearChildren(tbody);
    const displayRows = [...rows];
    if (sortCol) {
      const colObj = columns.find((c) => c.key === sortCol);
      displayRows.sort((a, b) => {
        if (a._groupHeader || b._groupHeader) return 0;
        const va = colObj && colObj.sortValue ? colObj.sortValue(a) : a[sortCol];
        const vb = colObj && colObj.sortValue ? colObj.sortValue(b) : b[sortCol];
        if (va === vb) return 0;
        if (va === null || va === undefined) return 1;
        if (vb === null || vb === undefined) return -1;
        if (typeof va === "number" && typeof vb === "number") {
          return sortAsc ? va - vb : vb - va;
        }
        return sortAsc ? String(va).localeCompare(String(vb)) : String(vb).localeCompare(String(va));
      });
    }

    for (const row of displayRows) {
      if (row._groupHeader) {
        const gtr = el("tr", { className: "group-row" }, [
          el("td", { colspan: String(columns.length), text: row._groupHeader }),
        ]);
        tbody.appendChild(gtr);
        continue;
      }
      const isSel = selectedKey !== null && rowKeyFn && rowKeyFn(row) === selectedKey;
      const tr = el("tr", {
        className: [onRowClick ? "is-clickable" : "", isSel ? "is-selected" : ""].filter(Boolean).join(" "),
        tabindex: onRowClick ? "0" : undefined,
      });
      if (onRowClick) {
        tr.addEventListener("click", () => onRowClick(row));
        tr.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onRowClick(row);
          }
        });
      }
      for (const col of columns) {
        const td = el("td", { className: col.numeric ? "num" : "" });
        const content = col.render ? col.render(row) : row[col.key];
        appendContent(td, content === null || content === undefined ? "—" : content);
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  renderHead();
  renderBody();
  return wrap;
}

export function createEmptyState(title, message, command = null) {
  const children = [
    el("div", { className: "state-box-title" }, [svgIcon("info"), el("span", { text: title })]),
    el("p", { text: message }),
  ];
  if (command) {
    children.push(el("p", null, ["Run: ", el("code", { text: command })]));
  }
  return el("div", { className: "state-box", role: "status" }, children);
}

export function createErrorState(title, message, retryFn = null) {
  const children = [
    el("div", { className: "state-box-title" }, [svgIcon("alert"), el("span", { text: title })]),
    el("p", { text: message }),
  ];
  if (retryFn) {
    children.push(createButton({ label: "Retry request", variant: "secondary", size: "sm", onClick: retryFn }));
  }
  return el("div", { className: "state-box is-error", role: "alert" }, children);
}

export function createSkeleton(lines = 4) {
  const stack = el("div", { className: "skeleton-stack", "aria-busy": "true", "aria-label": "Loading content" });
  const classes = ["is-short", "", "is-mid", ""];
  for (let i = 0; i < lines; i++) {
    stack.appendChild(el("div", { className: `skeleton-line ${classes[i % classes.length]}`.trim() }));
  }
  return stack;
}

export function createTooltip(labelText, tipText) {
  return el("span", { className: "tooltip-anchor", tabindex: "0" }, [
    el("span", { text: labelText }),
    el("span", { className: "tooltip-text", role: "tooltip", text: tipText }),
  ]);
}

export function createFigure({ title = null, content, caption = null, actions = [] }) {
  const children = [];
  if (title || actions.length) {
    children.push(
      el("div", { className: "figure-head" }, [
        title ? el("h3", { text: title }) : el("span"),
        actions.length ? el("div", { className: "btn-group no-print" }, actions) : null,
      ])
    );
  }
  children.push(content);
  if (caption) {
    children.push(el("figcaption", { text: caption }));
  }
  return el("figure", { className: "figure-box" }, children);
}

export function showToast(message, isError = false) {
  let region = document.getElementById("toastRegion");
  if (!region) {
    region = el("div", { id: "toastRegion", className: "toast-region", role: "status", "aria-live": "polite" });
    document.body.appendChild(region);
  }
  const dismissBtn = createButton({
    label: "Close",
    variant: "quiet",
    size: "sm",
    onClick: () => toast.remove(),
  });
  dismissBtn.style.color = "var(--color-text-primary)";
  const toast = el("div", { className: `toast${isError ? " is-error" : ""}` }, [
    el("span", { text: message }),
    dismissBtn,
  ]);
  region.appendChild(toast);
  setTimeout(() => {
    if (toast.parentNode) toast.remove();
  }, 4500);
}

export function fmtPct(val, decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const num = Number(val);
  const pct = num <= 1.0001 ? num * 100.0 : num;
  return `${pct.toFixed(decimals)}%`;
}

export function fmtNum(val, decimals = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(decimals);
}

export function fmtCiPct(ciObj, decimals = 1) {
  if (!ciObj || ciObj.lower === null || ciObj.lower === undefined) return "—";
  return `${(ciObj.lower * 100).toFixed(decimals)}% to ${(ciObj.upper * 100).toFixed(decimals)}%`;
}
