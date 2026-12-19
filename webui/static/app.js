/* MitoSuite front end. The server runs the module and streams page operations (webui/runtime.py);
   this file draws them with PhyloStudio components and sends back what the user changes. */
"use strict";

const $ = (id) => document.getElementById(id);
const S = { sid: null, mid: null, page: null, catalog: null, maxUpload: 0, running: 0, run: 0, scope: null, options: false };
const nodes = new Map();          // path -> {path, type, props, el, body, run}
const uiState = new Map();        // open tab / open expander by page + label
const formValues = new Map();     // form -> {widget: value} until its submit button

function h(tag, attrs = {}, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "html") el.innerHTML = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat(Infinity)) if (c !== null && c !== undefined && c !== false) el.append(c);
  return el;
}

/* HTML written by a module with unsafe_allow_html: no scripts, frames or event handlers. */
function sanitize(html) {
  const t = document.createElement("template");
  t.innerHTML = html;
  t.content.querySelectorAll("script,iframe,object,embed,link,meta,base,form,frame,frameset").forEach((e) => e.remove());
  t.content.querySelectorAll("*").forEach((e) => {
    for (const a of [...e.attributes]) {
      const n = a.name.toLowerCase();
      const url = ["href", "src", "xlink:href", "action", "formaction"].includes(n);
      if (n.startsWith("on") || n === "srcdoc" ||
          (url && /^\s*(javascript|vbscript|data:text\/html)/i.test(a.value.replace(/[\u0000-\u0020]/g, "")))) e.removeAttribute(a.name);
    }
  });
  return t.innerHTML;
}

function toast(text, kind = "") {
  const el = h("div", { class: "toast " + (kind && "toast-" + kind) }, text);
  $("toasts").append(el);
  setTimeout(() => el.remove(), 5000);
}

function help(text) {
  return text ? h("span", { class: "help", tabindex: 0, "data-tip": text, "aria-label": text }, "?") : null;
}
let tipEl = null;
function showTip(e) {
  const t = e.target.closest && e.target.closest("[data-tip]");
  hideTip();
  if (!t) return;
  tipEl = h("div", { class: "node-tooltip tip" }, t.dataset.tip);
  document.body.append(tipEl);
  const r = t.getBoundingClientRect(), b = tipEl.getBoundingClientRect();
  tipEl.style.left = Math.max(6, Math.min(r.left, innerWidth - b.width - 6)) + "px";
  tipEl.style.top = (r.bottom + b.height + 8 > innerHeight ? r.top - b.height - 5 : r.bottom + 5) + "px";
}
function hideTip() { if (tipEl) { tipEl.remove(); tipEl = null; } }
for (const ev of ["mouseover", "focusin"]) document.addEventListener(ev, showTip);
for (const ev of ["mousedown", "focusout", "scroll"]) document.addEventListener(ev, hideTip, true);

/* ------------------------------------------------------------------ talking to the server */
let posts = Promise.resolve(), reads = Promise.resolve(), failures = 0, dead = false;

function post(url, body) {
  return fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sid: S.sid, ...body }) });
}

/* Events go out at once (a new one replaces the run in progress); answers are read in order. */
function fire(event) {
  if (dead) return;
  const auto = !!(event.timer || event.fragment);
  S.running++;
  if (!auto) showRunning();
  const res = (posts = posts.catch(() => {}).then(() => post("api/run", event)));
  reads = reads.then(() => read(res, auto)).finally(() => { S.running--; showRunning(); });
}

async function read(pending, auto) {
  let ended = false;
  try {
    const res = await pending;
    if (res.status === 410) return expired();
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "HTTP " + res.status);
    S.run++;
    const dim = auto ? 0 : setTimeout(markStale, 700);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    try {
      for (;;) {
        const { value, done } = await reader.read();
        buf += dec.decode(value || new Uint8Array(), { stream: !done });
        const lines = buf.split("\n");
        buf = lines.pop();
        for (const l of lines) if (l) for (const op of JSON.parse(l)) { if (op[0] === "end") ended = true; apply(op); }
        if (done) break;
      }
    } finally {
      clearTimeout(dim);
      document.querySelectorAll(".stale").forEach((e) => e.classList.remove("stale"));
    }
    if (!ended) throw new Error("connection closed");
    failures = 0;
  } catch (err) {
    console.warn(err);
    if (++failures > 5) return expired("The server is not answering.");
    toast("Connection problem: trying again…", "error");
    setTimeout(() => fire({ fresh: true }), 1500 * failures);
  }
}

function expired(text = "This session has expired on the server.") {
  if (dead) return;
  dead = true;
  document.body.append(h("div", { class: "overlay" }, h("div", { class: "st-card" },
    h("p", {}, h("strong", {}, text)), h("p", { class: "st-muted" }, "Background jobs keep running; their results stay available by job ID."),
    h("button", { class: "st-btn st-btn-primary", onclick: () => location.reload() }, "Start a new session"))));
}

function showRunning() {
  const on = S.running > 0, slot = $("runSlot");
  if (on && !slot.firstChild) {
    slot.append(h("span", { class: "run-state", "data-testid": "stStatusWidget" }, h("i", { class: "spin" }), "Running",
      h("button", { class: "tool-btn", title: "Stop this run", onclick: () => post("api/stop", {}) }, "Stop")));
  } else if (!on) slot.replaceChildren();
}

function markStale() {
  for (const n of nodes.values()) {
    if (n.run !== S.run && !n.body && n.path.startsWith((S.scope || "main") + "/")) n.el.classList.add("stale");
  }
}

/* ------------------------------------------------------------------ page operations */
function apply(op) {
  const [kind, a, b, c] = op;
  if (kind === "e") draw(a, b, c);
  else if (kind === "s") { const n = nodes.get(a); if (n) { n.run = S.run; n.el.classList.remove("stale"); } }
  else if (kind === "d") a.forEach(remove);
  else if (kind === "run") S.scope = a;
  else if (kind === "shell") shell(a);
  else if (kind === "toast") toast(a);
  else if (kind === "reset") for (const p of [...nodes.keys()]) if (p.split("/").length === 2) remove(p);
  if (kind === "q") {
    const q = new URLSearchParams(a).toString();
    history.replaceState(null, "", location.pathname + (q ? "?" + q : ""));
  }
  if (kind === "end") {
    const opts = [...nodes.keys()].some((p) => p.startsWith("side/"));
    $("sideTab").hidden = !opts;
    if (opts && !S.options) panel("side");
    if (!opts && $("panel-side").classList.contains("active")) panel("modules");
    S.options = opts;
  }
}

function parentOf(path) {
  const p = path.slice(0, path.lastIndexOf("/"));
  return nodes.has(p) ? nodes.get(p).body : $("root-" + p);
}

function draw(path, type, props) {
  let n = nodes.get(path);
  const spec = T[type];
  if (!spec) { console.error("unknown element", type); return; }
  if (n && n.type === type) {
    const old = n.props;
    n.props = props;
    n.run = S.run;
    n.el.classList.remove("stale");
    if (spec.update && spec.update(n, old) !== false) return;
  } else if (n) { remove(path); n = null; }
  const active = document.activeElement, wid = props.wid;
  const focused = n && active && n.el.contains(active);
  const fresh = n || { path, type, props };
  fresh.run = S.run;
  const before = n && n.el;
  const el = spec.make(fresh);
  el.dataset.i = path.slice(path.lastIndexOf("/") + 1);
  if (wid) el.dataset.wid = wid;
  fresh.el = el;
  nodes.set(path, fresh);
  if (before) { if (n.cleanup) { n.cleanup(); n.cleanup = null; } before.replaceWith(el); }
  else {
    const box = parentOf(path);
    if (!box) { nodes.delete(path); return; }
    const i = +el.dataset.i;
    let next = null;
    for (const k of box.children) if (+k.dataset.i > i) { next = k; break; }
    box.insertBefore(el, next);
  }
  if (spec.mounted) spec.mounted(fresh);
  if (focused) { const f = el.querySelector("input,textarea,select,button"); if (f) f.focus({ preventScroll: true }); }
}

function remove(path) {
  for (const [p, n] of [...nodes]) {
    if (p !== path && !p.startsWith(path + "/")) continue;
    if (n.cleanup) n.cleanup();
    nodes.delete(p);
    if (p === path) n.el.remove();
  }
}

/* ------------------------------------------------------------------ sending widget values */
function change(n, value) {
  n.props.value = value;
  if (n.props.form) {
    if (!formValues.has(n.props.form)) formValues.set(n.props.form, {});
    formValues.get(n.props.form)[n.props.wid] = value;
  } else fire({ values: { [n.props.wid]: value } });
}
function click(n) {
  const values = n.props.submit ? formValues.get(n.props.form) || {} : {};
  if (n.props.submit) formValues.delete(n.props.form);
  fire({ trigger: n.props.wid, values });
}
function later(n, ms, fn) { clearTimeout(n.timer); n.timer = setTimeout(fn, ms); }

const sameBut = (a, b, keys) => {
  const f = (o) => JSON.stringify(o, (k, v) => (keys.includes(k) ? undefined : v));
  return f(a) === f(b);
};

/* A labelled widget: make the control with `build`, set its value with `set`; rebuilt only when needed. */
function widget(build, set, testid) {
  return {
    make(n) {
      const p = n.props, ctl = build(n);
      const el = h("div", { class: "w", "data-testid": testid, "data-off": p.disabled }, p.label && p.labels !== "collapsed" && !n.inline
        ? h("div", { class: "st-label", style: p.labels === "hidden" ? "visibility:hidden" : null }, h("span", { class: "lbl", html: p.label }), help(p.help)) : null, ctl);
      const inputs = el.querySelectorAll("input,select,textarea,button");
      inputs.forEach((i) => {
        if (p.disabled) i.disabled = true;
        if (!i.getAttribute("aria-label") && i.type !== "radio" && i.type !== "checkbox") i.setAttribute("aria-label", strip(p.label));
      });
      set(n, p.value);
      return el;
    },
    update(n, old) {
      if (!sameBut(n.props, old, ["value"])) return false;
      if (JSON.stringify(n.props.value) !== JSON.stringify(old.value)) set(n, n.props.value);
    },
  };
}
const strip = (html) => { const t = document.createElement("template"); t.innerHTML = html || ""; return t.content.textContent; };

/* ------------------------------------------------------------------ list popover (select, multiselect) */
let pop = null;
function closePop() { if (pop) { const p = pop; pop = null; p.el.remove(); p.done(); p.anchor.focus({ preventScroll: true }); } }
document.addEventListener("mousedown", (e) => { if (pop && !pop.el.contains(e.target) && !pop.anchor.contains(e.target)) closePop(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closePop(); document.querySelectorAll(".grid.full,.fig.full").forEach((x) => x.classList.remove("full")); } });
$("scroll").addEventListener("scroll", () => closePop());

function openList(n, anchor, multi, chosen, onPick, done) {
  if (pop) { const same = pop.anchor === anchor; closePop(); if (same) return; }
  const opts = n.props.options, list = h("div", { class: "list", role: "listbox" });
  const q = h("input", { class: "st-input", type: "search", placeholder: "Filter…", "aria-label": "Filter options" });
  let cur = 0, shown = [];
  const render = () => {
    const t = q.value.trim().toLowerCase();
    shown = opts.map((o, i) => i).filter((i) => !t || opts[i].toLowerCase().includes(t));
    const part = shown.slice(0, 300);
    cur = Math.min(cur, Math.max(0, part.length - 1));
    list.replaceChildren(...part.map((i, k) => h("div", { class: "opt" + (chosen().includes(i) ? " sel" : "") + (k === cur ? " cur" : ""), role: "option",
      "aria-selected": String(chosen().includes(i)), onclick: () => pick(i) }, multi ? h("input", { type: "checkbox", checked: chosen().includes(i), tabindex: -1 }) : null, h("span", {}, opts[i]))));
    if (shown.length > part.length) list.append(h("div", { class: "st-muted" }, `${shown.length - part.length} more: type to filter`));
    if (!shown.length) list.append(h("div", { class: "st-muted" }, "No options"));
  };
  const pick = (i) => { onPick([i]); if (multi) { const y = list.scrollTop; render(); list.scrollTop = y; } else closePop(); };
  q.addEventListener("input", () => { cur = 0; render(); });
  q.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") { cur = Math.max(0, cur + (e.key === "ArrowDown" ? 1 : -1)); render(); const c = list.querySelector(".cur"); if (c) c.scrollIntoView({ block: "nearest" }); e.preventDefault(); }
    if (e.key === "Enter" && shown[cur] !== undefined) { pick(shown[cur]); e.preventDefault(); }
    if (e.key === "Tab") closePop();
  });
  const el = h("div", { class: "pop" }, q, multi ? h("div", { class: "row" },
    h("button", { class: "st-btn st-btn-secondary st-btn-xs", onclick: () => { onPick(shown.filter((i) => !chosen().includes(i))); render(); } }, "Select all"),
    h("button", { class: "st-btn st-btn-ghost st-btn-xs", onclick: () => { onPick(shown.filter((i) => chosen().includes(i))); render(); } }, "Clear")) : null, list);
  if (!multi && chosen().length) cur = chosen()[0];
  document.body.append(el);
  pop = { el, anchor, done };
  render();
  const r = anchor.getBoundingClientRect(), w = Math.max(r.width, 230);
  el.style.width = w + "px";
  el.style.left = Math.max(6, Math.min(r.left, innerWidth - w - 6)) + "px";
  const ph = el.offsetHeight;
  el.style.top = (r.bottom + ph + 6 > innerHeight && r.top > ph ? r.top - ph - 3 : r.bottom + 3) + "px";
  q.focus({ preventScroll: true });
  const c = list.querySelector(".cur"); if (c && !multi) c.scrollIntoView({ block: "nearest" });
}

/* ------------------------------------------------------------------ tables */
const ROW = 27;
function fmtNum(v) {
  if (Number.isInteger(v)) return String(v);
  const a = Math.abs(v);
  if (a && (a < 1e-4 || a >= 1e15)) return v.toExponential(3);
  return String(+v.toFixed(4));
}

function grid(d, opts = {}) {
  const cols = d.cols, text = d.text || {}, style = d.style || {}, edits = opts.edits || {};
  const val = (r, c) => (edits[r] && c in edits[r] ? edits[r][c] : d.rows[r][c]);
  const show = (r, c) => {
    if (`${r},${c}` in text) return text[`${r},${c}`];
    const v = val(r, c);
    return v === null ? "None" : typeof v === "number" ? fmtNum(v) : String(v);
  };
  let order = d.rows.map((_, i) => i), sort = null, filter = "";
  const widths = cols.map((c, j) => {
    const preset = { small: 85, medium: 210, large: 420 }[c.width] || (typeof c.width === "number" ? c.width : 0);
    if (preset) return preset;
    let m = (c.label || c.name).length + 2;
    for (let i = 0; i < Math.min(d.rows.length, 150); i++) m = Math.max(m, show(i, j).length);
    return Math.max(52, Math.min(330, Math.round(m * 7.1 + 18)));
  });
  const tbody = h("tbody"), head = h("tr");
  const table = h("table", { style: `width:${widths.reduce((a, b) => a + b, 0)}px` }, h("colgroup", {}, widths.map((w) => h("col", { style: `width:${w}px` }))), h("thead", {}, head), tbody);
  const view = h("div", { class: "grid-view", tabindex: 0, style: opts.height ? `max-height:${opts.height}px` : null }, table);
  const count = h("span", { class: "n" });

  const heads = () => head.replaceChildren(...cols.map((c, j) => h("th", { class: c.kind === "num" ? "num" : "", title: c.help || c.label || c.name, onclick: () => {
    sort = sort && sort.c === j ? (sort.d === 1 ? { c: j, d: -1 } : null) : { c: j, d: 1 };
    arrange();
  } }, (c.label || c.name) + (sort && sort.c === j ? (sort.d === 1 ? " ↑" : " ↓") : ""))));

  const arrange = () => {
    order = d.rows.map((_, i) => i);
    if (filter) order = order.filter((r) => cols.some((_, c) => show(r, c).toLowerCase().includes(filter)));
    if (sort) {
      const { c, d: dir } = sort;
      order.sort((a, b) => {
        const x = val(a, c), y = val(b, c);
        if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1;
        return dir * (typeof x === "number" && typeof y === "number" ? x - y : String(x).localeCompare(String(y), undefined, { numeric: true }));
      });
    }
    count.textContent = (order.length === d.rows.length ? "" : `${order.length} of `) + `${d.rows.length} row${d.rows.length === 1 ? "" : "s"}`;
    heads();
    from = -1;
    paint();
  };

  const cell = (r, c) => {
    const col = cols[c], v = val(r, c);
    const td = h("td", { class: [col.index ? "idx" : "", col.kind === "num" ? "num" : "", v === null && !(`${r},${c}` in text) ? "none" : "", col.edit ? "edit" : "", edits[r] && c in edits[r] ? "edited" : ""].join(" "), style: style[`${r},${c}`] });
    if (col.kind === "bool" && typeof v === "boolean") {
      td.append(h("input", { type: "checkbox", checked: v, disabled: !col.edit, "aria-label": col.name, onchange: (e) => opts.onEdit(r, c, e.target.checked) }));
    } else if (col.type === "link" && /^https?:\/\//.test(v || "")) {
      td.append(h("a", { href: v, target: "_blank", rel: "noopener noreferrer" }, typeof col.display_text === "string" ? col.display_text : v));
    } else {
      td.textContent = v === null && col.edit ? "" : show(r, c);
      td.title = v === null ? "" : String(v);
      if (col.edit) td.addEventListener("click", () => edit(td, r, c));
    }
    return td;
  };
  const edit = (td, r, c) => {
    if (td.querySelector("input,select")) return;
    const col = cols[c], v = val(r, c);
    const inp = col.options ? h("select", {}, h("option", { value: "" }, ""), col.options.map((o) => h("option", { value: o, selected: o === v }, o)))
      : h("input", { type: col.kind === "num" ? "number" : "text", step: "any", value: v === null ? "" : v });
    let over = false;
    const end = (save) => {
      if (over) return;
      over = true;
      const raw = inp.value, nv = raw === "" ? (col.kind === "num" || col.options ? null : "") : col.kind === "num" ? +raw : raw;
      if (save && nv !== v && !(nv === "" && v === null)) opts.onEdit(r, c, nv);
      else td.replaceWith(cell(r, c));
    };
    inp.addEventListener("blur", () => end(true));
    if (col.options) inp.addEventListener("change", () => end(true));
    inp.addEventListener("keydown", (e) => { if (e.key === "Enter") end(true); if (e.key === "Escape") { end(false); e.stopPropagation(); } });
    td.replaceChildren(inp);
    inp.focus();
    if (inp.select) inp.select();
  };

  let from = -1;
  const paint = () => {                           // only the rows in view are in the document
    const n = order.length, big = n > 120, size = Math.ceil((view.clientHeight || 420) / ROW) + 24;
    const a = big ? Math.max(0, Math.min(n - size, Math.floor(view.scrollTop / ROW) - 12)) : 0, b = big ? Math.min(n, a + size) : n;
    if (a === from && tbody.children.length) return;
    from = a;
    const pad = (k) => h("tr", { style: `height:${k * ROW}px` });
    tbody.replaceChildren(...(a ? [pad(a)] : []), ...order.slice(a, b).map((r) => h("tr", {}, cols.map((_, c) => cell(r, c)))), ...(b < n ? [pad(n - b)] : []));
  };
  view.addEventListener("scroll", () => order.length > 120 && requestAnimationFrame(paint));

  const csv = () => {
    const q = (x) => { x = x === null ? "" : String(x); return /[",\n\r]/.test(x) ? `"${x.replace(/"/g, '""')}"` : x; };
    const out = [cols.map((c) => q(c.name)).join(","), ...order.map((r) => cols.map((_, c) => q(val(r, c))).join(","))].join("\n");
    save(new Blob(["\ufeff" + out], { type: "text/csv" }), "table.csv");
  };
  const box = h("div", { class: "grid" }, h("div", { class: "grid-bar" }, count,
    d.rows.length > 8 ? h("input", { class: "st-input", type: "search", placeholder: "Filter rows…", "aria-label": "Filter rows", oninput: (e) => { filter = e.target.value.trim().toLowerCase(); view.scrollTop = 0; arrange(); } }) : null,
    h("button", { class: "tool-btn", title: "Save this table as CSV", onclick: csv }, "⬇ CSV"),
    h("button", { class: "tool-btn", title: "Full screen", "aria-label": "Full screen", onclick: () => { box.classList.toggle("full"); from = -1; paint(); } }, "⛶")), view);
  arrange();
  box.view = view;
  return box;
}

function save(blob, name) {
  const url = URL.createObjectURL(blob), a = h("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

let plotly = null;
const loadPlotly = () => (plotly = plotly || new Promise((ok, bad) => document.head.append(h("script", { src: "static/plotly.min.js", onload: () => ok(window.Plotly), onerror: bad }))));

/* ------------------------------------------------------------------ elements */
const simple = (make) => ({ make });
const btnClass = (p, extra = "") => `st-btn st-btn-${p.kind === "primary" ? "primary" : p.kind === "tertiary" ? "ghost" : "secondary"} ${p.fill ? "st-btn-full" : ""} ${extra}`;
const stack = (cls, n, attrs = {}) => (n.body = h("div", { class: "stack " + cls, ...attrs }));
const keyOf = (n) => `${S.page}|${n.type}|${JSON.stringify(n.props.labels || n.props.label)}`;

const T = {
  md: simple((n) => {
    const p = n.props, html = p.raw ? sanitize(p.html) : p.html;
    return html.trim() || p.help ? h("div", { class: "md", "data-testid": "stMarkdown" }, h("div", { class: "md", style: p.help ? "display:inline-block" : null, html }), help(p.help)) : h("div", { class: "gap" });
  }),
  caption: simple((n) => h("div", { class: "cap" }, h("div", { html: n.props.raw ? sanitize(n.props.html) : n.props.html }), help(n.props.help))),
  heading: simple((n) => h("h" + (n.props.level + 1), { class: "h" + n.props.level, "data-testid": "stHeading" }, h("span", { html: n.props.html }), help(n.props.help))),
  text: simple((n) => h("div", { style: "white-space:pre-wrap" }, n.props.text)),
  divider: simple(() => h("hr", { class: "st-divider" })),
  empty: simple(() => h("div", { hidden: true })),
  code: simple((n) => h("div", { class: "codebox" }, h("pre", { tabindex: 0 }, n.props.text), h("button", { class: "st-btn st-btn-secondary st-btn-xs copy", onclick: (e) => {
    navigator.clipboard.writeText(n.props.text).then(() => { e.target.textContent = "Copied"; setTimeout(() => (e.target.textContent = "Copy"), 1500); }, () => toast("Could not copy", "error"));
  } }, "Copy"))),
  alert: simple((n) => h("div", { class: "st-info-box " + n.props.level, role: n.props.level === "error" ? "alert" : null,
    "data-testid": "stAlertContent" + n.props.level[0].toUpperCase() + n.props.level.slice(1), html: n.props.html })),
  exception: simple((n) => h("div", { class: "st-info-box error", role: "alert", "data-testid": "stException" }, h("strong", {}, n.props.title), h("pre", {}, n.props.trace))),
  spinner: simple((n) => h("div", { class: "spinner" }, h("i", { class: "spin" }), h("span", { html: n.props.text }))),
  progress: {
    make: (n) => h("div", { role: "progressbar", "aria-valuenow": Math.round(n.props.value * 100) }, n.props.text ? h("div", { class: "prog-text", html: n.props.text }) : null, h("div", { class: "bar" }, h("i", { style: `width:${n.props.value * 100}%` }))),
    update(n, old) {
      if (!n.props.text !== !old.text) return false;
      if (n.props.text) n.el.firstChild.innerHTML = n.props.text;
      n.el.querySelector("i").style.width = n.props.value * 100 + "%";
      n.el.setAttribute("aria-valuenow", Math.round(n.props.value * 100));
    },
  },
  metric: simple((n) => h("div", { class: "metric" }, h("div", { class: "k", "data-testid": "stMetricLabel" }, h("span", { html: n.props.label }), help(n.props.help)), h("div", { class: "v" }, n.props.value), n.props.delta ? h("span", { class: "badge badge-blue" }, n.props.delta) : null)),
  image: simple((n) => h("div", { class: "fig" + (n.props.fill ? " fill" : "") }, n.props.items.map((i) => [
    h("img", { class: "zoom", src: i.src, alt: strip(i.caption) || "Figure", style: n.props.width ? `width:${n.props.width}px` : null, onclick: (e) => e.target.parentNode.classList.toggle("full") }),
    i.caption ? h("div", { class: "cap", html: i.caption }) : null]))),
  iframe: simple((n) => h("iframe", { class: "frame", src: n.props.src, height: n.props.height, scrolling: n.props.scroll ? "auto" : "no", title: "Figure or report",
    sandbox: "allow-scripts allow-downloads allow-popups allow-popups-to-escape-sandbox allow-modals allow-forms" })),
  table: simple((n) => { const d = n.props.data; return h("table", { class: "tbl" }, h("thead", {}, h("tr", {}, d.cols.map((c) => h("th", {}, c.name)))), h("tbody", {}, d.rows.map((r) => h("tr", {}, r.map((v) => h("td", {}, v === null ? "" : typeof v === "number" ? fmtNum(v) : String(v))))))); }),
  dataframe: simple((n) => {
    const el = h("div", { "data-testid": "stDataFrame" }), p = n.props;
    if (p.data) el.append(grid(p.data, p));
    else {
      el.append(h("div", { class: "spinner" }, h("i", { class: "spin" }), `Loading ${p.n} rows…`));
      getJSON(p.src).then((d) => el.replaceChildren(grid(d, p)), () => el.replaceChildren(h("div", { class: "st-info-box error" }, "Could not load this table.")));
    }
    return el;
  }),
  plotly: {
    make(n) {
      const p = n.props, plot = h("div", { style: `min-height:${p.height}px` }), el = h("div", { class: "stPlotlyChart", style: "overflow-x:auto" }, plot);
      let drawn = false, last = 0, gone = false;
      const go = async () => {
        if (drawn || !el.clientWidth) return;
        drawn = true;
        try {
          const [P, fig] = await Promise.all([loadPlotly(), getJSON(p.src)]);
          if (gone) return;
          if (p.fill) { delete fig.layout.width; fig.layout.autosize = true; }
          last = el.clientWidth;
          await P.newPlot(plot, fig.data, fig.layout, { responsive: false, displaylogo: false, ...p.config });
          if (fig.frames) P.addFrames(plot, fig.frames);
        } catch (e) { console.error(e); plot.replaceChildren(h("div", { class: "st-info-box error" }, "Could not draw this chart.")); }
      };
      const ro = new ResizeObserver(() => {
        go();
        if (plot.data && p.fill && el.clientWidth && el.clientWidth !== last) { last = el.clientWidth; window.Plotly.Plots.resize(plot); }
      });
      ro.observe(el);
      n.cleanup = () => { gone = true; ro.disconnect(); if (window.Plotly && plot.data) window.Plotly.purge(plot); };
      return el;
    },
  },

  /* layout */
  box: {
    make: (n) => stack(n.props.border ? "boxed" : "", n, { style: n.props.height ? `max-height:${n.props.height}px;overflow:auto` : null }),
    update: (n, old) => { n.el.classList.toggle("boxed", n.props.border); n.el.style.maxHeight = n.props.height ? n.props.height + "px" : ""; },
  },
  columns: {
    make: (n) => (n.body = h("div", { class: "cols v-" + n.props.align })),
    update: (n) => { n.el.className = "cols v-" + n.props.align; },
  },
  column: {
    make: (n) => stack("col" + (n.props.border ? " bordered" : ""), n, { style: `flex:${n.props.w} 1 0` }),
    update: (n) => { n.el.style.flex = `${n.props.w} 1 0`; },
  },
  fragment: {
    make(n) {
      n.cleanup = () => clearInterval(n.every);
      T.fragment.clock(n);
      return stack("", n);
    },
    clock(n) {
      clearInterval(n.every);
      if (n.props.every) n.every = setInterval(() => { if (!S.running && !document.hidden) fire({ fragment: n.path }); }, n.props.every * 1000);
    },
    update(n) { T.fragment.clock(n); },
  },
  autorefresh: {
    make(n) {
      const t = setInterval(() => { if (!S.running && !document.hidden) fire({ timer: true }); }, n.props.every * 1000);
      n.cleanup = () => clearInterval(t);
      return h("div", { hidden: true });
    },
  },
  tabs: {
    make(n) {
      const bar = h("div", { class: "tabbar", role: "tablist" });
      n.body = h("div");
      n.select = (i) => {
        n.active = i;
        uiState.set(keyOf(n), i);
        [...bar.children].forEach((b, k) => { b.classList.toggle("active", k === i); b.setAttribute("aria-selected", String(k === i)); b.tabIndex = k === i ? 0 : -1; });
        [...n.body.children].forEach((b) => { b.hidden = +b.dataset.i !== i; });
      };
      n.heads = () => bar.replaceChildren(...n.props.labels.map((l, i) => h("button", { class: "tab-btn", role: "tab", html: l, onclick: () => n.select(i) })));
      bar.addEventListener("keydown", (e) => {
        const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
        if (d) { n.select((n.active + d + n.props.labels.length) % n.props.labels.length); bar.children[n.active].focus(); }
      });
      n.heads();
      n.select(uiState.get(keyOf(n)) ?? n.props.default);
      return h("div", {}, bar, n.body);
    },
    update(n, old) {
      n.heads();
      n.select(uiState.get(keyOf(n)) ?? (n.props.labels.length === old.labels.length ? n.active : n.props.default));
    },
  },
  tab: {
    make: (n) => stack("", n, { role: "tabpanel" }),
    mounted(n) { const t = nodes.get(n.path.slice(0, n.path.lastIndexOf("/"))); n.el.hidden = +n.el.dataset.i !== t.active; },
    update() {},
  },
  expander: {
    make(n) {
      const k = keyOf(n), el = h("details", { class: "st-card st-collapsible", open: uiState.get(k) ?? n.props.open },
        h("summary", { class: "st-section-title st-summary" }, h("span", { class: "lbl", html: n.props.label })), stack("", n));
      if (n.path.startsWith("ws/")) el.open = true;
      el.querySelector("summary").addEventListener("click", () => setTimeout(() => uiState.set(keyOf(n), el.open)));
      return el;
    },
    update(n, old) {
      n.el.querySelector(".lbl").innerHTML = n.props.label;
      if (n.props.open !== old.open) n.el.open = n.props.open;
    },
  },
  status: {
    make(n) {
      const el = h("details", { class: "st-card st-collapsible", open: n.props.open }, h("summary", { class: "st-section-title st-summary" }, h("i"), h("span", { class: "lbl" })), stack("", n));
      n.el = el;
      T.status.update(n, {});
      return el;
    },
    update(n, old) {
      const p = n.props, i = n.el.querySelector("summary > i");
      i.className = p.state === "running" ? "spin" : "";
      i.style.cssText = p.state === "running" ? "" : "font-style:normal;margin-right:7px";
      i.textContent = p.state === "running" ? "" : p.state === "error" ? "❌" : "✅";
      n.el.querySelector(".lbl").innerHTML = p.label;
      if (p.open !== old.open) n.el.open = p.open;
    },
  },
  form: { make: (n) => stack(n.props.border ? "boxed" : "", n), update() {} },

  /* buttons */
  button: simple((n) => h("div", { class: "w", "data-testid": "stButton" }, h("button", { class: btnClass(n.props), disabled: n.props.disabled, "data-tip": n.props.help || null, html: n.props.label, onclick: () => click(n) }))),
  link: simple((n) => h("div", { class: "w" }, /^(https?:|mailto:|\/|\?)/.test(n.props.url)
    ? h("a", { class: btnClass(n.props), href: n.props.disabled ? null : n.props.url, "aria-disabled": String(n.props.disabled), target: "_blank", rel: "noopener noreferrer", "data-tip": n.props.help || null, html: n.props.label }) : null)),
  download: simple((n) => h("div", { class: "w", "data-testid": "stDownloadButton" }, h("button", { class: btnClass(n.props), disabled: n.props.disabled, "data-tip": n.props.help || null, html: n.props.label, onclick: async (e) => {
    const url = `api/download/${S.mid}/${n.props.wid}`, b = e.currentTarget;
    if (n.props.lazy) {                            // made now: show that it is working, and any error
      b.disabled = true;
      b.prepend(h("i", { class: "spin" }));
      try {
        const r = await fetch(url);
        if (!r.ok) throw new Error(r.status);
        save(await r.blob(), n.props.file);
      } catch { toast("Could not make this file", "error"); }
      b.disabled = false;
      b.firstChild.remove();
    } else { const a = h("a", { href: url, download: n.props.file }); document.body.append(a); a.click(); a.remove(); }
    if (n.props.rerun) click(n);
  } }))),

  /* widgets */
  check: widget((n) => {
    n.inline = true;
    n.input = h("input", { type: "checkbox", onchange: (e) => change(n, e.target.checked) });
    return h("label", { class: "st-checkbox" }, n.input, h("span", { class: "lbl", html: n.props.label }), help(n.props.help));
  }, (n, v) => { n.input.checked = v; }, "stCheckbox"),

  radio: widget((n) => {
    const name = n.props.wid;
    n.box = h("div", { class: "radios" + (n.props.horizontal ? " h" : ""), role: "radiogroup" }, n.props.options.map((o, i) => h("label", {}, h("input", { type: "radio", name, value: i, onchange: () => change(n, i) }), h("span", { class: "lbl", html: o }))));
    return n.box;
  }, (n, v) => { n.box.querySelectorAll("input").forEach((r, i) => { r.checked = i === v; }); }, "stRadio"),

  segmented: widget((n) => (n.box = h("div", { class: "segmented" }, n.props.options.map((o, i) => h("button", { class: "seg-btn", html: o, onclick: () => { const v = n.props.value === i ? null : i; n.set(v); change(n, v); } })))),
    (n, v) => { n.set = (x) => [...n.box.children].forEach((b, i) => { b.classList.toggle("active", i === x); b.setAttribute("aria-pressed", String(i === x)); }); n.set(v); }, "stButtonGroup"),

  select: widget((n) => {
    const o = n.props.options;
    if (o.length <= 12) {
      n.box = h("select", { class: "st-select", onchange: (e) => change(n, e.target.value === "" ? null : +e.target.value) }, o.map((x, i) => h("option", { value: i }, x)));
      return n.box;
    }
    n.box = h("button", { type: "button", class: "st-select combo", "aria-haspopup": "listbox", onclick: () => openList(n, n.box, false, () => (n.props.value === null ? [] : [n.props.value]), ([i]) => { if (i !== n.props.value) { n.show(i); change(n, i); } }, () => {}) });
    return n.box;
  }, (n, v) => {
    n.show = (i) => n.box.replaceChildren(i === null ? h("span", { class: "ph" }, n.props.placeholder || "Choose an option") : h("span", {}, n.props.options[i]));
    if (n.box.tagName === "SELECT") {
      if (v === null && !n.box.querySelector('option[value=""]')) n.box.prepend(h("option", { value: "" }, n.props.placeholder || (n.props.options.length ? "Choose an option" : "No options")));
      n.box.value = v === null ? "" : v;
    } else n.show(v);
  }, "stSelectbox"),

  multi: widget((n) => {
    const commit = () => { clearTimeout(n.timer); if (n.dirty) { n.dirty = false; change(n, [...n.sel]); } };
    const toggle = (ids) => {
      for (const i of ids) {
        if (n.sel.includes(i)) n.sel = n.sel.filter((x) => x !== i);
        else if (!n.props.max || n.sel.length < n.props.max) n.sel = [...n.sel, i];
        else toast(`At most ${n.props.max} can be selected`);
      }
      n.dirty = true;
      n.show();
      later(n, 900, commit);
    };
    n.box = h("div", { class: "st-select combo", role: "button", tabindex: 0, "aria-haspopup": "listbox", "aria-label": strip(n.props.label) });
    const open = () => { if (!n.props.disabled) openList(n, n.box, true, () => n.sel, toggle, commit); };
    n.box.addEventListener("click", (e) => { if (!e.target.closest(".x")) open(); });
    n.box.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { open(); e.preventDefault(); } });
    n.show = () => {
      const part = n.sel.slice(0, 40);
      n.box.replaceChildren(...(n.sel.length ? part.map((i) => h("span", { class: "chip" }, h("span", {}, n.props.options[i]), n.props.disabled ? null : h("span", { class: "x", title: "Remove", onclick: () => { toggle([i]); commit(); } }, "×"))) : [h("span", { class: "ph" }, n.props.placeholder || "Choose options")]),
        n.sel.length > 40 ? h("span", { class: "badge" }, `+${n.sel.length - 40}`) : "");
    };
    return n.box;
  }, (n, v) => { if (n.dirty) return; n.sel = [...v]; n.show(); }, "stMultiSelect"),

  text_in: widget((n) => {
    const send = () => { if (n.input.value !== (n.props.value ?? "")) change(n, n.input.value); };
    n.input = h("input", { class: "st-input", type: n.props.password ? "password" : "text", placeholder: n.props.placeholder, maxlength: n.props.max, autocomplete: n.props.password ? "off" : null, onchange: send, onkeydown: (e) => { if (e.key === "Enter") send(); } });
    return n.input;
  }, (n, v) => { if (document.activeElement !== n.input || n.input.value === "" || !n.typed) n.input.value = v ?? ""; }, "stTextInput"),

  area: widget((n) => (n.input = h("textarea", { class: "st-textarea", style: `height:${n.props.height}px`, placeholder: n.props.placeholder, maxlength: n.props.max,
    onchange: () => { if (n.input.value !== (n.props.value ?? "")) change(n, n.input.value); } })), (n, v) => { n.input.value = v ?? ""; }, "stTextArea"),

  number: widget((n) => {
    const p = n.props;
    const send = () => { if (n.input.value !== "" && n.input.value !== p.value) change(n, n.input.value); else if (n.input.value === "") n.input.value = p.value; };
    n.input = h("input", { class: "st-input", type: "number", min: p.min, max: p.max, step: p.int ? p.step : "any", placeholder: p.placeholder, onchange: () => later(n, 250, send), onkeydown: (e) => {
      if (e.key === "Enter") { clearTimeout(n.timer); send(); }
      const d = { ArrowUp: 1, ArrowDown: -1 }[e.key];
      if (d && !p.int) { n.input.value = +((+n.input.value || 0) + d * p.step).toPrecision(12); later(n, 400, send); e.preventDefault(); }
    } });
    return n.input;
  }, (n, v) => { n.input.value = v; }, "stNumberInput"),

  slider: {
    ...widget((n) => {
      const p = n.props, fmt = (x) => (p.int ? String(x) : String(+(+x).toFixed(6)));
      const inputs = (p.pair ? [0, 1] : [0]).map((k) => h("input", { type: "range", min: p.min, max: p.max, step: p.step, "aria-label": strip(p.label) + (p.pair ? (k ? " (maximum)" : " (minimum)") : "") }));
      n.ins = inputs;
      n.out = h("span", {});
      n.show = () => { n.out.textContent = inputs.map((i) => fmt(i.value)).join(" – "); };
      inputs.forEach((i, k) => {
        i.addEventListener("input", () => { if (p.pair && +inputs[0].value > +inputs[1].value) inputs[1 - k].value = i.value; n.show(); });
        i.addEventListener("change", () => later(n, 150, () => change(n, p.pair ? inputs.map((x) => +x.value) : +i.value)));
      });
      n.inline = true;
      return h("div", {}, h("div", { class: "st-slider-head" }, h("span", {}, p.labels === "visible" ? h("span", { class: "lbl", html: p.label }) : "", help(p.help)), n.out), ...inputs);
    }, (n, v) => { n.ins.forEach((i, k) => { i.value = n.props.pair ? v[k] : v; }); n.show(); }, "stSlider"),
  },
  selslider: widget((n) => {
    const p = n.props;
    n.out = h("span", {});
    n.input = h("input", { type: "range", min: 0, max: p.options.length - 1, step: 1, oninput: () => { n.out.textContent = p.options[+n.input.value]; }, onchange: () => later(n, 150, () => change(n, +n.input.value)) });
    n.inline = true;
    return h("div", {}, h("div", { class: "st-slider-head" }, h("span", {}, h("span", { class: "lbl", html: p.label }), help(p.help)), n.out), n.input);
  }, (n, v) => { n.input.value = v ?? 0; n.out.textContent = n.props.options[v ?? 0] ?? ""; }, "stSlider"),

  color: widget((n) => (n.input = h("input", { type: "color", class: "st-color", onchange: (e) => change(n, e.target.value) })), (n, v) => { n.input.value = v; }, "stColorPicker"),

  upload: widget((n) => {
    const p = n.props;
    n.input = h("input", { type: "file", multiple: p.multiple, accept: p.types.join(",") || null, hidden: true, onchange: () => { send([...n.input.files]); n.input.value = ""; } });
    n.list = h("div", { class: "files" });
    const send = async (files) => {
      const ok = files.filter((f) => {
        if (p.types.length && !p.types.some((t) => f.name.toLowerCase().endsWith(t))) { toast(`${f.name}: this type is not accepted`, "error"); return false; }
        if (f.size > S.maxUpload) { toast(`${f.name}: larger than ${S.maxUpload / 1048576} MB`, "error"); return false; }
        return true;
      });
      if (!ok.length) return;
      n.busy = (n.busy || 0) + 1;
      const up = [];
      S.running++; showRunning();
      try { for (const f of p.multiple ? ok : ok.slice(-1)) up.push(await upload(f, n.list)); }
      catch (e) { toast(e.message, "error"); }
      finally { S.running--; n.busy--; showRunning(); }
      if (dead) return;
      const keep = p.multiple ? n.props.value || [] : [];
      if (up.length) { const all = [...keep, ...up]; change(n, all.map((f) => f.id)); n.props.value = all; n.show(); } else n.show();
    };
    const zone = h("div", { class: "dropzone dropzone-compact" }, h("div", { class: "dropzone-text" }, "Drop ", h("strong", {}, p.multiple ? "files" : "a file"), " here",
      h("div", { class: "dropzone-sub" }, `${p.types.map((t) => t.slice(1)).join(", ") || "any type"} · up to ${Math.round(S.maxUpload / 1048576)} MB`)),
      h("button", { type: "button", class: "st-btn st-btn-secondary st-btn-sm", onclick: () => n.input.click() }, "Browse"), n.input);
    let depth = 0;
    const drag = (d) => (e) => { e.preventDefault(); depth = Math.max(0, depth + d); zone.classList.toggle("dragover", depth > 0); };
    zone.addEventListener("dragenter", drag(1));
    zone.addEventListener("dragleave", drag(-1));
    zone.addEventListener("dragover", (e) => e.preventDefault());
    zone.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; zone.classList.remove("dragover"); if (!n.props.disabled) send([...e.dataTransfer.files]); });
    n.show = () => n.list.replaceChildren(...(n.props.value || []).map((f) => h("div", { class: "track-item" }, h("div", { class: "track-item-info" }, h("span", { class: "track-item-title" }, f.name), h("span", { class: "track-item-sub" }, bytes(f.size))),
      h("button", { type: "button", class: "popover-close", title: "Remove", "aria-label": `Remove ${f.name}`, onclick: () => { const left = n.props.value.filter((x) => x.id !== f.id); change(n, left.map((x) => x.id)); n.props.value = left; n.show(); } }, "×"))));
    return h("div", {}, zone, n.list);
  }, (n) => { if (!n.busy) n.show(); }, "stFileUploader"),

  editor: {
    make(n) {
      const p = n.props;
      n.build = () => {
        const g = grid(p.data, { height: p.height, edits: p.value, onEdit: (r, c, v) => {
          const e = JSON.parse(JSON.stringify(n.props.value));
          (e[r] = e[r] || {})[c] = v;
          change(n, e);
          const y = g.view.scrollTop;
          p.value = e;
          n.el.replaceChildren(n.build());
          n.el.firstChild.view.scrollTop = y;
        } });
        return g;
      };
      return h("div", { "data-testid": "stDataEditor" }, n.build());
    },
    update(n, old) {
      if (!sameBut(n.props, old, ["wid"]) ) {
        const y = n.el.firstChild.view.scrollTop;
        requestAnimationFrame(() => { const g = n.el.firstChild; if (g && g.view) g.view.scrollTop = y; });
        return false;
      }
    },
  },
};

const bytes = (b) => (b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(1) + " KB" : (b / 1048576).toFixed(1) + " MB");

function upload(file, list) {
  const bar = h("i", { style: "width:0" });
  const row = h("div", { class: "track-item" }, h("div", { style: "flex:1" }, h("div", { class: "track-item-title" }, file.name), h("div", { class: "bar" }, bar)));
  list.append(row);
  return new Promise((ok, bad) => {
    const x = new XMLHttpRequest();
    x.open("POST", "api/upload?name=" + encodeURIComponent(file.name));
    x.setRequestHeader("X-Session", S.sid);
    x.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    x.upload.onprogress = (e) => { bar.style.width = (100 * e.loaded) / e.total + "%"; };
    x.onload = () => {
      if (x.status === 200) return ok(JSON.parse(x.responseText));
      if (x.status === 410) expired();
      let m = "HTTP " + x.status;
      try { m = JSON.parse(x.responseText).detail || m; } catch { /* not JSON */ }
      bad(new Error(`${file.name}: ${m}`));
    };
    x.onerror = () => bad(new Error(`${file.name}: upload failed`));
    x.onloadend = () => row.remove();
    x.send(file);
  });
}

/* ------------------------------------------------------------------ shell: sidebar, topbar, Home */
function panel(name) {
  document.querySelectorAll(".ms-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.panel === name));
  document.querySelectorAll(".sidebar-body > .tab-panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + name));
}
const mod = (k) => S.catalog.modules.find((m) => m.key === k);

function go(page) {
  $("search").value = "";
  if (page !== S.page || page === "home") { $("home").hidden = page !== "home"; fire({ nav: page }); }
  if (innerWidth <= 900) collapse(true);
}

function shell({ page, genomes }) {
  const moved = page !== S.page;
  S.page = page;
  $("wsTab").textContent = `Workspace · ${genomes}`;
  $("badges").replaceChildren(h("span", { class: "badge " + (genomes ? "badge-green" : "") }, `${genomes} genome${genomes === 1 ? "" : "s"} in workspace`));
  if (!moved) return;
  const m = mod(page), hub = S.catalog.hubs.find((x) => x.members.includes(page));
  S.options = false;
  $("pageTitle").textContent = m ? m.title : page === "about" ? "ℹ️ About & Citation" : "🏠 Home";
  document.title = m ? `${m.title.replace(/^\P{L}+/u, "")} — MitoSuite` : "MitoSuite";
  document.querySelectorAll(".nav-item").forEach((b) => { b.classList.toggle("active", b.dataset.page === page); if (b.dataset.page === page) { b.setAttribute("aria-current", "page"); b.scrollIntoView({ block: "nearest" }); } else b.removeAttribute("aria-current"); });
  $("hub").hidden = !hub;
  if (hub) $("hub").replaceChildren(...hub.members.map((k) => h("button", { class: "seg-btn" + (k === page ? " active" : ""), onclick: () => go(k) }, mod(k).title)));
  $("home").hidden = page !== "home";
  $("root-main").hidden = page === "home";
  if (page === "home") home("");
  $("scroll").scrollTop = 0;
}

function navItem(key, title) { return h("button", { class: "nav-item", "data-page": key, onclick: () => go(key) }, title); }

function buildNav() {
  const c = S.catalog, out = [navItem("home", "🏠 Home"), navItem("jobs", mod("jobs").title)], alone = [], groups = [];
  for (const k of c.sidebar) {
    const hub = c.hubs.find((x) => x.key === k);
    if (hub) groups.push(h("div", { class: "nav-group" }, h("div", { class: "st-section-title" }, hub.title.replace(/^\P{L}+/u, "")), hub.members.map((m) => navItem(m, mod(m).title))));
    else alone.push(navItem(k, mod(k).title));
  }
  const tools = c.modules.filter((m) => m.category === "Tools").map((m) => navItem(m.key, m.title));
  $("nav").replaceChildren(...out, h("div", { class: "nav-group" }, h("div", { class: "st-section-title" }, "Main modules"), alone), ...groups,
    h("div", { class: "nav-group" }, h("div", { class: "st-section-title" }, "Tools"), tools), h("div", { class: "nav-group" }, navItem("about", "ℹ️ About & Citation")),
    h("div", { class: "nav-foot" }, `MitoSuite v${c.version} · Laboratory of Bioinformatics and Genomics`));
}

function home(query) {
  const q = query.trim().toLowerCase(), box = $("home");
  const hit = (m) => !q || [m.title, m.desc, m.key, ...m.keywords].some((x) => x.toLowerCase().includes(q));
  const card = (m) => h("button", { class: "mod-card", onclick: () => go(m.key) }, h("strong", {}, m.title), h("p", {}, m.desc), h("span", { class: "tags" }, m.keywords.slice(0, 4).map((k) => h("span", { class: "badge" }, k))));
  const part = (cat) => { const l = S.catalog.modules.filter((m) => m.category === cat && hit(m)); return l.length ? [h("div", { class: "st-section-title" }, cat), h("div", { class: "cards" }, l.map(card))] : []; };
  if (!box.firstChild) {
    box.className = "page home";
    box.append(h("h2", {}, "MitoSuite"), h("p", { class: "home-lead" }, "Integrated platform for analysis, standardization, and characterization of mitochondrial genomes."),
      h("input", { class: "st-input home-search", type: "search", id: "homeSearch", "aria-label": "Search modules", placeholder: "Search modules, tools or features (RSCU, alignment, tRNA, GFF, SNP, repeats…)", oninput: (e) => home(e.target.value) }), h("div", { id: "homeList" }));
  }
  const found = [...part("Analysis Modules"), ...part("Tools")];
  $("homeList").replaceChildren(...(found.length ? found : [h("div", { class: "st-info-box" }, `No module matches “${query}”.`)]));
}

function collapse(on) { $("sidebar").classList.toggle("collapsed", on); $("btnExpand").hidden = !on; }

/* ------------------------------------------------------------------ start */
async function start() {
  const press = (el, fn) => { el.addEventListener("click", fn); el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { fn(); e.preventDefault(); } }); };
  press($("btnCollapse"), () => collapse(true));
  $("btnExpand").addEventListener("click", () => collapse(false));
  document.querySelectorAll(".ms-tabs .tab-btn").forEach((b) => press(b, () => panel(b.dataset.panel)));
  document.querySelectorAll("[data-go]").forEach((b) => b.addEventListener("click", () => go(b.dataset.go)));
  $("search").addEventListener("input", (e) => {          // results over the page; the page itself stays
    const q = e.target.value, over = q.trim() || S.page === "home";
    $("home").hidden = !over;
    $("root-main").hidden = !!over;
    $("hub").hidden = !!over || !S.catalog.hubs.some((x) => x.members.includes(S.page));
    if (over) home(q);
  });
  try {
    const r = await fetch("api/session", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ query: Object.fromEntries(new URLSearchParams(location.search)) }) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail);
    Object.assign(S, { sid: d.sid, mid: d.mid, maxUpload: d.max_upload, catalog: d.catalog });
  } catch (e) { return expired(e.message || "The server is not answering."); }
  buildNav();
  if (innerWidth <= 900) collapse(true);
  fire({});
  setInterval(() => post("api/ping", {}).then((r) => r.status === 410 && expired()).catch(() => {}), 30000);
  addEventListener("pagehide", () => navigator.sendBeacon("api/close", JSON.stringify({ sid: S.sid })));
  addEventListener("pageshow", (e) => { if (e.persisted) location.reload(); });
}
start();
