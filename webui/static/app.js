// EcoEvoDevoNoise experiment browser (data from webui/server.py).
"use strict";
const $ = (id) => document.getElementById(id);
const ui = { crumbs: $("crumbs"), bfilter: $("bfilter"), bsort: $("bsort"), blist: $("blist"), bpreview: $("bpreview") };
const st = {
  bpath: "", blisting: null, bview: null, nav: 0,       // nav: number of the last navigation (late answers are dropped)
  cmp: null, cmpPath: null, cmpHl: null, cmpHidden: new Set(), timer: null,
  cmpKey: localStorage.getItem("ednn.cmpKey") || "coverage", smooth: localStorage.getItem("ednn.smooth") || "0",
};

const esc = (x) => String(x ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fileUrl = (rel) => "/files/" + rel.split("/").map(encodeURIComponent).join("/");
const parentOf = (p) => p.split("/").slice(0, -1).join("/");
const num = (v) => (v == null ? "–" : v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e6) ? v.toExponential(2) : String(+v.toPrecision(4)));
const plural = (n, w) => `${n} ${w}${n > 1 ? "s" : ""}`;

async function api(name, params) {
  const res = await fetch(`/api/${name}?${new URLSearchParams(params)}`);
  const j = await res.json();
  if (!res.ok) throw new Error(j.error || res.statusText);
  return j;
}

// --- navigation --------------------------------------------------------------
// The URL hash is the current path, followed by @<generation> in the explorer (explorer.js; "@last" = last
// sample) and by @tree in its tree view: reload, back / forward and bookmarks work. An "@" of a path is escaped.
function readHash() {
  const [path, gen, view] = location.hash.slice(1).split("@");
  try { return { path: decodeURIComponent(path), gen, view }; } catch { return { path: "" }; }
}
function browseTo(path) { if (path === readHash().path) return show(path); location.hash = encodeURIComponent(path); }
function route() {
  const { path, gen, view } = readHash(), explore = gen !== undefined;
  $("browser").classList.toggle("hidden", explore); $("explorer").classList.toggle("hidden", !explore);
  if (!explore) return show(path);
  st.nav++; clearTimeout(st.timer);   // stop what the browser was loading
  return openExplorer(path, gen, view);
}
window.addEventListener("hashchange", route);

async function show(path, refresh = false) {
  const id = ++st.nav;
  clearTimeout(st.timer);
  let view, listing;
  try {
    view = await api("browse", { path, refresh });
    listing = view.is_run ? await api("browse", { path: parentOf(path) }) : view;   // a run: list its siblings
  } catch (e) {
    if (id !== st.nav) return;
    ui.bpreview.innerHTML = `<p class="muted">${esc(e.message)} · <a href="#">back to data</a></p>`;
    return;
  }
  if (id !== st.nav) return;
  Object.assign(st, { bview: view, blisting: listing, bpath: path });
  renderCrumbs(); renderSort(); renderList(); renderPreview();
  ui.bpreview.scrollTop = 0;
}

function renderCrumbs() {
  const parts = st.bpath ? st.bpath.split("/") : [];
  ui.crumbs.innerHTML = [`<a data-p="">data</a>`].concat(
    parts.map((p, i) => `<a data-p="${esc(parts.slice(0, i + 1).join("/"))}">${esc(p)}</a>`)).join("<span>/</span>");
}
ui.crumbs.addEventListener("click", (e) => { const a = e.target.closest("a"); if (a) browseTo(a.dataset.p); });

// --- list --------------------------------------------------------------------
function renderSort() {
  if (ui.bsort.options.length) return;
  ui.bsort.innerHTML = `<option value="">name</option><option value="gen">generations</option>` +
    Object.entries(st.bview.headline).map(([k, l]) => `<option value="${esc(k)}">${esc(l)} ↓</option>`).join("");
}
function entries() {   // filtered and sorted (the server sorts by name)
  const q = ui.bfilter.value.toLowerCase().split(/\s+/).filter(Boolean), by = ui.bsort.value;
  const out = st.blisting.entries.filter((e) => q.every((w) => e.name.toLowerCase().includes(w)));
  const val = (e) => (by === "gen" ? e.gen_max : e.last[by]) ?? -Infinity;
  return by ? out.sort((a, b) => (val(a) === val(b) ? 0 : val(b) - val(a))) : out;
}
const progress = (e) => (e.is_run ? (e.n_done ? "✓ done" : `${e.gen_max}/${e.train_steps}`) : `${e.n_done}/${e.n_runs} done`);
function renderList() {
  const up = st.blisting.path ? `<li class="up" data-p="${esc(parentOf(st.blisting.path))}"><span class="ic">↰</span><span class="nm">..</span><span></span></li>` : "";
  ui.blist.innerHTML = up + entries().map((e) =>
    `<li class="${e.path === st.bpath ? "sel" : ""}" data-p="${esc(e.path)}" title="${esc(e.path)}"><span class="ic">${e.is_run ? "◆" : "▸"}</span>` +
    `<span class="nm">${esc(e.name)}</span><span class="meta">${progress(e)}</span></li>`).join("");
  ui.blist.querySelector("li.sel")?.scrollIntoView({ block: "nearest" });
}
ui.blist.addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) browseTo(li.dataset.p); });
for (const el of [ui.bfilter, ui.bsort]) el.addEventListener("input", () => {
  if (!st.bview) return;
  renderList(); const t = $("btable"); if (t) t.innerHTML = entryTable();
});

// --- preview -----------------------------------------------------------------
function renderPreview() {
  const v = st.bview;
  ui.bpreview.innerHTML = v.is_run ? runPreview(v) : folderPreview(v);
  st.cmp = null;
  if (v.path) loadCurves(v.path);
}
const noteBlock = (n) => !n ? "" : `<details><summary><b>Experiment note</b> · ${esc(n.path)}${n.status ? ` · ${esc(n.status)}` : ""}</summary>` +
  `<pre class="note">${esc(n.text)}</pre></details>`;
const curveBlock = () => `<div class="curvebox"><div class="cmpbar"><span id="cmpctl" class="cmpbar" style="margin:0"></span><span id="cmpinfo" class="muted small">loading metrics…</span></div>` +
  `<div class="chart"><canvas id="cmpchart"></canvas><div id="cmptip" class="tip hidden"></div></div><div id="cmplegend" class="legend2"></div></div>`;

function entryTable() {
  const v = st.bview, rows = entries(), cols = Object.entries(v.headline).filter(([k]) => v.entries.some((e) => e.last[k] != null));
  const notes = v.entries.some((e) => e.note_status), folders = v.entries.some((e) => !e.is_run);
  return `<table><tr><th>name</th>${notes ? "<th>note</th>" : ""}${folders ? "<th>runs done</th>" : ""}<th>generations</th>` + cols.map(([k, l]) => `<th title="${esc(k)}">${esc(l)}</th>`).join("") + `</tr>` +
    rows.map((e) => `<tr class="link" data-p="${esc(e.path)}"><td>${esc(e.name)}</td>${notes ? `<td>${esc(e.note_status ?? "–")}</td>` : ""}` +
      `${folders ? `<td class="num">${e.n_done}/${e.n_runs}</td>` : ""}<td class="num">${e.gen_min === e.gen_max ? e.gen_max : `${e.gen_min}–${e.gen_max}`} / ${e.train_steps}</td>` +
      cols.map(([k]) => `<td class="num">${num(e.last[k])}</td>`).join("") + `</tr>`).join("") + `</table>` +
    (rows.length ? "" : `<p class="muted">Nothing here.</p>`);
}
function folderPreview(v) {
  const n = v.entries.reduce((a, e) => a + e.n_runs, 0), done = v.entries.reduce((a, e) => a + e.n_done, 0);
  const folders = v.entries.some((e) => !e.is_run);
  return `<h2>${esc(v.path || "data")}</h2><div class="sub">${plural(n, "run")} · ${done} done</div>` + noteBlock(v.note) +
    (v.path ? `<h3>Metrics · ${folders ? "mean over the runs of each folder" : "each run"}</h3>` + curveBlock() : "") +
    `<h3>${!v.path ? "Experiments" : folders ? "Conditions" : "Runs"} · last logged values${folders ? " (mean over runs)" : ""}</h3>` +
    `<div id="btable" class="tablebox">${entryTable()}</div>`;
}
function runPreview(v) {
  const r = v.run, chip = (val, label) => `<div class="chip"><b>${esc(val)}</b><span>${esc(label)}</span></div>`;
  const git = r.git.map((g) => `<tr><td class="num">${esc(g.started_at)}</td><td class="num">${esc((g.commit || "–").slice(0, 8))}</td>` +
    `<td>${esc(g.branch)}</td><td>${g.dirty ? "uncommitted changes" : "clean"}</td></tr>`).join("");
  return `<h2>${esc(r.path)}</h2><div class="sub">${r.done ? "✓ done" : "not finished"} · generation ${r.gen} / ${r.train_steps ?? "?"} · seed ${esc(r.seed ?? "?")}` +
    Object.entries(r.params).map(([k, x]) => ` · ${esc(k)} = ${esc(Array.isArray(x) ? JSON.stringify(x) : x)}`).join("") + `</div>` +
    `<div class="chips">` + Object.entries(v.headline).filter(([k]) => k in r.last).map(([k, l]) => chip(num(r.last[k]), l)).join("") + `</div>` +
    (r.saved.samples ? `<button id="bexplore" class="primary" title="Load this run (e)">Explore samples</button>` : "") +
    noteBlock(v.note) + `<h3>Metrics</h3>` + curveBlock() +
    (r.images.length ? `<h3>Figures</h3><div class="media">` + r.images.map((f) =>
      `<figure><img src="${fileUrl(f)}"><figcaption>${esc(f.split("/").pop())}</figcaption></figure>`).join("") + `</div>` : "") +
    `<h3>Saved data</h3><table><tr><th>folder</th><th>files</th><th>generations</th></tr>` +
    (Object.entries(r.saved).map(([k, s]) => `<tr><td>${esc(k)}</td><td class="num">${s.files}</td><td class="num">${s.first === s.last ? s.last : `${s.first} … ${s.last}`}</td></tr>`).join("") ||
      `<tr><td class="muted" colspan="3">nothing yet</td></tr>`) + `</table>` +
    (git ? `<h3>Code</h3><table><tr><th>started</th><th>commit</th><th>branch</th><th>state</th></tr>${git}</table>` : "") +
    `<h3>Config</h3><pre>${esc(r.config)}</pre>`;
}

// --- curves ------------------------------------------------------------------
// One series per child (a run, or the mean over the runs of a condition with a min..max band).
// Colours in fixed order (8 hues); series past 8 are neutral. Legend: hover highlights, click hides.
const PAL = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"], OTHER = "#6f6e66";
const INK = { grid: "#2e2e2b", text: "#9a998f", bg: "#111110" };
const colorOf = (i) => PAL[i] ?? OTHER;

async function loadCurves(path) {
  const key = st.cmpKey, current = () => st.bview?.path === path && st.cmpKey === key && $("cmpchart");
  clearTimeout(st.timer);
  let d;
  try {
    d = await api("curves", { path, key });
    if (!d.keys.includes(key) && d.keys.length) d = await api("curves", { path, key: d.keys.includes("coverage") ? "coverage" : d.keys[0] });
  } catch (e) { if (current()) $("cmpinfo").textContent = `no metrics: ${e.message}`; return; }
  if (!current()) return;   // navigated away, or another metric picked
  if (st.cmpPath !== path) { st.cmpHidden = new Set(); st.cmpHl = null; st.cmpPath = path; }
  st.cmp = d;
  $("cmptip").classList.add("hidden");
  renderControls(); renderLegend(); draw();
  const unfinished = st.bview.is_run ? !st.bview.run.done : st.bview.entries.some((e) => e.n_done < e.n_runs);
  if (unfinished) st.timer = setTimeout(() => loadCurves(path), 30000);   // the files may be growing
}
function renderControls() {
  const d = st.cmp, head = Object.entries(st.bview.headline).filter(([k]) => d.keys.includes(k));
  const group = (k) => (/^d:/.test(k) ? "developmental (d:)" : /^m:/.test(k) ? "mutational (m:)" : /\((avg|max|min|var)\)$/.test(k) ? "evaluation" : "repertoire");
  const groups = {}; for (const k of d.keys) (groups[group(k)] ||= []).push(k);
  $("cmpctl").innerHTML = `<div class="seg" id="cmpkey">` + head.map(([k, l]) => `<button data-k="${esc(k)}" title="${esc(k)}" class="${k === d.key ? "on" : ""}">${esc(l)}</button>`).join("") + `</div>` +
    `<select id="cmpselect" title="All metrics">` + Object.entries(groups).sort().map(([g, ks]) => `<optgroup label="${esc(g)}">` +
      ks.map((k) => `<option ${k === d.key ? "selected" : ""}>${esc(k)}</option>`).join("") + `</optgroup>`).join("") + `</select>` +
    `<label>smoothing <select id="cmpsmooth">` + [["0", "none"], ["0.8", "light"], ["0.95", "strong"]].map(([v, l]) => `<option value="${v}" ${st.smooth === v ? "selected" : ""}>${l}</option>`).join("") + `</select></label>`;
  const bands = d.series.some((s) => s.n_runs > 1);
  $("cmpinfo").textContent = d.grid.length ? `up to generation ${d.grid.at(-1)}${bands ? " · band: min–max over runs" : ""}` : "nothing logged yet";
}
function renderLegend() {
  const s = st.cmp.series;
  $("cmplegend").innerHTML = s.length < 2 ? "" : s.map((x, i) => !x.n_runs ? "" : `<span class="li ${st.cmpHidden.has(i) ? "off" : ""}" data-i="${i}">` +
    `<i style="background:${colorOf(i)}"></i>${esc(x.name)}<em>${x.n_runs > 1 ? `n=${x.n_runs} · ` : ""}last ${num(x.last)}</em></span>`).join("");
}
function visible() {   // series to draw, smoothed (exponential moving average)
  const a = Number(st.smooth);
  const ema = (arr) => { let m = null; return !a ? arr : arr.map((v) => (m = v == null ? null : m == null ? v : a * m + (1 - a) * v)); };
  return st.cmp.series.map((x, i) => ({ ...x, i, color: colorOf(i) })).filter((x) => x.n_runs && !st.cmpHidden.has(x.i))
    .map((x) => ({ ...x, mean: ema(x.mean), lo: ema(x.lo), hi: ema(x.hi) }));
}
const showBand = (x, ser) => x.n_runs > 1 && (st.cmpHl === x.i || (st.cmpHl == null && ser.length <= 4));
function niceStep(span, n) {
  const raw = span / n, p = 10 ** Math.floor(Math.log10(raw)), f = raw / p;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p;
}
function geom(cv, ser) {
  const W = cv.clientWidth, H = cv.clientHeight, pad = { l: 62, r: 14, t: 10, b: 26 }, grid = st.cmp.grid;
  let y0 = Infinity, y1 = -Infinity;
  for (const x of ser) for (const k of x.n_runs > 1 && ser.length <= 4 ? ["lo", "hi"] : ["mean"]) for (const v of x[k]) if (v != null) { y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  if (st.cmpHl != null) for (const x of ser) if (x.i === st.cmpHl) for (const k of ["lo", "hi"]) for (const v of x[k]) if (v != null) { y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  if (!(y1 > y0)) { const m = Math.abs(y0) * 0.1 || 1; y0 -= m; y1 += m; }
  const m = (y1 - y0) * 0.04; y0 -= m; y1 += m;
  const x1 = grid.at(-1);
  return { W, H, pad, y0, y1, x1, X: (s) => pad.l + s / x1 * (W - pad.l - pad.r), Y: (v) => pad.t + (y1 - v) / (y1 - y0) * (H - pad.t - pad.b) };
}
function draw(hover = null) {
  const cv = $("cmpchart"), d = st.cmp; if (!cv || !d) return;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const ser = visible(); if (!ser.length || !d.grid.length) return;
  const g = geom(cv, ser), { W, H, pad, X, Y } = g, grid = d.grid, hl = st.cmpHl;
  ctx.font = "11px ui-monospace, Menlo, monospace"; ctx.fillStyle = INK.text; ctx.strokeStyle = INK.grid; ctx.lineWidth = 1;
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  const ys = niceStep(g.y1 - g.y0, 5);
  for (let k = Math.ceil(g.y0 / ys); k * ys <= g.y1; k++) {
    const y = Math.round(Y(k * ys)) + 0.5; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    ctx.fillText(num(k * ys), pad.l - 6, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const xs = Math.max(1, niceStep(g.x1, Math.max(2, Math.floor((W - pad.l - pad.r) / 90))));
  for (let s = 0; s <= g.x1; s += xs) ctx.fillText(s >= 1000 ? `${+(s / 1000).toFixed(2)}k` : s, X(s), H - pad.b + 7);
  const line = (arr) => { let on = false; arr.forEach((v, k) => { if (v == null) { on = false; return; } ctx[on ? "lineTo" : "moveTo"](X(grid[k]), Y(v)); on = true; }); };
  for (const x of ser) if (showBand(x, ser)) {
    const ok = grid.map((_, k) => k).filter((k) => x.lo[k] != null);
    ctx.globalAlpha = 0.16; ctx.fillStyle = x.color; ctx.beginPath();
    for (const k of ok) ctx.lineTo(X(grid[k]), Y(x.hi[k]));
    for (const k of ok.reverse()) ctx.lineTo(X(grid[k]), Y(x.lo[k]));
    ctx.closePath(); ctx.fill();
  }
  ctx.lineJoin = "round";
  for (const x of ser.slice().sort((a, b) => (a.i === hl) - (b.i === hl))) {   // highlighted on top
    ctx.globalAlpha = hl == null || hl === x.i ? 1 : 0.22;
    ctx.strokeStyle = x.color; ctx.lineWidth = hl === x.i ? 2.5 : 1.5; ctx.beginPath(); line(x.mean); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  if (hover == null) return;
  const x = X(grid[hover]);
  ctx.strokeStyle = "rgba(240,239,236,0.35)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
  for (const s of ser) if (s.mean[hover] != null) {
    ctx.beginPath(); ctx.arc(x, Y(s.mean[hover]), 4, 0, 2 * Math.PI); ctx.fillStyle = s.color; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = INK.bg; ctx.stroke();
  }
}
function hoverCurves(e) {
  const cv = $("cmpchart"), d = st.cmp, tip = $("cmptip"); if (!d || !d.grid.length) return;
  const ser = visible(); if (!ser.length) return;
  const g = geom(cv, ser), s = (e.clientX - cv.getBoundingClientRect().left - g.pad.l) / (g.W - g.pad.l - g.pad.r) * g.x1;
  if (s < 0 || s > g.x1) { tip.classList.add("hidden"); return draw(); }
  let k = 0; d.grid.forEach((v, j) => { if (Math.abs(v - s) < Math.abs(d.grid[k] - s)) k = j; });
  draw(k);
  const rows = ser.filter((x) => x.mean[k] != null).sort((a, b) => b.mean[k] - a.mean[k]);
  tip.innerHTML = `<div class="tt">generation ${k && d.grid[k] - d.grid[k - 1] > 1 ? `${d.grid[k - 1] + 1}–` : ""}${d.grid[k]} · ${esc(d.key)}${Number(st.smooth) ? " (smoothed)" : ""}</div>` +
    rows.slice(0, 14).map((x) => `<div><span><i style="background:${x.color}"></i>${esc(x.name)}${x.n_runs > 1 ? ` (n=${x.n[k]})` : ""}</span>` +
      `<b>${num(x.mean[k])}${x.n_runs > 1 ? ` [${num(x.lo[k])}, ${num(x.hi[k])}]` : ""}</b></div>`).join("") +
    (rows.length > 14 ? `<div class="tt">+ ${rows.length - 14} more</div>` : "") + (rows.length ? "" : `<div class="tt">no value here</div>`);
  tip.classList.remove("hidden");
  const x = g.X(d.grid[k]), tw = tip.offsetWidth;
  tip.style.left = `${x + 12 + tw > g.W ? Math.max(0, x - tw - 12) : x + 12}px`; tip.style.top = `${g.pad.t + 4}px`;
}
function pickMetric(key) { st.cmpKey = key; localStorage.setItem("ednn.cmpKey", key); loadCurves(st.bview.path); }

ui.bpreview.addEventListener("mousemove", (e) => {
  if (e.target.id === "cmpchart") return hoverCurves(e);
  const li = e.target.closest("#cmplegend .li"), hl = li ? Number(li.dataset.i) : null;
  if (st.cmp && hl !== st.cmpHl) { st.cmpHl = hl; draw(); }
});
ui.bpreview.addEventListener("mouseout", (e) => { if (e.target.id === "cmpchart") { $("cmptip").classList.add("hidden"); draw(); } });
ui.bpreview.addEventListener("click", (e) => {
  if (e.target.id === "bexplore") return explore();
  const row = e.target.closest("[data-p]"); if (row) return browseTo(row.dataset.p);
  const key = e.target.closest("#cmpkey button"); if (key) return pickMetric(key.dataset.k);
  const li = e.target.closest("#cmplegend .li"); if (!li) return;
  const i = Number(li.dataset.i); if (!st.cmpHidden.delete(i)) st.cmpHidden.add(i);
  renderLegend(); draw();
});
ui.bpreview.addEventListener("change", (e) => {
  if (e.target.id === "cmpselect") pickMetric(e.target.value);
  if (e.target.id === "cmpsmooth") { st.smooth = e.target.value; localStorage.setItem("ednn.smooth", st.smooth); draw(); }
});
window.addEventListener("resize", () => draw());

// --- keyboard ----------------------------------------------------------------
const explore = () => { if (st.bview?.run?.saved.samples) location.hash = `${encodeURIComponent(st.bpath)}@last`; };
const rescan = () => show(st.bpath, true);
$("brefresh").addEventListener("click", rescan);
document.addEventListener("keydown", (e) => {
  if (readHash().gen !== undefined) return explorerKey(e);
  if (e.target.matches("input, select") || e.metaKey || e.ctrlKey || e.altKey || !st.bview) return;
  const items = entries(), idx = items.findIndex((x) => x.path === st.bpath);
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {   // runs: previous / next sibling
    e.preventDefault();
    const next = idx < 0 ? items[0] : items[idx + (e.key === "ArrowDown" ? 1 : -1)];
    if (next) browseTo(next.path);
  } else if (e.key === "ArrowLeft" || e.key === "Backspace") { e.preventDefault(); if (st.bpath) browseTo(parentOf(st.bpath)); }
  else if ((e.key === "ArrowRight" || e.key === "Enter") && !st.bview.is_run && items.length) { e.preventDefault(); browseTo(items[0].path); }
  else if (e.key === "/") { e.preventDefault(); ui.bfilter.focus(); }
  else if (e.key === "r") rescan();
  else if (e.key === "e") explore();
});

window.addEventListener("DOMContentLoaded", route);   // once explorer.js is loaded too
