// Explorer: the descriptors of the samples of a run, generation by generation (data from webui/explorer.py).
// Two views: the samples on the map (this file) and the tree (tree.js).
// Loaded after app.js, whose helpers it uses ($, api, esc, num, plural, readHash).
"use strict";
const RAMP = ["#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"];   // low -> high, dark surface
const PLAIN = "#338ced";
const ex = { view: "map", msg: "", want: null,   // want: { gen, index } to select once its sample is loaded
   path: null, run: null, dots: [], cache: new Map(), i: 0, busy: false, hover: null, load: 0, sel: null, dist: {} };

function message(text) { ex.msg = text; showMessage(); }
function showMessage() {   // about the run, else about its tree
  const text = ex.msg || (ex.view === "tree" && ex.run?.tree?.msg) || "";
  $("xmsg").textContent = text; $("xmsg").classList.toggle("hidden", !text);
}

// --- views ---------------------------------------------------------------------
function setView(view) {
  ex.view = view === "tree" ? "tree" : "map";
  for (const b of $("xview").children) { b.classList.toggle("on", b.dataset.v === ex.view); b.setAttribute("aria-pressed", b.dataset.v === ex.view); }
  for (const id of ["xmap", "mapctl"]) $(id).classList.toggle("hidden", ex.view !== "map");
  for (const id of ["xtree", "tlabels", "treectl"]) $(id).classList.toggle("hidden", ex.view !== "tree");
  if (ex.view === "tree" && tr.back) { if (ex.i === tr.back.to) ex.i = tr.back.from; tr.back = null; }   // as it was before "Show on the map"
  ex.hover = null; tr.hover = null; $("xtip").classList.add("hidden");
  showMessage();
  goTo(ex.i);
}
$("xview").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { b.blur(); setView(b.dataset.v); } });

async function openExplorer(path, gen, view) {
  const id = ++ex.load;
  if (ex.path !== path || !ex.run || gen === "last") {   // "last": opened from the browser, a run that trains has new samples
    Object.assign(ex, { path, run: null, dots: [], hover: null, cache: new Map() });
    $("xname").textContent = path; $("xinfo").textContent = ""; $("xgen").textContent = ""; $("xsample").textContent = "";
    $("xtip").classList.add("hidden");
    ex.want = null; select(null); selectPoint(null);
    message("Loading the run… (a few seconds)");
    let run;
    try { run = await api("explore", { path }); } catch (e) { if (id === ex.load) message(`Cannot load this run: ${e.message}`); return; }
    if (id !== ex.load) return;
    ex.run = run;
    $("xslider").max = run.gens.length - 1;
    $("xinfo").textContent = (run.map ? `map ${run.map} · ` : "") + `${run.centroids.length} niches · ${plural(run.gens.length, "sample")}`;
    $("xwalls").parentElement.classList.toggle("hidden", !run.maze);
    message("");
  }
  const k = ex.run.gens.indexOf(Number(gen)), tree = $("xview").querySelector("[data-v=tree]");
  tree.disabled = !ex.run.population;
  tree.title = ex.run.population ? "Population over the generations, in genotype space (t)" : "This run has no population record";
  ex.i = k < 0 ? ex.run.gens.length - 1 : k;
  setView(ex.run.population ? view : "map");
}

// --- generation ----------------------------------------------------------------
function goTo(i) {
  if (!ex.run) return;
  ex.i = Math.max(0, Math.min(ex.run.gens.length - 1, i));
  const gen = ex.run.gens[ex.i], end = windowGens().at(-1);
  $("xslider").value = ex.i;
  $("xgen").textContent = ex.view === "tree" ? `gen ≤ ${gen}` : `gen ${gen}${end > gen ? `–${end}` : ""}`;
  $("xspan").textContent = windowSize() > 1 ? "samples" : "sample";
  if (ex.sel && !windowGens().includes(ex.sel.gen)) select(null);   // no longer shown
  if (ex.want && !windowGens().includes(ex.want.gen)) ex.want = null;
  clearTimeout(ex.hashTimer);   // browsers limit the rate of replaceState
  ex.hashTimer = setTimeout(() => { if (readHash().gen !== undefined && readHash().path === ex.path) history.replaceState(null, "", `#${encodeURIComponent(ex.path)}@${gen}${ex.view === "tree" ? "@tree" : ""}`); }, 200);
  if (ex.view === "tree") showTree(); else fetchSamples();
}
// Samples shown: `window` consecutive ones from the slider's (fewer at the end of the run).
const windowSize = () => Math.max(1, Math.floor(Number($("xwindow").value)) || 1);
const windowGens = () => ex.run.gens.slice(ex.i, ex.i + windowSize());
// One request at a time (at most BATCH missing samples); when it returns, what is available of the current
// window is drawn and the next missing samples are fetched.
const BATCH = 40;
async function fetchSamples() {
  if (ex.busy) return;
  ex.busy = true;
  try {
    while (ex.run) {
      const { path, cache } = ex, gens = windowGens(), missing = gens.filter((g) => !cache.has(g));
      if (missing.length < gens.length || !missing.length) showSamples(gens);
      if (!missing.length) return;
      const batch = missing.slice(0, BATCH);
      let got;
      try { got = await api("samples", { path, gens: batch }); }
      catch (e) { got = batch.map((gen) => ({ gen, error: e.message, drawn: 0, individuals: [] })); }
      for (const s of got) cache.set(s.gen, s);
    }
  } finally { ex.busy = false; }
}
function showSamples(gens) {
  const got = gens.map((g) => ex.cache.get(g)).filter(Boolean), errors = got.filter((s) => s.error);
  ex.dots = got.flatMap((s) => s.individuals.map((d) => ({ ...d, gen: s.gen })));   // later generations on top
  ex.hover = null;
  $("xtip").classList.add("hidden");
  const want = ex.want && ex.dots.find((d) => d.gen === ex.want.gen && d.index === ex.want.index);
  if (want) { ex.want = null; select(want); }
  const drawn = got.reduce((a, s) => a + s.drawn, 0);
  $("xsample").textContent = (gens.length > 1 ? `Generations ${gens[0]} to ${gens.at(-1)}, ${gens.length} samples` : `Generation ${gens[0]}`) +
    (got.length < gens.length ? ` (${got.length} loaded…)` : "") + ": " +
    (ex.dots.length ? `${plural(ex.dots.length, "dot")} from ${drawn} draws with replacement (one dot per individual and sample` +
      (gens.length > 1 ? "; one alive in several samples has a dot in each" : "") + ")." : errors.length ? "nothing to show." : "no living individual.") +
    (errors.length ? ` ${plural(errors.length, "unreadable sample")}: ${errors[0].error}` : "");
  drawMap();
}

// --- drawing -------------------------------------------------------------------
function mapGeom() {
  const cv = $("xmap"), W = cv.clientWidth, H = cv.clientHeight, pad = 34, size = Math.max(10, Math.min(W, H) - 2 * pad);
  const x0 = (W - size) / 2, y0 = (H - size) / 2;
  return { W, H, size, x0, y0, X: (x) => x0 + x * size, Y: (y) => y0 + (1 - y) * size };
}
const hexRgb = (h) => [1, 3, 5].map((k) => parseInt(h.slice(k, k + 2), 16));
const RAMP_RGB = RAMP.map(hexRgb);
function rampColor(x) {   // x in [0, 1] (clipped) -> [r, g, b]
  const t = Math.max(0, Math.min(1, x)) * (RAMP.length - 1), k = Math.min(RAMP.length - 2, Math.floor(t));
  return RAMP_RGB[k].map((a, j) => Math.round(a + (t - k) * (RAMP_RGB[k + 1][j] - a)));
}
function colorScale() {   // colours over the range of the dots shown
  const key = $("xcolor").value, dots = ex.dots;
  let lo = Infinity, hi = -Infinity;
  for (const d of dots) { lo = Math.min(lo, d[key]); hi = Math.max(hi, d[key]); }
  return { key, lo, hi, color: (d) => key ? `rgb(${rampColor(hi > lo ? (d[key] - lo) / (hi - lo) : 1).join(",")})` : PLAIN };
}
function drawMap() {
  const cv = $("xmap"), run = ex.run; if (!run || !cv.clientWidth) return;
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(cv.clientWidth * dpr); cv.height = Math.round(cv.clientHeight * dpr);
  const ctx = cv.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const { x0, y0, size, X, Y } = mapGeom(), inds = ex.dots, hov = inds[ex.hover];

  ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, size, size); ctx.clip();
  ctx.fillStyle = "#1a1a19"; ctx.fillRect(x0, y0, size, size);
  const cell = (c) => { c.forEach(([x, y], k) => ctx[k ? "lineTo" : "moveTo"](X(x), Y(y))); ctx.closePath(); };
  if ($("xcells").checked) {
    if (hov) { ctx.beginPath(); cell(run.cells[hov.cell ??= nearest(hov.descriptor)]); ctx.fillStyle = "#2f3a4a"; ctx.fill(); }
    ctx.beginPath(); run.cells.forEach(cell); ctx.strokeStyle = "#383835"; ctx.lineWidth = 1; ctx.stroke();
  }
  ctx.restore();
  ctx.strokeStyle = "#4a4a46"; ctx.lineWidth = 1; ctx.strokeRect(x0, y0, size, size);
  if (run.maze && $("xwalls").checked) {
    ctx.save(); ctx.beginPath(); ctx.rect(x0 - 2, y0 - 2, size + 4, size + 4); ctx.clip();   // some walls go past the arena
    ctx.beginPath(); for (const [a, b, c, d] of run.maze.walls) { ctx.moveTo(X(a), Y(b)); ctx.lineTo(X(c), Y(d)); }
    ctx.strokeStyle = "#c9c8c0"; ctx.lineWidth = 2.5; ctx.lineCap = "round"; ctx.stroke(); ctx.restore();
    const [sx, sy] = run.maze.start, r = 5;   // start: a cross
    ctx.beginPath(); ctx.moveTo(X(sx) - r, Y(sy) - r); ctx.lineTo(X(sx) + r, Y(sy) + r); ctx.moveTo(X(sx) - r, Y(sy) + r); ctx.lineTo(X(sx) + r, Y(sy) - r);
    ctx.strokeStyle = "#c9c8c0"; ctx.lineWidth = 2; ctx.stroke();
  }
  ctx.fillStyle = "#9a998f"; ctx.font = "11px ui-monospace, Menlo, monospace";
  for (const v of [0, 0.2, 0.4, 0.6, 0.8, 1]) {
    ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(v, X(v), y0 + size + 7);
    ctx.textAlign = "right"; ctx.textBaseline = "middle"; ctx.fillText(v, x0 - 7, Y(v));
  }

  const scale = colorScale(), radius = inds.length > 1000 ? 3 : inds.length > 200 ? 4 : 5.5;
  if (ex.sel) {   // the others recede, below the distributions
    ctx.lineWidth = 1; ctx.strokeStyle = "#111110"; ctx.fillStyle = "#4a4a46";
    for (const d of inds) { ctx.beginPath(); ctx.arc(X(d.descriptor[0]), Y(d.descriptor[1]), radius, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
    ctx.globalAlpha = 0.75;
    for (const s of shownDistributions()) {
      ctx.fillStyle = s.color;
      for (const [x, y] of s.descriptors || []) { ctx.beginPath(); ctx.arc(X(x), Y(y), s.n > 500 ? 2.5 : 4, 0, 2 * Math.PI); ctx.fill(); }
    }
    ctx.globalAlpha = 1;
  }
  inds.forEach((d, k) => {
    const sel = isSelected(d);
    if (ex.sel && !sel && k !== ex.hover) return;
    ctx.beginPath(); ctx.arc(X(d.descriptor[0]), Y(d.descriptor[1]), k === ex.hover || sel ? 8 : radius, 0, 2 * Math.PI);
    ctx.fillStyle = ex.sel && !sel ? "#4a4a46" : scale.color(d); ctx.fill();
    ctx.lineWidth = radius < 5 && k !== ex.hover && !sel ? 1 : 2; ctx.strokeStyle = k === ex.hover || sel ? "#f0efec" : "#111110"; ctx.stroke();
  });
  const box = $("xscale"), [bar, lo, hi] = box.children;
  box.classList.toggle("hidden", !scale.key || !inds.length);
  bar.style.background = `linear-gradient(to right, ${RAMP.join(",")})`; lo.textContent = num(scale.lo); hi.textContent = num(scale.hi);
}
function nearest([x, y]) {   // niche of a descriptor
  let best = 0, bd = Infinity;
  ex.run.centroids.forEach(([a, b], k) => { const d = (a - x) ** 2 + (b - y) ** 2; if (d < bd) { bd = d; best = k; } });
  return best;
}

// --- selected individual -------------------------------------------------------
// Its distributions are computed by the server when their box is ticked; the boxes stay as they are when
// another individual is selected.
const DIST = { d: { color: "#008fd5", box: "xshowd", name: "H(d)" }, m: { color: "#fc4f30", box: "xshowm", name: "H(m)" } };   // fivethirtyeight blue, red
const isSelected = (d) => ex.sel != null && d.gen === ex.sel.gen && d.index === ex.sel.index;
function select(d) {
  ex.sel = d || null; ex.dist = {};
  $("xsel").classList.toggle("hidden", !d);
  if (d) $("xseldetails").innerHTML = details(d);
  updateDistributions();
}
function updateDistributions() {
  const n = Number($("xn").value), sel = ex.sel, dist = ex.dist;
  if (sel) for (const kind in DIST) {
    if (!$(DIST[kind].box).checked || dist[kind]?.n === n) continue;
    const mine = dist[kind] = { n, pending: true };
    api("distribution", { path: ex.path, gen: sel.gen, index: sel.index, kind, n })
      .catch((e) => ({ n, error: e.message }))
      .then((res) => { if (ex.dist === dist && dist[kind] === mine) { dist[kind] = res; showDistributions(); } });   // else: outdated
  }
  showDistributions();
}
const shownDistributions = () => Object.keys(DIST).filter((k) => ex.dist[k] && $(DIST[k].box).checked).map((k) => ({ ...DIST[k], ...ex.dist[k], kind: k }));
function showDistributions() {
  $("xdist").innerHTML = shownDistributions().map((s) => `<div>${s.name}: ` + (s.pending ? "computing…" : s.error ? esc(s.error) :
    `<span title="Entropy over 128 cells, as d:B:H_128 / m:B:H_128. Depends on the number of samples.">${num(s.H)} (${plural(s.n, "sample")})</span>`) + `</div>`).join("");
  drawMap();
}

// --- events --------------------------------------------------------------------
$("xslider").addEventListener("input", (e) => goTo(Number(e.target.value)));
$("xwindow").addEventListener("input", () => goTo(ex.i));
$("xwindow").addEventListener("change", (e) => { e.target.value = windowSize(); });
$("xn").addEventListener("change", (e) => {
  e.target.value = Math.max(1, Math.min(Number(e.target.max), Math.floor(Number(e.target.value)) || 1)); updateDistributions();
});
for (const id of ["xshowd", "xshowm"]) $(id).addEventListener("change", updateDistributions);
$("xunselect").addEventListener("click", () => select(null));
$("xprev").addEventListener("click", () => goTo(ex.i - 1));
$("xnext").addEventListener("click", () => goTo(ex.i + 1));
$("xback").addEventListener("click", () => (location.hash = encodeURIComponent(readHash().path)));
for (const id of ["xcolor", "xcells", "xwalls"]) $(id).addEventListener("change", (e) => { e.target.blur(); drawMap(); });
new ResizeObserver(() => drawMap()).observe($("xmapbox"));   // also when the explorer becomes visible

function pick(e) {   // index of the closest dot within 14 px (the one on top), or null
  const r = $("xmap").getBoundingClientRect(), g = mapGeom(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let k = null, bd = 14 ** 2;
  ex.dots.forEach((d, j) => { const q = (g.X(d.descriptor[0]) - mx) ** 2 + (g.Y(d.descriptor[1]) - my) ** 2; if (q <= bd) { bd = q; k = j; } });
  return k;
}
function details(d) {
  const row = (l, v) => `<div><span>${l}</span><b>${v}</b></div>`;
  return row("sample", `gen ${d.gen}`) + row("descriptor", d.descriptor.map((v) => v.toFixed(3)).join(", ")) + row("fitness", num(d.fitness)) +
    row("age", d.age) + row("lineage depth", d.generation) + row("niche", d.niche) + (d.count > 1 ? row("drawn", `${d.count} times`) : "");
}
$("xmap").addEventListener("mousemove", (e) => {
  if (!ex.run) return;
  const k = pick(e);
  if (k === ex.hover) return;
  ex.hover = k; drawMap();
  const g = mapGeom(), tip = $("xtip"), d = ex.dots[k];
  $("xmap").style.cursor = d ? "pointer" : "";
  tip.classList.toggle("hidden", !d); if (!d) return;
  tip.innerHTML = details(d);
  const x = g.X(d.descriptor[0]), y = g.Y(d.descriptor[1]);
  tip.style.left = `${x + 14 + tip.offsetWidth > g.W ? x - 14 - tip.offsetWidth : x + 14}px`;
  tip.style.top = `${Math.max(0, Math.min(g.H - tip.offsetHeight, y - tip.offsetHeight / 2))}px`;
});
$("xmap").addEventListener("click", (e) => {   // a dot: select it (again: unselect); elsewhere: unselect
  if (!ex.run) return;
  const d = ex.dots[pick(e)];
  select(d && !isSelected(d) ? d : null);
});
$("xmap").addEventListener("mouseleave", () => { ex.hover = null; $("xtip").classList.add("hidden"); drawMap(); });

function explorerKey(e) {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.target.matches("input[type=number]")) { if (e.key === "Escape" || e.key === "Enter") e.target.blur(); return; }
  if (e.key === "Escape" && ex.view === "tree" && tr.sel) return selectPoint(null);
  if (e.key === "Escape") return ex.sel && ex.view === "map" ? select(null) : $("xback").click();
  if (e.target.matches("select")) return;
  if (e.key === "t" && ex.run?.population) return setView(ex.view === "tree" ? "map" : "tree");
  if (e.target.id === "tsize") return;
  const move = { ArrowLeft: -1, ArrowRight: 1, Home: -Infinity, End: Infinity }[e.key];
  if (move === undefined) return;
  e.preventDefault();   // the slider would move too
  goTo(ex.i + move * (e.shiftKey ? 10 : 1));
}
