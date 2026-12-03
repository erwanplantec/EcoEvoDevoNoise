// Tree: the whole population of a run over the generations, in the first principal components of its projected
// genotypes (data from Explorer.tree in webui/explorer.py). 3D scatter, plain WebGL.
// Loaded after explorer.js, which owns the run, the generation slider and the switch between the two views.
"use strict";
const tr = { gl: null, loc: null, buf: null, shown: null, pos: null, box: null, labels: [], mvp: null, hover: null, drag: null, frame: 0, cam: null,
  sel: null, back: null };   // sel: { k (point), near (answer of /api/closest) }; back: slider before and after "Show on the map"
const CAM = { yaw: -0.9, pitch: 0.35, dist: 4.2, target: [0, 0, 0] };   // angles in radians, the data fits in [-1, 1]^3
const resetCamera = () => { tr.cam = { ...CAM, target: [...CAM.target] }; };
resetCamera();

// --- data ----------------------------------------------------------------------
// Stored on the run (ex.run.tree): { msg } while loading or after an error, then the points, sorted by generation.
async function showTree() {
  const run = ex.run; if (!run) return;
  if (!run.tree) {
    run.tree = { msg: "Loading the population and computing the PCA… (a few seconds)" };
    showMessage();
    try {
      const t = await api("tree", { path: ex.path });
      const all = new Float32Array(Uint8Array.from(atob(t.data), (c) => c.charCodeAt(0)).buffer);
      t.col = Object.fromEntries(t.columns.map((c, k) => [c, all.subarray(k * t.n, (k + 1) * t.n)]));
      delete t.data;
      run.tree = t;
    } catch (e) { run.tree = { msg: `Cannot show the tree: ${e.message}` }; }
    if (run !== ex.run) return;   // another run was opened meanwhile
  }
  showMessage();
  drawTree();
}
function treeCount() {   // points born or alive at the generations up to the slider's: a prefix of the arrays
  const g = ex.run.tree.col.gen, gen = ex.run.gens[ex.i];
  if (ex.i === ex.run.gens.length - 1) return g.length;   // the population can be recorded after the last sample
  let a = 0, b = g.length;
  while (a < b) { const m = (a + b) >> 1; if (g[m] <= gen) a = m + 1; else b = m; }
  return a;
}

// --- WebGL ---------------------------------------------------------------------
const VERTEX = `attribute vec3 pos; attribute vec3 col; uniform mat4 mvp; uniform float size; varying vec3 c;
  void main() { gl_Position = mvp * vec4(pos, 1.0); gl_PointSize = max(1.5, size / gl_Position.w); c = col; }`;
const FRAGMENT = `precision mediump float; varying vec3 c; uniform float mode;   // 0: line, 1: point, 2: ringed point
  void main() {
    float r = mode > 0.5 ? length(gl_PointCoord - 0.5) : 0.0;
    if (r > 0.5) discard;
    gl_FragColor = vec4(mode > 1.5 && r > 0.34 ? vec3(0.94) : c, 1.0);
  }`;
function initGL() {
  const gl = $("xtree").getContext("webgl", { antialias: true });
  if (!gl) return false;
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(prog, s);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return false;
  gl.useProgram(prog);
  tr.loc = { pos: gl.getAttribLocation(prog, "pos"), col: gl.getAttribLocation(prog, "col") };
  for (const u of ["mvp", "size", "mode"]) tr.loc[u] = gl.getUniformLocation(prog, u);
  tr.buf = { pos: gl.createBuffer(), col: gl.createBuffer(), box: gl.createBuffer() };
  gl.enableVertexAttribArray(tr.loc.pos);
  tr.gl = gl;
  return true;
}
function upload(t) {   // when the run, the axes or the colour change
  const gl = tr.gl, n = t.n, axes = $("taxes").value.split(","), range = {};
  for (const a of axes) {
    let lo = Infinity, hi = -Infinity;
    for (const v of t.col[a]) { if (v < lo) lo = v; if (v > hi) hi = v; }
    range[a] = [lo, hi];
  }
  // same scale for all the PCs (distances are comparable); generations fill the height
  const span = Math.max(...axes.filter((a) => a !== "gen").map((a) => range[a][1] - range[a][0])) || 1;
  tr.pos = new Float32Array(3 * n);
  const half = axes.map((a, k) => {
    const [lo, hi] = range[a], mid = (lo + hi) / 2, s = 2 / (a === "gen" ? hi - lo || 1 : span), v = t.col[a];
    for (let i = 0; i < n; i++) tr.pos[3 * i + k] = (v[i] - mid) * s;
    return (hi - lo) / 2 * s;
  });
  const name = (a) => a === "gen" ? "generation" : `${a.toUpperCase()} (${(100 * t.explained[a[2] - 1]).toFixed(1)}%)`;
  const [X, Y, Z] = half, box = [];
  for (const a of [-1, 1]) for (const b of [-1, 1]) box.push(-X, a * Y, b * Z, X, a * Y, b * Z, a * X, -Y, b * Z, a * X, Y, b * Z, a * X, b * Y, -Z, a * X, b * Y, Z);
  tr.box = box.length / 3;
  tr.labels = [[name(axes[0]), [0, -Y - 0.12, -Z]], [name(axes[1]), [X + 0.12, 0, -Z]], [name(axes[2]), [-X - 0.08, -Y - 0.08, 0]]];
  if (axes[2] === "gen") for (const k of [0, 1]) tr.labels.push([String(range.gen[k]), [-X - 0.08, -Y - 0.08, k ? Z : -Z]]);
  $("tlabels").innerHTML = tr.labels.map(([l]) => `<span>${esc(l)}</span>`).join("");

  const key = $("tcolor").value, v = t.col[key], rgb = new Uint8Array(3 * n), scale = $("tscale");
  let lo = 0, hi = 0;
  if (key) {   // a few extreme values would flatten the scale: 1st to 99th percentile (generations: full range)
    const s = v.slice().sort(), q = key === "gen" ? 0 : 0.01;
    lo = s[Math.floor(q * (n - 1))]; hi = s[Math.ceil((1 - q) * (n - 1))];
  }
  const plain = hexRgb(PLAIN);
  for (let i = 0; i < n; i++) rgb.set(key ? rampColor(hi > lo ? (v[i] - lo) / (hi - lo) : 1) : plain, 3 * i);
  scale.classList.toggle("hidden", !key);
  scale.children[0].style.background = `linear-gradient(to right, ${RAMP.join(",")})`;
  scale.children[1].textContent = num(lo); scale.children[2].textContent = num(hi);

  for (const [b, data] of [["pos", tr.pos], ["col", rgb], ["box", new Float32Array(box)]]) {
    gl.bindBuffer(gl.ARRAY_BUFFER, tr.buf[b]); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
  }
  tr.shown = t;
}

// --- camera --------------------------------------------------------------------
// Turns around `target`, third axis up. Column-major matrices.
function cameraAxes() {
  const { yaw, pitch } = tr.cam, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  return { right: [-sy, cy, 0], up: [-sp * cy, -sp * sy, cp], back: [cp * cy, cp * sy, sp] };
}
function cameraMatrix(aspect) {
  const { right, up, back } = cameraAxes(), { target, dist } = tr.cam, dot = (a) => a[0] * target[0] + a[1] * target[1] + a[2] * target[2];
  const f = 2.2 * Math.min(1, aspect), near = 0.02, far = 50, A = (far + near) / (near - far), B = 2 * far * near / (near - far);
  const m = new Float32Array(16), z0 = -dot(back) - dist;
  for (let k = 0; k < 3; k++) { m[4 * k] = f / aspect * right[k]; m[4 * k + 1] = f * up[k]; m[4 * k + 2] = A * back[k]; m[4 * k + 3] = -back[k]; }
  m[12] = -f / aspect * dot(right); m[13] = -f * dot(up); m[14] = A * z0 + B; m[15] = -z0;
  return m;
}
function project(x, y, z) {   // -> [x, y (css pixels), depth]; depth <= 0: behind the camera
  const m = tr.mvp, cv = $("xtree"), w = m[3] * x + m[7] * y + m[11] * z + m[15];
  return [((m[0] * x + m[4] * y + m[8] * z + m[12]) / w + 1) / 2 * cv.clientWidth, (1 - (m[1] * x + m[5] * y + m[9] * z + m[13]) / w) / 2 * cv.clientHeight, w];
}

// --- drawing -------------------------------------------------------------------
function drawTree() { if (!tr.frame) tr.frame = requestAnimationFrame(() => { tr.frame = 0; renderTree(); }); }
function renderTree() {
  const t = ex.run?.tree, cv = $("xtree");
  if (ex.view !== "tree" || !t?.col || !cv.clientWidth) return;
  if (!tr.gl && !initGL()) { t.msg = "Cannot show the tree: WebGL is not available in this browser."; return showMessage(); }
  if (tr.shown !== t) upload(t);
  const gl = tr.gl, { loc, buf } = tr, dpr = window.devicePixelRatio || 1, W = Math.round(cv.clientWidth * dpr), H = Math.round(cv.clientHeight * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  gl.viewport(0, 0, W, H);
  gl.clearColor(0x11 / 255, 0x11 / 255, 0x10 / 255, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  tr.mvp = cameraMatrix(W / H);
  gl.uniformMatrix4fv(loc.mvp, false, tr.mvp);
  const bind = (b) => { gl.bindBuffer(gl.ARRAY_BUFFER, buf[b]); };

  gl.uniform1f(loc.mode, 0);
  bind("box"); gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
  gl.disableVertexAttribArray(loc.col); gl.vertexAttrib3f(loc.col, 0.22, 0.22, 0.21);
  gl.drawArrays(gl.LINES, 0, tr.box);

  const n = treeCount(), size = Number($("tsize").value) * dpr * CAM.dist;   // pixels at the initial distance
  bind("pos"); gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
  bind("col"); gl.enableVertexAttribArray(loc.col); gl.vertexAttribPointer(loc.col, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.uniform1f(loc.mode, 1); gl.uniform1f(loc.size, size);
  gl.drawArrays(gl.POINTS, 0, n);
  for (const k of new Set([tr.sel?.k, tr.hover])) {
    if (k == null || k >= n) continue;
    const i = 3 * k, w = project(tr.pos[i], tr.pos[i + 1], tr.pos[i + 2])[2];
    gl.disable(gl.DEPTH_TEST);
    gl.uniform1f(loc.mode, 2); gl.uniform1f(loc.size, 14 * dpr * w);
    gl.drawArrays(gl.POINTS, k, 1);
  }
  tr.labels.forEach(([, p], k) => {
    const [x, y, w] = project(...p), s = $("tlabels").children[k].style;
    s.display = w > 0 ? "" : "none"; s.left = `${x}px`; s.top = `${y}px`;
  });
  $("tinfo").textContent = `Generations ${t.col.gen[0]} to ${n ? t.col.gen[n - 1] : "–"}: ${n.toLocaleString("en")} points shown. ` +
    (t.n < t.total ? `The whole run has ${t.total.toLocaleString("en")} (one per individual alive and recorded generation), of which ${t.n.toLocaleString("en")} were drawn at random.`
      : "One point per individual alive and recorded generation.") +
    (t.unreadable ? ` ${plural(t.unreadable, "unreadable file")} skipped.` : "");
}

// --- selected point ------------------------------------------------------------
// The population record only has projected genotypes: to analyse a point, the server gives the sampled
// individual (full genotype) with the closest one.
function selectPoint(k) {
  const run = ex.run, sel = tr.sel = k == null ? null : { k, near: null };
  showPoint(); drawTree();
  if (!sel) return;
  const c = run.tree.col;
  api("closest", { path: ex.path, gen: c.gen[k], niche: c.niche[k] }).catch((e) => ({ error: e.message }))
    .then((near) => { if (tr.sel === sel) { sel.near = near; showPoint(); } });   // else: outdated
}
function showPoint() {
  const sel = tr.sel, near = sel?.near, row = (l, v) => `<div><span>${l}</span><b>${v}</b></div>`;
  $("tsel").classList.toggle("hidden", !sel);
  $("tshow").classList.toggle("hidden", !near || !!near.error);
  if (!sel) return;
  $("tseldetails").innerHTML = pointDetails(sel.k);
  $("tnear").innerHTML = !near ? `<div>searching…</div>` : near.error ? `<div>${esc(near.error)}</div>` :
    row("sample", `gen ${near.gen}`) + row("descriptor", near.descriptor.map((v) => v.toFixed(3)).join(", ")) + row("niche", near.niche) +
    (near.same ? row("genotype", "same individual") : row("genetic distance", num(+near.distance.toPrecision(3))) + row("median distance", num(+near.median.toPrecision(3))));
}
$("tunselect").addEventListener("click", () => selectPoint(null));
$("tshow").addEventListener("click", () => {
  const { gen, index } = tr.sel.near, from = ex.i, to = ex.run.gens.indexOf(gen);
  if (to < 0) return;   // sample saved after the run was opened
  tr.back = { from, to }; ex.i = to; ex.want = { gen, index };
  $("tshow").blur(); setView("map");
});

// --- events --------------------------------------------------------------------
function pointDetails(k) {
  const c = ex.run.tree.col, row = (l, v) => `<div><span>${l}</span><b>${v}</b></div>`;
  return row("generation", c.gen[k]) + row("descriptor", `${c.d0[k].toFixed(3)}, ${c.d1[k].toFixed(3)}`) + row("fitness", num(c.fitness[k])) +
    row("age", c.age[k]) + row("niche", c.niche[k]) + row("PC1, 2, 3", [c.pc1, c.pc2, c.pc3].map((p) => num(+p[k].toPrecision(3))).join(", "));
}
function hoverTree(k, mx, my) {
  const tip = $("xtip");
  if (k !== tr.hover) { tr.hover = k; drawTree(); }
  tip.classList.toggle("hidden", k == null); if (k == null) return;
  tip.innerHTML = pointDetails(k);
  const cv = $("xtree");
  tip.style.left = `${mx + 14 + tip.offsetWidth > cv.clientWidth ? mx - 14 - tip.offsetWidth : mx + 14}px`;
  tip.style.top = `${Math.max(0, Math.min(cv.clientHeight - tip.offsetHeight, my - tip.offsetHeight / 2))}px`;
}
function pickTree(mx, my) {   // the point nearest to the camera within 5 px, or null
  let k = null, best = Infinity;
  const p = tr.pos, n = treeCount(), m = tr.mvp, W = tcv.clientWidth / 2, H = tcv.clientHeight / 2;
  const [a, b, c, d, e, f, g, h] = [m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13]], [q, r, s, t] = [m[3], m[7], m[11], m[15]];
  for (let i = 0, j = 0; i < n; i++, j += 3) {   // `project`, inlined: called for every point at every mouse move
    const x = p[j], y = p[j + 1], z = p[j + 2], w = q * x + r * y + s * z + t;
    if (w <= 0 || w >= best) continue;
    const dx = ((a * x + b * y + c * z + d) / w + 1) * W - mx, dy = (1 - (e * x + f * y + g * z + h) / w) * H - my;
    if (dx * dx + dy * dy <= 25) { best = w; k = i; }
  }
  return k;
}
const tcv = $("xtree");
tcv.addEventListener("pointerdown", (e) => {
  tr.drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, moved: false, pan: e.shiftKey || e.button > 0 };
  tcv.setPointerCapture(e.pointerId); hoverTree(null);
});
tcv.addEventListener("pointermove", (e) => {
  if (!tr.mvp || tr.shown !== ex.run?.tree) return;
  const r = tcv.getBoundingClientRect(), d = tr.drag, c = tr.cam;
  if (!d) return hoverTree(pickTree(e.clientX - r.left, e.clientY - r.top), e.clientX - r.left, e.clientY - r.top);
  if (!d.moved && Math.hypot(e.clientX - d.x0, e.clientY - d.y0) < 4) return;   // still a click
  d.moved = true;
  const dx = e.clientX - d.x, dy = e.clientY - d.y;
  d.x = e.clientX; d.y = e.clientY;
  if (d.pan) {
    const { right, up } = cameraAxes(), s = c.dist / (1.1 * Math.min(r.width, r.height));   // the target follows the pointer
    for (let k = 0; k < 3; k++) c.target[k] += s * (dy * up[k] - dx * right[k]);
  } else {
    c.yaw -= dx * 0.008; c.pitch = Math.max(-1.57, Math.min(1.57, c.pitch + dy * 0.008));
  }
  drawTree();
});
tcv.addEventListener("pointerup", (e) => {   // a click: select the point, or unselect
  const d = tr.drag, r = tcv.getBoundingClientRect();
  tr.drag = null;
  if (d && !d.moved && !d.pan && tr.mvp && tr.shown === ex.run?.tree) selectPoint(pickTree(e.clientX - r.left, e.clientY - r.top));
});
tcv.addEventListener("pointercancel", () => { tr.drag = null; });
tcv.addEventListener("pointerleave", () => hoverTree(null));
tcv.addEventListener("contextmenu", (e) => e.preventDefault());
tcv.addEventListener("wheel", (e) => {
  e.preventDefault();
  tr.cam.dist = Math.max(0.1, Math.min(20, tr.cam.dist * Math.exp(e.deltaY * (e.deltaMode ? 0.03 : 0.0015))));
  hoverTree(null); drawTree();
}, { passive: false });
tcv.addEventListener("dblclick", () => { resetCamera(); drawTree(); });
$("treset").addEventListener("click", () => { resetCamera(); drawTree(); });
for (const id of ["taxes", "tcolor"]) $(id).addEventListener("change", (e) => { e.target.blur(); tr.shown = null; hoverTree(null); drawTree(); });
$("tsize").addEventListener("input", drawTree);
new ResizeObserver(drawTree).observe($("xmapbox"));
