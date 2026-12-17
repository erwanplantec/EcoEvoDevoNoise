"""Developmental noise structuring the mutational distribution: in some species (the ones climbing the narrow corridor
on the left of the maze), the mutational distribution changes significantly when the developmental noise is set to 0.
plots/baseline_long/noise_structuring.

    uv run python -m scripts.figures.noise_structuring candidates [--seeds 0 ...] [--gens 100000] [--n 1024]
    uv run python -m scripts.figures.noise_structuring rank [--top 20]
    uv run python -m scripts.figures.noise_structuring figure [--pick 5,100000,269] [--n 4096]

candidates: every individual of the samples records at --gens (32 per sample in baseline_long), N evaluations per
condition, common random numbers between M0 and M(0) (src/analysis/noise_counterfactual.py):
    D0     the genotype developed N times with the run's noise s_d0 (developmental distribution)
    M0     N mutants (s_m0 of the run), each developed once with s_d0 (mutational distribution)
    M(0)   the same mutants (same directions), developed without developmental noise
    M0'    N other mutants, developed with s_d0: an independent replicate of M0, the sampling floor
Cached in <run>/CACHE (descriptors (B, 4, N, 2), with gen, niche, descriptor of each individual).
Distributions compared on a fine grid (FINE x FINE cells over the maze, finer than the 128 CVT cells used elsewhere,
which merge the corridor into a few cells): JS(M(0), M0) against the replicate JS(M0', M0). Corridor axis: std of y
of M0 / M(0) (spread along the corridor) and std of x of D0 (horizontal spread of the developmental distribution).

rank: the individuals with the largest excess JS(M(0), M0) - JS(M0', M0), with their region.

figure: (A) individuals (--pick seed,gen,niche ..., one row each, default PICKS; re-evaluated with --n per condition, cached in
<run>/noise_structuring_<gen>_<niche>.npz) on the left part of the maze: developmental distribution, mutational
distribution, mutational distribution without developmental noise. (B) all the candidates: excess JS by region,
corridor vs the rest of the maze.
"""
import argparse
import copy

import numpy as np

from src.analysis.noise_counterfactual import entropy_bits, js_bits
from src.figures.theme import DATA

EXP = "baseline_long"
GENS = (100_000,)
N = 1024
BATCH = 32
CACHE = "noise_structuring.npz"
CONDITIONS = ("D0", "M0", "M(0)", "M0'")        # (dev factor, mut factor, key): see the docstring
FINE = 50                                        # cells per side of the fine grid
PICKS = ((5, 100_000, 488), (5, 100_000, 144))     # seed, gen, niche: among the largest excess JS of the corridor
N_DENSE = 4096
CHUNK = 1024
BIN = 0.004                     # descriptors pooled on this grid (markers)
MARKER = (2.0, 0.9)             # px: a point alone, increase per doubling of the number of points
ZOOM = dict(x=(0.0, 0.45), y=(0.0, 0.9))     # left part of the maze: start room and corridor
PANEL_W, GAP, SCATTER = 104, 8, 230          # px
TOP, BOTTOM, LEFT = 36, 36, 8
ROW_GAP = 40                                 # px between example rows (room for the JS)


def corridor(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Left column of the standard maze above the start room: left of the vertical wall x = 0.25, from the top of the
    start room to the wall (0, 0.8)-(0.25, 0.75)."""
    return (x < 0.25) & (y > 0.3) & (y < 0.8 - 0.05 * x / 0.25)


def region(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.where(corridor(x, y), "corridor", np.where((x < 0.25) & (y <= 0.3), "start", "rest"))


def fine_counts(xy: np.ndarray, n: int = FINE) -> np.ndarray:
    """(..., k, 2) descriptors -> (..., n * n) counts on a regular grid over [0, 1]^2."""
    i = np.clip((xy * n).astype(int), 0, n - 1)
    cells = i[..., 0] * n + i[..., 1]
    flat = cells.reshape(-1, cells.shape[-1])
    out = np.stack([np.bincount(c, minlength=n * n) for c in flat])
    return out.reshape(cells.shape[:-1] + (n * n,))


def make_fn(run, n: int):
    """jitted (genotypes (B, ...), s_d0 (B,), keys (B,), parent descriptors (B, 2)) -> descriptors (B, 4, n, 2)."""
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    from src.analysis.noise_counterfactual import noise_field
    from src.experiment import make_algo

    task, policy = run.experiment.task, run.experiment.policy
    field = noise_field(policy)
    _, statics = eqx.partition(policy, eqx.is_array)
    _, mutation_fn, _ = make_algo(run.config)
    sm0 = float(run.config["mutation"]["sigma_mut"])

    def evaluate(genotype, sd, sm, key, infos):
        task_cf = copy.copy(task)
        task_cf.prms_to_policy = lambda prms: eqx.tree_at(lambda p: getattr(p, field), eqx.combine(prms, statics),
                                                          sd, is_leaf=lambda x: x is None)
        mutate = eqx.tree_at(lambda m: m.sigma_mut, mutation_fn, sm)
        key_mut, key_eval = jr.split(key)
        mutants = jax.vmap(mutate, in_axes=(None, 0, None))(genotype, jr.split(key_mut, n), None)
        _, descriptors, _ = jax.vmap(task_cf.eval, in_axes=(0, 0, None))(mutants, jr.split(key_eval, n), infos)
        return descriptors

    def one(genotype, sd0, key, parent_bd):
        infos = {"parent_bd": parent_bd}
        k, k_rep = jr.split(key)
        return jnp.stack([evaluate(genotype, sd0, 0.0, k, infos),          # D0
                          evaluate(genotype, sd0, sm0, k, infos),          # M0
                          evaluate(genotype, 0.0 * sd0, sm0, k, infos),    # M(0): same keys as M0
                          evaluate(genotype, sd0, sm0, k_rep, infos)])     # M0': other keys

    return jax.jit(jax.vmap(one))


def candidates(run_dir, gens, n: int, corridor_only: bool = False):
    """Evaluate every sampled individual at `gens`, cached in <run>/CACHE."""
    path = run_dir / CACHE
    if path.exists():
        with np.load(path) as f:
            if f["xy"].shape[2] == n and set(gens) <= set(f["gen"].tolist()):
                return
    import jax
    import jax.random as jr
    from src.analysis.noise_counterfactual import original_values
    from src.experiment import load_run

    run = load_run(run_dir)
    fn = make_fn(run, n)
    out = {k: [] for k in ("gen", "niche", "descriptor", "xy")}
    for gen in gens:
        r = run.load_sample(gen).repertoire
        niches = np.asarray(r.niche_ids)
        _, rows = np.unique(niches, return_index=True)          # samples are drawn with replacement
        rows = rows[np.isfinite(np.asarray(r.fitnesses)[rows])]
        if corridor_only:
            rows = rows[corridor(*np.asarray(r.descriptors)[rows].T)]
        if len(rows) == 0:
            continue
        sd0, _ = original_values(run.config, run.experiment.policy, r.genotypes)
        for s in range(0, len(rows), BATCH):
            idx = rows[s:s + BATCH]
            pad = np.concatenate([idx, np.full(BATCH - len(idx), idx[-1])])
            g = jax.tree.map(lambda x: np.asarray(x)[pad], r.genotypes)
            keys = jax.vmap(lambda i: jr.fold_in(jr.fold_in(jr.key(5), gen), i))(niches[pad])
            xy = np.asarray(fn(g, np.asarray(sd0, np.float32)[pad], keys, np.asarray(r.descriptors)[pad]))
            out["xy"].append(xy[:len(idx)].astype(np.float32))
            out["gen"].append(np.full(len(idx), gen)), out["niche"].append(niches[idx])
            out["descriptor"].append(np.asarray(r.descriptors)[idx])
            print(f"{run_dir.name} generation {gen}: {s + len(idx)} / {len(rows)}", flush=True)
    np.savez_compressed(path, **{k: np.concatenate(v) for k, v in out.items()})


def scores(seeds) -> dict[str, np.ndarray]:
    """One row per cached individual: seed, gen, niche, descriptor, region, JS (fine grid) and spreads."""
    rows = {k: [] for k in ("seed", "gen", "niche", "descriptor", "js_nonoise", "js_rep", "H_D0", "H_M0", "H_M00",
                            "sy_M0", "sy_M00", "sx_D0")}
    for s in seeds:
        path = DATA / EXP / f"seed_{s}" / CACHE
        if not path.exists():
            continue
        with np.load(path) as f:
            xy, gen, niche, desc = f["xy"], f["gen"], f["niche"], f["descriptor"]
        c = fine_counts(xy)                                                     # (B, 4, FINE^2)
        rows["seed"].append(np.full(len(gen), s)), rows["gen"].append(gen), rows["niche"].append(niche)
        rows["descriptor"].append(desc)
        rows["js_nonoise"].append(js_bits(c[:, 2], c[:, 1])), rows["js_rep"].append(js_bits(c[:, 3], c[:, 1]))
        rows["H_D0"].append(entropy_bits(c[:, 0])), rows["H_M0"].append(entropy_bits(c[:, 1]))
        rows["H_M00"].append(entropy_bits(c[:, 2]))
        rows["sy_M0"].append(xy[:, 1, :, 1].std(-1)), rows["sy_M00"].append(xy[:, 2, :, 1].std(-1))
        rows["sx_D0"].append(xy[:, 0, :, 0].std(-1))
    d = {k: np.concatenate(v) for k, v in rows.items()}
    d["region"] = region(*d["descriptor"].T)
    d["excess"] = d["js_nonoise"] - d["js_rep"]
    return d


def rank(seeds, top: int):
    d = scores(seeds)
    print(f"{len(d['seed'])} individuals")
    for reg in ("corridor", "start", "rest"):
        m = d["region"] == reg
        print(f"{reg:9s} n={m.sum():4d}  JS no noise {np.median(d['js_nonoise'][m]):.3f}  replicate "
              f"{np.median(d['js_rep'][m]):.3f}  excess {np.median(d['excess'][m]):.3f} "
              f"(> 0 in {np.mean(d['excess'][m] > 0):.0%})  sy M0/M(0) {np.median(d['sy_M0'][m] / d['sy_M00'][m]):.2f}"
              f"  sx D0 {np.median(d['sx_D0'][m]):.3f}")
    order = np.argsort(-d["excess"])[:top]
    print("seed gen niche   x     y    region    JS0   JSrep  H_D0  H_M0  H_M(0)  sy M0 / M(0)  sx D0")
    for i in order:
        print(f"{d['seed'][i]:4d} {d['gen'][i]} {d['niche'][i]:4d} {d['descriptor'][i, 0]:.2f}  "
              f"{d['descriptor'][i, 1]:.2f}  {d['region'][i]:8s}  {d['js_nonoise'][i]:.3f}  {d['js_rep'][i]:.3f}  "
              f"{d['H_D0'][i]:.2f}  {d['H_M0'][i]:.2f}  {d['H_M00'][i]:.2f}  {d['sy_M0'][i]:.3f} / "
              f"{d['sy_M00'][i]:.3f}  {d['sx_D0'][i]:.3f}")


def sheet(seeds, top: int, region_name: str = "corridor", name: str = "noise_structuring_sheet"):
    """Contact sheet of the candidates of `region_name`, largest excess JS first (N evaluations, from the caches):
    mutational distribution (MUT), the same without developmental noise (AQUA), developmental distribution (DEV) on
    top. Panel label: seed,gen,niche (for --pick) and JS(M(0), M0) / replicate."""
    import plotly.graph_objects as go
    from scripts.figures.fig4 import draw_maze
    from src.experiment import load_run
    from src.figures.theme import AQUA, DEV, GRID, INK, MUT, rgba, save
    from webui.explorer import task_geometry

    d = scores(seeds)
    idx = np.flatnonzero(d["region"] == region_name)
    idx = idx[np.argsort(-d["excess"][idx])][:top]
    xys = {}
    for s in np.unique(d["seed"][idx]):
        with np.load(DATA / EXP / f"seed_{s}" / CACHE) as f:
            xys[s] = (f["xy"], f["gen"], f["niche"])
    geometry = task_geometry(load_run(DATA / EXP / f"seed_{d['seed'][0]}").experiment.task)
    zx, zy = ZOOM["x"], ZOOM["y"]
    cols, pw = 8, 150
    ph = pw * (zy[1] - zy[0]) / (zx[1] - zx[0])
    rows, head = -(-len(idx) // cols), 30
    W, H = cols * pw, rows * (ph + head)
    fig = go.Figure(layout=dict(width=W, height=H, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                                paper_bgcolor="white"))       # preview sheet, not a paper figure
    for k, i in enumerate(idx):
        xy, gen, niche = xys[d["seed"][i]]
        j = int(np.flatnonzero((gen == d["gen"][i]) & (niche == d["niche"][i]))[0])
        r, c = divmod(k, cols)
        sfx = "" if k == 0 else str(k + 1)
        y0 = r * (ph + head) + head
        fig.update_layout({f"xaxis{sfx}": dict(range=zx, visible=False, anchor=f"y{sfx}",
                                               domain=[(c * pw + 4) / W, ((c + 1) * pw - 4) / W]),
                           f"yaxis{sfx}": dict(range=zy, visible=False, anchor=f"x{sfx}",
                                               domain=[1 - (y0 + ph) / H, 1 - y0 / H])})
        axes = (f"x{sfx}", f"y{sfx}")
        for cond, color in ((1, MUT), (2, AQUA), (0, DEV)):
            pos, count = np.unique(np.round(xy[j, cond] / BIN) * BIN, axis=0, return_counts=True)
            order = np.argsort(count)
            fig.add_scatter(x=pos[order, 0], y=pos[order, 1], mode="markers", xaxis=axes[0], yaxis=axes[1],
                            hoverinfo="skip", marker=dict(size=(MARKER[0] + MARKER[1] * np.log2(count[order])) * 0.8,
                                                          color=rgba(color, 0.5), line_width=0))
        draw_maze(fig, geometry, axes, width=0.8, start=4)
        fig.add_shape(type="rect", x0=zx[0], x1=zx[1], y0=zy[0], y1=zy[1], xref=axes[0], yref=axes[1],
                      line=dict(color=GRID, width=1), layer="below")
        fig.add_annotation(text=f"<b>{d['seed'][i]},{d['gen'][i]},{d['niche'][i]}</b><br>JS {d['js_nonoise'][i]:.2f}"
                                f" / {d['js_rep'][i]:.2f}", xref=f"{axes[0]} domain", yref=f"{axes[1]} domain",
                           x=0.5, y=1, xanchor="center", yanchor="bottom", showarrow=False,
                           font=dict(size=10, color=INK))
    for t in fig.data:
        t.cliponaxis = True
    save(fig, name, f"data/{EXP}", formats=("png",), scale=2)
    print(f"{len(idx)} panels")


def dense(seed: int, gen: int, niche: int, n: int) -> np.ndarray:
    """(4, n, 2) descriptors of the CONDITIONS for one individual, cached in <run>/noise_structuring_<gen>_<niche>.npz."""
    run_dir = DATA / EXP / f"seed_{seed}"
    path = run_dir / f"noise_structuring_{gen}_{niche}.npz"
    if path.exists():
        with np.load(path) as f:
            if f["xy"].shape[1] == n:
                return f["xy"]
    import jax
    import jax.random as jr
    from src.analysis.noise_counterfactual import original_values
    from src.experiment import load_run

    run = load_run(run_dir)
    r = run.load_sample(gen).repertoire
    row = int(np.flatnonzero(np.asarray(r.niche_ids) == niche)[0])
    sd0, _ = original_values(run.config, run.experiment.policy, r.genotypes)
    fn = make_fn(run, CHUNK)
    g = jax.tree.map(lambda x: np.asarray(x)[[row]], r.genotypes)
    sd, bd = np.asarray(sd0, np.float32)[[row]], np.asarray(r.descriptors)[[row]]
    xy = np.concatenate([np.asarray(fn(g, sd, jr.fold_in(jr.key(9), c)[None], bd))[0] for c in range(n // CHUNK)], 1)
    np.savez_compressed(path, xy=xy)
    return xy


def figure(picks: list[tuple[int, int, int]], n: int, name: str = "noise_structuring"):
    """Left: for each pick (one row), D0, M0 and M(0) on the left part of the maze. Right: JS(M(0), M0) against the
    replicate JS(M0', M0), every candidate, corridor highlighted."""
    import plotly.graph_objects as go
    from scripts.figures.fig4 import draw_maze
    from src.experiment import load_run
    from src.figures.theme import AXIS, AQUA, DEV, GRID, INK, MUT, MUTED, VIOLET, WIDTH, rgba, save
    from webui.explorer import task_geometry

    geometry = task_geometry(load_run(DATA / EXP / "seed_0").experiment.task)
    zx, zy = ZOOM["x"], ZOOM["y"]
    panel_h = PANEL_W * (zy[1] - zy[0]) / (zx[1] - zx[0])
    rows = len(picks)
    height = TOP + BOTTOM + rows * panel_h + (rows - 1) * ROW_GAP
    plot_w = WIDTH - LEFT - 10
    plot_h = height - TOP - BOTTOM
    fig = go.Figure(layout=dict(width=WIDTH, height=height, showlegend=False,
                                margin=dict(l=LEFT, r=10, t=TOP, b=BOTTOM, autoexpand=False)))
    columns = ((0, DEV, "Developmental"), (1, MUT, "Mutational"), (2, AQUA, "Mutational,<br>no dev. noise"))
    k = 0
    for r, (seed, gen, niche) in enumerate(picks):
        xy = dense(seed, gen, niche, n)
        c = fine_counts(xy)
        js0, jsr = js_bits(c[2], c[1]), js_bits(c[3], c[1])
        print(f"seed {seed} gen {gen} niche {niche}: JS(M(0), M0) {js0:.3f}, replicate {jsr:.3f}; H D0 "
              f"{entropy_bits(c[0]):.2f}, M0 {entropy_bits(c[1]):.2f}, M(0) {entropy_bits(c[2]):.2f} bits")
        y0 = r * (panel_h + ROW_GAP)
        for j, (cond, color, title) in enumerate(columns):
            k += 1
            sfx = "" if k == 1 else str(k)
            x0 = j * (PANEL_W + GAP)
            fig.update_layout({f"xaxis{sfx}": dict(range=zx, visible=False, anchor=f"y{sfx}",
                                                   domain=[x0 / plot_w, (x0 + PANEL_W) / plot_w]),
                               f"yaxis{sfx}": dict(range=zy, visible=False, anchor=f"x{sfx}",
                                                   domain=[1 - (y0 + panel_h) / plot_h, 1 - y0 / plot_h])})
            axes = (f"x{sfx}", f"y{sfx}")
            fig.add_shape(type="rect", x0=zx[0], x1=zx[1], y0=zy[0], y1=zy[1], xref=axes[0], yref=axes[1],
                          line=dict(color=GRID, width=1), layer="below")
            pos, count = np.unique(np.round(xy[cond] / BIN) * BIN, axis=0, return_counts=True)
            order = np.argsort(count)
            fig.add_scatter(x=pos[order, 0], y=pos[order, 1], mode="markers", xaxis=axes[0], yaxis=axes[1],
                            hoverinfo="skip", marker=dict(size=MARKER[0] + MARKER[1] * np.log2(count[order]),
                                                          color=rgba(color, 0.5), line_width=0))
            draw_maze(fig, geometry, axes, width=1.0, start=5)
            for t in fig.data[-len(geometry["walls"]) - 1:]:
                t.cliponaxis = True
            if r == 0:
                fig.add_annotation(text=title, xref=f"{axes[0]} domain", yref=f"{axes[1]} domain", x=0.5, y=1,
                                   xanchor="center", yanchor="bottom", yshift=4, showarrow=False,
                                   font=dict(size=11, color=INK))
            if cond == 2:
                fig.add_annotation(text=f"JS = {js0:.2f} bits<br>(replicate {jsr:.2f})", xref=f"{axes[0]} domain",
                                   yref=f"{axes[1]} domain", x=0.5, y=0, xanchor="center", yanchor="top", yshift=-4,
                                   showarrow=False, font=dict(size=10, color=MUTED))

    # all the candidates
    d = scores(range(10))
    k += 1
    sfx = str(k)
    x0 = 3 * (PANEL_W + GAP) + 60
    side = min(SCATTER, plot_w - x0)
    top = (plot_h - side) / 2
    hi = float(max(d["js_nonoise"].max(), d["js_rep"].max())) * 1.05
    axis = dict(range=[0, hi], showgrid=False, zeroline=False, linecolor=AXIS, ticks="outside", tickfont_size=10,
                title_font_size=11, dtick=0.1)
    fig.update_layout({f"xaxis{sfx}": dict(axis, anchor=f"y{sfx}", domain=[x0 / plot_w, (x0 + side) / plot_w],
                                           title_text="JS(M0', M0): replicate (bits)"),
                       f"yaxis{sfx}": dict(axis, anchor=f"x{sfx}", domain=[1 - (top + side) / plot_h, 1 - top / plot_h],
                                           title_text="JS(M no noise, M0) (bits)", title_standoff=4)})
    fig.add_scatter(x=[0, hi], y=[0, hi], mode="lines", line=dict(color=MUTED, width=1, dash="dot"),
                    xaxis=f"x{sfx}", yaxis=f"y{sfx}", hoverinfo="skip")
    for reg, color, label in (("rest", MUTED, "elsewhere"), ("start", MUTED, None), ("corridor", VIOLET, "corridor")):
        m = d["region"] == reg
        fig.add_scatter(x=d["js_rep"][m], y=d["js_nonoise"][m], mode="markers", xaxis=f"x{sfx}", yaxis=f"y{sfx}",
                        marker=dict(size=3.5 if reg == "corridor" else 2.5,
                                    color=rgba(color, 0.8 if reg == "corridor" else 0.3), line_width=0),
                        hovertemplate=f"{reg}<extra></extra>")
        if label:
            above = np.mean(d["js_nonoise"][m] > d["js_rep"][m])
            fig.add_annotation(text=f"{label}: {above:.0%} above", xref=f"x{sfx} domain", yref=f"y{sfx} domain",
                               x=0.03, y=0.97 if reg == "corridor" else 0.89, xanchor="left", yanchor="top",
                               showarrow=False, font=dict(size=10, color=color))
    save(fig, name, f"data/{EXP}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["candidates", "rank", "sheet", "figure"])
    p.add_argument("--exp", default=EXP)
    p.add_argument("--corridor-only", action="store_true", help="candidates: only the corridor individuals")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--gens", type=int, nargs="+", default=list(GENS))
    p.add_argument("--n", type=int, default=N)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--pick", nargs="+", default=None, help="seed,gen,niche (several: one row each)")
    p.add_argument("--name", default="noise_structuring")
    args = p.parse_args()
    EXP = args.exp
    if args.what == "candidates":
        for s in args.seeds:
            candidates(DATA / EXP / f"seed_{s}", args.gens, args.n, args.corridor_only)
    elif args.what == "rank":
        rank(args.seeds, args.top)
    elif args.what == "sheet":
        sheet(args.seeds, args.top)
    else:
        picks = [tuple(map(int, p.split(","))) for p in (args.pick or [",".join(map(str, q)) for q in PICKS])]
        figure(picks, args.n if args.n != N else N_DENSE, args.name)
