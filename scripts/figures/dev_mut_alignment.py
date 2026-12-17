"""Alignment of the developmental and mutational distributions: angle between their principal axes of variation in
descriptor space. plots/<exp>/dev_mut_alignment{,_examples}.png.

    uv run python -m scripts.figures.dev_mut_alignment compute [--exp baseline] [--seeds 0 ...] [--gens-per-seed 10]
    uv run python -m scripts.figures.dev_mut_alignment figure [--exp baseline] [--min-elongation 3] [--examples 32]

compute: per seed, GENS_PER_SEED sample generations drawn at random (seeded, generation 0 left out), every distinct
individual of these samples; K developments (D, the run's noise) and K mutants (M, the run's mutation, each developed
once), as the distributions of src/qd/evaluation.py. Descriptors cached in <run>/CACHE (gen, niche, descriptor,
dev / mut (B, K, 2)).
Alignment: first principal axis (eigenvector of the largest eigenvalue of the 2 x 2 covariance) of D and of M; angle
between the two axes in [0, 90] degrees (90: orthogonal). For random axes the angle is uniform on [0, 90].
Elongation: lambda_1 / lambda_2 of each distribution; the axis of a round distribution means nothing, so the histogram
keeps the individuals whose D and M both have elongation >= --min-elongation (all of them in a lighter histogram).
figure: histogram of the angles; examples: the individuals with the largest angles (least aligned, among the kept
ones), D drawn above M, principal axes as segments (+-2 std), label seed,gen,niche and angle.
"""
import argparse

import numpy as np

from src.figures.theme import DATA

EXP = "baseline"
K = 256
GENS_PER_SEED = 10
BATCH = 32
CACHE = "dev_mut_alignment.npz"
MIN_ELONGATION = 3.0


def compute(run_dir, n_gens: int, k: int):
    path = run_dir / CACHE
    if path.exists():
        with np.load(path) as f:
            if f["dev"].shape[1] == k and len(np.unique(f["gen"])) >= n_gens:
                return
    import jax
    import jax.random as jr
    from src.experiment import load_run, make_algo

    run = load_run(run_dir)
    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    def one(genotype, key, parent_bd):
        k_dev, k_mut, k_eval = jr.split(key, 3)
        infos = {"parent_bd": parent_bd}
        _, dev, _ = jax.vmap(task.eval, (None, 0, None))(genotype, jr.split(k_dev, k), infos)
        mutants = jax.vmap(mutation_fn, (None, 0, None))(genotype, jr.split(k_mut, k), None)
        _, mut, _ = jax.vmap(task.eval, (0, 0, None))(mutants, jr.split(k_eval, k), infos)
        return dev, mut

    fn = jax.jit(jax.vmap(one))
    seed = int(run_dir.name[5:])
    gens = np.sort(np.random.default_rng(seed).choice([g for g in run.samples if g > 0], n_gens, replace=False))
    out = {n: [] for n in ("gen", "niche", "descriptor", "dev", "mut")}
    for gen in gens:
        r = run.load_sample(int(gen)).repertoire
        niches = np.asarray(r.niche_ids)
        _, rows = np.unique(niches, return_index=True)
        rows = rows[np.isfinite(np.asarray(r.fitnesses)[rows])]
        for s in range(0, len(rows), BATCH):
            idx = rows[s:s + BATCH]
            pad = np.concatenate([idx, np.full(BATCH - len(idx), idx[-1])])
            g = jax.tree.map(lambda x: np.asarray(x)[pad], r.genotypes)
            keys = jax.vmap(lambda i: jr.fold_in(jr.fold_in(jr.key(13), int(gen)), i))(niches[pad])
            d, m = (np.asarray(x)[:len(idx)] for x in fn(g, keys, np.asarray(r.descriptors)[pad]))
            out["dev"].append(d), out["mut"].append(m)
            out["gen"].append(np.full(len(idx), gen)), out["niche"].append(niches[idx])
            out["descriptor"].append(np.asarray(r.descriptors)[idx])
        print(f"{run_dir.name} generation {gen}: {len(rows)} individuals", flush=True)
    np.savez_compressed(path, **{n: np.concatenate(v) for n, v in out.items()})


def axes(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """xy (B, K, 2) -> principal axis (B, 2), eigenvalues (B, 2) (largest first), mean (B, 2)."""
    mean = xy.mean(1)
    c = xy - mean[:, None]
    cov = np.einsum("bki,bkj->bij", c, c) / (xy.shape[1] - 1)
    w, v = np.linalg.eigh(cov)                       # ascending
    return v[:, :, 1], w[:, ::-1], mean


def load(exp: str, seeds) -> dict[str, np.ndarray]:
    d = {n: [] for n in ("seed", "gen", "niche", "descriptor", "dev", "mut")}
    for s in seeds:
        path = DATA / exp / f"seed_{s}" / CACHE
        if not path.exists():
            continue
        with np.load(path) as f:
            for n in ("gen", "niche", "descriptor", "dev", "mut"):
                d[n].append(f[n])
            d["seed"].append(np.full(len(f["gen"]), s))
    d = {n: np.concatenate(v) for n, v in d.items()}
    (ad, wd, md), (am, wm, mm) = axes(d["dev"]), axes(d["mut"])
    d["angle"] = np.degrees(np.arccos(np.clip(np.abs((ad * am).sum(1)), 0, 1)))
    d["axis_dev"], d["axis_mut"], d["w_dev"], d["w_mut"], d["mean_dev"], d["mean_mut"] = ad, am, wd, wm, md, mm
    eps = 1e-12
    d["elong_dev"], d["elong_mut"] = wd[:, 0] / (wd[:, 1] + eps), wm[:, 0] / (wm[:, 1] + eps)
    return d


def histogram(d: dict, keep: np.ndarray, exp: str, min_elongation: float):
    from src.figures.theme import GRID, INK, MUTED, VIOLET, HALF, figure, save
    fig = figure(x="Angle between D and M principal axes (°)", y="Individuals",
                 width=HALF, height=280, xaxis=dict(range=[0, 90], dtick=15), bargap=0.05, barmode="overlay",
                 legend=dict(x=0, xanchor="left", y=1, yanchor="top"))
    bins = dict(start=0, end=90, size=5)
    fig.add_histogram(x=d["angle"], xbins=bins, marker_color=GRID, name=f"all ({len(keep)})")
    fig.add_histogram(x=d["angle"][keep], xbins=bins, marker_color=VIOLET,
                      name=f"both elongated ≥ {min_elongation:g} ({keep.sum()})")
    n_bins = 18
    fig.add_hline(y=keep.sum() / n_bins, line=dict(color=MUTED, width=1, dash="dot"))   # uniform (random axes)
    save(fig, "dev_mut_alignment", f"data/{exp}", formats=("pdf", "png"))
    return fig


def examples(d: dict, idx: np.ndarray, exp: str, name: str = "dev_mut_alignment_examples"):
    """Contact sheet: whole maze, M then D on top, principal axes (+-2 std) through the means."""
    import plotly.graph_objects as go
    from scripts.figures.fig4 import draw_maze
    from src.experiment import load_run
    from src.figures.theme import DEV, GRID, INK, MUT, rgba, save
    from webui.explorer import task_geometry

    geometry = task_geometry(load_run(DATA / exp / f"seed_{d['seed'][0]}").experiment.task)
    cols, pw, head = 8, 170, 30
    rows = -(-len(idx) // cols)
    W, H = cols * pw, rows * (pw + head)
    fig = go.Figure(layout=dict(width=W, height=H, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                                paper_bgcolor="white"))       # preview sheet, not a paper figure
    for k, i in enumerate(idx):
        r, c = divmod(k, cols)
        sfx = "" if k == 0 else str(k + 1)
        y0 = r * (pw + head) + head
        fig.update_layout({f"xaxis{sfx}": dict(range=[0, 1], visible=False, anchor=f"y{sfx}",
                                               domain=[(c * pw + 4) / W, ((c + 1) * pw - 4) / W]),
                           f"yaxis{sfx}": dict(range=[0, 1], visible=False, anchor=f"x{sfx}",
                                               domain=[1 - (y0 + pw - 8) / H, 1 - y0 / H])})
        ax = (f"x{sfx}", f"y{sfx}")
        fig.add_shape(type="rect", x0=0, x1=1, y0=0, y1=1, xref=ax[0], yref=ax[1], line=dict(color=GRID, width=1),
                      layer="below")
        for kind, color in (("mut", MUT), ("dev", DEV)):
            xy = d[kind][i]
            fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", xaxis=ax[0], yaxis=ax[1], hoverinfo="skip",
                            marker=dict(size=3, color=rgba(color, 0.45), line_width=0))
        for kind, color in (("mut", MUT), ("dev", DEV)):
            m, a, s = d[f"mean_{kind}"][i], d[f"axis_{kind}"][i], 2 * np.sqrt(d[f"w_{kind}"][i, 0])
            fig.add_scatter(x=[m[0] - s * a[0], m[0] + s * a[0]], y=[m[1] - s * a[1], m[1] + s * a[1]],
                            mode="lines", xaxis=ax[0], yaxis=ax[1], hoverinfo="skip",
                            line=dict(color=color, width=2.5))
        draw_maze(fig, geometry, ax, width=0.8, start=4)
        fig.add_annotation(text=f"<b>{d['seed'][i]},{d['gen'][i]},{d['niche'][i]}</b><br>{d['angle'][i]:.0f}°, "
                                f"elong. D {d['elong_dev'][i]:.0f} M {d['elong_mut'][i]:.0f}",
                           xref=f"{ax[0]} domain", yref=f"{ax[1]} domain", x=0.5, y=1, xanchor="center",
                           yanchor="bottom", showarrow=False, font=dict(size=10, color=INK))
    for t in fig.data:
        t.cliponaxis = True
    save(fig, name, f"data/{exp}", formats=("png",), scale=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["compute", "figure"])
    p.add_argument("--exp", default=EXP)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--gens-per-seed", type=int, default=GENS_PER_SEED)
    p.add_argument("--k", type=int, default=K)
    p.add_argument("--min-elongation", type=float, default=MIN_ELONGATION)
    p.add_argument("--examples", type=int, default=32)
    args = p.parse_args()
    if args.what == "compute":
        for s in args.seeds:
            compute(DATA / args.exp / f"seed_{s}", args.gens_per_seed, args.k)
    else:
        d = load(args.exp, args.seeds)
        keep = (d["elong_dev"] >= args.min_elongation) & (d["elong_mut"] >= args.min_elongation)
        a = d["angle"]
        print(f"{len(a)} individuals; angle median {np.median(a):.1f}° (uniform: 45); kept {keep.sum()}: median "
              f"{np.median(a[keep]):.1f}°, > 60°: {np.mean(a[keep] > 60):.0%}, < 30°: {np.mean(a[keep] < 30):.0%}")
        histogram(d, keep, args.exp, args.min_elongation)
        idx = np.flatnonzero(keep)
        examples(d, idx[np.argsort(-a[idx])][:args.examples], args.exp)
