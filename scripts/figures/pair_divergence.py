"""Developmental vs mutational divergence of pairs of individuals over time: plots/baseline_long/pair_divergence

    uv run python -m scripts.figures.pair_divergence [--gens 1000 2000 5000 20000 100000] [--seeds ...] [--sparse]
                                                     [--niches]

Individuals: the distinct sampled individuals of a generation (samples/gen-G) with a species, i.e. an HDBSCAN cluster
of the population record (cache of species_interactions.py). Their distributions: N = 2048 developments and 2048
mutants each (`evaluate` of individual_niche_coverage_dense.py, cached in <run>/individual_niche_coverage_<G>_2048.npz;
evaluated if missing); --sparse: the 64 of the species_interactions.py cache instead. Every pair of individuals of the
same seed and generation: D_JS (bits) between their developmental distributions (x) and between their mutational
distributions (y), on the 128 cells of src/qd/evaluation.py, or with --niches on the run's atomic niches (its CVT
centroids, 512: the grain at which offspring compete). Intra: both in the same species; inter: different species.
Lines: least-squares fit of y on x for each class. One panel per generation. Printed: the fit on all pairs and a
one-sided test of the slope > 0 on the per-seed slopes (pairs share individuals and seeds: not independent).
"""
import argparse
from itertools import combinations

import numpy as np
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree
from scipy.stats import linregress, ttest_1samp, wilcoxon

from scripts.figures.species_interactions import js
from src.figures.theme import CATEGORICAL, MUTED, WIDTH, save
from src.qd.evaluation import discretizations

SOURCE = "data/baseline_long"
CLASSES = (("inter", "Inter-species", CATEGORICAL[0], "x-thin-open"),
           ("intra", "Intra-species", CATEGORICAL[1], "circle-open"))


def histogram(points: np.ndarray):
    tree = cKDTree(points)
    return lambda xy: np.bincount(tree.query(np.clip(np.asarray(xy, float).reshape(-1, 2), 0, 1))[1],
                                  minlength=tree.n) / len(xy)


def pairs(seed: int, gens, sparse: bool, niches: bool) -> dict[int, list]:
    run_dir = f"{SOURCE}/seed_{seed}"
    f = np.load(f"{run_dir}/species_interactions.npz")
    run = None
    if not sparse or niches:
        from src.experiment import load_run
        run = load_run(run_dir)
    hist = histogram(np.asarray(run.load_checkpoint().repertoire.centroids) if niches
                     else np.asarray(discretizations[0]))
    if not sparse:
        from scripts.figures.individual_niche_coverage_dense import evaluate, evaluator
        ev = evaluator(run)
    out = {}
    for g in gens:
        t = int(np.flatnonzero(f["gens"] == g)[0])
        dev, mut = (f["dev"][t], f["mut"][t]) if sparse else evaluate(run, g, ev)
        _, first = np.unique(f["sample_niches"][t], return_index=True)       # distinct individuals
        ind = [i for i in first if f["sample_labels"][t][i] >= 0]
        hd, hm = {i: hist(dev[i]) for i in ind}, {i: hist(mut[i]) for i in ind}
        out[g] = [(js(hd[i], hd[j]), js(hm[i], hm[j]), f["sample_labels"][t][i] == f["sample_labels"][t][j], seed)
                  for i, j in combinations(ind, 2)]
        print(f"seed {seed}, generation {g}: {len(ind)} individuals", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gens", type=int, nargs="+", default=[1000, 2000, 5000, 20_000, 100_000])
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--niches", action="store_true")
    a = p.parse_args()
    rows = {g: [] for g in a.gens}
    for s in a.seeds:
        for g, r in pairs(s, a.gens, a.sparse, a.niches).items():
            rows[g] += r
    n = len(a.gens)
    fig = make_subplots(1, n, shared_yaxes=True, horizontal_spacing=0.025,
                        subplot_titles=[f"Generation {g:,}".replace(",", " ") for g in a.gens])
    fig.update_layout(width=WIDTH, height=230, margin=dict(l=45, r=5, t=25, b=75),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.38, font_size=10))
    fig.update_annotations(font_size=11)
    for c, g in enumerate(a.gens):
        r = np.array(rows[g], float)
        x, y, intra, seed = r[:, 0], r[:, 1], r[:, 2].astype(bool), r[:, 3]
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#bbbbbb", width=0.8, dash="dot"),
                        showlegend=False, hoverinfo="skip", row=1, col=c + 1)
        for key, name, color, symbol in CLASSES:
            m = intra if key == "intra" else ~intra
            fig.add_scatter(x=x[m], y=y[m], mode="markers", name=name, showlegend=c == 0, legendgroup=key,
                            marker=dict(symbol=symbol, size=2.5, color=color, opacity=0.3,
                                        line=dict(width=0.5, color=color)), row=1, col=c + 1)
            if m.sum() > 2:
                f = linregress(x[m], y[m])
                xs = np.array([x[m].min(), x[m].max()])
                fig.add_scatter(x=xs, y=f.intercept + f.slope * xs, mode="lines", showlegend=c == 0,
                                name=f"{name}, least-squares fit", legendgroup=key,
                                line=dict(color=color, width=2), row=1, col=c + 1)
                sl = np.array([linregress(x[m & (seed == s)], y[m & (seed == s)]).slope for s in np.unique(seed)
                               if (m & (seed == s)).sum() >= 5 and np.ptp(x[m & (seed == s)]) > 0])
                print(f"generation {g}, {name}: {m.sum()} pairs; d {x[m].mean():.2f} ± {x[m].std():.2f}, "
                      f"m {y[m].mean():.2f} ± {y[m].std():.2f}; fit y = {f.intercept:.2f} + {f.slope:.2f} x, "
                      f"r = {f.rvalue:.2f}; m > d: {np.mean(y[m] > x[m]):.0%}; per-seed slopes {sl.mean():.2f} ± "
                      f"{sl.std(ddof=1):.2f}, positive {np.sum(sl > 0)}/{len(sl)}, t p = "
                      f"{ttest_1samp(sl, 0, alternative='greater').pvalue:.2g}, Wilcoxon p = "
                      f"{wilcoxon(sl, alternative='greater').pvalue:.2g}")
    fig.update_xaxes(range=[0, 1.02], dtick=0.5, title_text=None)
    fig.update_yaxes(range=[0, 1.02], dtick=0.5)
    fig.update_yaxes(title_text="D<sub>JS</sub>(<b>m</b><sub>i</sub>, <b>m</b><sub>j</sub>)", row=1, col=1)
    fig.add_annotation(text="D<sub>JS</sub>(<b>d</b><sub>i</sub>, <b>d</b><sub>j</sub>) (bits)", x=0.5, y=0,
                       xref="paper", yref="paper", yshift=-38, showarrow=False, font=dict(size=11, color=MUTED))
    save(fig, "pair_divergence" + ("_sparse" if a.sparse else "") + ("_niches" if a.niches else ""), SOURCE)
