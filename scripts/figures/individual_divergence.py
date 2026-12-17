"""Per individual: median developmental vs mutational divergence to the other sampled members of its species, generations
pooled: plots/baseline_long/individual_divergence

    uv run python -m scripts.figures.individual_divergence

As pair_divergence.py with --niches (2048 developments and mutants per individual, D_JS on the run's atomic niches), but
one point per individual with at least one other sampled member of its species in the same generation:
x = median D_JS(d_i, d_j), y = median D_JS(m_i, m_j) over those members j. Panels: groups of generations (GROUPS).
Lines: least-squares fit; printed: per-seed slopes (all generations of a group) and one-sided tests of slope > 0.
"""
from itertools import combinations

import numpy as np
from plotly.subplots import make_subplots
from scipy.stats import linregress, spearmanr, ttest_1samp, wilcoxon

from scripts.figures.individual_niche_coverage_dense import evaluate, evaluator
from scripts.figures.pair_divergence import SOURCE, histogram
from scripts.figures.species_interactions import js
from src.experiment import load_run
from src.figures.theme import CATEGORICAL, HALF, MUTED, save

GROUPS = {"Expansion (generations 1 000, 2 000, 5 000)": (1000, 2000, 5000),
          "Late (generations 90 000, 95 000, 100 000)": (90_000, 95_000, 100_000)}
COLOR = CATEGORICAL[1]


def individuals(seed: int, gens) -> list[tuple]:
    run_dir = f"{SOURCE}/seed_{seed}"
    f = np.load(f"{run_dir}/species_interactions.npz")
    run = load_run(run_dir)
    hist, ev = histogram(np.asarray(run.load_checkpoint().repertoire.centroids)), evaluator(run)
    out = []
    for g in gens:
        t = int(np.flatnonzero(f["gens"] == g)[0])
        dev, mut = evaluate(run, g, ev)
        lab = f["sample_labels"][t]
        _, first = np.unique(f["sample_niches"][t], return_index=True)
        ind = [i for i in first if lab[i] >= 0]
        hd, hm = {i: hist(dev[i]) for i in ind}, {i: hist(mut[i]) for i in ind}
        D, M = {}, {}
        for i, j in combinations(ind, 2):
            if lab[i] == lab[j]:
                D[i, j] = D[j, i] = js(hd[i], hd[j])
                M[i, j] = M[j, i] = js(hm[i], hm[j])
        for i in ind:
            mates = [j for j in ind if j != i and lab[j] == lab[i]]
            if mates:
                out.append((np.median([D[i, j] for j in mates]), np.median([M[i, j] for j in mates]), seed, g, len(mates)))
    return out


if __name__ == "__main__":
    gens = sorted({g for v in GROUPS.values() for g in v})
    rows = np.array([r for s in range(10) for r in individuals(s, gens)], float)
    fig = make_subplots(1, len(GROUPS), shared_yaxes=True, horizontal_spacing=0.04, subplot_titles=list(GROUPS))
    fig.update_layout(width=2 * HALF, height=300, showlegend=False, margin=dict(l=50, r=10, t=30, b=55))
    fig.update_annotations(font_size=11)
    for c, (name, group) in enumerate(GROUPS.items()):
        m = np.isin(rows[:, 3], group)
        x, y, seed = rows[m, 0], rows[m, 1], rows[m, 2]
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#bbbbbb", width=0.8, dash="dot"),
                        hoverinfo="skip", row=1, col=c + 1)
        fig.add_scatter(x=x, y=y, mode="markers", marker=dict(symbol="circle-open", size=4, color=COLOR, opacity=0.5,
                                                              line=dict(width=0.7, color=COLOR)), row=1, col=c + 1)
        f = linregress(x, y)
        xs = np.array([x.min(), x.max()])
        fig.add_scatter(x=xs, y=f.intercept + f.slope * xs, mode="lines", line=dict(color=COLOR, width=2), row=1, col=c + 1)
        sl = np.array([linregress(x[seed == s], y[seed == s]).slope for s in np.unique(seed)
                       if (seed == s).sum() >= 5 and np.ptp(x[seed == s]) > 0])
        print(f"{name}: {m.sum()} individuals; x {x.mean():.2f} ± {x.std():.2f}, y {y.mean():.2f} ± {y.std():.2f}; "
              f"fit y = {f.intercept:.2f} + {f.slope:.2f} x, r = {f.rvalue:.2f}, Spearman {spearmanr(x, y).correlation:.2f}; "
              f"per-seed slopes {sl.mean():.2f} ± {sl.std(ddof=1):.2f}, positive {np.sum(sl > 0)}/{len(sl)}, "
              f"t p = {ttest_1samp(sl, 0, alternative='greater').pvalue:.2g}, "
              f"Wilcoxon p = {wilcoxon(sl, alternative='greater').pvalue:.2g}")
    fig.update_xaxes(range=[0, 1.02], dtick=0.25)
    fig.update_yaxes(range=[0, 1.02], dtick=0.25)
    fig.update_yaxes(title_text="Median D<sub>JS</sub>(<b>m</b><sub>i</sub>, <b>m</b><sub>j</sub>) to conspecifics", row=1, col=1)
    fig.add_annotation(text="Median D<sub>JS</sub>(<b>d</b><sub>i</sub>, <b>d</b><sub>j</sub>) to conspecifics (bits)",
                       x=0.5, y=0, xref="paper", yref="paper", yshift=-42, showarrow=False, font=dict(size=11, color=MUTED))
    save(fig, "individual_divergence", SOURCE)
