"""H(D) and H(M) over time in the expanding lineages vs the others, one plot: plots/<exp>/lineage_groups_entropies.

    uv run python -m scripts.figures.lineage_groups_entropies --exp baseline --cut 1500
    uv run python -m scripts.figures.lineage_groups_entropies --exp baseline_long --cut 1500 --log-scale --share 0.3

Needs <run>/sample_entropies.npz (scripts/sample_entropies.py) for every seed.
Lineages (exact, genealogy record): every occupant at the cut generation founds a clade; every later individual belongs
to the clade of its ancestor at the cut. A clade is expanding if more than --share (default 0.5) of its occupancy after the cut
(population record) is beyond the corridor (`beyond_corridor` of counterfactual_matrices.py: upper-right chamber and top
corridor). Before the cut, an individual belongs to a group if it is an ancestor (or the individual itself) of members
of that group only at the cut; ancestors of both groups (the common trunk) are left out.
Values: the sampled individuals (sample_entropies.npz, each at every generation where it is sampled), mean per seed
and group in bins of generations (BIN, or log-spaced bins with --log-scale; the cut is a bin edge); line: mean over
the seeds having the group in the bin, band: std. Before the cut: one line of all the sampled individuals (the common
trunk), from whose last point both groups start. Colors: DEV / MUT; solid: expanding lineages, short dashes: others.
"""
import argparse

import numpy as np

from scripts.figures.counterfactual_matrices import beyond_corridor
from src.experiment import find_runs, load_run
from src.figures.theme import DEV, HALF, MUT, MUTED, add_band, figure, legend_on_top, save

GROUPS = ("Other lineages", "Expanding lineages")
DASH = ("4px,3px", "solid")                             # line style of each group
ROWS = {"H_dev": ("Developmental", DEV), "H_mut": ("Mutational", MUT)}
BIN = 500
N_LOG_BINS = 22         # after the cut (log scale); 2 before
SHARE = 0.5


def clades(genealogy: dict, cut: int) -> np.ndarray:
    """(generations, niches): niche at `cut` of the ancestor of each occupant after the cut, -1 elsewhere."""
    occ, parent = genealogy["occupied"], genealogy["parent"]
    out = np.full(occ.shape, -1)
    out[cut] = np.where(occ[cut], np.arange(occ.shape[1]), -1)
    for g in range(cut + 1, len(occ)):
        out[g] = np.where(parent[g] >= 0, out[g - 1][np.maximum(parent[g], 0)], out[g - 1])
        out[g][~occ[g]] = -1
    return out


def groups(run, cut: int, threshold: float = SHARE) -> tuple[np.ndarray, dict]:
    """(generations, niches) group of each occupant (0 other, 1 expanding, -1 none / both) and the share beyond the
    corridor of each surviving clade."""
    gen, pop = run.genealogy, run.population
    lab = clades(gen, cut)
    gs = pop["gens"][pop["gens"] > cut]
    rows = np.searchsorted(pop["gens"], gs)
    L, occ, d = lab[gs], pop["occupied"][rows], pop["descriptors"][rows]
    occ = occ & (L >= 0)
    n = np.bincount(L[occ], minlength=lab.shape[1])
    k = np.bincount(L[occ & beyond_corridor(d[..., 0], d[..., 1])], minlength=lab.shape[1])
    share = {int(c): k[c] / n[c] for c in np.flatnonzero(n)}
    expanding = np.array([share.get(c, 0) > threshold for c in range(lab.shape[1])])
    out = np.full(lab.shape, -1)
    after = lab >= 0
    out[after] = expanding[lab[after]].astype(int)
    # before the cut: ancestors of one group only
    occupied, parent = gen["occupied"], gen["parent"]
    niches = np.arange(lab.shape[1])
    member = np.stack([occupied[cut] & ~expanding, occupied[cut] & expanding])     # (2, niches)
    for g in range(cut, 0, -1):
        target = np.where(parent[g] >= 0, parent[g], niches)
        prev = np.zeros_like(member)
        for j in range(2):
            prev[j, target[member[j]]] = True
        member = prev & occupied[g - 1]
        out[g - 1] = np.where(member[1] & ~member[0], 1, np.where(member[0] & ~member[1], 0, -1))
    return out, share


def binned(run, group: np.ndarray, edges: np.ndarray) -> dict[str, np.ndarray]:
    """key -> (3, bins) mean of the sampled individuals (NaN where none): other, expanding, all of them."""
    with np.load(run.dir / "sample_entropies.npz") as f:
        gen, ind = f["sample_gen"], f["sample_individual"]
        g = group[gen, f["niche"][ind]]
        values = {k: f[k][ind] for k in ROWS}
    b = np.digitize(gen, edges) - 1
    out = {k: np.full((3, len(edges) - 1), np.nan) for k in ROWS}
    for j in range(3):
        for i in range(len(edges) - 1):
            sel = ((g == j) if j < 2 else np.ones_like(g, bool)) & (b == i)
            if sel.any():
                for k in ROWS:
                    out[k][j, i] = values[k][sel].mean()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default="baseline")
    p.add_argument("--cut", type=int, default=1500)
    p.add_argument("--log-scale", action="store_true")
    p.add_argument("--share", type=float, default=SHARE)
    args = p.parse_args()

    source = f"data/{args.exp}"
    runs = [load_run(r) for r in find_runs(source)]
    last = len(runs[0].genealogy["occupied"]) - 1
    start = 500 if args.log_scale else 0
    if args.log_scale:
        edges = np.concatenate([np.geomspace(start, args.cut, 3)[:-1], np.geomspace(args.cut, last + 1, N_LOG_BINS + 1)])
    else:
        edges = np.unique(np.concatenate([np.arange(0, args.cut, BIN), np.arange(args.cut, last + BIN + 1, BIN)]))
    edges = edges.astype(float)
    per_seed = []
    for run in runs:
        group, share = groups(run, args.cut, args.share)
        print(f"{run.dir.name}: clades at {args.cut} -> share beyond the corridor "
              f"{ {c: round(float(s), 2) for c, s in sorted(share.items(), key=lambda x: -x[1]) if s > 0} }")
        per_seed.append(binned(run, group, edges))
    centers = np.sqrt(edges[:-1] * edges[1:]) if args.log_scale and start > 0 else (edges[:-1] + edges[1:]) / 2
    before = edges[1:] <= args.cut

    ticks = [g for g in (500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000) if g <= last]
    xaxis = dict(type="log", range=np.log10([start, last]).tolist(), tickvals=ticks,
                 ticktext=[f"{g / 1000:g}k" if g >= 1000 else str(g) for g in ticks]) \
        if args.log_scale else dict(range=[0, last])
    fig = figure("Generation", "Entropy (bits)", width=round(1.3 * HALF), height=320, xaxis=xaxis)
    for key, (_, color) in ROWS.items():
        y = np.stack([s[key] for s in per_seed])           # (seeds, 3, bins)
        mean, std = np.nanmean(y, 0), np.nanstd(y, 0)
        trunk = before & ~np.isnan(mean[2])
        add_band(fig, centers[trunk], mean[2, trunk], (mean - std)[2, trunk], (mean + std)[2, trunk], color)
        join = np.flatnonzero(trunk)[-1]                    # last point before the cut
        for j in range(2):
            ok = ~before & ~np.isnan(mean[j])
            idx = np.concatenate([[join], np.flatnonzero(ok)])
            m, sd = np.where(np.arange(len(centers)) == join, mean[2], mean[j]), \
                np.where(np.arange(len(centers)) == join, std[2], std[j])
            add_band(fig, centers[idx], m[idx], (m - sd)[idx], (m + sd)[idx], color, line_dash=DASH[j])
    fig.add_vline(x=args.cut, line=dict(color=MUTED, width=1, dash="dot"))
    fig.add_annotation(text="cut", x=np.log10(args.cut) if args.log_scale else args.cut, y=1, yref="paper",
                       yanchor="bottom", xanchor="left", showarrow=False, font=dict(size=10, color=MUTED))
    # legend: colors for the distributions, line styles for the groups
    for name, color in ROWS.values():
        fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=color, width=2))
    for j in (1, 0):
        fig.add_scatter(x=[None], y=[None], mode="lines", name=GROUPS[j],
                        line=dict(color=MUTED, width=2, dash=DASH[j]))
    save(legend_on_top(fig), "lineage_groups_entropies", source)
