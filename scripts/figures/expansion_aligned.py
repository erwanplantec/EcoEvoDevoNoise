"""Entropies along the surviving lineages of one run, beyond the corridor vs in it: plots/<run>/expansion_lineages[_zoom].

    uv run python -m scripts.figures.expansion_aligned [--run data/baseline_short/seed_9] [--cut 1200] [--share 0.5]

Needs <run>/sample_entropies.npz (scripts/sample_entropies.py) and a population record at every generation.
Lineages (exact, genealogy record): the clades founded at --cut (lineage_groups_entropies.clades) that survive to the
end; expanding: those with more than --share of their occupancy after the cut beyond the corridor (`beyond_corridor` of
counterfactual_matrices.py: upper-right chamber and top corridor).
    expanding  members of the expanding clades from the cut on, direct ancestors of their founders before
    others     same for the other surviving clades
    trunk      ancestors of the founders of both (before their split)
Clades that die out, and side branches before the cut, are left out. The two lines start from the last trunk
point. Marks: split (last generation with a common ancestor), arrival (first generation at which the expanding lineage
has an occupant beyond the corridor), t0 (first generation after the warmup with N_FRONT occupied niches beyond the
corridor, by any lineage: the first wave).
Top: H(D) (DEV) and H(M) (MUT) of the sampled individuals of each lineage, mean per bin of --bin generations, band:
standard error of the mean; solid: expanding, short dashes: others. Bottom: occupied niches beyond the corridor, all
lineages (grey) and held by the expanding clades from the cut on (black). _zoom: generations ZOOM.
"""
import argparse

import numpy as np
from plotly.subplots import make_subplots

from scripts.figures.counterfactual_matrices import beyond_corridor
from scripts.figures.lineage_groups_entropies import clades
from src.experiment import load_run
from src.figures.theme import DEV, INK, MUT, MUTED, WIDTH, rgba, save

WARMUP = 500
N_FRONT = 5
ZOOM = (400, 2500)
DASH = {0: "4px,3px", 1: "solid", 2: "solid"}
GROUPS = {1: "Expanding lineage", 0: "Other lineages"}
ROWS = {"H_dev": ("Developmental", DEV), "H_mut": ("Mutational", MUT)}


def lineages(genealogy: dict, beyond: np.ndarray, cut: int, share: float) -> np.ndarray:
    """(generations, niches): 1 expanding, 0 other surviving lineages, 2 trunk, -1 none (see the docstring)."""
    occ, parent = genealogy["occupied"], genealogy["parent"]
    lab = clades(genealogy, cut)
    last = len(occ) - 1
    alive = np.unique(lab[last][lab[last] >= 0])
    after = lab[cut:] >= 0
    n = np.bincount(lab[cut:][after], minlength=occ.shape[1])
    k = np.bincount(lab[cut:][after & beyond[cut:]], minlength=occ.shape[1])
    expanding = np.zeros(occ.shape[1], bool)
    expanding[alive] = k[alive] > share * n[alive]
    surviving = np.zeros(occ.shape[1], bool)
    surviving[alive] = True
    print("surviving clades at the cut (share beyond the corridor):",
          {int(c): round(k[c] / n[c], 2) for c in alive})
    out = np.full(occ.shape, -1)
    ok = lab >= 0
    out[ok] = np.where(expanding[lab[ok]], 1, np.where(surviving[lab[ok]], 0, -1))
    out[:cut] = -1
    niches = np.arange(occ.shape[1])
    member = np.stack([occ[cut] & (out[cut] == 0), occ[cut] & (out[cut] == 1)])
    for t in range(cut, -1, -1):
        if t < cut:
            out[t] = np.where(member[0] & member[1], 2, np.where(member[1], 1, np.where(member[0], 0, -1)))
        if t == 0:
            break
        target = np.where(parent[t] >= 0, parent[t], niches)
        prev = np.zeros_like(member)
        for j in range(2):
            prev[j, target[member[j]]] = True
        member = prev & occ[t - 1]
    return out


def make_figure(x_range, centers, stats, gens, front, marks: dict):
    fig = make_subplots(2, 1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.06)
    for key, (_, color) in ROWS.items():
        trunk_mean, trunk_sem = stats[key][2]
        join = np.flatnonzero(~np.isnan(trunk_mean))[-1]
        for j in (2, 1, 0):
            mean, sem = stats[key][j]
            idx = np.flatnonzero(~np.isnan(mean))
            if j < 2:           # start from the last trunk point
                idx = np.concatenate([[join], idx[idx > join]])
                mean, sem = mean.copy(), sem.copy()
                mean[join], sem[join] = trunk_mean[join], trunk_sem[join]
            x, m, s = centers[idx], mean[idx], sem[idx]
            fig.add_scatter(x=list(x) + list(x[::-1]), y=list(m + s) + list((m - s)[::-1]), fill="toself",
                            fillcolor=rgba(color, 0.15), line_width=0, mode="lines", hoverinfo="skip",
                            showlegend=False, row=1, col=1)
            fig.add_scatter(x=x, y=m, mode="lines", showlegend=False, row=1, col=1,
                            line=dict(color=color, width=2 if j else 1.5, dash=DASH[j]))
    fig.add_scatter(x=gens, y=front["all"], mode="lines", showlegend=False, row=2, col=1,
                    line=dict(color="#b0b0b0", width=1))
    fig.add_scatter(x=gens, y=front["expanding"], mode="lines", showlegend=False, row=2, col=1,
                    line=dict(color=INK, width=1.5))
    for r in (1, 2):
        fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below", row=r, col=1)
        for name, g in marks.items():
            fig.add_vline(x=g, line=dict(color=MUTED, width=1, dash="dot"), row=r, col=1)
    for i, (name, g) in enumerate(marks.items()):
        if x_range[0] <= g <= x_range[1]:
            fig.add_annotation(text=f"{name} ({g})", x=g, y=1, xref="x", yref="paper", xanchor="left",
                               yanchor="bottom", yshift=-14 * i, showarrow=False, font=dict(size=10, color=MUTED))
    for name, color in ROWS.values():
        fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=color, width=2), row=1, col=1)
    for j, name in GROUPS.items():
        fig.add_scatter(x=[None], y=[None], mode="lines", name=name, line=dict(color=MUTED, width=2, dash=DASH[j]),
                        row=1, col=1)
    fig.add_annotation(text="Entropy (bits)", x=0, y=1, xref="paper", yref="y domain", xanchor="left",
                       yanchor="bottom", yshift=18, showarrow=False, font=dict(size=13, color=INK))
    fig.add_annotation(text="Niches beyond the corridor", x=0, y=1, xref="paper", yref="y2 domain", xanchor="left",
                       yanchor="bottom", yshift=4, showarrow=False, font=dict(size=11, color=INK))
    fig.update_xaxes(range=list(x_range), showgrid=False)
    fig.update_xaxes(title_text="Generation", row=2, col=1)
    fig.update_layout(width=WIDTH, height=480, margin=dict(l=40, r=10, t=80, b=40),
                      legend=dict(orientation="h", x=1, xanchor="right", y=1.14, yanchor="bottom"))
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="data/baseline_short/seed_9")
    p.add_argument("--bin", type=int, default=25)
    p.add_argument("--cut", type=int, default=1200)
    p.add_argument("--share", type=float, default=0.5)
    args = p.parse_args()

    run = load_run(args.run)
    pop = run.population
    if len(pop["gens"]) != len(run.genealogy["occupied"]):
        raise SystemExit("needs a population record at every generation")
    d = pop["descriptors"]
    beyond = beyond_corridor(d[..., 0], d[..., 1]) & pop["occupied"]
    last = len(beyond) - 1
    lab = lineages(run.genealogy, beyond, args.cut, args.share)
    split = int(np.flatnonzero((lab == 2).any(1))[-1])
    arrival = int(np.flatnonzero((beyond & (lab == 1)).any(1))[0])
    t0 = int(np.flatnonzero((pop["gens"] > WARMUP) & (beyond.sum(1) >= N_FRONT))[0])
    print(f"t0 (first wave) {t0}, split {split}, arrival of the expanding lineage {arrival}")

    with np.load(run.dir / "sample_entropies.npz") as f:
        gen, ind = f["sample_gen"], f["sample_individual"]
        group = lab[gen, f["niche"][ind]]
        values = {k: f[k][ind] for k in ROWS}
    edges = np.arange(0, last + args.bin + 1, args.bin)
    centers = (edges[:-1] + edges[1:]) / 2
    b = np.digitize(gen, edges) - 1
    stats = {k: {} for k in ROWS}
    for k in ROWS:
        for j in (0, 1, 2):
            mean, sem = np.full(len(centers), np.nan), np.full(len(centers), np.nan)
            for i in range(len(centers)):
                v = values[k][(group == j) & (b == i)]
                if len(v) >= 2:
                    mean[i], sem[i] = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            stats[k][j] = (mean, sem)
    print("sample rows:", {name: int((group == j).sum()) for j, name in {**GROUPS, 2: "trunk", -1: "extinct"}.items()})
    expanding_from_cut = (lab == 1) & (np.arange(len(lab)) >= args.cut)[:, None]
    front = {"all": beyond.sum(1), "expanding": np.where(np.arange(len(lab)) >= args.cut,
                                                         (beyond & expanding_from_cut).sum(1), np.nan)}
    marks = {"first wave": t0, "split": split, "arrival": arrival, "cut": args.cut}     # labels staggered downwards

    save(make_figure((0, last), centers, stats, pop["gens"], front, marks), "expansion_lineages", args.run)
    save(make_figure(ZOOM, centers, stats, pop["gens"], front, marks), "expansion_lineages_zoom", args.run)
