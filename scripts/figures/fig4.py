"""Figure 4 (niche and variation): one lineage over time, plots/baseline_short/seed_9/fig4_<lineage>.pdf

    uv run python -m scripts.figures.fig4 --reference 1000 1 --times 568 625 700 800 1000
    uv run python -m scripts.figures.fig4 --species 7 --times 2000 2750 3500 4250 5000

Lineage: the members of a cluster at a reference generation and all their ancestors (exact, genealogy record).
`--species S`: species S of species_map.py (clusters of the K generations up to the last one); `--reference G C`:
cluster C of the K generations up to G (`pooled_species(end=G)`), e.g. a lineage that dies out later. One column per
generation t of `--times` (<= the reference), the cluster of the K generations up to t that holds most of the
ancestors living in those K generations. Rows:
    realized       descriptors of the members of the cluster (black), the rest of the population (grey)
    variation      union of the developmental (DEV) and mutational (MUT, drawn below) distributions of at most
                   MAX_MEMBERS sampled members of the cluster, N_EVALS developments / mutants (developed once) each
    individuals    GRID x GRID small panels, one per sampled member of the cluster (distinct): first row (thick
                   frame), up to GRID direct ancestors of the lineage spread over the K generations (at the
                   reference generation, all members belong to it: picked far apart in descriptor space and all framed); the others,
                   labelled with the generations since their ancestor split from the lineage (`split`), spread from
                   the closest to the most distant relative and sorted;
                   N_INDIVIDUAL developments (DEV) and N_INDIVIDUAL mutants (MUT, below); dot: the individual
Evaluations are cached in <run>/species_distributions.npz (row 2) and <run>/fig4_individuals.npz (row 3).
"""
import argparse

import numpy as np
import plotly.graph_objects as go

from scripts.figures.species_distributions import Evaluator, TIMES, labels_by_generation, sampled
from scripts.figures.species_map import K, RUN
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import DEV, INK, MUT, SURFACE, WIDTH, rgba, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

FORMATS = ("pdf",)
MAX_MEMBERS = 64                # sampled members evaluated per column (row 2)
GRID = 3                        # row 3: GRID x GRID individuals per column
N_INDIVIDUAL = 2048             # developments / mutants of each individual of row 3
DOT, ALPHA = 1.2, 0.2           # row 3: marker size (px) and opacity of the developments / mutants
CONTEXT = "#d4d4d4"             # rest of the population
ROWS = ("Realized", "Variation", "Individuals")
LEFT, RIGHT, TOP, GAP, SUBGAP = 28, 6, 56, 6, 2     # px: row labels, right margin, column titles and arrow,
                                                    # between panels, between the small panels of row 3


def pick(descriptors: np.ndarray, ancestor: np.ndarray, back: np.ndarray | None,
         rng: np.random.Generator) -> tuple[list[int], int]:
    """Rows of GRID x GRID individuals (members in generation order) and how many are ancestors (first ones).
    With `back` (generations since the split from the lineage): up to GRID ancestors evenly spread in time, then
    the others spread from the closest to the most distant relative (nearest to evenly spaced values of `back`,
    sorted). Without (all members in the lineage): farthest point sampling on the descriptors."""
    if back is None:
        chosen = [int(rng.integers(len(descriptors)))]
        dist = np.linalg.norm(descriptors - descriptors[chosen[0]], axis=-1)
        while len(chosen) < min(GRID ** 2, len(descriptors)):
            chosen.append(int(dist.argmax()))
            dist = np.minimum(dist, np.linalg.norm(descriptors - descriptors[chosen[-1]], axis=-1))
        return chosen, 0
    anc, others = np.flatnonzero(ancestor), np.flatnonzero(~ancestor)
    chosen = [int(anc[i]) for i in np.unique(np.linspace(0, len(anc) - 1, GRID).round().astype(int))] if anc.size else []
    n_anc = len(chosen)
    free = others[rng.permutation(len(others))]             # random among equally related members
    picked = []
    if free.size:
        for target in np.linspace(back[free].min(), back[free].max(), GRID ** 2 - GRID if n_anc else GRID ** 2):
            if not free.size:
                break
            j = int(np.abs(back[free] - target).argmin())
            picked.append(int(free[j]))
            free = np.delete(free, j)
    return chosen + sorted(picked, key=lambda i: back[i]), n_anc


def lineage_ancestors(genealogy: dict, gen: int, niches: np.ndarray, to_gen: int) -> dict[int, np.ndarray]:
    """generation g in [to_gen, gen] -> niches at g of the ancestors (or the individuals themselves) of `niches` at
    `gen`, without repeats."""
    out, current = {gen: np.unique(niches)}, np.unique(niches)
    for g in range(gen, to_gen, -1):
        parent = genealogy["parent"][g][current]
        current = np.unique(np.where(parent >= 0, parent, current))
        out[g - 1] = current
    return out


def split(genealogy: dict, lineage: dict[int, np.ndarray], gen: int, niche: int) -> int:
    """Last generation <= gen at which the ancestor (or itself) of the occupant of `niche` at `gen` is in the
    lineage (-1: never, within the lineage's generations)."""
    for g in range(gen, min(lineage) - 1, -1):
        if niche in lineage[g]:
            return g
        parent = genealogy["parent"][g][niche]
        niche = parent if parent >= 0 else niche
    return -1


class Panels:
    """Figure with axes placed in px (origin: top left of the plotting area)."""
    def __init__(self, width: float, height: float, margin: dict):
        self.w, self.h = width - margin["l"] - margin["r"], height - margin["t"] - margin["b"]
        self.fig = go.Figure(layout=dict(width=width, height=height, margin=margin, showlegend=False))
        self.n = 0

    def add(self, x: float, y: float, size: float) -> tuple[str, str]:
        """Square panel of `size` px at (x, y) px; returns its axis ids (x, y), e.g. ("x3", "y3")."""
        self.n += 1
        k = "" if self.n == 1 else str(self.n)
        axis = dict(range=[0, 1], visible=False)
        clip = lambda *v: [min(max(u, 0.0), 1.0) for u in v]         # rounding errors at the edges
        self.fig.update_layout({f"xaxis{k}": dict(axis, domain=clip(x / self.w, (x + size) / self.w), anchor=f"y{k}"),
                                f"yaxis{k}": dict(axis, domain=clip(1 - (y + size) / self.h, 1 - y / self.h),
                                                  anchor=f"x{k}")})
        return f"x{k}", f"y{k}"


def draw_maze(fig, geometry: dict, axes: tuple[str, str], width=1.0, start=5):
    xa, ya = axes
    for x1, y1, x2, y2 in geometry["walls"]:
        fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=width), xaxis=xa, yaxis=ya,
                        cliponaxis=False, hoverinfo="skip")
    fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", xaxis=xa, yaxis=ya,
                    marker=dict(size=start, color=SURFACE, line=dict(color=INK, width=start / 3.5)))


def points(fig, xy: np.ndarray, axes: tuple[str, str], color: str, size: float, alpha: float):
    fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", xaxis=axes[0], yaxis=axes[1], hoverinfo="skip",
                    marker=dict(size=size, color=rgba(color, alpha), line_width=0))


def lineage_figure(columns: list[dict], times: list[int], geometry: dict) -> go.Figure:
    """columns[c]: `context`, `realized`, `dev`, `mut` (points, 2), `individuals`: [(dev, mut, own)] at times[c],
    the first `n_ancestors` of them ancestors of the lineage, the others from the second row of the grid, labelled
    with `back` (generations since the split from the lineage)."""
    n, m = len(times), len(ROWS)
    panel = (WIDTH - LEFT - RIGHT - (n - 1) * GAP) / n
    small = (panel - (GRID - 1) * SUBGAP) / GRID
    p = Panels(WIDTH, TOP + m * panel + (m - 1) * GAP, dict(l=LEFT, r=RIGHT, t=TOP, b=0))
    fig = p.fig
    row_axes = []
    for c, column in enumerate(columns):
        x = c * (panel + GAP)
        axes = p.add(x, 0, panel)
        points(fig, column["context"], axes, CONTEXT, 2, 1)
        points(fig, column["realized"], axes, INK, 2.5, 0.6)
        draw_maze(fig, geometry, axes)
        fig.add_annotation(text=f"{times[c]:,}".replace(",", " "), x=0.5, y=1, xanchor="center", yanchor="bottom",
                           xref=f"{axes[0]} domain", yref=f"{axes[1]} domain", yshift=2, showarrow=False,
                           font=dict(size=11, color=INK))
        if c == 0:
            row_axes.append(axes)
        axes = p.add(x, panel + GAP, panel)
        points(fig, column["mut"], axes, MUT, 2, 0.2)
        points(fig, column["dev"], axes, DEV, 2, 0.2)
        draw_maze(fig, geometry, axes)
        if c == 0:
            row_axes.append(axes)
        for k, ((dev, mut, own), back) in enumerate(zip(column["individuals"], column["back"])):
            i = k if k < column["n_ancestors"] or not column["n_ancestors"] else GRID + k - column["n_ancestors"]
            axes = p.add(x + (i % GRID) * (small + SUBGAP), 2 * (panel + GAP) + (i // GRID) * (small + SUBGAP), small)
            points(fig, mut, axes, MUT, DOT, ALPHA)
            points(fig, dev, axes, DEV, DOT, ALPHA)
            draw_maze(fig, geometry, axes, width=0.5, start=3)
            fig.add_scatter(x=own[:1], y=own[1:], mode="markers", xaxis=axes[0], yaxis=axes[1],
                            marker=dict(size=4, color=INK, line=dict(color=SURFACE, width=0.5)))
            fig.add_shape(type="rect", x0=0, y0=0, x1=1, y1=1, xref=f"{axes[0]} domain", yref=f"{axes[1]} domain",
                          line=dict(color=INK, width=1.5 if k < column["n_ancestors"] else 0.5))
            if k >= column["n_ancestors"]:
                fig.add_annotation(text=str(back), x=1, y=1, xref=f"{axes[0]} domain", yref=f"{axes[1]} domain",
                                   xanchor="right", yanchor="top", xshift=-1, yshift=-1, showarrow=False,
                                   font=dict(size=7, color=INK))
            if c == 0 and i == GRID:
                row_axes.append(axes)
    for (xa, ya), name in zip(row_axes, ROWS):
        fig.add_annotation(text=name, x=0, y=0.5, xref="paper", yref=f"{ya} domain", xanchor="right", xshift=-6,
                           textangle=-90, showarrow=False, font=dict(size=11, color=INK))
    y_arrow = 1 + 26 / p.h
    fig.add_annotation(x=1, y=y_arrow, ax=-p.w, ay=0, xref="paper", yref="paper", showarrow=True, arrowhead=2,
                       arrowsize=1, arrowwidth=1.2, arrowcolor=INK, text="")
    fig.add_annotation(text="Generation", x=0.5, y=y_arrow, xref="paper", yref="paper", yanchor="bottom", yshift=2,
                       showarrow=False, font=dict(size=11, color=INK))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--species", type=int, help="species of species_map.py")
    group.add_argument("--reference", type=int, nargs=2, metavar=("GEN", "CLUSTER"),
                       help="cluster CLUSTER of pooled_species(end=GEN)")
    parser.add_argument("--times", type=int, nargs="+", default=TIMES, help="generations of the columns")
    parser.add_argument("--seed", type=int, default=0, help="first individual of row 3 when no ancestor is sampled")
    args = parser.parse_args()

    run = load_run(RUN)
    geometry = task_geometry(run.experiment.task)
    ref_gen, ref_cluster = (run.population["gens"][-1], args.species) if args.species is not None else args.reference
    ref_gen = int(ref_gen)
    times = sorted(args.times)
    if times[-1] > ref_gen:
        raise SystemExit(f"--times must not go past the reference generation {ref_gen}")
    clusters = {t: pooled_species(run.dir, K, end=t) for t in sorted({*times, ref_gen})}
    labels = {t: labels_by_generation(run, data, t) for t, data in clusters.items()}

    # lineage: members at the last generation of the window where the reference cluster has some
    ref_labels = labels[ref_gen]
    last = max(g for g in range(ref_gen - K + 1, ref_gen + 1) if (ref_labels[g] == ref_cluster).any())
    lineage = lineage_ancestors(run.genealogy, last, np.flatnonzero(ref_labels[last] == ref_cluster),
                                0)          # back to the start, for `split`

    samples, evaluate, single = {}, Evaluator(run), Evaluator(run, N_INDIVIDUAL, "fig4_individuals.npz")
    rng, draw = np.random.default_rng(0), np.random.default_rng(args.seed)
    columns = []
    for t in times:
        if t == ref_gen:
            cluster = ref_cluster
        else:
            found = np.concatenate([labels[t][g][lineage[g]] for g in range(t - K + 1, t + 1) if g in lineage])
            found = found[found >= 0]
            if not found.size:
                raise SystemExit(f"generation {t}: no ancestor is in a cluster")
            cluster = int(np.bincount(found).argmax())
        members = sampled(run, labels[t], cluster, t, samples)      # distinct individuals
        ancestor = np.array([t < ref_gen and samples[g].repertoire.niche_ids[i] in lineage.get(g, ())
                             for g, i in members])
        back = None if t == ref_gen else np.array([g - split(run.genealogy, lineage, g,
                                                             samples[g].repertoire.niche_ids[i]) for g, i in members])
        rows, n_ancestors = pick(np.array([samples[g].repertoire.descriptors[i] for g, i in members]), ancestor, back,
                                 draw if back is not None else np.random.default_rng(args.seed))  # own draw
        if t == ref_gen:                # all members belong to the lineage: all framed
            n_ancestors = len(rows)
        back = [0] * len(rows) if back is None else [int(back[r]) for r in rows]
        chosen = [members[i] for i in rows]
        if len(members) > MAX_MEMBERS:
            members = [members[i] for i in np.sort(rng.choice(len(members), MAX_MEMBERS, False))]
        dev, mut = evaluate(members, samples)
        individuals = [(*single([(g, i)], samples), samples[g].repertoire.descriptors[i]) for g, i in chosen]
        in_cluster = clusters[t]["labels"] == cluster
        columns.append(dict(context=clusters[t]["descriptors"][~in_cluster],
                            realized=clusters[t]["descriptors"][in_cluster], dev=dev, mut=mut,
                            individuals=individuals, n_ancestors=n_ancestors, back=back))
        print(f"generation {t}: cluster {cluster} of {in_cluster.sum()} individuals, {len(members)} evaluated; "
              f"{ancestor.sum()} ancestors sampled; individuals {chosen}, generations since the split {back}", flush=True)
    evaluate.save()
    single.save()
    name = f"species-{args.species}" if args.species is not None else f"cluster-{ref_cluster}_gen-{ref_gen}"
    save(lineage_figure(columns, times, geometry), f"fig4_{name}", RUN, FORMATS)
