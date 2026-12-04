"""Phylogeny of the species of species_map.py: plots/baseline_short/seed_9/species_phylogeny.

    uv run python -m scripts.figures.species_phylogeny

Exact ancestry from the genealogy record: the ancestors of the members of each species are followed back generation
by generation (as in species_distributions.py). Two species split at the last generation at which they still have an
ancestor in common. The tree is the average linkage of these split times (they are not exactly ultrametric: species
are sets of individuals, a lineage can leave descendants in several of them); the cophenetic correlation is printed.
Leaves: the species at the last generation, dot area = individuals (distinct, last K generations).
"""
import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import squareform

from scripts.figures.species_distributions import ancestors, labels_by_generation
from scripts.figures.species_map import K, RUN, densities, species_colors
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import INK, MUTED, WIDTH, figure, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

WARMUP = 500
ROW = 18            # px per species


def split_times(lineage: dict[int, np.ndarray]) -> np.ndarray:
    """(species, species): last generation at which each pair has a common ancestor (diagonal: last generation)."""
    gens = sorted(lineage, reverse=True)
    n = len(lineage[gens[0]])
    split = np.full((n, n), -1)
    for g in gens:
        m = lineage[g].astype(float)
        shared = (m @ m.T > 0) & (split < 0)
        split[shared] = g
    return split


if __name__ == "__main__":
    run = load_run(RUN)
    geometry = task_geometry(run.experiment.task)
    data = pooled_species(run.dir, K)
    labels = data["labels"]
    last = len(run.genealogy["occupied"]) - 1
    n = labels.max() + 1
    colors = species_colors(densities(data["descriptors"], labels, geometry["walls"], 0.02))
    lineage = ancestors(run.genealogy, labels_by_generation(run, data, last), n, range(last + 1))
    split = split_times(lineage)
    if (split < 0).any():
        raise ValueError("some species have no common ancestor (extinct population in between?)")

    distance = last - split
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance), "average")
    print(f"cophenetic correlation {cophenet(tree, squareform(distance))[0]:.3f}; first split at generation "
          f"{split.min()}")
    d = dendrogram(tree, no_plot=True)
    sizes = np.bincount(labels[labels >= 0])

    height = 40 + n * ROW + 40
    fig = figure("Generation", None, width=WIDTH, height=height, showlegend=False,
                 margin=dict(l=20, r=150, t=20, b=40),
                 xaxis=dict(range=[0, last * 1.01], tickvals=list(range(0, last + 1, 1000)),
                            ticktext=["0"] + [f"{k}k" for k in range(1, last // 1000 + 1)]),
                 yaxis=dict(visible=False, range=[-5, 10 * n + 5]))
    fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")
    fig.add_annotation(text="warmup", x=WARMUP / 2, y=1, yref="paper", yanchor="top", showarrow=False,
                       font=dict(size=11, color=MUTED))
    for xs, ys in zip(d["dcoord"], d["icoord"]):        # scipy: icoord = leaf axis, dcoord = height (distance)
        fig.add_scatter(x=[last - x for x in xs], y=ys, mode="lines", line=dict(color=INK, width=1.2),
                        hoverinfo="skip")
    root = tree[-1, 2]
    fig.add_scatter(x=[0, last - root], y=[np.mean(d["icoord"][-1][1:3])] * 2, mode="lines",
                    line=dict(color=INK, width=1.2), hoverinfo="skip")
    leaves = np.array(d["leaves"])
    y = 5 + 10 * np.arange(n)
    fig.add_scatter(x=[last] * n, y=y, mode="markers+text", text=[f"  Species {s} ({sizes[s]})" for s in leaves],
                    textposition="middle right", textfont=dict(size=11, color=INK), cliponaxis=False,
                    marker=dict(color=[colors[s] for s in leaves], size=4 + 10 * np.sqrt(sizes[leaves] / sizes.max()),
                                line_width=0))
    save(fig, "species_phylogeny", RUN)
