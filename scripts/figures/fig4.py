"""Panels of Figure 4 (niche and variation), saved separately in plots/baseline_short/seed_9/.

    uv run python -m scripts.figures.fig4 [--species 2] [--individual I]

lineage   one species (`--species`, numbered as in species_map.py) and its ancestors (same tracing as
          species_distributions.py) at generations `--times` (default TIMES), in 3 rows: realized (descriptors of the members, the rest of the
          population in grey), developmental (union of the developmental distributions of at most MAX_INDIVIDUALS
          sampled members, N_EVALS developments each), mutational (same, N_EVALS mutants each). The dashed square on
          the last mutational panel is the area of the zoom.
zoom      one sampled member of the species at the last generation (`--individual`: its rank among the sampled
          members evaluated for the lineage panel; default: the one closest to the median descriptor of the species),
          N_ZOOM developments (DEV) and N_ZOOM mutants (MUT), over the mutational distribution of the species (grey:
          union of the mutational distributions of its members, as in the last mutational panel). Star: the
          individual itself.
Evaluations are cached in <run>/species_distributions.npz (lineage) and <run>/fig4_zoom.npz (zoom).
"""
import argparse

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.figures.species_distributions import (Evaluator, MAX_INDIVIDUALS, N_EVALS, TIMES, ancestors, axis,
                                                   labels_by_generation, sampled)
from scripts.figures.species_map import K, RUN
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import DEV, INK, MUT, MUTED, SURFACE, WIDTH, figure, rgba, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

SPECIES = 2
FORMATS = ("pdf",)
N_ZOOM = 512                    # developments / mutants of the zoomed individual
CONTEXT = "#d4d4d4"             # rest of the population
ROWS = ("Realized", "Developmental", "Mutational")
LEFT, TOP, GAP = 28, 56, 6      # px: row labels, column titles and arrow, between panels
MARGIN = 0.03                   # around the zoomed area, in maze units
ZOOM_HEIGHT = 250               # px


def draw_maze(fig, geometry: dict, row=None, col=None, width=1, clip=False):
    for x1, y1, x2, y2 in geometry["walls"]:
        fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=width), row=row, col=col,
                        cliponaxis=clip, hoverinfo="skip")
    fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", row=row, col=col,
                    marker=dict(size=5, color=SURFACE, line=dict(color=INK, width=1.5)))


def lineage_figure(columns: list[dict], times: list[int], geometry: dict,
                   box: tuple[float, float, float, float]) -> go.Figure:
    """columns[c]: `context`, `realized`, `dev`, `mut` (points, 2) at times[c]."""
    n = len(times)
    panel = (WIDTH - LEFT - (n - 1) * GAP) / n
    fig = make_subplots(len(ROWS), n, horizontal_spacing=GAP / (WIDTH - LEFT),
                        vertical_spacing=GAP / (3 * panel + 2 * GAP))
    fig.update_layout(width=WIDTH, height=TOP + 3 * panel + 2 * GAP, showlegend=False,
                      margin=dict(l=LEFT, r=0, t=TOP, b=0))
    for c, column in enumerate(columns):
        for r, (key, color, size, alpha) in enumerate((("realized", INK, 2.5, 0.6), ("dev", DEV, 2, 0.2),
                                                       ("mut", MUT, 2, 0.2))):
            if r == 0:
                xy = column["context"]
                fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", row=1, col=c + 1, hoverinfo="skip",
                                marker=dict(size=2, color=CONTEXT, line_width=0))
            xy = column[key]
            fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", row=r + 1, col=c + 1,
                            marker=dict(size=size, color=rgba(color, alpha), line_width=0))
            draw_maze(fig, geometry, r + 1, c + 1)
        fig.add_annotation(text=f"{times[c]:,}".replace(",", " "), x=0.5, y=1, xanchor="center", yanchor="bottom",
                           xref=f"{axis('x', c)} domain", yref="y domain", yshift=2, showarrow=False,
                           font=dict(size=11, color=INK))
    for r, name in enumerate(ROWS):
        fig.add_annotation(text=name, x=0, y=0.5, xref="paper", yref=f"{axis('y', r * n)} domain", xanchor="right",
                           xshift=-6, textangle=-90, showarrow=False, font=dict(size=11, color=INK))
    y_arrow = 1 + 26 / (3 * panel + 2 * GAP)
    fig.add_annotation(x=1, y=y_arrow, ax=-(WIDTH - LEFT), ay=0, xref="paper", yref="paper", showarrow=True,
                       arrowhead=2, arrowsize=1, arrowwidth=1.2, arrowcolor=INK, text="")
    fig.add_annotation(text="Generation", x=0.5, y=y_arrow, xref="paper", yref="paper", yanchor="bottom", yshift=2,
                       showarrow=False, font=dict(size=11, color=INK))
    x0, y0, x1, y1 = box
    fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, row=3, col=n, line=dict(color=INK, width=1, dash="dot"))
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[0, 1], visible=False)
    return fig


def zoom_figure(species_mut: np.ndarray, dev: np.ndarray, mut: np.ndarray, own: np.ndarray, geometry: dict,
                box: tuple[float, float, float, float]) -> go.Figure:
    """Same scale on both axes: the plot is ZOOM_HEIGHT px high, its width follows the box."""
    x0, y0, x1, y1 = box
    width = ZOOM_HEIGHT * (x1 - x0) / (y1 - y0)
    legend = 4 * 16
    fig = figure(width=max(width, 170) + 8, height=ZOOM_HEIGHT + 8 + legend, margin=dict(l=4, r=4, t=4, b=4 + legend),
                 legend=dict(x=0, xanchor="left", y=0, yanchor="top", itemsizing="constant", font=dict(size=10)))
    fig.add_scatter(x=species_mut[:, 0], y=species_mut[:, 1], mode="markers", name="Species, mutational",
                    marker=dict(size=3, color=CONTEXT, line_width=0))
    for xy, color, name in ((mut, MUT, "Individual, mutational"), (dev, DEV, "Individual, developmental")):
        fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", name=name,
                        marker=dict(size=3, color=rgba(color, 0.45), line_width=0))
    fig.add_scatter(x=own[:1], y=own[1:], mode="markers", name="Individual",
                    marker=dict(size=11, symbol="star", color=INK, line=dict(color=SURFACE, width=1)))
    n = len(fig.data)
    draw_maze(fig, geometry, width=1.5, clip=True)
    for trace in fig.data[n:]:
        trace.showlegend = False
    fig.update_xaxes(range=[x0, x1], visible=False, domain=[0, min(1, width / max(width, 170))])
    fig.update_yaxes(range=[y0, y1], visible=False)
    fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=INK, width=1, dash="dot"))
    return fig


def bounds(points: np.ndarray) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1): the central 96% of `points` on each axis, plus MARGIN, inside [0, 1]^2."""
    low, high = np.quantile(points, [0.02, 0.98], axis=0)
    low, high = np.clip(low - MARGIN, 0, 1), np.clip(high + MARGIN, 0, 1)
    return (*low, *high)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--species", type=int, default=SPECIES)
    p.add_argument("--individual", type=int, default=None)
    p.add_argument("--times", type=int, nargs="+", default=TIMES, help="generations of the columns")
    args = p.parse_args()

    run = load_run(RUN)
    geometry = task_geometry(run.experiment.task)
    clusters = {t: pooled_species(run.dir, K, end=t) for t in args.times}
    labels = {t: labels_by_generation(run, data, t) for t, data in clusters.items()}
    last = max(args.times)
    lineage = ancestors(run.genealogy, labels[last], clusters[last]["labels"].max() + 1, args.times)
    samples, evaluate, rng = {}, Evaluator(run), np.random.default_rng(0)
    columns = []
    for t in args.times:
        if t == last:
            cluster = args.species
        else:
            of_ancestors = labels[t][t][lineage[t][args.species]]
            of_ancestors = of_ancestors[of_ancestors >= 0]
            if not of_ancestors.size:
                raise SystemExit(f"generation {t}: no ancestor of species {args.species} is in a cluster")
            cluster = np.bincount(of_ancestors).argmax()
        individuals = sampled(run, labels[t], cluster, t, samples)
        if len(individuals) > MAX_INDIVIDUALS:
            individuals = [individuals[i] for i in np.sort(rng.choice(len(individuals), MAX_INDIVIDUALS, False))]
        in_cluster = clusters[t]["labels"] == cluster
        dev, mut = evaluate(individuals, samples)
        columns.append(dict(context=clusters[t]["descriptors"][~in_cluster],
                            realized=clusters[t]["descriptors"][in_cluster], dev=dev, mut=mut))
        print(f"generation {t}: cluster {cluster} of {in_cluster.sum()} individuals, {len(individuals)} evaluated",
              flush=True)
    evaluate.save()

    # zoom: one of the members evaluated at the last generation
    descriptors = np.array([samples[g].repertoire.descriptors[i] for g, i in individuals])
    if args.individual is None:
        args.individual = int(np.linalg.norm(descriptors - np.median(columns[-1]["realized"], 0), axis=1).argmin())
    chosen = individuals[args.individual]
    zoom = Evaluator(run, N_ZOOM, "fig4_zoom.npz")
    dev, mut = zoom([chosen], samples)
    zoom.save()
    print(f"zoom: individual {args.individual} (generation {chosen[0]}, row {chosen[1]}) at {descriptors[args.individual]}")
    box = bounds(np.concatenate([columns[-1]["mut"], dev, mut]))
    save(lineage_figure(columns, args.times, geometry, box), f"fig4_lineage_species-{args.species}", RUN, FORMATS)
    save(zoom_figure(columns[-1]["mut"], dev, mut, descriptors[args.individual], geometry, box),
         f"fig4_zoom_species-{args.species}", RUN, FORMATS)
