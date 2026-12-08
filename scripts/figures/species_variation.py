"""Variational partition of the final population of each baseline_long run, and the network of species it implies:
plots/baseline_long/seed_<N>/species_mutational.{pdf,png} and species_mutational_network.{pdf,png}.

    uv run python -m scripts.figures.species_variation [--seeds 0 1 ...] [--n 4096] [--min-weight 0.05]
                                                       [--combined-min-weight 0.3]

Several seeds: also plots/baseline_long/species_variation, one column per seed (page width): the variational
partition (each cell of the maze in the color of the species with the most mutants there, opacity: number of mutants)
above the species network (no labels; edges with w_ij < --combined-min-weight not drawn).

Final generation (last checkpoint, the whole repertoire with full genotypes):
    species   HDBSCAN clusters of the population record at that generation (`cluster`, MIN_CLUSTER_SIZE of
              species_interactions.py; the labels of its cache <run>/species_interactions.npz, run it first)
    mutational distribution of a species: N mutants of its members, as evenly shared as possible between them
              (N // members or one more each), each developed once: an equal-weight mixture of the mutational
              distributions of the members. Noise (no species) is left out.
The mutants are evaluated once and cached in <run>/CACHE_FILE (delete it, or change --n, to recompute).

species_mutational: every mutant at its descriptor in the maze, colored by species (colors of species_map.py: species
    that overlap get distant colors).
species_mutational_network: one node per species (same colors; area proportional to its members, label = species id),
    edge weight w_ij = 1 - D_JS(m_i, m_j) (distributions on the 128 cells of src/qd/evaluation.py, bits, as in
    species_interactions.py). Edge width and opacity proportional to w_ij; edges with w_ij < --min-weight are not
    drawn. Layout: weighted spring layout (strongly overlapping species close together); positions mean nothing else.
"""
import argparse

import networkx as nx
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from scripts.figures.species_interactions import CACHE, EXP, pairwise_js
from scripts.figures.species_map import densities, species_colors
from src.experiment import load_run
from src.figures.theme import DATA, INK, MUTED, SURFACE, WIDTH, figure, rgba, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

N = 4096                # mutants per species
BATCH = 1024            # mutants evaluated per jitted call
CACHE_FILE = "species_variation.npz"
MIN_WEIGHT = 0.05       # edges below are not drawn
MAX_EDGE_WIDTH = 8      # px, for w = 1
SIZE = 360              # px, side of the panels
COMBINED_MIN_WEIGHT = 0.3   # all seeds: weaker edges are not drawn (small panels)
MAP_GRID = 48           # cells per side of the partition maps
MAP_SMOOTH = 1          # cells, std of the smoothing of the partition maps
NETWORK_SCALE = 0.25    # node sizes and edge widths of the small networks
GAP, TOP = 4, 16        # px: between panels, column titles


def final_mutants(run_dir, n: int) -> tuple[int, dict[int, np.ndarray], np.ndarray]:
    """(generation, species -> (n, 2) descriptors of its mutants, members per species), cached."""
    path = run_dir / CACHE_FILE
    if path.exists():
        with np.load(path) as f:
            if int(f["n"]) == n:
                return int(f["gen"]), {int(s): f["descriptors"][f["species"] == s] for s in np.unique(f["species"])}, \
                    f["members"]
    import jax
    import jax.random as jr
    from src.experiment import make_algo

    run = load_run(run_dir)
    state = run.load_checkpoint()
    r = state.repertoire
    gen = int(state.steps)
    with np.load(run_dir / CACHE) as f:
        t = int(np.flatnonzero(f["gens"] == gen)[0])
        labels = f["pop_labels"][t]
    with np.load(run_dir / "population" / f"gen-{gen}.npz") as f:      # same repertoire as the checkpoint?
        i = int(np.flatnonzero(f["gens"] == gen)[0])
        occupied, descriptors = f["occupied"][i], f["descriptors"][i]
    assert np.array_equal(occupied, np.isfinite(r.fitnesses)) and np.allclose(descriptors[occupied],
                                                                                r.descriptors[occupied])
    members = np.bincount(labels[labels >= 0])
    # one row per mutant: its parent, members in turn (as even a share as possible)
    parent = np.concatenate([np.flatnonzero(labels == s)[np.arange(n) % m] for s, m in enumerate(members)])
    species = np.repeat(np.arange(len(members)), n)

    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    @jax.jit
    def evaluate(genotypes, g_infos, keys, parent_bd):
        def one(g, gi, key, bd):
            k_mut, k_eval = jr.split(key)
            mutant = mutation_fn(g, k_mut, gi)
            return task.eval(mutant, k_eval, {"intervention": state.intervention_prms, "parent_bd": bd})[1]
        return jax.vmap(one)(genotypes, g_infos, keys, parent_bd)

    keys = jr.split(jr.key(gen), len(parent))
    out = []
    for start in range(0, len(parent), BATCH):
        rows = parent[start:start + BATCH]
        out.append(np.asarray(evaluate(*jax.tree.map(lambda x: x[rows], (r.genotypes, r.genotype_infos)),
                                       keys[start:start + BATCH], r.descriptors[rows])))
        print(f"{run_dir.name}: {start + len(rows)} / {len(parent)} mutants", flush=True)
    descriptors = np.concatenate(out)
    np.savez_compressed(path, n=n, gen=gen, species=species, parent=parent, descriptors=descriptors, members=members)
    return gen, {s: descriptors[species == s] for s in range(len(members))}, members


def mutational_js(mutants: dict[int, np.ndarray]) -> np.ndarray:
    """(S, S) D_JS (bits) between the mutational distributions on the cells of src/qd/evaluation.py, as in
    species_interactions.py."""
    from src.qd.evaluation import discretizations
    tree = cKDTree(np.asarray(discretizations[0]))
    hist = np.stack([np.bincount(tree.query(m)[1], minlength=tree.n) / len(m) for m in mutants.values()])
    return pairwise_js(hist)


def scatter_figure(mutants: dict[int, np.ndarray], colors: dict[int, str], geometry: dict) -> go.Figure:
    fig = figure(y="Mutational distribution of each species", width=SIZE, height=SIZE + 40, showlegend=False,
                 margin=dict(l=10, r=10, t=50, b=10))
    rng = np.random.default_rng(0)
    xy = np.concatenate(list(mutants.values()))
    color = np.concatenate([[rgba(colors[s], 0.25)] * len(m) for s, m in mutants.items()])
    name = np.concatenate([[f"species {s}"] * len(m) for s, m in mutants.items()])
    order = rng.permutation(len(xy))        # no species systematically on top
    fig.add_scatter(x=xy[order, 0], y=xy[order, 1], mode="markers", text=name[order], hoverinfo="text",
                    marker=dict(size=2, color=color[order], line_width=0))
    for x1, y1, x2, y2 in geometry["walls"]:
        fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=1), hoverinfo="skip")
    fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", hoverinfo="skip",
                    marker=dict(size=6, color=SURFACE, line=dict(color=INK, width=1.5)))
    axis = dict(range=[0, 1], visible=False)
    return fig.update_layout(xaxis=axis, yaxis=dict(axis, scaleanchor="x"))


def network_traces(species: list[int], weights: np.ndarray, members: np.ndarray, colors: dict[int, str],
                   min_weight: float, scale: float = 1, labels: bool = True) -> list[go.Scatter]:
    """Edges (strongest on top) then nodes; `scale` multiplies widths and sizes."""
    g = nx.Graph()
    g.add_nodes_from(species)
    for a in range(len(species)):
        for b in range(a):
            if np.isfinite(weights[a, b]) and weights[a, b] > 0:
                g.add_edge(species[a], species[b], weight=float(weights[a, b]))
    pos = nx.spring_layout(g, weight="weight", seed=0)
    traces = []
    for a, b, w in sorted(g.edges(data="weight"), key=lambda e: e[2]):
        if w >= min_weight:
            traces.append(go.Scatter(x=[pos[a][0], pos[b][0]], y=[pos[a][1], pos[b][1]], mode="lines",
                                     hoverinfo="text", text=f"{a}–{b}: w = {w:.2f}",
                                     line=dict(color=rgba(MUTED, 0.15 + 0.75 * w), width=MAX_EDGE_WIDTH * w * scale)))
    n = members[species]
    traces.append(go.Scatter(
        x=[pos[s][0] for s in species], y=[pos[s][1] for s in species], mode="markers+text" if labels else "markers",
        text=[str(s) for s in species], textfont=dict(size=10, color=INK), textposition="middle center",
        hovertext=[f"species {s}: {k} members" for s, k in zip(species, n)], hoverinfo="text",
        marker=dict(size=(10 + 30 * np.sqrt(n / n.max())) * scale, color=[colors[s] for s in species],
                    line=dict(color=SURFACE, width=1.5 * scale))))
    return traces


def network_figure(species: list[int], weights: np.ndarray, members: np.ndarray, colors: dict[int, str],
                   min_weight: float = MIN_WEIGHT) -> go.Figure:
    fig = figure(y="Species network, weight 1 − D<sub>JS</sub> of the mutational distributions", width=SIZE + 60,
                 height=SIZE + 40, showlegend=False, margin=dict(l=20, r=20, t=50, b=20))
    fig.add_traces(network_traces(species, weights, members, colors, min_weight))
    axis = dict(visible=False)
    return fig.update_layout(xaxis=axis, yaxis=dict(axis, scaleanchor="x"))


def partition_image(mutants: dict[int, np.ndarray], colors: dict[int, str], grid: int = MAP_GRID) -> go.Image:
    """Variational partition: each cell of a grid x grid grid of the maze in the color of the species with the most
    mutants there (counts smoothed by a gaussian of MAP_SMOOTH cells, ignoring walls); opacity grows with the
    number of mutants in the cell (square root, saturated at its 90th
    percentile over the non-empty cells), transparent where there are none."""
    counts = np.zeros((len(mutants), grid, grid))
    for i, m in enumerate(mutants.values()):
        cell = np.clip((m * grid).astype(int), 0, grid - 1)
        np.add.at(counts[i], (cell[:, 1], cell[:, 0]), 1)
    counts = gaussian_filter(counts, (0, MAP_SMOOTH, MAP_SMOOTH), mode="constant")      # less speckle where sparse
    total = counts.sum(0)
    rgb = np.array([[int(c[k:k + 2], 16) for k in (1, 3, 5)] for c in (colors[s] for s in mutants)])
    alpha = np.clip(total / np.quantile(total[total > 1e-3 * total.max()], 0.9), 0, 1) ** 0.5
    z = np.concatenate([rgb[counts.argmax(0)], np.where(total > 1e-3 * total.max(), alpha, 0)[..., None]], -1)       # rows: y increasing
    return go.Image(z=z, colormodel="rgba", x0=0.5 / grid, dx=1 / grid, y0=0.5 / grid, dy=1 / grid, hoverinfo="skip")


def combined_figure(seeds: list[tuple[str, dict, dict, np.ndarray, np.ndarray]], geometry: dict,
                    min_weight: float) -> go.Figure:
    """One column per seed: variational partition (top), species network (bottom). seeds: (name, mutants, colors,
    members, weights)."""
    n = len(seeds)
    panel = (WIDTH - (n - 1) * GAP) / n
    fig = make_subplots(2, n, horizontal_spacing=GAP / WIDTH, vertical_spacing=GAP / (2 * panel + GAP))
    fig.update_layout(width=WIDTH, height=TOP + 2 * panel + GAP, showlegend=False, margin=dict(l=0, r=0, t=TOP, b=0))
    for c, (name, mutants, colors, members, weights) in enumerate(seeds, 1):
        fig.add_trace(partition_image(mutants, colors), row=1, col=c)
        for x1, y1, x2, y2 in geometry["walls"]:
            fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=0.6), hoverinfo="skip",
                            row=1, col=c)
        fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", hoverinfo="skip",
                        marker=dict(size=3, color=SURFACE, line=dict(color=INK, width=0.8)), row=1, col=c)
        traces = network_traces(list(mutants), weights, members, colors, min_weight, scale=NETWORK_SCALE,
                                labels=False)
        fig.add_traces(traces, rows=2, cols=c)
        xy = np.array([[x, y] for t in traces for x, y in zip(t.x, t.y)])
        center, half = (xy.max(0) + xy.min(0)) / 2, (xy.max(0) - xy.min(0)).max() / 2 * 1.15
        fig.update_xaxes(range=[center[0] - half, center[0] + half], row=2, col=c)
        fig.update_yaxes(range=[center[1] - half, center[1] + half], row=2, col=c)
        fig.add_annotation(text=f"Seed {name[5:]}", x=0.5, y=1, xref=f"{'x' if c == 1 else f'x{c}'} domain",
                           yref="y domain", xanchor="center", yanchor="bottom", yshift=2, showarrow=False,
                           font=dict(size=10, color=INK))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_xaxes(range=[0, 1], row=1)
    fig.update_yaxes(range=[0, 1], row=1)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--n", type=int, default=N, help="mutants per species")
    p.add_argument("--min-weight", type=float, default=MIN_WEIGHT, help="edges below are not drawn (one seed)")
    p.add_argument("--combined-min-weight", type=float, default=COMBINED_MIN_WEIGHT,
                   help="edges below are not drawn (all seeds)")
    args = p.parse_args()
    dirs = sorted((DATA / EXP).glob("seed_*"), key=lambda d: int(d.name[5:]))
    if args.seeds is not None:
        dirs = [d for d in dirs if int(d.name[5:]) in args.seeds]
    geometry, combined = None, []
    for d in dirs:
        if not (d / CACHE).exists():
            print(f"{d.name}: no {CACHE}, run scripts.figures.species_interactions first")
            continue
        geometry = geometry or task_geometry(load_run(d).experiment.task)      # same maze for every seed
        gen, mutants, members = final_mutants(d, args.n)
        species = list(mutants)
        xy = np.concatenate([mutants[s] for s in species])
        lab = np.concatenate([[i] * len(mutants[s]) for i, s in enumerate(species)])
        palette = species_colors(densities(np.clip(xy, 0, 1 - 1e-9), lab, np.asarray(geometry["walls"]), 0.02))
        colors = dict(zip(species, palette))
        weights = 1 - mutational_js(mutants)
        source = f"data/{EXP}/{d.name}"
        save(scatter_figure(mutants, colors, geometry), "species_mutational", source)
        save(network_figure(species, weights, members, colors, args.min_weight), "species_mutational_network", source)
        combined.append((d.name, mutants, colors, members, weights))
        off = weights[~np.eye(len(species), dtype=bool)]
        print(f"{d.name} generation {gen}: {len(species)} species, members {members.tolist()}, {args.n} mutants each; "
              f"weights: median {np.median(off):.2f}, max {off.max():.2f}, {(off >= args.min_weight).sum() // 2} "
              "edges drawn", flush=True)
    if len(combined) > 1:
        save(combined_figure(combined, geometry, args.combined_min_weight), "species_variation", f"data/{EXP}")
