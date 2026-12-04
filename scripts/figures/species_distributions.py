"""Realized, developmental and mutational behaviour distributions of a few species over time:
plots/baseline_short/seed_9/species_distributions.

    uv run python -m scripts.figures.species_distributions [--species 0 2 3 5]

Species: those of species_map.py (HDBSCAN clusters of the K generations up to the last one, same colors). Columns:
generations t in TIMES, left to right. The population is clustered in the same way at each t (`pooled_species` of the
K generations up to t); the species at t is the cluster holding most of the ancestors (exact, from the genealogy
record) at t of its members at the last generation where it has some. A cluster from which several of the species
shown descend is drawn once, in grey. Colors: the species, in every row (not DEV / MUT: the species must be told apart).
Rows:
    realized       descriptors of the individuals of the cluster (population record), each individual once
    developmental  union of the developmental distributions (the same genotype developed N_EVALS times) of the
                   individuals of the cluster found in the samples (at most MAX_INDIVIDUALS, drawn at random)
    mutational     same, N_EVALS mutants of each, developed once
Sampled individuals are evaluated once and cached in <run>/species_distributions.npz (delete it to recompute).
"""
import argparse

import jax
import jax.random as jr
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from scripts.figures.species_map import K, RUN, densities, species_colors
from src.analysis.speciation import pooled_species
from src.experiment import load_run, make_algo
from src.figures.theme import INK, SURFACE, WIDTH, rgba, save
from src.qd.evaluation import eval_developmental_distribution, eval_mutational_distribution
from webui.explorer import task_geometry        # sets JAX to the CPU by default

TIMES = (1000, 2000, 3000, 4000, 5000)      # generations of the columns
MAX_INDIVIDUALS = 32                        # sampled individuals evaluated per species and column
N_EVALS = 64                                # developments / mutants per individual
CACHE = "species_distributions.npz"
ROWS = ("Realized", "Developmental", "Mutational")
SPECIES = (0, 2, 3, 5)      # the largest species of each of the 4 clusters they descend from at generation 2000
SHARED = "#9a9a9a"          # cluster from which several of the species shown descend
STYLES = ((3, 0.7), (2, 0.25), (2, 0.25))   # marker size (px) and opacity: realized, developmental, mutational
LEFT, TOP, GAP, BOTTOM = 28, 56, 6, 28      # px: row labels, column titles and arrow, between panels, legend


def labels_by_generation(run, data: dict, end: int) -> np.ndarray:
    """(generations, niches) species of each occupant in the K generations up to `end` (rows of `pooled_species`
    `data` computed with this `end`), -1 = noise, -2 = empty or out of the window."""
    label = {g.tobytes(): s for g, s in zip(data["genotypes"], data["labels"])}
    pop = run.population
    out = np.full(pop["occupied"].shape, -2, int)
    for g in range(end - K + 1, end + 1):
        for niche in np.flatnonzero(pop["occupied"][g]):
            out[g, niche] = label[pop["genotypes"][g, niche].tobytes()]
    return out


def ancestors(genealogy: dict, labels: np.ndarray, n_species: int, gens) -> dict[int, np.ndarray]:
    """generation -> (species, niches): niches of the ancestors at that generation (or the individuals themselves)
    of the members of each species (`labels`, generations x niches) at the last generation where it has some."""
    occupied, parent = genealogy["occupied"], genealogy["parent"]
    present = np.stack([(labels == s).any(1) for s in range(n_species)])     # species, generations
    last = present.shape[1] - 1 - present[:, ::-1].argmax(1)
    out, current = {}, np.zeros((n_species, labels.shape[1]), bool)
    niches = np.arange(labels.shape[1])
    for g in range(len(occupied) - 1, min(gens) - 1, -1):
        current[last == g] = labels[g][None] == np.flatnonzero(last == g)[:, None]
        if g in gens:
            out[g] = current
        alive = occupied[g]
        target = np.where(parent[g] >= 0, parent[g], niches)
        step = np.zeros((len(niches), len(niches)))
        step[niches[alive], target[alive]] = 1
        current = (current & alive) @ step > 0
    return out


def sampled(run, labels: np.ndarray, cluster: int, end: int, samples: dict) -> list[tuple[int, int]]:
    """(generation, row of its sample) of the distinct individuals of `cluster` in the samples of the K generations
    up to `end`."""
    found, seen = [], set()
    for g in range(end - K + 1, end + 1):
        if g not in samples:
            samples[g] = run.load_sample(g)
        r = samples[g].repertoire
        for i in np.flatnonzero(np.isfinite(r.fitnesses) & (labels[g][r.niche_ids] == cluster)):
            key = r.descriptors[i].tobytes()
            if key not in seen:
                seen.add(key)
                found.append((g, int(i)))
    return found


class Evaluator:
    """Developmental and mutational distributions of sampled individuals, cached on disk."""
    def __init__(self, run, n_evals: int = N_EVALS, cache: str = CACHE):
        self.run, self.path = run, run.dir / cache
        self.done = {}
        if self.path.exists():
            with np.load(self.path) as f:
                if f["dev"].shape[1] == n_evals:
                    self.done = {tuple(k): (d, m) for k, d, m in zip(f["keys"], f["dev"], f["mut"])}
        task = run.experiment.task
        _, mutation_fn, _ = make_algo(run.config)
        self.fn = jax.jit(lambda g, g_infos, key, infos: (
            eval_developmental_distribution(g, jr.fold_in(key, 0), infos, n_evals, task)[1],
            eval_mutational_distribution(g, g_infos, jr.fold_in(key, 1), infos, n_evals, task, mutation_fn)[1]))

    def __call__(self, individuals: list[tuple[int, int]], samples: dict) -> tuple[np.ndarray, np.ndarray]:
        """Pooled descriptors (developmental, mutational) of the individuals (generation, row of its sample)."""
        for gen, i in individuals:
            if (gen, i) not in self.done:
                state = samples[gen]
                r = state.repertoire
                g, g_infos = jax.tree.map(lambda x: x[i], (r.genotypes, r.genotype_infos))
                infos = {"intervention": state.intervention_prms, "parent_bd": r.descriptors[i]}
                self.done[gen, i] = tuple(np.asarray(x) for x in self.fn(g, g_infos, jr.key(gen * 1000 + i), infos))
        dev, mut = zip(*[self.done[k] for k in individuals]) if individuals else ([np.zeros((0, 2))],) * 2
        return np.concatenate(dev), np.concatenate(mut)

    def save(self):
        keys = list(self.done)
        np.savez_compressed(self.path, keys=np.array(keys), dev=np.stack([self.done[k][0] for k in keys]),
                            mut=np.stack([self.done[k][1] for k in keys]))


def axis(letter: str, i: int) -> str:
    """Name of the axis of subplot i (0-based, row-major): x, x2, x3..."""
    return letter if i == 0 else f"{letter}{i + 1}"


def species_figure(columns: list[list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]], geometry: dict,
                   legend: list[tuple[str, str]]) -> go.Figure:
    """3 rows (realized, developmental, mutational) x len(TIMES) maze panels, time arrow on top, legend below.
    columns[c]: (color, realized, developmental, mutational) of each cluster shown at TIMES[c]."""
    n = len(TIMES)
    panel = (WIDTH - LEFT - (n - 1) * GAP) / n
    fig = make_subplots(len(ROWS), n, horizontal_spacing=GAP / (WIDTH - LEFT),
                        vertical_spacing=GAP / (3 * panel + 2 * GAP))
    fig.update_layout(width=WIDTH, height=TOP + 3 * panel + 2 * GAP + BOTTOM, showlegend=False,
                      margin=dict(l=LEFT, r=0, t=TOP, b=BOTTOM))
    rng = np.random.default_rng(0)
    for c, clusters in enumerate(columns):
        for r, (size, alpha) in enumerate(STYLES):
            xy = np.concatenate([cluster[r + 1] for cluster in clusters])
            color = np.concatenate([[rgba(cluster[0], alpha)] * len(cluster[r + 1]) for cluster in clusters])
            order = rng.permutation(len(xy))        # no species systematically on top
            fig.add_scatter(x=xy[order, 0], y=xy[order, 1], mode="markers", row=r + 1, col=c + 1,
                            marker=dict(size=size, color=color[order], line_width=0))
            for x1, y1, x2, y2 in geometry["walls"]:
                fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=1), row=r + 1,
                                col=c + 1, cliponaxis=False, hoverinfo="skip")
            fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers", row=r + 1, col=c + 1,
                            marker=dict(size=5, color=SURFACE, line=dict(color=INK, width=1.5)))
        fig.add_annotation(text=f"{TIMES[c]:,}".replace(",", " "), x=0.5, y=1, xanchor="center", yanchor="bottom",
                           xref=f"{axis('x', c)} domain", yref="y domain", yshift=2, showarrow=False,
                           font=dict(size=11, color=INK))
    for r, name in enumerate(ROWS):
        fig.add_annotation(text=name, x=0, y=0.5, xref="paper", yref=f"{axis('y', r * n)} domain", xanchor="right",
                           xshift=-6, textangle=-90, showarrow=False, font=dict(size=11, color=INK))
    # time arrow above the column titles
    y_arrow = 1 + 26 / (3 * panel + 2 * GAP)
    fig.add_annotation(x=1, y=y_arrow, ax=-(WIDTH - LEFT), ay=0, xref="paper", yref="paper", showarrow=True,
                       arrowhead=2, arrowsize=1, arrowwidth=1.2, arrowcolor=INK, text="")
    fig.add_annotation(text="Generation", x=0.5, y=y_arrow, xref="paper", yref="paper", yanchor="bottom", yshift=2,
                       showarrow=False, font=dict(size=11, color=INK))
    # legend: one line below the panels
    text = "&nbsp;&nbsp;&nbsp;".join(f'<span style="color:{color}">●</span> {name}' for color, name in legend)
    fig.add_annotation(text=text, x=0.5, y=0, xref="paper", yref="paper", yanchor="top", yshift=-6,
                       showarrow=False, font=dict(size=11, color=INK))
    fig.update_xaxes(range=[0, 1], visible=False)      # square panels: by the spacings
    fig.update_yaxes(range=[0, 1], visible=False)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--species", type=int, nargs="+", default=SPECIES)
    args = p.parse_args()

    run = load_run(RUN)
    geometry = task_geometry(run.experiment.task)
    clusters = {t: pooled_species(run.dir, K, end=t) for t in TIMES}         # t -> data
    labels = {t: labels_by_generation(run, data, t) for t, data in clusters.items()}
    last = max(TIMES)
    final = clusters[last]
    colors = species_colors(densities(final["descriptors"], final["labels"], geometry["walls"], 0.02))
    lineage = ancestors(run.genealogy, labels[last], len(colors), TIMES)
    samples, evaluate, rng = {}, Evaluator(run), np.random.default_rng(0)     # samples: generation -> TrainState
    columns = []
    for t in TIMES:
        shown = {}                                  # cluster at t -> species of args.species that descend from it
        for s in args.species:
            of_ancestors = labels[t][t][lineage[t][s]]
            of_ancestors = s if t == last else of_ancestors[of_ancestors >= 0]     # the species may have died out
            if np.size(of_ancestors):               # else: all its ancestors are in no cluster
                shown.setdefault(np.bincount(np.atleast_1d(of_ancestors)).argmax(), []).append(s)
        column = []
        for cluster, species in shown.items():
            individuals = sampled(run, labels[t], cluster, t, samples)
            if len(individuals) > MAX_INDIVIDUALS:
                individuals = [individuals[i] for i in np.sort(rng.choice(len(individuals), MAX_INDIVIDUALS, False))]
            xy = clusters[t]["descriptors"][clusters[t]["labels"] == cluster]
            column.append((colors[species[0]] if len(species) == 1 else SHARED, xy, *evaluate(individuals, samples)))
            print(f"generation {t}: species {species} in a cluster of {len(xy)} individuals, {len(individuals)} "
                  "evaluated", flush=True)
        columns.append(column)
    evaluate.save()
    legend = [(colors[s], f"Species {s}") for s in args.species] + [(SHARED, "Common ancestor")]
    save(species_figure(columns, geometry, legend), "species_distributions", RUN)
