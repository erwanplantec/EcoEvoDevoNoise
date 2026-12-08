"""Phylogeny of the final population, branches colored by developmental / mutational entropy:
plots/baseline_short/seed_9/lineage_entropies.

    uv run python -m scripts.figures.lineage_entropies

Tree: exact ancestry of the occupants of the last generation (genealogy record); one node per individual (born at a
generation in a niche), drawn from its birth to the birth of its last child on the tree (leaves: to the last
generation). x: generation; y: leaves evenly spaced in tree order, an inner node at the mean of its leaves.
Values: entropy (bits) of the developmental (genotype developed N_EVALS times) and mutational (N_EVALS mutants,
developed once) distributions over the 128 CVT cells of src/qd/evaluation.py, as in the training log. Only sampled
individuals (samples record, 32 per generation; final population: last checkpoint) have a genotype: they are evaluated
and cached in <run>/lineage_entropies.npz. Each other individual takes the value of the nearest evaluated one along
the tree (in generations), up to MAX_GAP; beyond, grey.
"""
import heapq

import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from scripts.figures.species_distributions import Evaluator
from src.experiment import load_run
from src.figures.theme import INK, MUTED, SEQUENTIAL, WIDTH, save
from src.qd.evaluation import compute_distribution, discretizations, entropy
from webui.explorer import task_geometry  # noqa: F401  (sets JAX to the CPU by default)

RUN = "data/baseline_short/seed_9"
WARMUP = 500
N_EVALS = 64
CACHE = "lineage_entropies.npz"
CKPT = 99_999           # generation key of the individuals of the last checkpoint in the cache
MAX_GAP = 100           # generations along the tree over which a value is propagated
N_COLORS = 64           # color bins (one trace each)
UNKNOWN = "#d0d0d0"
PANEL = 300             # px, height of each panel


def lineage_tree(genealogy: dict) -> tuple[dict, np.ndarray]:
    """Individuals (birth generation, niche) -> parent (None for the root), and (generations, niches) birth
    generation of each occupant."""
    occupied, parent = genealogy["occupied"], genealogy["parent"]
    birth = np.zeros(occupied.shape, int)
    for t in range(1, len(occupied)):
        birth[t] = np.where(parent[t] >= 0, t, birth[t - 1])
    last = len(occupied) - 1
    nodes, frontier = {}, {(int(birth[last, i]), int(i)) for i in np.flatnonzero(occupied[last])}
    while frontier:
        new = set()
        for b, i in frontier:
            p = None if b == 0 else (int(birth[b - 1, parent[b, i]]), int(parent[b, i]))
            nodes[b, i] = p
            if p is not None and p not in nodes:
                new.add(p)
        frontier = new
    if sum(p is None for p in nodes.values()) != 1:
        raise ValueError("the final population has several roots (extinction in between?)")
    return nodes, birth


def evaluate(run, nodes: dict, birth: np.ndarray) -> dict:
    """Individual -> (developmental, mutational) entropies in bits, of the sampled individuals of the tree."""
    evaluator = Evaluator(run, N_EVALS, CACHE)
    found = {}                                       # individual -> (generation, row of its sample)
    by_gen = {}
    for g in run.samples:
        state = run.load_sample(g)
        r = state.repertoire
        for i in np.flatnonzero(np.isfinite(r.fitnesses)):
            k = (int(birth[g, r.niche_ids[i]]), int(r.niche_ids[i]))
            if k in nodes and k not in found:
                found[k] = (g, int(i))
                by_gen.setdefault(g, []).append(int(i))
        if g in by_gen:
            evaluator([(g, i) for i in by_gen[g]], {g: state})
        if g % 500 == 0:
            print(f"generation {g}: {len(found)} individuals")
            evaluator.save()
    state = run.load_checkpoint()                    # the leaves (whole final population)
    r, last = state.repertoire, len(birth) - 1
    rows = [i for i in np.flatnonzero(np.isfinite(r.fitnesses))
            if (int(birth[last, r.niche_ids[i]]), int(r.niche_ids[i])) not in found]
    evaluator([(CKPT, int(i)) for i in rows], {CKPT: state})
    found.update({(int(birth[last, r.niche_ids[i]]), int(r.niche_ids[i])): (CKPT, int(i)) for i in rows})
    evaluator.save()
    print(f"{len(found)} of {len(nodes)} individuals evaluated")

    keys = list(found)
    dev, mut = (jnp.asarray(np.stack([evaluator.done[found[k]][j] for k in keys])) for j in (0, 1))
    h = jax.vmap(lambda xs: entropy(compute_distribution(xs, discretizations[0])) / np.log(2))
    return dict(zip(keys, zip(np.asarray(h(dev)).tolist(), np.asarray(h(mut)).tolist())))


def propagate(nodes: dict, values: dict) -> dict:
    """Value of each individual: its own, else that of the nearest evaluated individual along the tree (distance:
    generations between births), if within MAX_GAP; else None."""
    neighbours = {k: [] for k in nodes}
    for k, p in nodes.items():
        if p is not None:
            neighbours[k].append(p)
            neighbours[p].append(k)
    dist = {k: 0 for k in values}
    out = dict(values)
    heap = [(0, k, k) for k in values]
    while heap:
        d, k, source = heapq.heappop(heap)
        if d > dist.get(k, np.inf):
            continue
        for n in neighbours[k]:
            dn = d + abs(n[0] - k[0])
            if dn <= MAX_GAP and dn < dist.get(n, np.inf):
                dist[n], out[n] = dn, values[source]
                heapq.heappush(heap, (dn, n, source))
    return {k: out.get(k) for k in nodes}


def layout(nodes: dict, last: int) -> tuple[dict, dict]:
    """y (leaves 0..n-1 in depth-first order, children by birth) and end generation of each individual."""
    children = {k: [] for k in nodes}
    for k, p in nodes.items():
        if p is not None:
            children[p].append(k)
    root = next(k for k, p in nodes.items() if p is None)
    y, end, order = {}, {}, []
    stack = [root]
    while stack:                                     # pre-order, then y bottom-up
        k = stack.pop()
        order.append(k)
        stack.extend(sorted(children[k], reverse=True))
    leaf = 0
    for k in order:
        if not children[k]:
            y[k], leaf = leaf, leaf + 1
    for k in reversed(order):
        if children[k]:
            y[k] = np.mean([y[c] for c in children[k]])
        end[k] = max((c[0] for c in children[k]), default=last)
    return y, end


def color_of(v: float | None, lo: float, hi: float) -> str:
    if v is None:
        return UNKNOWN
    t = (np.clip(v, lo, hi) - lo) / (hi - lo)
    return sample_colorscale(SEQUENTIAL, [round(t * (N_COLORS - 1)) / (N_COLORS - 1)])[0]


def add_tree(fig: go.Figure, row: int, nodes: dict, y: dict, end: dict, value: dict, lo: float, hi: float):
    segments = {}                                    # color -> x, y with None separators
    for k, p in nodes.items():
        xs, ys = segments.setdefault(color_of(value[k], lo, hi), ([], []))
        xs += [k[0], end[k], None]
        ys += [y[k], y[k], None]
        if p is not None:                            # connector, in the color of the child
            xs += [k[0], k[0], None]
            ys += [y[p], y[k], None]
    for color, (xs, ys) in sorted(segments.items(), key=lambda s: s[0] != UNKNOWN):
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=0.8), hoverinfo="skip",
                        showlegend=False, row=row, col=1)


if __name__ == "__main__":
    run = load_run(RUN)
    nodes, birth = lineage_tree(run.genealogy)
    last = len(birth) - 1
    values = evaluate(run, nodes, birth)
    y, end = layout(nodes, last)
    n_leaves = int(max(y.values())) + 1
    entropies = np.array(list(values.values()))
    lo, hi = np.percentile(entropies, [1, 99])
    print(f"entropy (bits): dev {entropies[:, 0].mean():.2f}, mut {entropies[:, 1].mean():.2f}; colors {lo:.2f}-{hi:.2f}")

    names = ("Developmental entropy", "Mutational entropy")
    fig = make_subplots(2, 1, shared_xaxes=True, vertical_spacing=0.08)
    for j, name in enumerate(names):
        value = propagate(nodes, {k: v[j] for k, v in values.items()})
        print(f"{name}: {sum(v is None for v in value.values())} individuals without a value")
        add_tree(fig, j + 1, nodes, y, end, value, lo, hi)
        fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below", row=j + 1, col=1)
        fig.add_annotation(text=name, x=1, y=1, xref=f"x{'' if j == 0 else j + 1} domain",
                           yref=f"y{'' if j == 0 else j + 1} domain", xanchor="right", yanchor="bottom",
                           showarrow=False, font=dict(size=12, color=INK))
    fig.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip", row=1, col=1,
                    marker=dict(color=[lo], cmin=lo, cmax=hi, colorscale=SEQUENTIAL, showscale=True,
                                colorbar=dict(title=dict(text="Entropy<br>(bits)", font_size=11), thickness=10,
                                              len=0.6, x=1.01, tickfont_size=10)))
    fig.update_layout(width=WIDTH, height=2 * PANEL + 80, margin=dict(l=20, r=60, t=30, b=40))
    fig.update_xaxes(range=[0, last * 1.005], tickvals=list(range(0, last + 1, 1000)),
                     ticktext=["0"] + [f"{k}k" for k in range(1, last // 1000 + 1)], showgrid=False)
    fig.update_xaxes(title_text="Generation", row=2, col=1)
    fig.update_yaxes(visible=False, range=[-2, n_leaves + 1])
    fig.add_annotation(text="warmup", x=WARMUP / 2, y=1, xref="x", yref="y domain", yanchor="bottom",
                       showarrow=False, font=dict(size=10, color=MUTED))
    save(fig, "lineage_entropies", RUN)
    fig.update_layout(width=1400, height=1200)
    save(fig, "lineage_entropies", RUN, formats=("html",))
