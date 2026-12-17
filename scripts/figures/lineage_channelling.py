"""Variation channelling along one lineage: the variance distribution over the weights of W of every sampled ancestor
of one individual of the final population: plots/<run>/lineage_channelling_niche<N>.{pdf,png}.

    uv run python -m scripts.figures.lineage_channelling [--run data/baseline_short/seed_0] [--niche N] [--k 256]
                                                         [--force]

Lineage (exact, genealogy record): the ancestors of the occupant of niche N at the last generation (default: the
final occupant whose lineage has the most sampled ancestors). An ancestor is an individual (birth generation, niche);
it has a genotype if it is in the samples record at some generation of its life (baseline_short: 32 individuals at
every generation, i.e. a sampled ancestor every ~5 generations); the last one is the final individual (checkpoint).
Each is evaluated as in variation_channelling.py (K developments / K mutants, phenotype W, v_i variance of weight i,
p_i = v_i / sum_j v_j, H = -sum p_i log2 p_i), placed at its birth generation.
Cached in <run>/lineage_channelling_niche<N>.npz (birth (A,), H_dev / H_mut / V_dev / V_mut (A,), P_dev / P_mut
(A, n_weights)).
Figure (lineage_channelling_niche<N>), x = generation of birth:
                                           log10 p_i of every weight (rows) of the mutational distribution; rows
                                           ordered by the generation at which the weight carries the most variance
                                           (before ~1500, while the variance is spread, this order draws a spurious
                                           diagonal); color scale as variation_channelling.py (uniform spread: -3.0)
Size and margins: PANEL of variation_channelling.py (900 x 300 px, stacked with other panels).
"""
import argparse
from pathlib import Path

import numpy as np
from scripts.figures.variation_channelling import (LOG_MIN, NAMES, PANEL, RATIO_SCALE, panel, channelling, log_ratio,
                                                   phenotype_fn)
from src.experiment import load_run
from src.figures.theme import MUTED, figure, save

RUN = "data/baseline_short/seed_0"
K = 256
BATCH = 32


def birth_generations(genealogy: dict) -> np.ndarray:
    """(generations, niches) birth generation of the occupant of each niche."""
    occupied, parent = genealogy["occupied"], genealogy["parent"]
    birth = np.zeros(occupied.shape, int)
    for t in range(1, len(occupied)):
        birth[t] = np.where(parent[t] >= 0, t, birth[t - 1])
    return birth


def lineage(genealogy: dict, birth: np.ndarray, niche: int) -> list[tuple[int, int]]:
    """Ancestors (birth generation, niche) of the final occupant of `niche`, from the root to itself."""
    parent, last = genealogy["parent"], len(birth) - 1
    node, out = (int(birth[last, niche]), niche), []
    while True:
        out.append(node)
        b, i = node
        if b == 0:
            return out[::-1]
        p = int(parent[b, i])
        node = (int(birth[b - 1, p]), p)


def sampled_rows(run, birth: np.ndarray) -> dict[tuple[int, int], tuple[int, int]]:
    """Individual (birth, niche) -> (generation, row) of its first appearance in the samples."""
    found = {}
    for g in run.samples:
        r = run.load_sample(g).repertoire
        for row in np.flatnonzero(np.isfinite(r.fitnesses)):
            found.setdefault((int(birth[g, r.niche_ids[row]]), int(r.niche_ids[row])), (g, int(row)))
    return found


def compute(run_dir: Path, niche: int | None, k: int, force: bool) -> tuple[int, dict]:
    import jax
    import jax.random as jr

    run = load_run(run_dir)
    genealogy = run.genealogy
    birth = birth_generations(genealogy)
    last = len(birth) - 1
    index_path = run_dir / "lineage_channelling_samples.npz"     # which individuals are sampled where (slow to scan)
    if index_path.exists():
        with np.load(index_path) as f:
            found = {(int(b), int(n)): (int(g), int(r)) for b, n, g, r in f["rows"]}
    else:
        found = sampled_rows(run, birth)
        np.savez_compressed(index_path, rows=np.array([(*a, *b) for a, b in found.items()]))
    finals = np.flatnonzero(genealogy["occupied"][last])
    if niche is None:
        counts = [sum(a in found for a in lineage(genealogy, birth, int(n))) for n in finals]
        niche = int(finals[int(np.argmax(counts))])
    path = run_dir / f"lineage_channelling_niche{niche}.npz"
    if path.exists() and not force:
        with np.load(path) as f:
            if int(f["k"]) == k:
                return niche, dict(f)

    ancestors = lineage(genealogy, birth, niche)
    todo = [(a, found[a]) for a in ancestors[:-1] if a in found]
    print(f"niche {niche}: {len(ancestors)} ancestors, {len(todo)} sampled", flush=True)
    by_gen = {}
    for a, (g, row) in todo:
        by_gen.setdefault(g, []).append((a, row))
    genotypes, births = [], []
    for g in sorted(by_gen):
        state = run.load_sample(g)
        for a, row in by_gen[g]:
            genotypes.append(jax.tree.map(lambda x: x[row], state.repertoire.genotypes))
            births.append(a[0])
    ckpt = run.load_checkpoint().repertoire                      # the final individual itself
    row = int(np.flatnonzero(np.asarray(ckpt.niche_ids) == niche)[0])
    genotypes.append(jax.tree.map(lambda x: np.asarray(x)[row], ckpt.genotypes))
    births.append(ancestors[-1][0])
    order = np.argsort(births, kind="stable")
    genotypes = [genotypes[i] for i in order]

    fn = phenotype_fn(run, k)
    out = {n: [] for n in ("H_dev", "H_mut", "V_dev", "V_mut", "P_dev", "P_mut")}
    for s in range(0, len(genotypes), BATCH):
        batch = jax.tree.map(lambda *x: np.stack(x), *genotypes[s:s + BATCH])
        n = len(genotypes[s:s + BATCH])
        if n < BATCH:                                            # pad: one compiled shape
            batch = jax.tree.map(lambda x: np.concatenate([x, np.repeat(x[-1:], BATCH - n, 0)]), batch)
        keys = jr.split(jr.fold_in(jr.key(1), s), BATCH)
        dev, mut = (np.asarray(x)[:n] for x in fn(batch, keys))
        for name, w in (("dev", dev), ("mut", mut)):
            h, v, p = channelling(w)
            out[f"H_{name}"].append(h), out[f"V_{name}"].append(v), out[f"P_{name}"].append(p)
    out = {n: np.concatenate(v) for n, v in out.items()}
    out["birth"] = np.asarray(births)[order]
    np.savez_compressed(path, k=k, **out)
    return niche, out


def weight_order(p: np.ndarray, birth: np.ndarray) -> np.ndarray:
    """Weights ordered by the birth generation of the ancestor where their ratio is the highest."""
    return np.lexsort((-p.max(0), birth[p.argmax(0)]))


def x_range(d: dict) -> list[int]:
    """From 0 to the end of the run (rounded up to 1000)."""
    return [0, int(np.ceil(d["birth"][-1] / 1000) * 1000)]


def matrix_figure(d: dict):
    """log10 p_i of the mutational distribution, weights (rows) x ancestors (birth generation)."""
    order = weight_order(d["P_mut"], d["birth"])
    z = log_ratio(d["P_mut"][:, order]).T
    fig = figure(x="Generation", y="Mut. variance distribution", **PANEL)
    fig.add_heatmap(x=d["birth"], z=z, coloraxis="coloraxis",
                    hovertemplate="generation %{x}, weight rank %{y}: log10 ratio %{z:.2f}<extra></extra>")
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_xaxes(showgrid=False, range=x_range(d))
    fig.update_layout(coloraxis=dict(colorscale=RATIO_SCALE, cmin=LOG_MIN, cmax=z.max()))
    fig = panel(fig)
    # horizontal color bar in the top margin, right: bar at the top of the figure, tick labels under it
    bar = 12        # px
    fig.update_layout(coloraxis_colorbar=dict(
        orientation="h", thickness=bar, len=0.28, x=1, xanchor="right", xpad=0, yref="container", y=1,
        yanchor="top", ypad=2, dtick=1, tick0=-5, ticklabelposition="outside bottom", tickfont_size=28, ticklen=0))
    m = PANEL["margin"]
    centre = PANEL["height"] - bar / 2 - 2 - m["b"]                 # px above the bottom of the plot area
    fig.add_annotation(text="log<sub>10</sub> ratio", xref="paper", yref="paper", x=0.72, xanchor="right",
                       y=centre / (PANEL["height"] - m["t"] - m["b"]), yanchor="middle", xshift=-14, yshift=0,
                       showarrow=False, font=dict(size=28, color=MUTED))
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN)
    p.add_argument("--niche", type=int, help="final niche whose lineage is traced (default: most sampled lineage)")
    p.add_argument("--k", type=int, default=K, help="developments / mutants per individual")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    run_dir = Path(args.run)
    niche, d = compute(run_dir, args.niche, args.k, args.force)
    for name in NAMES:
        h = d[f"H_{name}"]
        print(f"{name}: H {h[0]:.2f} -> {h[-1]:.2f} bits (min {np.nanmin(h):.2f} at generation "
              f"{d['birth'][np.nanargmin(h)]}), {len(h)} ancestors")
    save(matrix_figure(d), f"lineage_channelling_niche{niche}", run_dir)
