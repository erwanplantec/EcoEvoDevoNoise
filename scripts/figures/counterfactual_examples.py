"""Counterfactual examples: for one genotype per generation of the counterfactual matrices, its original mutational
distribution and two counterfactuals, on the maze: plots/baseline_long/counterfactual_examples.

    uv run python -m scripts.figures.counterfactual_examples [--gens 500 1000 5000 15000 50000 100000] [--n 2048]

Rows (src/analysis/noise_counterfactual.py, factors of the run's values):
    Original               M0 = M(s_d0, s_m0): mutants of the genotype, each developed once with the run's noise
    No developmental noise M(0, s_m0): the same mutants, developed without noise
    No mutation            D0 = M(s_d0, 0): the genotype itself developed with the run's noise (developmental
                           distribution)
All three with the same random numbers (mutation directions and latent draws only rescaled), N evaluations each.
Genotype of a generation: among the genotypes of the counterfactual results of every seed (<run>/counterfactual,
scripts/counterfactual.py), the one whose JS(M(0, s_m0), M0) and JS(D0, M0) are closest to their medians at that
generation (each divided by its spread): a typical genotype, not a striking one. One row, a maze per generation, the
three distributions overlaid: original (MUT), without developmental noise (AQUA, smaller markers, on top of the
original), without mutation (DEV, on top). Entropies and JS divergences to M0 are printed. Descriptors pooled and
drawn as in dev_shrink.py.
Cached in <run>/counterfactual_examples_<gen>_<niche>.npz.
"""
import argparse
import copy

import numpy as np

from scripts.figures.dev_shrink import BIN, MARKER, counts
from src.analysis.noise_counterfactual import entropy_bits, js_bits
from src.figures.theme import DATA

EXP = "baseline_long"
GENS = (500, 1000, 5000, 15_000, 50_000, 100_000)
N = 2048
CHUNK = 512
ROWS = {(1.0, 1.0): "Original", (0.0, 1.0): "No dev. noise", (1.0, 0.0): "No mutation"}   # (dev, mut) factors
WIDTH, HEIGHT = 900, 250
MARGIN = dict(l=4, r=4, t=42, b=58)
TEXT = dict(header=28, legend=26)


def typical(gen: int) -> tuple[int, int]:
    """(seed, niche) of the typical genotype of the counterfactual results at `gen`, all seeds."""
    import yaml
    rows = []
    for run in sorted((DATA / EXP).glob("seed_*")):
        folder = run / "counterfactual"
        path = folder / f"gen-{gen}.npz"
        if not path.exists():
            continue
        s = yaml.safe_load((folder / "settings.yaml").read_text())
        dev_f, mut_f = np.array(s["dev_factors"]), np.array(s["mut_factors"])
        i1, i0 = int(np.flatnonzero(dev_f == 1)[0]), int(np.flatnonzero(dev_f == 0)[0])
        j1, j0 = int(np.flatnonzero(mut_f == 1)[0]), int(np.flatnonzero(mut_f == 0)[0])
        with np.load(path) as f:
            c = f["counts"].astype(float)
            m0 = c[:, i1, j1]
            rows += [(int(run.name[5:]), int(n), a, b) for n, a, b in
                     zip(f["niches"], js_bits(c[:, i0, j1], m0), js_bits(c[:, i1, j0], m0))]
    r = np.array(rows, float)
    z = (r[:, 2:] - np.median(r[:, 2:], 0)) / (r[:, 2:].std(0) + 1e-9)
    k = int(np.argmin((z ** 2).sum(1)))
    print(f"generation {gen}: {len(r)} genotypes, median JS(no noise) {np.median(r[:, 2]):.2f}, "
          f"JS(no mutation) {np.median(r[:, 3]):.2f}; seed {int(r[k, 0])} niche {int(r[k, 1])}: "
          f"{r[k, 2]:.2f}, {r[k, 3]:.2f}")
    return int(r[k, 0]), int(r[k, 1])


def evaluate(seed: int, gen: int, niche: int, n: int) -> dict:
    """Descriptors (n, 2) of the genotype under the (dev, mut) factors of ROWS, cached."""
    run_dir = DATA / EXP / f"seed_{seed}"
    path = run_dir / f"counterfactual_examples_{gen}_{niche}.npz"
    if path.exists():
        with np.load(path) as f:
            if f["xy"].shape[1] == n:
                return dict(zip(ROWS, f["xy"]))
    import equinox as eqx
    import jax
    import jax.random as jr
    from src.analysis.noise_counterfactual import noise_field, original_values
    from src.experiment import load_run, make_algo

    run = load_run(run_dir)
    r = run.load_sample(gen).repertoire
    row = int(np.flatnonzero(np.asarray(r.niche_ids) == niche)[0])
    genotype = jax.tree.map(lambda x: x[row], r.genotypes)
    sd0, sm0 = original_values(run.config, run.experiment.policy, jax.tree.map(lambda x: x[None], genotype))
    task, policy = run.experiment.task, run.experiment.policy
    field = noise_field(policy)
    _, statics = eqx.partition(policy, eqx.is_array)
    _, mutation_fn, _ = make_algo(run.config)
    infos = {"parent_bd": np.asarray(r.descriptors[row])}

    @jax.jit
    def kernel(sd, sm, key):                                   # as make_kernel, returning the descriptors
        task_cf = copy.copy(task)
        task_cf.prms_to_policy = lambda prms: eqx.tree_at(lambda p: getattr(p, field), eqx.combine(prms, statics),
                                                          sd, is_leaf=lambda x: x is None)
        mutate = eqx.tree_at(lambda m: m.sigma_mut, mutation_fn, sm)
        key_mut, key_eval = jr.split(key)
        mutants = jax.vmap(mutate, in_axes=(None, 0, None))(genotype, jr.split(key_mut, CHUNK), None)
        _, descriptors, _ = jax.vmap(task_cf.eval, in_axes=(0, 0, None))(mutants, jr.split(key_eval, CHUNK), infos)
        return descriptors

    out = {}
    for (fd, fm) in ROWS:          # same keys for every condition: common random numbers
        out[fd, fm] = np.concatenate([np.asarray(kernel(np.float32(fd * sd0[0]), np.float32(fm * sm0),
                                                        jr.fold_in(jr.key(3), c))) for c in range(n // CHUNK)])
    np.savez_compressed(path, xy=np.stack([out[k] for k in ROWS]))
    return out


def figure(columns: list[tuple[int, dict]]):
    """One row: a maze per generation, the three distributions overlaid (original, then without developmental
    noise, smaller, then without mutation on top)."""
    from plotly.subplots import make_subplots
    from scripts.figures.fig4 import draw_maze
    from scripts.figures.variation_channelling import PANEL_SCALE
    from src.experiment import load_run
    from src.figures.theme import AQUA, DEV, INK, MUT, MUTED, enlarge, rgba, save
    from webui.explorer import task_geometry

    colors = {(1.0, 1.0): MUT, (0.0, 1.0): AQUA, (1.0, 0.0): DEV}
    shrink = {(1.0, 1.0): 1.0, (0.0, 1.0): 0.55, (1.0, 0.0): 1.0}     # no-noise inside the original markers
    geometry = task_geometry(load_run(DATA / EXP / "seed_0").experiment.task)
    fig = make_subplots(1, len(columns), horizontal_spacing=0.016)
    for c, (gen, xy) in enumerate(columns):
        axes = ("x" if c == 0 else f"x{c + 1}", "y" if c == 0 else f"y{c + 1}")
        m0 = counts(xy[1.0, 1.0])
        for factors, label in ROWS.items():
            pos, count = np.unique(np.round(xy[factors] / BIN) * BIN, axis=0, return_counts=True)
            order = np.argsort(count)
            size = (MARKER[0] + MARKER[1] * np.log2(count[order])) * 0.6 * shrink[factors] / PANEL_SCALE
            fig.add_scatter(x=pos[order, 0], y=pos[order, 1], mode="markers", xaxis=axes[0], yaxis=axes[1],
                            hoverinfo="skip", name=label, showlegend=c == 0, legendgroup=label,
                            marker=dict(size=size, color=rgba(colors[factors], 0.6), line_width=0))
            if factors != (1.0, 1.0):
                print(f"generation {gen} {label}: H {entropy_bits(counts(xy[factors])):.2f}, "
                      f"JS to original {js_bits(counts(xy[factors]), m0):.3f}")
        draw_maze(fig, geometry, axes, width=0.5, start=2.5)
        fig.data[-1].showlegend = False
    fig.update_xaxes(range=[0, 1], showticklabels=False, showline=False, showgrid=False)
    fig.update_yaxes(range=[0, 1], showticklabels=False, showline=False, showgrid=False, scaleanchor="x",
                     constrain="domain")
    fig.update_layout(width=WIDTH, height=HEIGHT, margin=MARGIN | dict(autoexpand=False),
                      legend=dict(orientation="h", x=0.5, xanchor="center", y=0, yanchor="top",
                                  itemsizing="constant"))
    for t in fig.data:                          # maze lines and start marker: no legend entries
        if t.name not in ROWS.values():
            t.showlegend = False
    enlarge(fig, PANEL_SCALE)
    fig.update_layout(legend=dict(font=dict(size=TEXT["legend"], color=MUTED), itemwidth=30))
    for c, (gen, _) in enumerate(columns):
        label = f"{gen // 1000}k" if gen >= 1000 else str(gen)
        fig.add_annotation(text=label, xref="x domain" if c == 0 else f"x{c + 1} domain",
                           yref="y domain" if c == 0 else f"y{c + 1} domain", x=0.5, y=1,
                           xanchor="center", yanchor="bottom", yshift=4, showarrow=False,
                           font=dict(size=TEXT["header"], color=INK))
    save(fig, "counterfactual_examples", f"data/{EXP}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gens", type=int, nargs="+", default=list(GENS))
    p.add_argument("--n", type=int, default=N, help=f"evaluations per distribution (multiple of {CHUNK})")
    args = p.parse_args()
    columns = []
    for gen in args.gens:
        seed, niche = typical(gen)
        columns.append((gen, evaluate(seed, gen, niche, args.n)))
    figure(columns)
