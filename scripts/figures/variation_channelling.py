"""Variation channelling: how evenly developmental / mutational variation is spread over the weights of the network,
along a run. plots/<exp>/seed_<N>/variation_channelling{,_matrices}.{pdf,png}.

    uv run python -m scripts.figures.variation_channelling [--exp baseline] [--seeds 0 ...] [--k 256] [--force]
                                                           [--matrix-gens 1000 3000]

Every individual of every samples record of the run (32 every 100 generations in the baseline):
    developmental   K developments of the genotype
    mutational      K mutants (mutation of the run), each developed once with the run's developmental noise (as the
                    mutational distribution of src/qd/evaluation.py)
Phenotype: the CTRNN weight matrix W (32 x 32 = 1024 weights; the only part development changes). For each
distribution, v_i = variance of weight i over the K samples, p_i = v_i / sum_j v_j, and
    H = -sum_i p_i log2 p_i   (bits, at most log2(1024) = 10 for variance spread evenly over all the weights)
The lower H, the more variation is channelled into a few weights. 2^H = effective number of weights that vary.
The total variance sum_i v_i and the variance ratios p_i are saved too.
Cached in <run>/CACHE_FILE (gens (G,), H_dev / H_mut / V_dev / V_mut (G, 32), P_dev / P_mut (G, 32, 1024));
--force or another --k recomputes.
Figures (one per seed):
    variation_channelling            H along the run: mean over the sampled individuals, 10-90 % quantile band;
                                     several seeds: also plots/<exp>/variation_channelling, mean over individuals,
                                     mean of seeds, band: std over the seeds, log generation axis;
                                     PANEL size (900 x 300 px, stacked with other panels)
    variation_channelling_matrices   variance ratio p_i of each weight of W (32 x 32, row = postsynaptic neuron) of
                                     one sampled individual (not averaged) at each generation of --matrix-gens
                                     (default: before and after the drop of H): the one with the lowest H_dev
                                     there, or --individual (index in the sample); rows developmental / mutational
Ratios on a log10 color scale (uniform spread: 1/1024, i.e. -3.0), Turbo: dark blue (no variance) to red (channels).
"""
import argparse

import numpy as np

from src.experiment import load_run
from plotly.subplots import make_subplots

from src.figures.theme import DATA, DEV, HALF, INK, MUT, add_band, enlarge, figure, save

EXP = "baseline"
K = 256                 # developments / mutants per individual
CACHE_FILE = "variation_channelling.npz"
MATRIX_GENS = (1000, 3000)     # before / after the drop of H in baseline seed 0
LOG_MIN = -5                   # lowest log10 ratio of the color scale
NAMES = {"dev": "Developmental", "mut": "Mutational"}
# Panels stacked in one figure (this seeds figure, lineage_channelling.py, warmup_direct_coverage.py): same size and
# margins, so that their plot areas line up
# A 900 px panel in a 3000 px page: text, lines and markers PANEL_SCALE times their theme size (tick labels 30 px, i.e.
# 1 % of the page width, 5 pt on a 7 in page), tight spacing; margins fixed (not expanded by plotly) so that the plot
# areas of the stacked panels line up
PANEL = dict(width=900, height=300, margin=dict(l=110, r=40, t=50, b=90, autoexpand=False))
PANEL_SCALE = 2.5


def panel(fig):
    """Enlarge a PANEL figure for the page, with the spacing tightened to leave room for the plot."""
    enlarge(fig, PANEL_SCALE)
    fig.update_xaxes(title_standoff=4, ticklabelstandoff=6, automargin=False, title_font_size=32)
    fig.update_yaxes(ticklabelstandoff=6, automargin=False)
    fig.update_annotations(yshift=6, font_size=34)      # y label of theme.figure, above the plot
    return fig
RATIO_SCALE = "Turbo"           # matrices: dark blue (no variance) to red (channels)


def phenotype_fn(run, k: int):
    """jitted (genotypes (B, ...), keys (B,)) -> (W of the K developments, W of the K mutants), (B, K, n_weights)."""
    import jax
    import jax.random as jr
    from src.experiment import make_algo

    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    def develop(genotype, key):
        return task.prms_to_policy(genotype).init(key, {}).W.ravel()

    def one(genotype, key):
        k_dev, k_mut, k_mdev = jr.split(key, 3)
        dev = jax.vmap(develop, (None, 0))(genotype, jr.split(k_dev, k))
        mutants = jax.vmap(mutation_fn, (None, 0, None))(genotype, jr.split(k_mut, k), None)
        mut = jax.vmap(develop)(mutants, jr.split(k_mdev, k))
        return dev, mut

    return jax.jit(jax.vmap(one))


def channelling(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """w (..., K, n): entropy (bits) of the variance distribution over the n weights, total variance, ratios."""
    v = w.var(-2, dtype=np.float64)
    total = v.sum(-1)
    p = v / np.where(total > 0, total, 1)[..., None]
    h = -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0), -1)
    return np.where(total > 0, h, np.nan), total, p.astype(np.float32)


def compute(run_dir, k: int, force: bool) -> dict[str, np.ndarray]:
    path = run_dir / CACHE_FILE
    if path.exists() and not force:
        with np.load(path) as f:
            if int(f["k"]) == k and "P_dev" in f:
                return dict(f)
    import jax
    import jax.random as jr

    run = load_run(run_dir)
    fn = phenotype_fn(run, k)
    out = {n: [] for n in ("gens", "H_dev", "H_mut", "V_dev", "V_mut", "P_dev", "P_mut")}
    for gen in run.samples:
        r = run.load_sample(gen).repertoire
        alive = np.isfinite(r.fitnesses)                # samples are drawn from occupied niches; check anyway
        keys = jr.split(jr.fold_in(jr.key(0), gen), len(r.fitnesses))
        dev, mut = (np.asarray(x) for x in fn(r.genotypes, keys))
        (hd, vd, pd), (hm, vm, pm) = channelling(dev), channelling(mut)
        for n, x in zip(("H_dev", "V_dev", "P_dev", "H_mut", "V_mut", "P_mut"), (hd, vd, pd, hm, vm, pm)):
            out[n].append(np.where(alive.reshape(-1, *[1] * (x.ndim - 1)), x, np.nan))
        out["gens"].append(gen)
        if gen % 1000 == 0:
            print(f"{run_dir.name} generation {gen}: H_dev {np.nanmean(hd):.2f}, H_mut {np.nanmean(hm):.2f} bits",
                  flush=True)
    out = {n: np.array(v) for n, v in out.items()}
    np.savez_compressed(path, k=k, **out)
    return out


def seed_figure(d: dict):
    fig = figure(x="Generation", y="Entropy of morphotype variance distribution", width=HALF, height=300,
                 yaxis=dict(range=[0, 10.3]), legend=dict(x=1, xanchor="right", y=1, yanchor="top"))
    for name, color in (("dev", DEV), ("mut", MUT)):
        h = d[f"H_{name}"]
        add_band(fig, d["gens"], np.nanmean(h, 1), np.nanquantile(h, 0.1, 1), np.nanquantile(h, 0.9, 1), color,
                 "Developmental" if name == "dev" else "Mutational")
    return fig


def seeds_figure(data: dict[str, dict]):
    """Mean over seeds of the mean H over individuals, band: std over the seeds (as the other figures), log x
    (generation 0 is left out)."""
    gens = next(iter(data.values()))["gens"]
    fig = figure(x="Generation", y="Entropy of morphotype variance distribution", **PANEL,
                 yaxis=dict(autorange=True, rangemode="normal"),
                 legend=dict(orientation="h", x=1, xanchor="right", y=1, yanchor="top"),
                 xaxis=dict(type="log", range=np.log10([gens[gens > 0][0], gens[-1]]),
                            tickvals=[500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000],
                            ticktext=["500", "1k", "2k", "5k", "10k", "20k", "50k", "100k"]))
    for name, color in (("dev", DEV), ("mut", MUT)):
        curves = [np.nanmean(d[f"H_{name}"], 1) for d in data.values()]
        n = min(map(len, curves))
        c = np.array([c[:n] for c in curves])[:, gens[:n] > 0]
        mean = c.mean(0)
        half = c.std(0)
        add_band(fig, gens[:n][gens[:n] > 0], mean, mean - half, mean + half, color,
                 "Developmental" if name == "dev" else "Mutational")
    return panel(fig)


def log_ratio(p: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(p, 10.0 ** LOG_MIN, None))


def colorbar(zmax: float) -> dict:
    return dict(coloraxis=dict(colorscale=RATIO_SCALE, cmin=LOG_MIN, cmax=zmax, colorbar=dict(
        title=dict(text="log<sub>10</sub> ratio", side="right"), thickness=10, len=0.9)))


def example(h: np.ndarray) -> int:
    """Index of the individual with the lowest h (most channelled)."""
    return int(np.nanargmin(h))


def matrices_figure(d: dict, gens: list[int], individual: int | None = None):
    """Rows: developmental / mutational; columns: generations. Ratios of one individual per generation, as W."""
    cols = [int(np.flatnonzero(d["gens"] == g)[0]) for g in gens]
    who = {t: example(d["H_dev"][t]) if individual is None else individual for t in cols}
    n = int(np.sqrt(d["P_dev"].shape[-1]))
    mats = {(name, t): d[f"P_{name}"][t, who[t]].reshape(n, n) for name in NAMES for t in cols}
    zmax = max(log_ratio(m).max() for m in mats.values())
    panel = 210
    fig = make_subplots(2, len(cols), horizontal_spacing=0.03, vertical_spacing=0.06,
                        column_titles=[f"Generation {g} (individual {who[t]})<br>H<sub>dev</sub> "
                                       f"{d['H_dev'][t, who[t]]:.1f}, H<sub>mut</sub> {d['H_mut'][t, who[t]]:.1f} bits"
                                       for g, t in zip(gens, cols)])
    fig.update_layout(width=len(cols) * panel + 160, height=2 * panel + 60, margin=dict(l=110, r=10, t=50, b=10),
                      showlegend=False, **colorbar(zmax))
    for r, name in enumerate(NAMES, 1):
        for c, t in enumerate(cols, 1):
            fig.add_heatmap(z=log_ratio(mats[name, t]), coloraxis="coloraxis", row=r, col=c,
                            hovertemplate="post %{y}, pre %{x}: log10 ratio %{z:.2f}<extra></extra>")
        fig.update_yaxes(title_text=NAMES[name], row=r, col=1)
    fig.update_xaxes(showticklabels=False, constrain="domain")
    fig.update_yaxes(showticklabels=False, autorange="reversed", scaleanchor="x", constrain="domain")
    for a in fig.layout.annotations:
        a.font = dict(size=11, color=INK)
    return fig


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", default=EXP)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--k", type=int, default=K, help="developments / mutants per individual")
    p.add_argument("--force", action="store_true")
    p.add_argument("--matrix-gens", type=int, nargs="+", default=list(MATRIX_GENS))
    p.add_argument("--individual", type=int, help="index in the samples for the matrices (default: lowest H_dev)")
    args = p.parse_args()
    data = {}
    for s in args.seeds:
        d = DATA / args.exp / f"seed_{s}"
        data[d.name] = compute(d, args.k, args.force)
        x = data[d.name]
        for name in ("dev", "mut"):
            h, v = np.nanmean(x[f"H_{name}"], 1), np.nanmean(x[f"V_{name}"], 1)
            print(f"{d.name} {name}: H {h[0]:.2f} -> {h[-1]:.2f} bits (min {h.min():.2f} at gen "
                  f"{x['gens'][h.argmin()]}), total variance {v[0]:.3g} -> {v[-1]:.3g}")
            mean_p = np.nanmean(x[f"P_{name}"], 1)
            h_mean = -np.sum(np.where(mean_p > 0, mean_p * np.log2(np.where(mean_p > 0, mean_p, 1)), 0), -1)
            print(f"    H of the mean ratios (shared channels if close to the mean H): {h_mean[0]:.2f} -> "
                  f"{h_mean[-1]:.2f} bits")
        source = f"data/{args.exp}/{d.name}"
        save(seed_figure(x), "variation_channelling", source)
        save(matrices_figure(x, args.matrix_gens, args.individual), "variation_channelling_matrices", source)
    if len(data) > 1:
        save(seeds_figure(data), "variation_channelling", f"data/{args.exp}")
