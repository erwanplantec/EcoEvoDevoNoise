"""Coverage of the species' realised niche by individuals (individual_niche_coverage.py) late in the run, against the
number of developments / mutants per individual: plots/baseline_long/individual_niche_coverage_dense.{pdf,png}

    uv run python -m scripts.figures.individual_niche_coverage_dense [--seeds 0 1 ...]

Species, realised niches and sampled individuals at each generation of GENS: the cache of species_interactions.py.
N developments and N mutants of every sampled individual are evaluated once (in batches of BATCH) and cached in
<run>/individual_niche_coverage_<gen>_<N>.npz (delete to recompute); with k < N points, the first k of them (same
draws). Measures, for each distinct sampled individual in a species:
    m, own species    share of the realised niche of its species in the atomic niches reached by its mutants
    m, other species  same for the niche of each other species, mean over them
    d, own species    as the first, with its developments
One point per seed: mean over its individuals of all the GENS; bar: mean over the seeds (style of conditions.py).
"""
import argparse

import numpy as np
from scipy.spatial import cKDTree

from scripts.figures.species_interactions import EXP, compute_run
from src.experiment import load_run
from src.figures.theme import DATA, DEV, HALF, MUT, MUTED, figure, rgba, save

GENS = (90_000, 95_000, 100_000)
N, BATCH = 2048, 1024
KS = (32, 128, 512, 2048)      # evenly spaced on a log scale (x 4)
ALPHAS = (0.35, 0.55, 0.8, 1.0)
MEASURES = (("m_own", "<b>m</b>, own", MUT), ("m_other", "<b>m</b>, other", MUT), ("d_own", "<b>d</b>, own", DEV))


def evaluate(run, gen: int, ev) -> tuple[np.ndarray, np.ndarray]:
    """(individuals, N, 2) developments and mutants of the individuals sampled at `gen`, cached."""
    path = run.dir / f"individual_niche_coverage_{gen}_{N}.npz"
    if path.exists():
        with np.load(path) as f:
            return f["dev"], f["mut"]
    import jax
    import jax.random as jr
    state = run.load_sample(gen)
    r = state.repertoire
    infos = {"intervention": state.intervention_prms, "parent_bd": r.descriptors}
    dev, mut = [], []
    for b in range(N // BATCH):
        keys = jax.vmap(lambda i: jr.fold_in(jr.fold_in(jr.key(gen), b), i))(np.arange(len(r.fitnesses)))
        d, m = ev(r.genotypes, r.genotype_infos, keys, infos)
        dev.append(np.asarray(d))
        mut.append(np.asarray(m))
    dev, mut = np.concatenate(dev, 1), np.concatenate(mut, 1)
    np.savez_compressed(path, dev=dev, mut=mut)
    return dev, mut


def evaluator(run):
    import jax
    import jax.random as jr
    from src.experiment import make_algo
    from src.qd.evaluation import eval_developmental_distribution, eval_mutational_distribution
    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    def one(g, g_infos, key, infos):
        return (eval_developmental_distribution(g, jr.fold_in(key, 0), infos, BATCH, task)[1],
                eval_mutational_distribution(g, g_infos, jr.fold_in(key, 1), infos, BATCH, task, mutation_fn)[1])
    return jax.jit(jax.vmap(one, in_axes=(0, 0, 0, {"intervention": None, "parent_bd": 0})))


def coverages(run_dir) -> dict[str, dict[int, list[float]]]:
    """measure -> k -> values, one per distinct sampled individual in a species, all the GENS."""
    cache = compute_run(run_dir, cached=True)
    run = load_run(run_dir)
    ev = evaluator(run)
    centroids = np.asarray(run.load_checkpoint().repertoire.centroids)
    tree = cKDTree(centroids)
    cells = lambda xy: tree.query(np.clip(np.asarray(xy, float).reshape(-1, 2), 0, 1))[1]
    reached = lambda xy: np.bincount(cells(xy), minlength=len(centroids)) > 0
    out = {m: {k: [] for k in KS} for m, _, _ in MEASURES}
    for gen in GENS:
        t = int(np.flatnonzero(cache["gens"] == gen)[0])
        dev, mut = evaluate(run, gen, ev)
        pop, smp = cache["pop_labels"][t], cache["sample_labels"][t]
        _, first = np.unique(cache["sample_niches"][t], return_index=True)     # distinct individuals
        ind = first[smp[first] >= 0]
        species = np.unique(pop[pop >= 0])
        b = {s: np.bincount(cells(cache["pop_descriptors"][t][pop == s]), minlength=len(centroids))
             / (pop == s).sum() for s in species}
        for i in ind:
            s = smp[i]
            for k in KS:
                m, d = reached(mut[i][:k]), reached(dev[i][:k])
                out["m_own"][k].append(b[s][m].sum())
                out["m_other"][k].append(np.mean([b[o][m].sum() for o in species if o != s]))
                out["d_own"][k].append(b[s][d].sum())
    return out


def tick(k: int) -> str:
    return f"{k // 1024}k" if k >= 1024 else str(k)


def plot_columns(values: dict):
    """Conditions along x (style of conditions.py)."""
    rng = np.random.default_rng(0)
    fig = figure(y="Coverage of the species' realised niche", width=round(1.3 * HALF), height=250,
                 showlegend=False, margin_b=56, yaxis=dict(range=[0, 1], dtick=0.25))
    x, ticks, labels = 0.0, [], []
    for i, (m, name, color) in enumerate(MEASURES):
        start = x
        for k, alpha in zip(KS, ALPHAS):
            v = np.array(values[m, k])
            fig.add_scatter(x=x + rng.uniform(-0.15, 0.15, len(v)), y=v, mode="markers",
                            marker=dict(color=rgba(color, 0.5 * alpha), size=6))
            fig.add_scatter(x=[x - 0.28, x + 0.28], y=[v.mean()] * 2, mode="lines",
                            line=dict(color=rgba(color, alpha), width=3))
            ticks.append(x)
            labels.append(tick(k))
            x += 1
        fig.add_annotation(text=name, x=(start + x - 1) / 2, y=0, yref="paper", yanchor="top", yshift=-27,
                           showarrow=False, font=dict(size=13, color=MUTED))
        if i < len(MEASURES) - 1:
            fig.add_vline(x=x - 0.25, line=dict(color="#c2c2c2", width=1))
            x += 0.5
    fig.update_xaxes(range=[-0.75, x - 0.25], tickvals=ticks, ticktext=labels, tickangle=0, automargin=False)
    save(fig, "individual_niche_coverage_dense", f"data/{EXP}")


def plot_rows(values: dict):
    """Same, conditions along y (top to bottom), coverage along x."""
    rng = np.random.default_rng(0)
    top = max(max(v) for v in values.values())
    fig = figure("Coverage of the species'<br>realised niche", "Sampling density", width=250, height=320, showlegend=False,
                 margin=dict(l=40, r=10, t=30, b=60), xaxis=dict(range=[0, 1.05 * top], dtick=0.2))
    y, ticks, labels = 0.0, [], []
    for i, (m, name, color) in enumerate(MEASURES):
        fig.add_annotation(text=name, x=1, xref="paper", xanchor="right", y=y - 0.1, yanchor="middle",
                           showarrow=False, font=dict(size=12, color=MUTED))
        for k, alpha in zip(KS, ALPHAS):
            v = np.array(values[m, k])
            fig.add_scatter(y=y + rng.uniform(-0.15, 0.15, len(v)), x=v, mode="markers",
                            marker=dict(color=rgba(color, 0.5 * alpha), size=5))
            fig.add_scatter(y=[y - 0.3, y + 0.3], x=[v.mean()] * 2, mode="lines",
                            line=dict(color=rgba(color, alpha), width=3))
            ticks.append(y)
            labels.append(tick(k))
            y -= 1
        if i < len(MEASURES) - 1:
            fig.add_hline(y=y + 0.25, line=dict(color="#c2c2c2", width=1))
            y -= 0.5
    fig.update_yaxes(range=[y + 0.25, 0.75], tickvals=ticks, ticktext=labels, showgrid=False, automargin=False)
    fig.update_xaxes(showgrid=True)
    save(fig, "individual_niche_coverage_dense_rows", f"data/{EXP}")


def plot_lines(values: dict):
    """Coverage against the number of points per individual: mean +- std over the seeds, one line per measure."""
    fig = figure("Points per individual", "Coverage of the species' realised niche", width=HALF, height=250,
                 margin=dict(l=40, r=10, t=40, b=45), legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top"))
    for (m, name, color), dash in zip(MEASURES, ("solid", "dash", "solid")):
        mean = [np.mean(values[m, k]) for k in KS]
        std = [np.std(values[m, k], ddof=1) for k in KS]
        fig.add_scatter(x=KS, y=mean, mode="lines+markers", name=name, line=dict(color=color, dash=dash, width=2),
                        marker=dict(size=6), error_y=dict(type="data", array=std, thickness=1.5, width=4))
    fig.update_xaxes(type="log", tickvals=KS, ticktext=[tick(k) for k in KS])
    fig.update_yaxes(range=[0, 0.8], dtick=0.2)
    save(fig, "individual_niche_coverage_dense_lines", f"data/{EXP}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    dirs = sorted((DATA / EXP).glob("seed_*"), key=lambda d: int(d.name[5:]))
    if args.seeds is not None:
        dirs = [d for d in dirs if int(d.name[5:]) in args.seeds]
    values = {(m, k): [] for m, _, _ in MEASURES for k in KS}        # one mean per seed
    n_ind = 0
    for d in dirs:
        for m, per_k in coverages(d).items():
            for k, v in per_k.items():
                values[m, k].append(np.mean(v))
        n_ind += len(v)
        print(f"{d.name} done", flush=True)

    plot_columns(values)
    plot_rows(values)
    plot_lines(values)
    print(f"{len(dirs)} seeds, generations {GENS}, {n_ind} individuals in all")
    for m, name, _ in MEASURES:
        print(m, {k: f"{np.mean(values[m, k]):.3f} ± {np.std(values[m, k], ddof=1):.3f}" for k in KS})
