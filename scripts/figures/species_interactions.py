"""Interactions between species over time, from their pooled behaviour distributions: plots/baseline_long/
species_interactions.

    uv run python -m scripts.figures.species_interactions [--seeds 0 1 ...] [--cached]

--cached: only the generations already in the caches (no evaluation, caches not written).
Figures: plots/baseline_long/species_interactions (mean over the complete seeds; pooled level left, individual level
right) and plots/baseline_long/seed_<N>/species_interactions (each seed: number of species, then the two levels).

At every sample generation (every 500), the population record is clustered into species (HDBSCAN on the projected
genotypes, `cluster` of src/analysis/speciation.py, min cluster size MIN_CLUSTER_SIZE) and each sampled individual
gets the species of its niche (same generation, same repertoire). For each species s, three distributions over the
128 CVT cells of src/qd/evaluation.py, pooled over the species (not individual ones):
    b_s  realized    descriptors of every member of s in the population record
    d_s  developmental  union of the developmental distributions (N_EVALS developments) of the sampled members of s
    m_s  mutational  same, N_EVALS mutants of each sampled member, developed once
Samples are drawn with replacement: each distinct individual (niche) counts once.

Interaction matrices (S x S, all the species of the population record; D_JS in bits, in [0, 1]; high = little
overlap, i.e. weak interaction), saved for every sample generation in <run>/MATRICES, at two levels that are each
consistent between the diagonal (intraspecific) and the rest (interspecific):
    pooled (b, d, m)            off the diagonal: D_JS between the pooled distributions of species i and j.
                                diagonal: D_JS between the pooled distributions of two random halves of the members
                                (mean over N_SPLITS splits; at least 2 members). Halves hold fewer points than whole
                                species, which biases the diagonal up a little.
    individual (b_ind, d_ind, m_ind)  mean D_JS between the distributions of an individual of i and one of j (two
                                distinct individuals on the diagonal). b: an individual's realized behaviour is a single
                                point, so the D_JS of a pair is 0 (same cell) or 1: the probability that the two end in
                                different cells.
d, m use the sampled members (NaN for a species without any), b every member of the population. Pooling lowers D_JS
(it is jointly convex: the D_JS of two mixtures is at most the mean D_JS of their components), so only values of the
same level compare.
Summary figure (2 x 2: inter / intra, pooled / individual): the realised distribution only between pooled niches (an
individual's is a point; two halves of a species measure the sampling of its niche).
Curves: mean over the species with at least one sampled member (the same for the three kinds), off the diagonal
(interspecific, solid; at least 2 such species) and on it (intraspecific, dashed).

The sampled individuals are evaluated once and cached, with the species, in <run>/species_interactions.npz (delete it
to recompute); interrupted runs resume.
"""
import argparse
from pathlib import Path

import numpy as np

from plotly.subplots import make_subplots

from src.analysis.speciation import cluster
from src.figures.theme import AQUA, DATA, DEV, GRID, INK, MUT, MUTED, WIDTH, add_band, rgba, save

EXP = "baseline_long"
MIN_CLUSTER_SIZE = 10
N_EVALS = 64
CACHE = "species_interactions.npz"
MATRICES = "species_interaction_matrices.npz"
N_SPLITS = 10          # random halves per species (pooled intraspecific)
SAVE_EVERY = 10         # sample generations between two writes of the cache
SMOOTH = 0.03           # decades: gaussian smoothing of the per-seed curves in log(generation)
LOG_X = dict(type="log", range=np.log10([500, 100_000]), tickvals=[500, 1000, 2000, 5000, 10_000, 20_000, 50_000,
             100_000], ticktext=["500", "1k", "2k", "5k", "10k", "20k", "50k", "100k"])


def smooth_log(gens: np.ndarray, y: np.ndarray, sigma: float = SMOOTH) -> np.ndarray:
    """Gaussian smoothing in log10(generation) (same width on the log axis everywhere); NaN ignored, and kept where
    `y` is NaN (no value is made up)."""
    x = np.log10(gens)
    w = np.exp(-0.5 * ((x[:, None] - x[None]) / sigma) ** 2) * np.isfinite(y)[None]
    return np.where(np.isfinite(y), (w * np.nan_to_num(y)[None]).sum(1) / w.sum(1), np.nan)
KINDS = {"b": ("Realized (niche)", AQUA), "d": ("Developmental", DEV), "m": ("Mutational", MUT)}


def js(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits."""
    m = (p + q) / 2
    kl = lambda a: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(m > 0, m, 1)), 0))
    return float((kl(p) + kl(q)) / 2)


def compute_run(run_dir: Path, cached: bool = False) -> dict:
    """Species labels and sample evaluations of every sample generation, cached in <run>/CACHE. `cached`: what the
    cache holds only, nothing written."""
    import jax
    import jax.random as jr
    from src.experiment import load_run, make_algo
    from src.qd.evaluation import eval_developmental_distribution, eval_mutational_distribution

    path = run_dir / CACHE
    data = dict(np.load(path)) if path.exists() else {}
    run = load_run(run_dir)
    if data and "sample_niches" not in data:        # older cache
        data["sample_niches"] = np.stack([run.load_sample(g).repertoire.niche_ids for g in data["gens"]])
        if not cached:
            np.savez_compressed(path, **data)
    todo = [g for g in run.samples if g not in set(data.get("gens", []))]
    if not todo or cached:
        return data
    task = run.experiment.task
    _, mutation_fn, _ = make_algo(run.config)

    def one(g, g_infos, key, infos):
        return (eval_developmental_distribution(g, jr.fold_in(key, 0), infos, N_EVALS, task)[1],
                eval_mutational_distribution(g, g_infos, jr.fold_in(key, 1), infos, N_EVALS, task, mutation_fn)[1])
    evaluate = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, {"intervention": None, "parent_bd": 0})))

    fields = ("gens", "pop_labels", "pop_descriptors", "sample_labels", "sample_valid", "sample_niches", "dev",
              "mut")
    rows = {k: list(data.get(k, [])) for k in fields}
    for n, gen in enumerate(todo):
        with np.load(run_dir / "population" / f"gen-{gen}.npz") as f:
            i = int(np.flatnonzero(f["gens"] == gen)[0])
            occ, genotypes, descriptors = f["occupied"][i], f["genotypes"][i], f["descriptors"][i]
        labels = np.full(len(occ), -2, int)          # -1 = noise, -2 = empty niche
        if occ.any():
            labels[occ] = cluster(genotypes[occ].astype(np.float32), MIN_CLUSTER_SIZE)
        state = run.load_sample(gen)
        r = state.repertoire
        valid = np.isfinite(r.fitnesses)
        infos = {"intervention": state.intervention_prms, "parent_bd": r.descriptors}
        keys = jax.vmap(lambda i: jr.fold_in(jr.key(gen), i))(np.arange(len(valid)))
        dev, mut = (np.asarray(x) for x in evaluate(r.genotypes, r.genotype_infos, keys, infos))
        for k, v in zip(fields, (gen, labels, descriptors, np.where(valid, labels[r.niche_ids], -2), valid,
                                 np.asarray(r.niche_ids), dev, mut)):
            rows[k].append(v)
        print(f"{run_dir.name} generation {gen}: {labels.max() + 1} species, "
              f"{len(set(rows['sample_labels'][-1][valid]) - {-1})} sampled", flush=True)
        if (n + 1) % SAVE_EVERY == 0 or n == len(todo) - 1:
            order = np.argsort(rows["gens"])
            data = {k: np.stack(v)[order] for k, v in rows.items()}
            np.savez_compressed(path, **data)
    return data


def pairwise_js(h: np.ndarray) -> np.ndarray:
    """(n, C) distributions -> (n, n) D_JS in bits."""
    p, q = h[:, None], h[None]
    m = (p + q) / 2
    kl = lambda a: np.sum(np.where(a > 0, a * np.log2(np.where(a > 0, a, 1) / np.where(m > 0, m, 1)), 0), -1)
    return (kl(p) + kl(q)) / 2


def interactions(data: dict, seed: int = 0) -> dict[str, np.ndarray]:
    """Interaction matrices at every generation, NaN-padded to the largest number of species, (T, S, S):
    `b`, `d`, `m` (pooled level) and `b_ind`, `d_ind`, `m_ind` (individual level); `n_members` (T, S) in the
    population, `n_sampled` (T, S) distinct sampled members."""
    from scipy.spatial import cKDTree
    from src.qd.evaluation import discretizations
    tree = cKDTree(np.asarray(discretizations[0]))
    C = tree.n
    cells = lambda xy: tree.query(np.asarray(xy, float).reshape(-1, 2))[1]
    hist = lambda xy: np.bincount(cells(xy), minlength=C) / max(len(cells(xy)), 1)
    rng = np.random.default_rng(seed)
    T, S = len(data["gens"]), int(data["pop_labels"].max()) + 1
    out = {k + level: np.full((T, S, S), np.nan) for k in "bdm" for level in ("", "_ind")}
    out["n_members"], out["n_sampled"] = np.zeros((T, S), int), np.zeros((T, S), int)
    for t in range(T):
        pop, smp = data["pop_labels"][t], data["sample_labels"][t]
        _, first = np.unique(data["sample_niches"][t], return_index=True)     # distinct individuals
        ind = first[smp[first] >= 0]
        lab = smp[ind]
        n = int(pop.max()) + 1
        out["n_members"][t, :n] = np.bincount(pop[pop >= 0], minlength=n)
        out["n_sampled"][t, :n] = np.bincount(lab, minlength=n)
        # one distribution per individual: (members, cells) counts / per-member histograms
        units = {"b": [np.eye(C)[cells(data["pop_descriptors"][t][pop == s])] for s in range(n)],
                 "d": [np.stack([hist(x) for x in data["dev"][t][ind[lab == s]]]) if (lab == s).any()
                       else np.zeros((0, C)) for s in range(n)]}
        units["m"] = [np.stack([hist(x) for x in data["mut"][t][ind[lab == s]]]) if (lab == s).any()
                      else np.zeros((0, C)) for s in range(n)]
        for k, per_species in units.items():
            sizes = np.array([len(u) for u in per_species])
            have = np.flatnonzero(sizes > 0)
            if not len(have):       # e.g. every sampled individual in noise
                continue
            # individual level: mean D_JS over pairs of individuals (distinct ones on the diagonal)
            allu = np.concatenate([per_species[s] for s in have])
            owner = np.repeat(have, sizes[have])
            if k == "b":            # points: D_JS = 0 (same cell) or 1, from the cell counts
                counts = np.stack([u.sum(0) for u in per_species])          # (n, C)
                same = counts @ counts.T                                    # pairs in the same cell
                same[np.diag_indices(n)] -= sizes                           # not an individual with itself
                pairs = np.outer(sizes, sizes) - np.diag(sizes)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out["b_ind"][t, :n, :n] = np.where(pairs > 0, 1 - same / pairs, np.nan)
            else:
                D = pairwise_js(allu)
                for a in have:
                    for b in have:
                        block = D[np.ix_(owner == a, owner == b)]
                        if a == b:
                            block = block[~np.eye(len(block), dtype=bool)]
                        if block.size:
                            out[k + "_ind"][t, a, b] = block.mean()
            # pooled level: D_JS between the pooled distributions; diagonal: two random halves of the members
            pooled = np.stack([u.mean(0) if len(u) else np.zeros(C) for u in per_species])
            P = pairwise_js(pooled[have])
            out[k][t][np.ix_(have, have)] = P
            for s in have:
                u = per_species[s]
                if len(u) < 2:
                    out[k][t, s, s] = np.nan
                    continue
                splits = []
                for _ in range(N_SPLITS):
                    perm = rng.permutation(len(u))
                    half = len(u) // 2
                    splits.append(js(u[perm[:half]].mean(0), u[perm[half:]].mean(0)))
                out[k][t, s, s] = np.mean(splits)
    return out


def summary(m: dict) -> dict[str, np.ndarray]:
    """Mean interspecific (off the diagonal) and intraspecific (diagonal) interaction of each kind and level, over the
    species with at least one sampled member: `b`, `b_intra`, `b_ind`, `b_ind_intra`, ... (T,)."""
    out = {}
    for kind in [k + level for k in "bdm" for level in ("", "_ind")]:
        inter, intra = [], []
        for t in range(len(m[kind])):
            keep = np.flatnonzero(m["n_sampled"][t] > 0)
            sub = m[kind][t][np.ix_(keep, keep)]
            off, diag = sub[~np.eye(len(keep), dtype=bool)], np.diag(sub)
            inter.append(np.nanmean(off) if np.isfinite(off).any() else np.nan)
            intra.append(np.nanmean(diag) if np.isfinite(diag).any() else np.nan)
        out[kind], out[f"{kind}_intra"] = np.array(inter), np.array(intra)
    return out


LEVELS = (("", "Pooled distributions of the species"), ("_ind", "Individual distributions"))
SHORT = {"b": "realised", "d": "<b>d</b>", "m": "<b>m</b>"}      # legend of the compact figure


def plot(results: dict[int, dict], gens: np.ndarray):
    """Mean over seeds (band: std), 2 x 2: interspecific (top), pooled (left) and individual (right) levels;
    intraspecific (bottom right), individual level only; the legend in the empty bottom left cell. Pooled
    intraspecific is left out: species have few sampled members (median 2 after 10k generations), so its two halves
    are mostly single individuals, i.e. the individual level again."""
    keep = gens > 0                 # log axis
    gens = gens[keep]
    results = {seed: {k: v[keep] for k, v in r.items()} for seed, r in results.items()}
    fig = make_subplots(2, 2, horizontal_spacing=0.12, vertical_spacing=0.16,
                        subplot_titles=["Pooled (species)", "Individuals", "", ""])
    fig.update_layout(width=WIDTH - 250, height=320, margin=dict(l=50, r=10, t=30, b=45),   # next to a 250 px panel
                      legend=dict(orientation="v", x=0.22, xanchor="center", y=0.22, yanchor="middle",
                                  title_text="D<sub>JS</sub> (bits) of:"))
    fig.update_annotations(font_size=12)
    for row, col, suffix, level in ((1, 1, "", ""), (1, 2, "", "_ind"), (2, 2, "_intra", "_ind")):
        for k, (_, color) in KINDS.items():
            if k == "b" and (row, col) != (1, 1):     # realised: only between the pooled niches (see docstring)
                continue
            y = np.stack([r[k + level + suffix] for r in results.values()])
            mean, std = smooth_log(gens, np.nanmean(y, 0)), smooth_log(gens, np.nanstd(y, 0))
            add_band(fig, gens, mean, mean - std, mean + std, color,
                     SHORT[k] if (row, col) == (1, 1) else None, row=row, col=col)
    minor_x = [m * 10 ** e for e in (2, 3, 4) for m in range(1, 10) if 500 <= m * 10 ** e <= 100_000]
    fig.update_xaxes(**{**LOG_X, "tickvals": [1000, 10_000, 100_000], "ticktext": ["1k", "10k", "100k"]},
                     showgrid=True, minor=dict(tickvals=minor_x, showgrid=True, gridcolor=GRID, ticklen=0))
    fig.update_xaxes(title_text="Generation", row=2, col=2)
    fig.update_yaxes(range=[0, 1], dtick=0.5, minor=dict(dtick=0.1, showgrid=True, gridcolor=GRID, ticklen=0))
    fig.update_yaxes(title_text="Inter", row=1, col=1)
    fig.update_yaxes(title_text="Intra", row=2, col=2)
    fig.update_xaxes(visible=False, row=2, col=1)
    fig.update_yaxes(visible=False, row=2, col=1)
    save(fig, "species_interactions", f"data/{EXP}")


def plot_seed(seed: int, gens: np.ndarray, m: dict, r: dict):
    """Number of species (all / with a sampled member) on top; then interspecific (solid) and intraspecific (dashed)
    interaction of each kind, pooled level then individual level: raw (faint) and smoothed (SMOOTH decades)."""
    fig = make_subplots(3, 1, shared_xaxes=True, row_heights=[0.18, 0.41, 0.41], vertical_spacing=0.06,
                        subplot_titles=["", *(t for _, t in LEVELS)])
    fig.update_layout(width=WIDTH + 170, height=600, margin=dict(l=50, r=20, t=30, b=45),
                      legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top"))
    fig.update_annotations(font_size=12)
    keep = gens > 0                 # generation 0 (a single species) is not on the log axis
    for y, name, color in (((m["n_members"] > 0).sum(1), "species", INK),
                           ((m["n_sampled"] > 0).sum(1), "with a sampled member", MUTED)):
        fig.add_scatter(x=gens[keep], y=y[keep], mode="lines", name=name, line=dict(color=color, width=1.5),
                        row=1, col=1, legendgroup="n", legendgrouptitle_text="Species:")
    for row, (level, _) in enumerate(LEVELS, 2):
        for k, (name, color) in KINDS.items():
            for suffix, dash, label in (("", "solid", "inter"), ("_intra", "dash", "intra")):
                y = r[k + level + suffix][keep]
                fig.add_scatter(x=gens[keep], y=y, mode="lines", showlegend=False, hoverinfo="skip", row=row, col=1,
                                line=dict(color=rgba(color, 0.25), width=0.8))
                fig.add_scatter(x=gens[keep], y=smooth_log(gens[keep], y), mode="lines", name=f"{name}, {label}",
                                showlegend=row == 2, row=row, col=1, line=dict(color=color, dash=dash, width=2),
                                legendgroup="d", legendgrouptitle_text="D<sub>JS</sub>:")
        fig.update_yaxes(title_text="Mean D<sub>JS</sub> (bits)", range=[0, 1], row=row, col=1)
    fig.update_yaxes(title_text="Species", rangemode="tozero", row=1, col=1)
    fig.update_xaxes(**LOG_X)
    fig.update_xaxes(title_text="Generation", row=3, col=1)
    save(fig, "species_interactions", f"data/{EXP}/seed_{seed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--cached", action="store_true", help="use the caches as they are (no evaluation)")
    args = p.parse_args()
    dirs = sorted((DATA / EXP).glob("seed_*"), key=lambda d: int(d.name[5:]))
    if args.seeds is not None:
        dirs = [d for d in dirs if int(d.name[5:]) in args.seeds]
    data = {int(d.name[5:]): compute_run(d, args.cached) for d in dirs}
    data = {s: v for s, v in data.items() if v}
    last = max(v["gens"][-1] for v in data.values())
    complete = {s: v for s, v in data.items() if v["gens"][-1] == last}
    print("seeds shown (complete):", sorted(complete), "- left out:", sorted(set(data) - set(complete)))
    for s, v in data.items():
        m = interactions(v, s)
        if not args.cached:
            np.savez_compressed(DATA / EXP / f"seed_{s}" / MATRICES, gens=v["gens"], **m)
        plot_seed(s, v["gens"], m, summary(m))
        if s in complete:
            complete[s] = summary(m)
            print(f"seed {s}: species {np.median((m['n_members'] > 0).sum(1)):.0f} (median), sampled "
                  f"{np.median((m['n_sampled'] > 0).sum(1)):.0f}", flush=True)
    plot(complete, next(v["gens"] for s, v in data.items() if s in complete))
