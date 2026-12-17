"""Coverage of the realised niche of a species by the variational distributions of its individuals, over time:
plots/baseline_long/individual_niche_coverage.{pdf,png}

    uv run python -m scripts.figures.species_interactions          # first: fills <run>/species_interactions.npz
    uv run python -m scripts.figures.individual_niche_coverage

From the cache of species_interactions.py (every sample generation, every 500): species = HDBSCAN clusters of the
population record; each distinct sampled individual i of a species s has N_EVALS developments and N_EVALS mutants.
Niches are the atomic niches of the run (CVT centroids). The realised niche b_s of a species is the share of its
members (population record, at that generation) in each atomic niche. Coverage of b_s by a set of points: the share
of b_s in the atomic niches the points reach (as in events_coverage.py).
    own species    coverage of b_s by the mutants of i (m) and by its developments (d)
    other species  mean over the other species s' of the coverage of b_s' by the mutants of i
Each curve: mean over the individuals at each generation, smoothed in log(generation), then mean +- std over the seeds.
"""
import numpy as np
from scipy.spatial import cKDTree

from scripts.figures.species_interactions import EXP, LOG_X, compute_run, smooth_log
from src.experiment import load_run
from src.figures.theme import DATA, DEV, HALF, MUT, add_band, figure, save

KEYS = ("m_own", "d_own", "m_other")


def curves(data: dict, centroids: np.ndarray, n: int | None = None) -> dict[str, np.ndarray]:
    """`n`: only the first n developments / mutants of each individual (all if None)."""
    tree = cKDTree(centroids)
    C = len(centroids)
    cells = lambda xy: tree.query(np.clip(np.asarray(xy, float).reshape(-1, 2), 0, 1))[1]
    reached = lambda xy: np.bincount(cells(xy), minlength=C) > 0
    out = {k: np.full(len(data["gens"]), np.nan) for k in KEYS}
    for t in range(len(data["gens"])):
        pop, smp = data["pop_labels"][t], data["sample_labels"][t]
        _, first = np.unique(data["sample_niches"][t], return_index=True)     # distinct individuals
        ind = first[smp[first] >= 0]
        if not len(ind):
            continue
        species = np.unique(pop[pop >= 0])
        niche = {s: data["pop_descriptors"][t][pop == s] for s in species}
        b = {s: np.bincount(cells(x), minlength=C) / len(x) for s, x in niche.items()}
        rows = []
        for i in ind:
            s = smp[i]
            m = reached(data["mut"][t][i][:n])
            others = [b[o][m].sum() for o in species if o != s]
            rows.append((b[s][m].sum(), b[s][reached(data["dev"][t][i][:n])].sum(),
                         np.mean(others) if others else np.nan))
        out["m_own"][t], out["d_own"][t], out["m_other"][t] = np.nanmean(rows, 0)
    return out


if __name__ == "__main__":
    dirs = sorted((DATA / EXP).glob("seed_*"), key=lambda d: int(d.name[5:]))
    data = {int(d.name[5:]): compute_run(d, cached=True) for d in dirs}
    data = {s: v for s, v in data.items() if v}
    last = max(v["gens"][-1] for v in data.values())
    data = {s: v for s, v in data.items() if v["gens"][-1] == last}
    gens = next(iter(data.values()))["gens"]
    keep = gens > 0                                     # log axis
    res = {}
    for s, v in data.items():
        centroids = np.asarray(load_run(DATA / EXP / f"seed_{s}").load_checkpoint().repertoire.centroids)
        res[s] = {k: smooth_log(gens[keep], y[keep]) for k, y in curves(v, centroids).items()}
    print("seeds:", sorted(res))

    fig = figure("Generation", "Coverage of the species' realised niche", width=HALF + 120, height=300,
                 margin=dict(l=40, r=10, t=40, b=110),
                 legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.32, yanchor="top"))
    for k, name, color, dash in (("m_own", "<b>m</b>, own species", MUT, "solid"),
                                 ("d_own", "<b>d</b>, own species", DEV, "solid"),
                                 ("m_other", "<b>m</b>, other species (mean)", MUT, "dash")):
        y = np.stack([r[k] for r in res.values()])
        mean, std = np.nanmean(y, 0), np.nanstd(y, 0)
        if dash == "solid":
            add_band(fig, gens[keep], mean, mean - std, mean + std, color, name)
        else:
            fig.add_scatter(x=gens[keep], y=mean, mode="lines", name=name, line=dict(color=color, dash=dash, width=1.5))
    fig.update_xaxes(**LOG_X)
    fig.update_yaxes(range=[0, 1])
    save(fig, "individual_niche_coverage", f"data/{EXP}")
    final = {k: np.mean([r[k][-1] for r in res.values()]) for k in KEYS}
    print("last generation (mean over seeds):", {k: round(v, 3) for k, v in final.items()})
