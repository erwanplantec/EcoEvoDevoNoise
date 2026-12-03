"""Number of species over time (HDBSCAN clusters of the whole population) and net speciation rate.

    uv run python -m src.analysis.speciation data/<xx>/<cfg>[/<combo>] [...] [--every 10] [--workers 8] [--force]

Reads the `population` record of each run (genotypes of every occupant, randomly projected to 128 dims) and writes
<run>/species.npz:
    gens               (T,)     generations analysed
    min_cluster_sizes  (M,)     HDBSCAN setting, all computed (the count depends on it)
    n_species          (M, T)   clusters found; at least 1 while the population is alive, 0 if it is extinct
    noise_fraction     (M, T)   individuals in no cluster
    labels             (M, T, niches) int16, cluster of each occupant, -1 = noise, -2 = empty niche; labels are
                                arbitrary at each generation (not tracked in time)
    population         (T,)     number of occupants
The speciation rate is derived from `n_species` by `speciation_rate` (not stored: it depends on the smoothing).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.cluster import HDBSCAN

from src.log import saved_gens

MIN_CLUSTER_SIZES = (5, 10, 20)
FILE = "species.npz"


def cluster(genotypes: np.ndarray, min_cluster_size: int) -> np.ndarray:
    """(N, D) -> (N,) labels, -1 = noise. A single cluster is allowed: otherwise a homogeneous population is all
    noise (0 species)."""
    if len(genotypes) < min_cluster_size:
        return np.zeros(len(genotypes), int)
    return HDBSCAN(min_cluster_size=min_cluster_size, allow_single_cluster=True, copy=True).fit_predict(genotypes)


def analyse_run(run_dir: Path, every: int = 10, force: bool = False) -> str:
    out = run_dir / FILE
    if out.exists() and not force:
        return f"{run_dir}: already done"
    gens, labels = [], []
    for last in saved_gens(run_dir / "population"):
        with np.load(run_dir / "population" / f"gen-{last}.npz") as f:
            rows = np.flatnonzero(f["gens"] % every == 0)
            if not len(rows):
                continue
            chunk_gens, occupied, genotypes = f["gens"], f["occupied"], f["genotypes"]
        for i in rows:
            occ = occupied[i]
            row = np.full((len(MIN_CLUSTER_SIZES), len(occ)), -2, np.int16)
            if occ.any():
                x = genotypes[i][occ].astype(np.float32)
                for m, size in enumerate(MIN_CLUSTER_SIZES):
                    row[m, occ] = cluster(x, size)
            gens.append(chunk_gens[i])
            labels.append(row)
    if not gens:
        return f"{run_dir}: no population record"
    gens, labels = np.array(gens), np.stack(labels, axis=1)
    population = (labels[0] > -2).sum(-1)
    n_species = np.maximum(labels.max(-1) + 1, population > 0).astype(int)
    np.savez_compressed(out, gens=gens, min_cluster_sizes=np.array(MIN_CLUSTER_SIZES), n_species=n_species,
                        noise_fraction=(labels == -1).sum(-1) / np.maximum(population, 1),
                        labels=labels, population=population)
    return f"{run_dir}: {len(gens)} generations"


def load_species(run_dir: str | Path, min_cluster_size: int = 10) -> dict[str, np.ndarray]:
    """`gens`, `population`, `n_species`, `noise_fraction`, `labels` for one HDBSCAN setting."""
    with np.load(Path(run_dir) / FILE) as f:
        m = int(np.flatnonzero(f["min_cluster_sizes"] == min_cluster_size)[0])
        return {"gens": f["gens"], "population": f["population"],
                **{k: f[k][m] for k in ("n_species", "noise_fraction", "labels")}}


def pooled_species(run_dir: str | Path, k: int = 50, min_cluster_size: int = 10, end: int | None = None) -> dict:
    """Species over the last `k` generations (up to `end`), clustered together so that labels are consistent in time.

    Each individual counts once, although it lives several generations. The HDBSCAN minimum cluster size is
    `min_cluster_size` per generation, scaled by (distinct individuals) / (mean population), i.e. the same fraction of
    the points as in `analyse_run`. Needs a population record at every generation.
    Returns `genotypes`, `descriptors`, `fitnesses`, `labels` (N, ...), labels sorted by decreasing size, -1 = noise."""
    folder = Path(run_dir) / "population"
    files = saved_gens(folder)
    end = files[-1] if end is None else end
    keys, parts, sizes = ("genotypes", "descriptors", "fitnesses"), [], []
    for last in files:
        if last <= end - k:
            continue
        with np.load(folder / f"gen-{last}.npz") as f:
            for i in np.flatnonzero((f["gens"] > end - k) & (f["gens"] <= end)):
                occ = f["occupied"][i]
                parts.append([f[key][i][occ] for key in keys])
                sizes.append(occ.sum())
        if last >= end:
            break
    if len(sizes) != k:
        raise ValueError(f"{run_dir}: {len(sizes)} generations recorded out of the last {k}.")
    data = {key: np.concatenate([p[j] for p in parts]) for j, key in enumerate(keys)}
    _, first = np.unique(data["genotypes"], axis=0, return_index=True)
    data = {key: v[np.sort(first)] for key, v in data.items()}
    size = round(min_cluster_size * len(first) / np.mean(sizes))
    labels = HDBSCAN(min_cluster_size=size, min_samples=min_cluster_size, allow_single_cluster=True,
                     copy=True).fit_predict(data["genotypes"].astype(np.float32))
    order = np.argsort(-np.bincount(labels[labels >= 0]))
    rank = np.empty(len(order) + 1, int)
    rank[order], rank[-1] = np.arange(len(order)), -1
    return {**data, "labels": rank[labels], "min_cluster_size": size}


def smooth(gens: np.ndarray, y: np.ndarray, sigma: float, start: int = 0) -> np.ndarray:
    """Gaussian smoothing over time (last axis, evenly spaced `gens`), `sigma` in generations. The generations up to
    `start` (end of the warmup) and the following ones are smoothed separately, not to blur the opening."""
    y, width = np.asarray(y, float), sigma / (gens[1] - gens[0])
    parts = np.split(y, [int((gens <= start).sum())], axis=-1)
    return np.concatenate([gaussian_filter1d(p, width, axis=-1, mode="nearest") if p.shape[-1] else p
                           for p in parts], axis=-1)


def speciation_rate(gens: np.ndarray, n_species: np.ndarray, sigma: float = 200, start: int = 0) -> np.ndarray:
    """Net rate (speciations - extinctions), in species per 100 generations: time derivative of the number of
    species after `smooth`. The jump between the two parts (at `start`) is not counted as a rate."""
    y = smooth(gens, n_species, sigma, start)
    k = int((gens <= start).sum())
    return 100 * np.concatenate([np.gradient(y[..., part], gens[part], axis=-1)
                                 for part in (slice(0, k), slice(k, None)) if len(gens[part]) > 1], axis=-1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--force", action="store_true", help="recompute existing results")
    args = p.parse_args()
    runs = sorted({c.parent for f in args.folders for c in f.glob("**/config.yaml")})
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(partial(analyse_run, every=args.every, force=args.force), runs):
            print(message, flush=True)
