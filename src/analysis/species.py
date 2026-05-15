from jax.flatten_util import ravel_pytree
from scipy.cluster.hierarchy import dendrogram, fcluster, inconsistent, linkage
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

import jax
import numpy as np

from .utils import js_divergence


def _compute_linkages(genotypes, all_m, all_d):
    flat_genotypes = np.asarray(jax.vmap(lambda tree: ravel_pytree(tree)[0])(genotypes))
    n_components = min(128, flat_genotypes.shape[0], flat_genotypes.shape[1])
    pcs = PCA(n_components=n_components).fit_transform(flat_genotypes)
    zm = linkage(all_m, method="average", optimal_ordering=True, metric=lambda p, q: js_divergence(p,q))#type:ignore
    zd = linkage(all_d, method="average", optimal_ordering=True, metric=lambda p, q: js_divergence(p,q))#type:ignore
    zg = linkage(pcs, method="average", optimal_ordering=True,)
    return zg, zm, zd, pcs


def n_species_from_linkage(Z: np.ndarray, depth: int = 2, threshold: float = 1.15) -> int:
    """
    Estimate the number of species from a linkage matrix using the
    inconsistency coefficient.

    For each merge i the inconsistency coefficient is:
        I[i] = (d[i] - mean(d[i-depth+1 : i+1])) / std(d[i-depth+1 : i+1])

    The dendrogram is cut wherever I[i] > threshold; the number of resulting
    clusters is returned as the estimated species count.

    Parameters
    ----------
    Z         : (n-1, 4) linkage matrix from scipy.cluster.hierarchy.linkage
    depth     : levels below each merge used to compute local mean/std (default 2)
    threshold : inconsistency coefficient cut-off (scipy default 1.15)

    Returns
    -------
    Estimated number of species (int >= 1).
    """
    labels = fcluster(Z, threshold, criterion="inconsistent", depth=depth)
    return int(labels.max())


def n_species_log_ratio(Z: np.ndarray, min_ratio: float = np.log(2)) -> int:
    """
    Estimate the number of species from a linkage matrix using the largest
    log-ratio between consecutive merge distances (scale-invariant gap detection).

    The cut is placed at the largest multiplicative jump in merge distances:
        ratio[i] = log(d[i+1] / d[i])

    If no ratio exceeds min_ratio (i.e. no jump is at least a factor of e^min_ratio),
    returns 1 (no meaningful cluster structure detected).

    Parameters
    ----------
    Z         : (n-1, 4) linkage matrix from scipy.cluster.hierarchy.linkage
    min_ratio : minimum log-ratio to accept a cut (default log(2) ≈ 0.693,
                meaning distances must at least double)

    Returns
    -------
    Estimated number of species (int >= 1).
    """
    if Z.shape[0] < 2:
        return 1
    d = Z[:, 2]
    eps = 1e-10
    log_d = np.log(d + eps)
    ratios = np.diff(log_d)
    best = int(np.argmax(ratios))
    if ratios[best] < min_ratio:
        return 1
    # best is the index of the gap between d[best] and d[best+1]
    # cutting there leaves (n-1 - best) clusters
    n = Z.shape[0] + 1
    return n - 1 - best

def n_species_hdbscan(
    pcs: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int | None = None,
) -> dict:
    """
    Estimate species count from PC-projected genotypes using HDBSCAN.

    HDBSCAN is parameter-light and handles variable-density clusters without
    requiring a distance threshold. Points that don't belong to any cluster
    are labelled -1 (noise).

    Parameters
    ----------
    pcs              : (N, D) array of PC-projected genotypes
    min_cluster_size : minimum points to form a cluster (main sensitivity parameter)
    min_samples      : neighbourhood size for core-point determination;
                       defaults to min_cluster_size when None

    Returns
    -------
    dict with keys:
        "n_species"      : number of clusters found (noise excluded)
        "labels"         : (N,) integer cluster labels (-1 = noise)
        "probabilities"  : (N,) soft membership probability per point
        "noise_fraction" : fraction of points labelled as noise
    """
    from sklearn.cluster import HDBSCAN

    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clusterer.fit_predict(pcs)
    n_species = max(int(labels.max()) + 1, 0)  # labels are 0-indexed; all-noise → 0

    return {
        "n_species":      n_species,
        "labels":         labels,
        "probabilities":  clusterer.probabilities_,
        "noise_fraction": float((labels == -1).mean()),
    }


def species_plot(Z, m_samples, d_samples):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))

    dendro = dendrogram(Z, above_threshold_color='k', ax=ax[0], color_threshold=100)

    order = dendro["leaves"]

    for d, m, c in zip(d_samples[order], m_samples[order], dendro["leaves_color_list"]):
        ax[1].scatter(*d.T, s=5, alpha=.3, color=c)
        ax[2].scatter(*m.T, s=5, alpha=.3, color=c)

    return fig, ax


def pairwise_js_matrix(all_m: np.ndarray) -> np.ndarray:
    """Compute the upper-triangle pairwise JS divergence matrix (N, N), zero on diagonal."""
    from .utils import js_divergence
    N = len(all_m)
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            D[i, j] = D[j, i] = js_divergence(all_m[i], all_m[j])
    return D


def cluster_js_divergences(labels: np.ndarray, all_m: np.ndarray,
                            D: np.ndarray | None = None) -> dict:
    """
    Compute inter- and within-cluster JS divergences from all pairwise JS values.

    Within-cluster divergence: average JS over all pairs (i, j) where labels[i] == labels[j].
    Between-cluster divergence: average JS over all pairs (i, j) where labels[i] != labels[j].

    Parameters
    ----------
    labels : (N,) integer cluster assignments from fcluster
    all_m  : (N, C) pre-computed distributions per individual
    D      : optional (N, N) pre-computed pairwise JS matrix; computed if not provided

    Returns
    -------
    dict with keys:
        "inter" : average JS between members of different clusters
        "within": average JS between members of the same cluster (0.0 if all singletons)
    """
    if D is None:
        D = pairwise_js_matrix(all_m)

    N = len(labels)
    within_total, within_count = 0.0, 0
    inter_total,  inter_count  = 0.0, 0

    for i in range(N):
        for j in range(i + 1, N):
            if labels[i] == labels[j]:
                within_total += D[i, j]
                within_count += 1
            else:
                inter_total += D[i, j]
                inter_count += 1

    return {
        "inter":  inter_total  / inter_count  if inter_count  > 0 else 0.0,
        "within": within_total / within_count if within_count > 0 else 0.0,
    }


def find_best_threshold(
    Z: np.ndarray,
    all_m: np.ndarray,
    candidates: np.ndarray | None = None,
    criterion: str = "distance",
    D: np.ndarray | None = None,
) -> dict:
    """
    Find the clustering threshold that maximises inter / within JS divergence ratio.

    Pairwise JS divergences are computed once and reused across all candidate thresholds.

    Parameters
    ----------
    Z          : linkage matrix (e.g. zg from _compute_linkages)
    all_m      : (N, C) pre-computed distributions per individual
    candidates : 1-D array of threshold values to try.
                 Defaults to 20 values log-spaced between the 5th and 95th
                 percentile of merge distances in Z.
    criterion  : fcluster criterion (default "distance")

    Returns
    -------
    dict with keys:
        "best_threshold"  : float
        "best_ratio"      : float
        "n_clusters"      : int at best threshold
        "ratios"          : (n_candidates,) array of inter/within ratios
        "thresholds"      : (n_candidates,) candidate thresholds tried
    """
    if candidates is None:
        candidates = np.asarray([10, 50, 100, 150, 200])

    if D is None:
        D = pairwise_js_matrix(all_m)

    eps = 1e-10
    ratios = np.zeros(len(candidates))
    for k, t in enumerate(candidates):
        labels = fcluster(Z, t, criterion=criterion)
        divs   = cluster_js_divergences(labels, all_m, D=D)
        ratios[k] = divs["inter"] / (divs["within"] + eps)

    best_k = int(np.argmax(ratios))
    best_t = candidates[best_k]
    best_labels = fcluster(Z, best_t, criterion=criterion)

    return {
        "best_threshold": float(best_t),
        "best_ratio":     float(ratios[best_k]),
        "n_clusters":     int(best_labels.max()),
        "ratios":         ratios,
        "thresholds":     candidates,
    }


def make_species_analysis(
    genotypes,
    all_m,
    all_d,
    centroids,
    threshold: float = 1.15,
    hdbscan_min_cluster_size: int = 5,
    hdbscan_min_samples: int | None = None,
) -> dict:
    if all_m.shape[0] < 10:
        print(f"  Skipping species analysis: only {all_m.shape[0]} individuals (need >= 10).")
        return {}
    zg, zm, zd, pcs = _compute_linkages(genotypes, all_m, all_d)

    dendro_g = dendrogram(zg, no_plot=True)
    dendro_m = dendrogram(zm, no_plot=True)
    dendro_d = dendrogram(zd, no_plot=True)

    gclusters = fcluster(zg, 100, criterion="distance")

    D_m = pairwise_js_matrix(all_m)
    D_d = pairwise_js_matrix(all_d)

    return {
        "linkages":    {"genotype": zg, "mutational": zm, "developmental": zd},
        "dendrograms": {"genotype": dendro_g, "mutational": dendro_m, "developmental": dendro_d},
        "n_species_inconsistency": {
            "genotype":      n_species_from_linkage(zg, threshold=threshold),
            "mutational":    n_species_from_linkage(zm, threshold=threshold),
            "developmental": n_species_from_linkage(zd, threshold=threshold),
        },
        "n_species_log_ratio": {
            "genotype":      n_species_log_ratio(zg),
            "mutational":    n_species_log_ratio(zm),
            "developmental": n_species_log_ratio(zd),
        },
        "n_species_hdbscan":  n_species_hdbscan(
            pcs,
            min_cluster_size=hdbscan_min_cluster_size,
            min_samples=hdbscan_min_samples,
        ),
        "n_species_genetic_dist": int(fcluster(zg, 100, criterion="distance").max()),
        "cluster_js_mut":         cluster_js_divergences(gclusters, all_m, D=D_m),
        "cluster_js_dev":         cluster_js_divergences(gclusters, all_d, D=D_d),
        "best_threshold_mut":     find_best_threshold(zg, all_m, D=D_m),
        "best_threshold_dev":     find_best_threshold(zg, all_d, D=D_d),
    }