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
    return zg, zm, zd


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

def species_plot(Z, m_samples, d_samples):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))

    dendro = dendrogram(Z, above_threshold_color='k', ax=ax[0], color_threshold=100)

    order = dendro["leaves"]

    for d, m, c in zip(d_samples[order], m_samples[order], dendro["leaves_color_list"]):
        ax[1].scatter(*d.T, s=5, alpha=.3, color=c)
        ax[2].scatter(*m.T, s=5, alpha=.3, color=c)

    return fig, ax


def cluster_js_divergences(labels: np.ndarray, all_m: np.ndarray) -> dict:
    """
    Compute inter- and within-cluster JS divergences in one pass.

    For each cluster the mixture distribution is the mean of its members'
    distributions. Inter-cluster JS is computed between mixture distributions;
    within-cluster JS is the average pairwise JS between members of the same
    cluster (weighted by number of pairs).

    Parameters
    ----------
    labels : (N,) integer cluster assignments from fcluster
    all_m  : (N, C) pre-computed distributions per individual

    Returns
    -------
    dict with keys:
        "inter" : average pairwise JS between cluster mixtures (0.0 if <2 clusters)
        "within": weighted average pairwise JS within clusters (0.0 if all singletons)
    """
    from .utils import js_divergence

    cluster_ids = np.unique(labels)

    # per-cluster: mixture distribution and list of member distributions
    mixtures = []
    members_list = []
    for c in cluster_ids:
        members = all_m[labels == c]
        mixtures.append(members.mean(axis=0))
        members_list.append(members)

    # inter-cluster: pairwise JS between mixtures
    n_clusters = len(mixtures)
    inter_total, inter_count = 0.0, 0
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            inter_total += js_divergence(mixtures[i], mixtures[j])
            inter_count += 1
    inter = inter_total / inter_count if inter_count > 0 else 0.0

    # within-cluster: pairwise JS between members of same cluster
    within_total, within_count = 0.0, 0
    for members in members_list:
        n = len(members)
        for i in range(n):
            for j in range(i + 1, n):
                within_total += js_divergence(members[i], members[j])
                within_count += 1
    within = within_total / within_count if within_count > 0 else 0.0

    return {"inter": inter, "within": within}


def make_species_analysis(genotypes, all_m, all_d, centroids, threshold: float = 1.15) -> dict:
    zg, zm, zd = _compute_linkages(genotypes, all_m, all_d)
    
    dendro_g = dendrogram(zg, no_plot=True)
    dendro_m = dendrogram(zm, no_plot=True)
    dendro_d = dendrogram(zd, no_plot=True)

    gclusters = fcluster(zg, 100, criterion="distance")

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
        "n_species_genetic_dist": int(fcluster(zg, 100, criterion="distance").max()),
        "cluster_js_mut":         cluster_js_divergences(gclusters, all_m),
        "cluster_js_dev":         cluster_js_divergences(gclusters, all_d),
    }