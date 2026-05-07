"""
tree_analysis.py — Detect and characterise transient cluster lineages (sprouts)
in evolutionary trajectories projected onto PC space.

Usage
-----
from src.analysis.tree_analysis import sprout_analysis

result = sprout_analysis(pcs_per_step, eps=10., min_samples=2,
                         max_match_dist=50., sprout_max_lifespan=3)
"""

from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Lineage:
    born:        int              # step index (not step value) at which lineage appeared
    died:        int | None       # step index at which it disappeared (None = still alive)
    centroids:   list = field(default_factory=list)   # centroid in PC space at each observed step
    sizes:       list = field(default_factory=list)   # number of members at each observed step
    step_values: list = field(default_factory=list)   # actual step values (time axis)

    def lifespan(self) -> int:
        """Duration in number of steps."""
        return self.died - self.born + 1

    def extent(self) -> float:
        """Max displacement of centroid from birth position."""
        c0 = np.array(self.centroids[0])
        return float(max(np.linalg.norm(np.array(c) - c0) for c in self.centroids))

    def mean_size(self) -> float:
        return float(np.mean(self.sizes))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cluster_step(pcs: np.ndarray, eps: float, min_samples: int):
    """
    DBSCAN cluster a (N, D) PC array.
    Returns (labels, centroids) where noise (label -1) is ignored and
    centroids[k] is the mean of cluster k (0-indexed contiguously).
    """
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(pcs)
    labels_raw = db.labels_
    cluster_ids = np.unique(labels_raw[labels_raw >= 0])

    # remap to 0-indexed
    remap = {old: new for new, old in enumerate(cluster_ids)}
    labels = np.full_like(labels_raw, -1)
    for old, new in remap.items():
        labels[labels_raw == old] = new

    centroids = np.array([pcs[labels == k].mean(axis=0)
                          for k in range(len(cluster_ids))]) if len(cluster_ids) > 0 else np.empty((0, pcs.shape[1]))
    return labels, centroids


def _match_clusters(
    centroids_prev: np.ndarray,
    centroids_curr: np.ndarray,
    max_dist: float,
) -> dict[int, int]:
    """
    Nearest-neighbour matching between previous and current cluster centroids.
    Each current cluster is matched to its closest previous cluster if within max_dist.
    Multiple current clusters can match the same previous one (split events).
    Returns {curr_k: prev_k} for matched pairs.
    """
    if len(centroids_prev) == 0 or len(centroids_curr) == 0:
        return {}
    diff = centroids_curr[:, None, :] - centroids_prev[None, :, :]  # (C_curr, C_prev, D)
    dist = np.linalg.norm(diff, axis=-1)                             # (C_curr, C_prev)
    nearest = dist.argmin(axis=1)                                    # (C_curr,)
    return {int(curr_k): int(nearest[curr_k])
            for curr_k in range(len(centroids_curr))
            if dist[curr_k, nearest[curr_k]] <= max_dist}


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def sprout_analysis(
    pcs_per_step: dict[int, np.ndarray],
    eps: float = 10.0,
    min_samples: int = 2,
    max_match_dist: float = 50.0,
    sprout_max_lifespan: int = 3,
) -> dict:
    """
    Detect transient cluster lineages (sprouts) in PC trajectories over time.

    Algorithm
    ---------
    1. At each sample step, DBSCAN-cluster genotypes in PC space.
    2. Match clusters to the previous step via centroid proximity (Hungarian).
    3. Track lineages: unmatched current clusters → born;
                       unmatched previous clusters → died.
    4. Sprout = lineage whose total lifespan ≤ sprout_max_lifespan steps.

    Parameters
    ----------
    pcs_per_step       : dict  step_value -> (N_i, D) PC array
    eps                : DBSCAN neighbourhood radius in PC space
    min_samples        : DBSCAN min neighbours to form a core point
    max_match_dist     : max centroid distance to accept a match across steps
    sprout_max_lifespan: lineages lasting ≤ this many steps are labelled sprouts

    Returns
    -------
    dict:
        "lineages"              : list[Lineage] — all detected lineages
        "sprouts"               : list[Lineage] — short-lived lineages only
        "n_lineages"            : int
        "n_sprouts"             : int
        "sprout_frequency"      : sprouts per inter-step interval
        "sprout_lifespans"      : (n_sprouts,) lifespan in number of steps
        "sprout_mean_lifespan"  : float
        "sprout_extents"        : (n_sprouts,) max centroid displacement from birth
        "sprout_mean_extent"    : float
        "sprout_mean_size"      : float — mean cluster size averaged over sprout lifetime
        "cluster_counts"        : dict step -> int, number of clusters at that step
    """
    steps = sorted(pcs_per_step.keys())
    n_steps = len(steps)

    # --- cluster each step ---
    step_labels:    dict[int, np.ndarray] = {}
    step_centroids: dict[int, np.ndarray] = {}
    cluster_counts: dict[int, int]        = {}

    for step in steps:
        labels, centroids = _cluster_step(pcs_per_step[step], eps, min_samples)
        step_labels[step]    = labels
        step_centroids[step] = centroids
        cluster_counts[step] = len(centroids)

    # --- lineage tracking ---
    # active: curr_cluster_id -> Lineage (alive at the current step)
    active: dict[int, Lineage] = {}
    all_lineages: list[Lineage] = []

    for t_idx, step in enumerate(steps):
        centroids_curr = step_centroids[step]
        labels_curr    = step_labels[step]
        n_curr         = len(centroids_curr)

        if t_idx == 0:
            for k in range(n_curr):
                active[k] = Lineage(
                    born=0, died=None,
                    centroids=[centroids_curr[k].copy()],
                    sizes=[int((labels_curr == k).sum())],
                    step_values=[step],
                )
            continue

        # match to previous step
        prev_ids      = list(active.keys())
        prev_cents    = np.array([active[pid].centroids[-1] for pid in prev_ids])
        matches       = _match_clusters(prev_cents, centroids_curr, max_match_dist)
        matched_prev  = set(matches.values())   # indices into prev_ids
        matched_curr  = set(matches.keys())     # curr cluster ids

        new_active: dict[int, Lineage] = {}

        # extend matched lineages
        for curr_k, prev_idx in matches.items():
            lin = active[prev_ids[prev_idx]]
            lin.centroids.append(centroids_curr[curr_k].copy())
            lin.sizes.append(int((labels_curr == curr_k).sum()))
            lin.step_values.append(step)
            new_active[curr_k] = lin

        # kill unmatched previous lineages
        for idx, prev_id in enumerate(prev_ids):
            if idx not in matched_prev:
                lin = active[prev_id]
                lin.died = t_idx - 1
                all_lineages.append(lin)

        # birth unmatched current clusters
        for curr_k in range(n_curr):
            if curr_k not in matched_curr:
                new_active[curr_k] = Lineage(
                    born=t_idx, died=None,
                    centroids=[centroids_curr[curr_k].copy()],
                    sizes=[int((labels_curr == curr_k).sum())],
                    step_values=[step],
                )

        active = new_active

    # close lineages still alive at last step
    for lin in active.values():
        lin.died = n_steps - 1
        all_lineages.append(lin)

    # --- classify sprouts ---
    sprouts = [lin for lin in all_lineages if lin.lifespan() <= sprout_max_lifespan]

    ls = np.array([s.lifespan()   for s in sprouts], dtype=float)
    ex = np.array([s.extent()     for s in sprouts], dtype=float)
    sz = np.array([s.mean_size()  for s in sprouts], dtype=float)

    return {
        "lineages":             all_lineages,
        "sprouts":              sprouts,
        "n_lineages":           len(all_lineages),
        "n_sprouts":            len(sprouts),
        "sprout_frequency":     len(sprouts) / max(n_steps - 1, 1),
        "sprout_lifespans":     ls,
        "sprout_mean_lifespan": float(ls.mean()) if len(sprouts) > 0 else 0.0,
        "sprout_extents":       ex,
        "sprout_mean_extent":   float(ex.mean()) if len(sprouts) > 0 else 0.0,
        "sprout_mean_size":     float(sz.mean()) if len(sprouts) > 0 else 0.0,
        "cluster_counts":       cluster_counts,
    }
