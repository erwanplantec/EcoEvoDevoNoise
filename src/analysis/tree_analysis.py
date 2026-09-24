"""
tree_analysis.py — Detect and characterise transient cluster lineages (sprouts)
in evolutionary trajectories projected onto PC space.

Lineage reconstruction goes backwards from the last time step (tree top).
Each active tip searches for its closest predecessor centroid; centroids at t-1
that are not claimed by any tip start their own new lineages (they had no
descendants → sprout endpoints).

Usage
-----
from src.analysis.tree_analysis import sprout_analysis

result = sprout_analysis(pcs_per_step, eps=10., min_samples=2,
                         max_match_dist=50., sprout_max_lifespan=3)
"""

from dataclasses import dataclass, field

import numpy as np
import networkx as nx
from sklearn.cluster import DBSCAN
import math


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

from dataclasses import dataclass, field

@dataclass
class Lineage:
    tip_step_idx:  int              # step index (into sorted steps) where this lineage ends (top of branch)
    root_step_idx: int | None       # step index where it merges into a longer lineage (None = reaches t=0)
    centroids:     list = field(default_factory=list)  # centroid positions, ordered tip → root
    step_values:   list = field(default_factory=list)  # actual step values, ordered tip → root
    parent:        'Lineage | None' = None              # lineage this one joined (None = reaches t=0 or dies alone)
    childs:        'list[Lineage|None]' = field(default_factory=list)

    def lifespan(self) -> int:
        """Duration in number of steps (tip to root inclusive)."""
        return len(self.centroids)

    def extent(self) -> float:
        """Max displacement of centroid from tip position."""
        c0 = np.array(self.centroids[0])
        return float(max(np.linalg.norm(np.array(c) - c0) for c in self.centroids))


def _nearest_predecessor(tip: np.ndarray, prev_centroids: np.ndarray, max_dist: float) -> int | None:
    """Return index of closest centroid in prev_centroids within max_dist, or None."""
    dists = np.linalg.norm(prev_centroids - tip, axis=-1)
    idx = int(dists.argmin())
    return idx if dists[idx] <= max_dist else None


def reconstruct_lineages(
    step_centroids: dict[int, np.ndarray],
    step_sizes:     dict[int, np.ndarray],
    max_match_dist: float = 50.0,
) -> list[Lineage]:
    """
    Reconstruct lineages by tracing backwards from the last time step.

    At each step t going backwards:
      - Each active tip finds its nearest centroid at t-1.
      - Centroids at t-1 NOT claimed by any tip → they had no descendants at t
        → they are lineage endpoints; start a new lineage from them.
      - Active tips that find no predecessor within max_match_dist → their
        lineage ends (e.g. cluster vanishes between samples).

    Parameters
    ----------
    step_centroids : dict step_value -> (K_t, D) centroid array
    step_sizes     : dict step_value -> (K_t,) cluster sizes
    max_match_dist : max centroid distance to accept a match

    Returns
    -------
    list of Lineage objects, each tracing one branch tip-to-root.
    """
    steps = sorted(step_centroids.keys())
    n_steps = len(steps)
    completed: list[Lineage] = []

    # Initialise: one lineage tip per centroid at the last step
    last_step = steps[-1]
    active = [
        Lineage(
            tip_step_idx  = n_steps - 1,
            root_step_idx = None,
            centroids     = [step_centroids[last_step][k].copy()],
            step_values   = [last_step],
        )
        for k in range(len(step_centroids[last_step]))
    ]

    # Walk backwards from second-to-last step to first
    for t_idx in range(n_steps - 2, -1, -1):
        step      = steps[t_idx]
        prev_cents = step_centroids[step]   # centroids at this earlier step

        if len(prev_cents) == 0:
            # nothing to match — all active lineages end here
            for lin in active:
                lin.root_step_idx = t_idx + 1
                completed.append(lin)
            active = []
            continue

        claimed: dict[int, Lineage] = {}  # idx into prev_cents -> lineage that claimed it

        still_active: list[Lineage] = []
        for lin in active:
            tip = np.array(lin.centroids[-1])
            idx = _nearest_predecessor(tip, prev_cents, max_match_dist)
            if idx is not None and idx not in claimed:
                lin.centroids.append(prev_cents[idx].copy())
                lin.step_values.append(step)
                claimed[idx] = lin
                still_active.append(lin)
            elif idx is not None:
                lin.centroids.append(prev_cents[idx].copy())
                lin.step_values.append(step)
                lin.root_step_idx = t_idx + 1
                lin.parent = claimed[idx]
                claimed[idx].childs.append(lin)
                completed.append(lin)
            else:
                # lineage ends — no close predecessor found
                lin.root_step_idx = t_idx + 1
                completed.append(lin)

        # Unclaimed centroids at this step → new lineage tips (sprout endpoints)
        for k in range(len(prev_cents)):
            if k not in claimed:
                still_active.append(Lineage(
                    tip_step_idx  = t_idx,
                    root_step_idx = None,
                    centroids     = [prev_cents[k].copy()],
                    step_values   = [step],
                ))

        active = still_active

    # Lineages still active reach the first step (root of tree)
    for lin in active:
        lin.root_step_idx = 0
        completed.append(lin)

    return completed


def build_lineage_graph(
    step_centroids: dict[int, np.ndarray],
    step_sizes:     dict[int, np.ndarray],
    max_match_dist: float = 50.0,
) -> nx.DiGraph:
    """
    Build a directed graph of centroids using the same predecessor-matching
    logic as reconstruct_lineages.

    Each node is a (step, k) tuple identifying centroid k at a given step.
    Node attributes: pos (centroid position), size (cluster size), step.
    Edges are directed forward in time: (step_t, k) -> (step_t+1, j).

    Parameters
    ----------
    step_centroids : dict step_value -> (K_t, D) centroid array
    step_sizes     : dict step_value -> (K_t,) cluster-size array
    max_match_dist : max centroid distance to accept a predecessor match

    Returns
    -------
    nx.DiGraph
    """
    steps = sorted(step_centroids.keys())
    n_steps = len(steps)

    G = nx.DiGraph()

    # Add every centroid as a node
    for step in steps:
        cents = step_centroids[step]
        sizes = step_sizes.get(step, np.ones(len(cents)))
        for k in range(len(cents)):
            G.add_node((step, k), pos=cents[k].copy(), size=float(sizes[k]), step=step)

    # Walk backwards, adding edges by the same matching logic
    active = [(steps[-1], k) for k in range(len(step_centroids[steps[-1]]))]

    for t_idx in range(n_steps - 2, -1, -1):
        step       = steps[t_idx]
        prev_cents = step_centroids[step]

        if len(prev_cents) == 0:
            active = []
            continue

        claimed: dict[int, tuple] = {}  # centroid idx -> successor node id
        still_active = []

        for node_id in active:
            tip = G.nodes[node_id]['pos']
            idx = _nearest_predecessor(tip, prev_cents, max_match_dist)

            if idx is not None and idx not in claimed:
                G.add_edge((step, idx), node_id)
                claimed[idx] = node_id
                still_active.append((step, idx))
            elif idx is not None:
                G.add_edge((step, idx), node_id)
                # predecessor already claimed — this branch ends here

        # Unclaimed centroids at this step become new tips
        for k in range(len(prev_cents)):
            if k not in claimed:
                still_active.append((step, k))

        active = still_active

    return G


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def lineage_statistics(
    lineages: list[Lineage],
    sprout_max_lifespan: int = 3,
) -> dict:
    """
    Compute summary statistics from a list of reconstructed lineages.

    Sprouts are lineages whose lifespan (in number of steps) is ≤ sprout_max_lifespan.
    Non-sprout lineages are referred to as 'main' lineages.

    Parameters
    ----------
    lineages            : output of reconstruct_lineages
    sprout_max_lifespan : lifespan threshold (inclusive) that marks a lineage as a sprout

    Returns
    -------
    dict with keys:
        n_lineages              total number of lineages
        n_sprouts               number of sprout lineages
        n_main                  number of non-sprout lineages
        sprout_fraction         n_sprouts / n_lineages
        sprout_frequency        sprouts per step interval (n_sprouts / n_intervals)
        lineage_lifespans       array of all lifespan values
        sprout_lifespans        array of sprout lifespan values
        main_lifespans          array of main lineage lifespan values
        mean_lineage_lifespan   mean over all lineages
        mean_sprout_lifespan    mean over sprouts (nan if none)
        mean_main_lifespan      mean over main lineages (nan if none)
        sprout_extents          array of max centroid displacement for each sprout
        mean_sprout_extent      mean extent (nan if none)
        sprouts                 list[Lineage] — the sprout objects
        main_lineages           list[Lineage] — the non-sprout objects
    """
    if len(lineages) == 0:
        return {
            "n_lineages": 0, "n_sprouts": 0, "n_main": 0,
            "sprout_fraction": float("nan"), "sprout_frequency": 0.0,
            "lineage_lifespans": np.array([]), "sprout_lifespans": np.array([]),
            "main_lifespans": np.array([]),
            "mean_lineage_lifespan": float("nan"),
            "mean_sprout_lifespan": float("nan"), "mean_main_lifespan": float("nan"),
            "sprout_extents": np.array([]), "mean_sprout_extent": float("nan"),
            "sprouts": [], "main_lineages": [],
        }

    sprouts = [l for l in lineages if l.lifespan() <= sprout_max_lifespan]
    main    = [l for l in lineages if l.lifespan() >  sprout_max_lifespan]

    all_ls     = np.array([l.lifespan() for l in lineages], dtype=float)
    sprout_ls  = np.array([l.lifespan() for l in sprouts],  dtype=float)
    main_ls    = np.array([l.lifespan() for l in main],     dtype=float)
    sprout_ex  = np.array([l.extent()   for l in sprouts],  dtype=float)

    # n_intervals = max lifespan of any lineage minus 1 (proxy for total time span)
    n_intervals = max(int(all_ls.max()) - 1, 1)

    return {
        "n_lineages":            len(lineages),
        "n_sprouts":             len(sprouts),
        "n_main":                len(main),
        "sprout_fraction":       len(sprouts) / len(lineages),
        "sprout_frequency":      len(sprouts) / n_intervals,
        "lineage_lifespans":     all_ls,
        "sprout_lifespans":      sprout_ls,
        "main_lifespans":        main_ls,
        "mean_lineage_lifespan": float(all_ls.mean()),
        "mean_sprout_lifespan":  float(sprout_ls.mean()) if len(sprouts) > 0 else float("nan"),
        "mean_main_lifespan":    float(main_ls.mean())   if len(main)    > 0 else float("nan"),
        "sprout_extents":        sprout_ex,
        "mean_sprout_extent":    float(sprout_ex.mean()) if len(sprouts) > 0 else float("nan"),
        "sprouts":               sprouts,
        "main_lineages":         main,
    }


def branching_rates(
    lineages: list[Lineage],
    window: int = 5,
    speciation_min_lifespan: int = 50,
    speciation_max_lifespan: int | None = None,
    count_surviving: bool = True,
) -> dict:
    """
    Compute moving-average sprouting and speciation rates over the step grid.

    A branching event is assigned to the step where a lineage first appears in
    forward time (lineage.step_values[-1]).  Ancestral lineages that persist
    from the very first recorded step (root_step_idx == 0) have no known
    branching event and are excluded.

    Sprouting rate    : moving average over ALL branching events — every new
                        lineage, whether ephemeral or not.
    Speciation rate   : moving average over branchings where the branch
                        survives for at least `speciation_min_lifespan` actual
                        training steps (step_values[0] - step_values[-1]).

    Parameters
    ----------
    lineages                : output of reconstruct_lineages
    window                  : smoothing window in number of grid steps (checkpoints)
    speciation_min_lifespan : minimum duration in actual step units for a branch
                              to count as a speciation event (default 50)
    speciation_max_lifespan : maximum duration; no upper bound if None
    count_surviving         : if True (default), lineages still alive at the last
                              recorded step are always counted as speciation events,
                              bypassing the lifespan filter (their true lifespan is
                              unknown — only a lower bound is observed)

    Returns
    -------
    dict with keys:
        "steps"             : (T,) sorted array of actual step values (time axis)
        "sprout_rate"       : (T,) moving average of all branching events per step
        "speciation_rate"   : (T,) moving average of speciation events per step
        "sprout_events"     : (T,) raw branching counts at each step
        "speciation_events" : (T,) raw speciation counts at each step
    """
    all_steps = sorted({s for lin in lineages for s in lin.step_values})
    if not all_steps:
        empty = np.array([], dtype=float)
        return {
            "steps": empty,
            "sprout_rate": empty,
            "speciation_rate": empty,
            "sprout_events": empty,
            "speciation_events": empty,
        }

    last_step     = all_steps[-1]
    _max_lifespan = speciation_max_lifespan if speciation_max_lifespan is not None else math.inf
    step_to_idx   = {s: i for i, s in enumerate(all_steps)}
    T             = len(all_steps)
    sprout_counts     = np.zeros(T)
    speciation_counts = np.zeros(T)

    for lin in lineages:
        if lin.root_step_idx == 0:
            continue  # ancestral lineage — predates the observation window

        branch_step       = lin.step_values[-1]
        temporal_lifespan = lin.step_values[0] - branch_step

        idx = step_to_idx[branch_step]
        sprout_counts[idx] += 1

        surviving = count_surviving and lin.step_values[0] == last_step
        if surviving or (speciation_min_lifespan <= temporal_lifespan <= _max_lifespan):
            speciation_counts[idx] += 1

    kernel          = np.ones(window) / window
    sprout_rate     = np.convolve(sprout_counts,     kernel, mode="same")
    speciation_rate = np.convolve(speciation_counts, kernel, mode="same")

    return {
        "steps":             np.array(all_steps, dtype=float),
        "sprout_rate":       sprout_rate,
        "speciation_rate":   speciation_rate,
        "sprout_events":     sprout_counts,
        "speciation_events": speciation_counts,
    }
