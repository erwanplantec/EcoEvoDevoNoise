"""Species tree with the extinct lineages: species found at regular times, each linked to its ancestral species.

    uv run python -m src.analysis.species_tree data/<xx>/<cfg>[/<combo>] [...] [--step 100] [--force]

Every `step` generations t, the population is clustered as in `pooled_species` (distinct individuals of the K
generations up to t). Each cluster (node) is linked to a parent: the cluster at t - step holding most of the ancestors
(exact, genealogy record) of its members, traced from the last generation of the window where it has some.
Writes <run>/species_tree.npz, one row per node:
    time       generation t of the clustering
    cluster    label in `pooled_species(run, k, end=time)` (at the last time: the species of species_map.py)
    size       distinct individuals of the cluster
    parent     row of the parent node, -1 at the first time. If all the ancestors at t - step are noise, the parent
               is looked for at t - 2 step, etc.: its time can be earlier than t - step
    share      fraction of the ancestors (in clusters) that are in the parent
    offspring  whether some member has a descendant alive at the next time (any cluster or noise): a node with no
               child but offspring was absorbed by another cluster (or its descendants are noise), not extinct
    heir       row of the node at the next time holding most of the descendants (in clusters) of the occupants at
               `time`; if they are all noise, at the following times; -1 if none. For a node with children, usually
               one of them
    heir_share fraction of these descendants in the heir
    centroid   mean descriptor of the members
    occupancy  (niches,) generations of the window during which the niche was held by a member: the territory
Needs `population` and `genealogy` records at every generation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from src.analysis.genealogy import trace_ancestors
from src.analysis.speciation import pooled_species
from src.log import read_records

FILE = "species_tree.npz"
STEP, K, MIN_CLUSTER_SIZE = 100, 50, 10


def window_labels(run_dir: Path, data: dict, end: int, k: int = K) -> np.ndarray:
    """(k, niches) cluster of each occupant at generations end - k + 1 ... end (`data`: `pooled_species` with this
    `end`), -1 = noise, -2 = empty."""
    label = {g.tobytes(): s for g, s in zip(data["genotypes"], data["labels"])}
    rows = []
    for g in range(end - k + 1, end + 1):
        with np.load(run_dir / "population" / f"gen-{g}.npz") as f:
            occupied, genotypes = f["occupied"][0], f["genotypes"][0]
        row = np.full(len(occupied), -2)
        for niche in np.flatnonzero(occupied):
            row[niche] = label[genotypes[niche].tobytes()]
        rows.append(row)
    return np.stack(rows)


def trace_back(genealogy: dict, seeds: dict[int, np.ndarray], to_gen: int) -> np.ndarray:
    """(groups, niches) niches of the ancestors at generation `to_gen` of groups of individuals: `seeds`,
    generation -> (groups, niches) boolean, the individuals of each group added at that generation (all >= to_gen)."""
    occupied, parent = genealogy["occupied"], genealogy["parent"]
    current = None
    for g in range(max(seeds), to_gen, -1):
        current = seeds[g].copy() if current is None else current | seeds.get(g, False)
        alive = np.flatnonzero(occupied[g])
        source = np.where(parent[g] >= 0, parent[g], np.arange(len(parent[g])))
        move = np.zeros((len(parent[g]),) * 2, np.float32)
        move[alive, source[alive]] = 1
        current = current.astype(np.float32) @ move > 0
    return current | seeds.get(to_gen, False)


def build(run_dir: Path, step: int = STEP, k: int = K, min_cluster_size: int = MIN_CLUSTER_SIZE) -> dict:
    genealogy = read_records(run_dir / "genealogy")
    last = len(genealogy["occupied"]) - 1
    times = list(range(last % step or step, last + 1, step))
    times = [t for t in times if t >= k]
    nodes, history = [], {}             # history: time -> (first row, clusters of the occupants at that generation)
    for t in times:
        data = pooled_species(run_dir, k, min_cluster_size, end=t)
        labels = window_labels(run_dir, data, t, k)
        n = data["labels"].max() + 1
        first = len(nodes)
        for c in range(n):
            members = data["labels"] == c
            nodes.append(dict(time=t, cluster=c, size=members.sum(), parent=-1, share=np.nan, offspring=False,
                              heir=-1, heir_share=np.nan, centroid=data["descriptors"][members].mean(0),
                              occupancy=(labels == c).sum(0).astype(np.uint8)))
        if history:
            t0 = t - step
            prev_first, at_t0 = history[t0]
            # each cluster, from the last generation of the window where it has members
            present = np.stack([(labels == c).any(1) for c in range(n)])         # clusters, window generations
            last_row = k - 1 - present[:, ::-1].argmax(1)
            seeds = {}
            for c in range(n):
                g = t - k + 1 + last_row[c]
                seeds.setdefault(g, np.zeros((n, labels.shape[1]), bool))[c] = labels[last_row[c]] == c
            ancestors = trace_back(genealogy, seeds, t0)
            for c in range(n):
                # all the ancestors in no cluster (noise): further back, until some are
                mask, back = ancestors[c], t0
                while back in history:
                    back_first, at_back = history[back]
                    of = at_back[mask]
                    of = of[of >= 0]
                    if len(of):
                        p = np.bincount(of).argmax()
                        nodes[first + c].update(parent=back_first + p, share=(of == p).mean())
                        break
                    if back - step not in history:
                        break
                    mask = trace_back(genealogy, {back: mask[None]}, back - step)[0]
                    back -= step
            # descendants: the occupants at t, by the cluster of their ancestor at t0
            occupants = np.flatnonzero(genealogy["occupied"][t])
            of = at_t0[trace_ancestors(genealogy, t, occupants, t0)]
            now = labels[-1][occupants]
            for c in np.unique(of[of >= 0]):
                node = nodes[prev_first + c]
                node["offspring"] = True
                heirs = now[(of == c) & (now >= 0)]
                if len(heirs):
                    h = np.bincount(heirs).argmax()
                    node.update(heir=first + h, heir_share=(heirs == h).mean())
        history[t] = (first, labels[-1])
        print(f"{run_dir}: generation {t}, {n} clusters", flush=True)
    # descendants all noise at the next time: further ahead, until some are in a cluster (or none is left)
    for node in nodes:
        t0 = node["time"]
        if not node["offspring"] or node["heir"] >= 0 or t0 == times[-1]:
            continue
        for t in range(t0 + 2 * step, times[-1] + 1, step):
            first, at_t = history[t]
            occupants = np.flatnonzero(genealogy["occupied"][t])
            mine = history[t0][1][trace_ancestors(genealogy, t, occupants, t0)] == node["cluster"]
            heirs = at_t[occupants[mine]]
            heirs = heirs[heirs >= 0]
            if len(heirs):
                h = np.bincount(heirs).argmax()
                node.update(heir=first + h, heir_share=(heirs == h).mean())
            if len(heirs) or not mine.any():
                break
    for node in nodes:
        if node["time"] == times[-1]:
            node["offspring"] = True
    out = {key: np.array([node[key] for node in nodes]) for key in nodes[0]}
    return {**out, "step": step, "k": k, "min_cluster_size": min_cluster_size}


def analyse_run(run_dir: Path, step: int = STEP, force: bool = False) -> str:
    out = run_dir / FILE
    if out.exists() and not force:
        with np.load(out) as f:
            if int(f["step"]) == step:
                return f"{run_dir}: already done"
    tree = build(run_dir, step)
    np.savez_compressed(out, **tree)
    return f"{run_dir}: {len(tree['time'])} nodes"


def load_tree(run_dir: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(run_dir) / FILE) as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--step", type=int, default=STEP)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true", help="recompute existing results")
    args = p.parse_args()
    runs = sorted({c.parent for f in args.folders for c in f.glob("**/config.yaml")})
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(partial(analyse_run, step=args.step, force=args.force), runs):
            print(message, flush=True)
