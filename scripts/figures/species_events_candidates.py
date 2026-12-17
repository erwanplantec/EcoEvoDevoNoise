"""Candidate events for fig 3 (partial replacements, re-absorptions), drawn as the rows of scripts/figures/species_events.py:
plots/baseline_short/seed_9/candidates_{partial_replacement,re-absorption}.

    uv run python -m scripts.figures.species_events_candidates

Candidates: events of data/baseline_short/events_list.csv (scripts/count_events.py) in seed 9.
Partial replacement (replaced lineage n at t_n, main taker k found `after` generations later): VIOLET = n's lineage
(largest kept child, as scripts/count_events.py), AQUA = k's lineage (its ancestor at earlier times), at t_n, t_n + after / 2 (rounded to an interval) and
t_n + after.
Re-absorption (absorbed n, heir h): AQUA = n's branch, VIOLET = the heir's lineage (its ancestor at that time), at the
start of n's branch and at t_n; then the heir (ANCESTOR) at its time.
"""
import numpy as np
import pandas as pd

from pathlib import Path

from scripts.count_events import PARAMS, Tree
from scripts.figures.species_events import ANCESTOR, events_figure
from scripts.figures.species_map import RUN
from scripts.figures.species_niches import bounded_voronoi
from src.analysis.species_tree import load_tree
from src.experiment import load_run
from src.figures.theme import AQUA, VIOLET, save
from webui.explorer import task_geometry

PARTIAL = [210, 241, 269, 38, 317, 478]         # replaced nodes
REABSORBED = [323, 541, 203, 423]               # absorbed nodes (272 left out: its heir descends from it through a pruned child)
ROW = 120                                       # px per row


def ancestor_at(tree: dict, node: int, t: int) -> int | None:
    """The ancestor of `node` (or itself) at time <= t, the latest one."""
    while node >= 0 and tree["time"][node] > t:
        node = tree["parent"][node]
    return node if node >= 0 and tree["time"][node] <= t else None


def layer(tree, node, color):
    return [(node, color)] if node is not None else []


def partial_rows(tree, events):
    step = int(tree["step"])
    lineage = Tree(tree, PARAMS)      # follows lineages as the classifier does (largest kept child)
    rows = []
    for n in PARTIAL:
        e = events[(events.node == n) & events.kind.str.startswith("partial replacement")].iloc[0]
        k, after, t0 = int(e.other), int(e.after), int(tree["time"][n])
        mid = int(round(after / 2 / step)) * step or step
        panels = []
        for dt in (0, mid, after):
            mine = lineage.follow(n, t0 + dt)
            mine = mine if lineage.time[mine] == t0 + dt else None      # ended before
            panels.append(layer(tree, mine, VIOLET) + layer(tree, ancestor_at(tree, k, t0 + dt), AQUA))
        sib = "sibling clade" if "sibling" in e.kind else "other"
        print(f"partial replacement {n} by {k}: replaced {e.replaced:.0%} after {after} gen., taker {sib}, "
              f"taker ephemeral {bool(e.eph_other)}, replaced ephemeral {bool(e.eph_node)}; panels at {t0}, {t0 + mid}, {t0 + after}")
        rows.append(dict(name=f"{n} by {k}", color=VIOLET, panels=panels))
    return rows


def reabsorption_rows(tree, events):
    rows = []
    for n in REABSORBED:
        e = events[(events.node == n) & (events.kind == "re-absorption")].iloc[0]
        h = int(e.other)
        start = n
        while tree["parent"][start] >= 0 and (tree["parent"] == tree["parent"][start]).sum() == 1:
            start = tree["parent"][start]
        panels = [layer(tree, start, AQUA) + layer(tree, ancestor_at(tree, h, int(tree["time"][start])), VIOLET),
                  layer(tree, n, AQUA) + layer(tree, ancestor_at(tree, h, int(tree["time"][n])), VIOLET),
                  layer(tree, h, ANCESTOR)]
        print(f"re-absorption {n} into {h}: overlap {e.overlap:.0%}, branch from {int(tree['time'][start])}, heir ephemeral {bool(e.eph_other)}")
        rows.append(dict(name=f"{n} into {h}", color=AQUA, panels=panels))
    return rows


DISPLACED = [21, 159, 211, 87, 145, 363, 536]   # displaced nodes, from low to high inside share


def displacement_rows(tree, events):
    """ANCESTOR = the displaced lineage n at t_n; VIOLET = the node followed by the classifier (largest kept child) at
    t_n + after / 2 and t_n + after (`after`: when the inside share on n's support first drops below the threshold)."""
    step = int(tree["step"])
    lineage = Tree(tree, PARAMS)
    rows = []
    for n in DISPLACED:
        e = events[(events.node == n) & (events.kind == "displacement")].iloc[0]
        t0, after = int(tree["time"][n]), int(e.after)
        mid = int(round(after / 2 / step)) * step or step
        nodes = [lineage.follow(n, t0 + dt) for dt in (mid, after)]
        path, j = [], nodes[-1]                     # branchings crossed between n and the last node
        while j != n:
            j = int(tree["parent"][j])
            path.append(j)
        splits = sum(len(lineage.children[j]) > 1 for j in path)
        print(f"displacement {n}: inside {e.inside:.0%} after {after} gen., branchings crossed {splits}, "
              f"ephemeral {bool(e.eph_node)}; panels at {t0}, {t0 + mid}, {t0 + after}")
        panels = [[(n, ANCESTOR)]] + [layer(tree, m, VIOLET) for m in nodes]
        rows.append(dict(name=f"{n} ({e.inside:.0%})", color=VIOLET, panels=panels))
    return rows


if __name__ == "__main__":
    run = load_run(RUN)
    tree = load_tree(run.dir)
    events = pd.read_csv("data/baseline_short/events_list.csv")
    events = events[events.seed == "seed_9"]
    centroids = np.asarray(run.load_checkpoint().repertoire.centroids)
    vor = bounded_voronoi(centroids)
    polygons = [vor.vertices[vor.regions[vor.point_region[i]]] for i in range(len(centroids))]
    geometry = task_geometry(run.experiment.task)
    import sys
    sets = {"partial_replacement": partial_rows, "re-absorption": reabsorption_rows, "displacement": displacement_rows}
    for name in sys.argv[1:] or sets:
        rows = sets[name](tree, events)
        fig = events_figure(tree, polygons, geometry, width=3 * ROW + 40, height=len(rows) * ROW + 12, events=rows)
        save(fig, f"candidates_{name}", RUN)
