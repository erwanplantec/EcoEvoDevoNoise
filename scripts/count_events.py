"""Count the events of the species trees (src/analysis/species_tree.py) by type, from the lineages' territories.

    uv run python -m src.analysis.species_tree data/baseline_short/seed_<N>      # first, the trees
    uv run python -m scripts.count_events [data/baseline_short] [--check] [--sensitivity]

A node is a cluster at a clustering time t (every `step` generations); its territory is w = occupancy / k, the share of the
window (k generations up to t) during which it held each niche. The tree is pruned as in scripts/figures/species_tree.py
(extinct tips shorter than min_points clusterings removed). Lineages are followed forward through the largest child at
each split (`follow`). Definitions (thresholds: PARAMS):

Branchings, a kept node p with >= 2 kept children. Each child c is followed until t_p + lag * step (or its last node if
it ends before); D_c is the territory then, A the territory of p, support(x) = niches with x >= support. For the two
largest children a, b (size at the first clustering):
    inside_c = share of D_c on support(A);  J = weighted Jaccard(D_a, D_b) = sum min / sum max
    A child stays if inside_c >= inside, leaves otherwise (a single cut).
    same niche       both children stay and J >= j_same          (genetic divergence without ecological divergence)
    niche splitting  both children stay and J < j_same
    new niche        one stays, the other leaves (new to the lineage: the niches may be held by others)
    both leave       neither stays
    New niches also give `novel`: share of the leaving child's territory on niches held by no node at t_p.

Endings, a kept node with no kept child before the last time:
    absorbed (heir >= 0). re-absorption: share of its territory on support(heir territory) >= inside; else
                     absorbed elsewhere
    extinct (no heir) and not replaced (below): extinct, vacated

Replacement (partial or total), any kept node n: its territory T_n; others = the nodes that neither descend from n nor
belong to its sibling clade (descendants of the other children of the branching n was born from: their taking over is
the split itself). replaced(t) = sum_x T_n,x * max(0, H_t,x - H_0,x) / sum T_n, H_t = min(1, sum of the others' w at
time t), H_0 at t_n: the share of n's territory newly held by other lineages. If replaced(t_n + i * step) >= taken for
some i = 1 .. `window`: total replacement if the lineage of n (followed through its largest child) has ended by then
without heir, partial replacement otherwise; "by the sibling clade" when the main taker (holding most of the replaced
part) descends from the other branch of the branching the replaced lineage's branch started from (`taker_sibling`),
reported apart because these may continue the split itself. Consecutive replaced nodes of a lineage count once.
`taker_mrca`: generations back to the common ancestor with the other node holding most of the replaced part.

Displacement, along a lineage: f = follow(n, t_n + i * step), i = 1 .. `window`; n is displaced (the lineage moved) if
for some i the share of T_f on support(T_n) < inside. Consecutive displaced nodes count once.
The common ancestor is looked for on the full tree (separate roots: none, -1).

--check: the classification of the hand-picked events of seed 9 (scripts/figures/species_events.py).
Writes <folder>/events_counts.csv (default thresholds) and <folder>/events_sensitivity.csv (one threshold changed at a time).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.species_tree import FILE, load_tree

PARAMS = dict(
    min_points=2,       # pruning, as scripts/figures/species_tree.py (1: no pruning)
    lag=3,              # branchings: clusterings after the event at which the outcome is read (300 generations)
    window=8,           # extinctions, displacements: outcome looked for 1 to `window` clusterings after (800 generations)
    support=0.1,        # a node holds a niche if it held it during >= 10% of the window
    exclude_siblings=False,  # replacement: ignore takers of the sibling clade (see the docstring)
    inside=0.5,         # share of a territory "within" another one (single cut: a child stays / leaves)
    j_same=0.4,         # weighted Jaccard of the descendants above which they share a niche
    taken=0.3,          # share of a territory held by a group at the later time
)
SENSITIVITY = dict(lag=[2, 4], window=[4, 12], support=[0.05, 0.2], inside=[0.4, 0.6], j_same=[0.3, 0.5],
                   taken=[0.2, 0.4], min_points=[1, 3],
                   )
TYPES = ["niche splitting", "new niche", "same niche", "both leave", "re-absorption", "absorbed elsewhere",
         "total replacement", "total replacement by the sibling clade", "partial replacement",
         "partial replacement by the sibling clade", "extinct, vacated", "displacement"]


def prune(tree: dict, min_points: int) -> np.ndarray:
    """Kept nodes: extinct tips shorter than `min_points` nodes since their last split removed, repeatedly (as
    scripts/figures/species_tree.prune, copied to avoid importing the figure stack)."""
    parent, time = tree["parent"], tree["time"]
    kept, last = np.ones(len(parent), bool), time.max()
    while True:
        children = np.bincount(parent[kept & (parent >= 0)], minlength=len(parent))
        removed = False
        for tip in np.flatnonzero(kept & (children == 0) & (time < last)):
            branch = [tip]
            while parent[branch[-1]] >= 0 and children[parent[branch[-1]]] == 1:
                branch.append(parent[branch[-1]])
            if len(branch) < min_points and parent[branch[-1]] >= 0:
                kept[branch] = False
                removed = True
        if not removed:
            return kept


class Tree:
    def __init__(self, tree: dict, p: dict):
        self.t, self.p = tree, p
        self.parent, self.time, self.size = tree["parent"], tree["time"], tree["size"]
        self.w = tree["occupancy"] / float(tree["k"])
        self.step, self.last = int(tree["step"]), self.time.max()
        self.kept = prune(tree, p["min_points"])
        self.children = [[] for _ in self.parent]
        for i in np.flatnonzero(self.kept & (self.parent >= 0)):
            self.children[self.parent[i]].append(i)
        self.at = {t: np.flatnonzero(self.time == t) for t in np.unique(self.time)}
        self._anc = {}

    def ancestors(self, n: int) -> dict[int, int]:
        """{ancestor (incl. n): time}."""
        if n not in self._anc:
            out, j = {}, n
            while j >= 0:
                out[j] = self.time[j]
                j = self.parent[j]
            self._anc[n] = out
        return self._anc[n]

    def mrca_time(self, a: int, b: int) -> float:
        anc = self.ancestors(a)
        for j in self.ancestors(b):        # from b upwards: the first one shared
            if j in anc:
                return self.time[j]
        return -np.inf

    def own(self, n: int, j: int) -> bool:
        """j is n or descends from it."""
        return n in self.ancestors(j)

    def follow(self, n: int, until: int) -> int:
        """Along the lineage (largest kept child), the node at time >= until, or the last one."""
        while self.time[n] < until and self.children[n]:
            kids = self.children[n]
            n = kids[int(np.argmax(self.size[kids]))]
        return n

    def others(self, n: int, t: int) -> list[int]:
        """Nodes at time t that neither descend from n nor belong to its sibling clade."""
        sib = [c for c in self.children[self.parent[n]] if c != n] if self.parent[n] >= 0 else []
        # the sibling clade of n's lineage: siblings of n or of any ancestor of n up to its birth (the start of the branch)
        j = n
        while self.parent[j] >= 0 and len(self.children[self.parent[j]]) == 1:
            j = self.parent[j]
        if self.parent[j] >= 0:
            sib = [c for c in self.children[self.parent[j]] if c != j]
        if not self.p["exclude_siblings"]:
            sib = []
        return [k for k in self.at.get(t, []) if not self.own(n, k) and not any(self.own(c, k) for c in sib)]

    def branch_root(self, n: int) -> int:
        j = n
        while self.parent[j] >= 0 and len(self.children[self.parent[j]]) == 1:
            j = self.parent[j]
        return j

    def branch_start(self, n: int) -> int:
        """Time of the branching the branch of n started from (-1: a root)."""
        j = n
        while self.parent[j] >= 0 and len(self.children[self.parent[j]]) == 1:
            j = self.parent[j]
        return int(self.time[self.parent[j]]) if self.parent[j] >= 0 else -1

    def ephemeral(self, n: int) -> bool:
        """No node at the last time descends from n (full tree, pruned nodes included): a grey lineage of fig 3."""
        if not hasattr(self, "_alive"):
            self._alive = set()
            for j in self.at[self.last]:
                self._alive.update(self.ancestors(j))
        return n not in self._alive

    def cover(self, nodes: list[int]) -> np.ndarray:
        return np.minimum(sum((self.w[k] for k in nodes), np.zeros(self.w.shape[1])), 1)

    def replaced(self, n: int) -> dict | None:
        p, T = self.p, self.w[n]
        if T.sum() == 0:
            return None
        H0 = self.cover(self.others(n, self.time[n]))
        for i in range(1, p["window"] + 1):
            t = self.time[n] + i * self.step
            if t > self.last:
                return None
            oth = self.others(n, t)
            share = float((T * np.maximum(self.cover(oth) - H0, 0)).sum() / T.sum())
            if share >= p["taken"]:
                f = self.follow(n, t)
                ended = self.time[f] < t and self.t["heir"][f] < 0 and not self.children[f]
                top = oth[int(np.argmax([(T * self.w[k]).sum() for k in oth]))]
                mrca = self.mrca_time(n, top)
                sib = self.p["exclude_siblings"] is False and any(
                    self.own(c, top) for j in [n] for c in self.children[self.parent[self.branch_root(n)]]
                    if self.parent[self.branch_root(n)] >= 0 and c != self.branch_root(n))
                return dict(node=n, time=int(self.time[n]), replaced=share, after=i * self.step,
                            taker_sibling=bool(sib), since_split=int(self.time[n] - self.branch_start(n)),
                            other=int(top), eph_node=self.ephemeral(n), eph_other=self.ephemeral(top),
                            kind=("total" if ended else "partial") + " replacement" + (" by the sibling clade" if sib else ""),
                            taker_mrca=float(self.time[n] - mrca) if np.isfinite(mrca) else -1.0)
        return None

    def displaced(self, n: int) -> dict | None:
        p = self.p
        A, prev = self.w[n] >= p["support"], n
        for i in range(1, p["window"] + 1):
            f = self.follow(n, self.time[n] + i * self.step)
            if f == prev:
                return None
            prev = f
            d = self.w[f]
            inside = float((d * A).sum() / max(d.sum(), 1e-9))
            if inside < p["inside"]:
                return dict(node=n, time=int(self.time[n]), inside=inside, after=int(self.time[f] - self.time[n]),
                            kind="displacement", eph_node=self.ephemeral(n))
        return None

    # ---
    def branching(self, n: int) -> dict:
        p = self.p
        kids = sorted(self.children[n], key=lambda c: -self.size[c])[:2]
        A = self.w[n] >= p["support"]
        until = self.time[n] + p["lag"] * self.step
        D = [self.w[self.follow(c, until)] for c in kids]
        inside = [float((d * A).sum() / max(d.sum(), 1e-9)) for d in D]
        J = float(np.minimum(*D).sum() / max(np.maximum(*D).sum(), 1e-9))
        novel = np.nan
        if min(inside) >= p["inside"]:          # both stay in the ancestral territory
            kind = "same niche" if J >= p["j_same"] else "niche splitting"
        elif max(inside) >= p["inside"]:
            kind = "new niche"
            leaving = D[int(np.argmin(inside))]
            held = np.zeros(len(A), bool)
            for j in self.at[self.time[n]]:
                held |= self.w[j] >= p["support"]
            novel = float((leaving * ~held).sum() / max(leaving.sum(), 1e-9))
        else:
            kind = "both leave"
        return dict(node=n, time=int(self.time[n]), kind=kind, inside_a=inside[0], inside_b=inside[1], jaccard=J,
                    novel=novel, child_a=int(kids[0]), child_b=int(kids[1]), eph_node=self.ephemeral(n),
                    eph_a=self.ephemeral(kids[0]), eph_b=self.ephemeral(kids[1]))

    def ending(self, n: int) -> dict | None:
        p = self.p
        T, heir = self.w[n], self.t["heir"][n]
        out = dict(node=n, time=int(self.time[n]), eph_node=self.ephemeral(n))
        if heir >= 0:
            out.update(other=int(heir), eph_other=self.ephemeral(heir))
            H = self.w[heir] >= p["support"]
            overlap = float((T * H).sum() / max(T.sum(), 1e-9))
            return {**out, "kind": "re-absorption" if overlap >= p["inside"] else "absorbed elsewhere",
                    "overlap": overlap}
        return None         # extinct: replacement (total) or vacated, see events

    def events(self) -> list[dict]:
        out, kept = [], np.flatnonzero(self.kept)
        for n in kept:
            if len(self.children[n]) >= 2:
                out.append(self.branching(n))
            elif not self.children[n] and self.time[n] < self.last:
                e = self.ending(n)
                if e is not None:
                    out.append(e)
        for fn in (self.replaced, self.displaced):          # merged along lineages
            found = {n: e for n in kept for e in [fn(n)] if e is not None}
            for n, e in found.items():
                base = lambda k: k.removesuffix(" by the sibling clade")      # merged whoever the taker
                if self.parent[n] in found and base(found[self.parent[n]]["kind"]) == base(e["kind"]):
                    continue
                out.append(e)
        replaced = {e["node"] for e in out if e["kind"].startswith("total replacement")}
        for n in kept:      # extinct without heir, not replaced (its own node or an earlier one of its branch)
            if not self.children[n] and self.time[n] < self.last and self.t["heir"][n] < 0:
                j, hit = n, False
                while j >= 0 and not hit:
                    hit = j in replaced
                    j = self.parent[j] if self.parent[j] >= 0 and len(self.children[self.parent[j]]) == 1 else -1
                if not hit:
                    out.append(dict(node=n, time=int(self.time[n]), kind="extinct, vacated", eph_node=self.ephemeral(n)))
        return out


def seed_events(run_dir: Path, params: dict) -> list[dict]:
    tree = Tree(load_tree(run_dir), params)
    return [{**e, "seed": run_dir.name} for e in tree.events()]


def counts(runs: list[Path], params: dict) -> pd.DataFrame:
    rows = [e for r in runs for e in seed_events(r, params)]
    df = pd.DataFrame(rows)
    table = df.groupby(["seed", "kind"]).size().unstack(fill_value=0).reindex(columns=TYPES, fill_value=0)
    return table, df


def check(run_dir: Path, params: dict):
    """The hand-picked events of scripts/figures/species_events.py, as classified here."""
    tree = Tree(load_tree(run_dir), params)
    found = {e["node"]: e for e in tree.events()}
    picks = {"Niche splitting": [239], "New niche": [287], "Re-absorption": [348],
             "Replacement (violet 176 lineage ends at 199)": [176, 199], "Displacement (violet 62, by lineage 75)": [62, 77, 84]}
    for name, nodes in picks.items():
        for n in nodes:
            kids = tree.children[n]
            e = found.get(n)
            if e is None:       # merged into an earlier node of the lineage, or none
                e = {k: v for fn in (tree.replaced, tree.displaced) for d in [fn(n)] if d for k, v in d.items()} or None
            e = e or {"kind": "-"}
            detail = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in e.items()
                      if k not in ("node", "seed")}
            print(f"  {name:45s} node {n} (t={tree.time[n]}, kept={tree.kept[n]}, kids={len(kids)}): {detail}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="data/baseline_short", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    args = ap.parse_args()
    runs = sorted(p.parent for p in args.folder.glob(f"seed_*/{FILE}"))
    print(f"{len(runs)} trees: {[r.name for r in runs]}")
    if args.check:
        print("Hand-picked events, seed 9:")
        check(args.folder / "seed_9", PARAMS)
    table, df = counts(runs, PARAMS)
    pd.set_option("display.width", 250)
    print(table)
    print("\nmean [min, max] over seeds:")
    for k in TYPES:
        print(f"  {k:30s} {table[k].mean():5.1f} [{table[k].min()}, {table[k].max()}]")
    table.to_csv(args.folder / "events_counts.csv")
    df.to_csv(args.folder / "events_list.csv", index=False)
    if args.sensitivity:
        rows = [{"param": "default", "value": "", **table.mean().round(1).to_dict()}]
        for name, values in SENSITIVITY.items():
            for v in values:
                t, _ = counts(runs, {**PARAMS, name: v})
                rows.append({"param": name, "value": v, **t.mean().round(1).to_dict()})
        sens = pd.DataFrame(rows)
        print("\nSensitivity (mean count per seed, one threshold changed at a time):")
        print(sens.to_string(index=False))
        sens.to_csv(args.folder / "events_sensitivity.csv", index=False)
