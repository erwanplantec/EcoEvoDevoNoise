"""Species tree with the extinct lineages: plots/baseline_short/seed_9/species_tree.

    uv run python -m src.analysis.species_tree data/baseline_short/seed_9      # first, computes the tree
    uv run python -m scripts.figures.species_tree

Nodes: clusters every `step` generations, linked to their ancestral cluster (src/analysis/species_tree.py). Extinct
tips that last fewer than MIN_POINTS clusterings are left out (repeatedly: a split whose other branches are all left
out becomes a continuation). Black: lineages of the species alive at the end (colored dots, as in species_map.py);
grey: extinct lineages, ending with a dot (extinct: no descendant in any cluster later on) or an open circle
(absorbed), linked by a vertical line to the branch of the cluster holding its descendants (`heir`). Absorbed by a cluster that is
left out (short extinct tip): counted as extinct.
Clusters with no ancestor in a cluster start a new root.
Left panel of a full-width figure (ratio 2 together; the rest of the width) next to species_events.py: the nodes shown
of each event row are in a box of the event's color, their branches drawn in their colors in the panels.
"""
import numpy as np

from scripts.figures.species_map import K, RUN, densities, species_colors
from src.analysis.species_tree import load_tree
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from scripts.figures.species_events import EVENTS, EVENTS_WIDTH, event_nodes, resolve
from src.figures.theme import INK, MUTED, WIDTH, figure, rgba, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

MIN_POINTS = 2
WARMUP = 500
EXTINCT = "#b0b0b0"
BOX_PAD = (60, 1.5)  # generations, rows: margin of the event boxes around the lineages shown
BOX_GAP = 6          # rows: lineages of an event further apart than this get separate boxes
ALIVE_ROWS = 3.5    # rows per tip alive at the end (marker and label), 1 per extinct tip
TREE_HEIGHT = 280                   # px: wider than tall, about 2:1 at its width (WIDTH - EVENTS_WIDTH)


def prune(tree: dict, min_points: int) -> np.ndarray:
    """Nodes kept: the extinct tips shorter than `min_points` nodes since their last split are removed, repeatedly."""
    parent, time = tree["parent"], tree["time"]
    kept, last = np.ones(len(parent), bool), time.max()
    while True:
        children = np.bincount(parent[kept & (parent >= 0)], minlength=len(parent))
        removed = False
        for tip in np.flatnonzero(kept & (children == 0) & (time < last)):
            branch = [tip]
            while parent[branch[-1]] >= 0 and children[parent[branch[-1]]] == 1:
                branch.append(parent[branch[-1]])
            if len(branch) < min_points and parent[branch[-1]] >= 0:   # a root branch is never removed here
                kept[branch] = False
                removed = True
        if not removed:
            return kept


def layout(tree: dict, kept: np.ndarray) -> np.ndarray:
    """Vertical position of the kept nodes, in rows: consecutive tips (ALIVE_ROWS for a tip alive at the end, 1
    otherwise), a continuation at the height of its child, a split halfway between its outer children. Larger
    subtrees first."""
    parent, n = tree["parent"], len(tree["parent"])
    children = [[] for _ in range(n)]
    for i in np.flatnonzero(kept & (parent >= 0)):
        children[parent[i]].append(i)
    tips = np.zeros(n, int)
    for i in np.argsort(-tree["time"]):         # leaves first
        tips[i] = max(1, sum(tips[c] for c in children[i]))
    y, counter = np.full(n, np.nan), [0]

    def place(i):
        if not children[i]:
            rows = ALIVE_ROWS if tree["time"][i] == tree["time"].max() else 1
            y[i] = counter[0] + rows / 2
            counter[0] += rows
            return
        for c in sorted(children[i], key=lambda c: -tips[c]):
            place(c)
        ys = [y[c] for c in children[i]]
        y[i] = ys[0] if len(ys) == 1 else (min(ys) + max(ys)) / 2

    roots = np.flatnonzero(kept & (parent < 0))
    for r in sorted(roots, key=lambda r: (tree["time"][r], -tips[r])):
        place(r)
    return y


def highlights(tree: dict, layers: list[tuple[int, str]]) -> list[tuple[str, int, str]]:
    """Segments of the tree that show the lineages of an event, in the panel color of each node: ("edge", node,
    color) for the incoming edge of a node, from its parent; ("link", node, color) for the absorption of a node by
    another node of the event. A node is joined (through nodes not shown) to the latest earlier node of the event it
    descends from; a node of the first panel by its own incoming edge; a node descending from no node of the event, from
    where its lineage branches off after the first panel."""
    parent, time = tree["parent"], tree["time"]
    shown = {node for node, _ in layers}
    first = min(time[list(shown)])
    out = []
    for d, color in layers:
        path, j = [d], d
        while parent[j] >= 0 and time[parent[j]] >= first and parent[j] not in shown:
            j = parent[j]
            path.append(j)
        if time[d] == first:                    # first panel: its own incoming edge
            path = [d] if parent[d] >= 0 else []
        elif parent[j] not in shown:            # from another lineage: from where it branches off, within the event
            path = [i for i in path if time[i] > first]
        out += [("edge", i, color) for i in path]
        if tree["heir"][d] in shown:
            out.append(("link", d, color))
    return out


def tree_figure(run, tree: dict, events: list[dict], width: int, height: int):
    parent, time = tree["parent"], tree["time"]
    last, n = time.max(), len(time)
    kept = prune(tree, MIN_POINTS)
    shown = {e["name"]: event_nodes(tree, e) for e in events}
    for nodes in shown.values():                # the nodes of the events are always drawn
        for j in nodes:
            while j >= 0 and not kept[j]:
                kept[j] = True
                j = parent[j]
    y = layout(tree, kept)

    survivor = time == last                    # lineages of the species alive at the end
    for i in np.argsort(-time):
        if survivor[i] and parent[i] >= 0:
            survivor[parent[i]] = True
    children = np.bincount(parent[kept & (parent >= 0)], minlength=n)
    tips = kept & (children == 0)
    # absorbed: into a cluster that is drawn (one that is left out is a short extinct tip: the lineage died out)
    absorbed = (tree["heir"] >= 0) & kept[np.maximum(tree["heir"], 0)]
    print(f"{kept.sum()} / {n} nodes kept; tips: {(tips & (time == last)).sum()} alive, "
          f"{(tips & (time < last) & ~absorbed).sum()} extinct, {(tips & (time < last) & absorbed).sum()} "
          f"absorbed; roots {(kept & (parent < 0)).sum()}")

    data = pooled_species(run.dir, K)          # the species of species_map.py: clusters of the last time
    colors = species_colors(densities(data["descriptors"], data["labels"],
                                      task_geometry(run.experiment.task)["walls"], 0.02))

    def elbow(i):
        p = parent[i]
        if p >= 0:          # down from the parent at its time, then along to the node
            return [time[p], time[p], time[i], None], [y[p], y[i], y[i], None]
        return [time[i] - tree["step"], time[i], None], [y[i], y[i], None]      # root: from the previous clustering

    def link(i):            # vertical from the tip to the heir's branch (along the row first, if it starts later)
        h = tree["heir"][i]
        x = max(time[i], time[parent[h]] if parent[h] >= 0 else -np.inf)
        return [time[i], x, x, None], [y[i], y[i], y[h], None]

    def lines(segments):
        xs, ys = [], []
        for x, yy in segments:
            xs += x
            ys += yy
        return xs, ys

    rows = np.nanmax(y) + ALIVE_ROWS / 2
    margin = dict(l=6, r=22, t=16, b=34)
    fig = figure("Generation", None, width=width, height=height, showlegend=False, margin=margin,
                 xaxis=dict(range=[0, last * 1.01], tickvals=list(range(0, last + 1, 1000)),
                            ticktext=["0"] + [f"{k}k" for k in range(1, last // 1000 + 1)], title_standoff=2),
                 yaxis=dict(visible=False, range=[rows, 0]))
    fig.add_vrect(x0=0, x1=WARMUP, fillcolor="#f0f0f0", line_width=0, layer="below")
    fig.add_annotation(text="warmup", x=WARMUP / 2, y=1, yref="paper", yanchor="bottom", showarrow=False,
                       font=dict(size=9, color=MUTED))
    overlays = []
    for event in events:                       # box around the event, under the tree
        layers = [(n_, c_) for items in event["panels"] for n_, c_ in (resolve(tree, item) for item in items)
                  if n_ is not None]
        segments = highlights(tree, layers)
        xy = [elbow(i) if kind == "edge" else link(i) for kind, i, _ in segments]
        # one box per group of segments close to each other in the tree (lineages far apart: separate boxes)
        spans = sorted(([v for v in x if v is not None], [v for v in yy if v is not None]) for x, yy in xy)
        spans = sorted(spans, key=lambda span: min(span[1]))
        groups = []
        for x, yy in spans:
            if groups and min(yy) - groups[-1][3] <= BOX_GAP:
                g = groups[-1]
                groups[-1] = [min(g[0], min(x)), max(g[1], max(x)), g[2], max(g[3], max(yy))]
            else:
                groups.append([min(x), max(x), min(yy), max(yy)])
        for x0, x1, y0, y1 in groups:
            fig.add_shape(type="rect", x0=x0 - BOX_PAD[0], x1=x1 + BOX_PAD[0], y0=y0 - BOX_PAD[1], y1=y1 + BOX_PAD[1],
                          fillcolor=rgba(event["color"], 0.3), line_width=0, layer="below")
        overlays += [(x, yy, color) for (x, yy), (_, _, color) in zip(xy, segments)]
    for group, color, width_ in ((False, EXTINCT, 0.7), (True, INK, 1.1)):     # survivors on top
        xs, ys = lines([elbow(i) for i in np.flatnonzero(kept & (survivor == group))])
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width_), hoverinfo="skip")
    xs, ys = lines([link(i) for i in np.flatnonzero(tips & (time < last) & absorbed)])
    fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=MUTED, width=0.8), hoverinfo="skip")
    for color in dict.fromkeys(c for _, _, c in overlays):     # the lineages shown, in their panel colors
        xs, ys = lines([(x, yy) for x, yy, c in overlays if c == color])
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2), hoverinfo="skip")
    for group, symbol in ((False, "circle"), (True, "circle-open")):
        end = tips & (time < last) & (absorbed == group)
        fig.add_scatter(x=time[end], y=y[end], mode="markers",
                        marker=dict(symbol=symbol, size=3.5, color=EXTINCT, line=dict(color=EXTINCT, width=1)))
    alive = np.flatnonzero(kept & (time == last))
    fig.add_scatter(x=time[alive], y=y[alive], mode="markers+text", cliponaxis=False,
                    text=[f" {tree['cluster'][i]}" for i in alive], textposition="middle right",
                    textfont=dict(size=7, color=INK),
                    marker=dict(size=5, color=[colors[tree["cluster"][i]] for i in alive], line_width=0))
    return fig


if __name__ == "__main__":
    run = load_run(RUN)
    tree = load_tree(run.dir)
    save(tree_figure(run, tree, EVENTS, WIDTH - EVENTS_WIDTH, TREE_HEIGHT), "species_tree", RUN)
