"""Territories of related lineages around typical events of the species tree: plots/baseline_short/seed_9/species_events.

    uv run python -m src.analysis.species_tree data/baseline_short/seed_9      # first, computes the tree
    uv run python -m scripts.figures.species_events

Right panel of a full-width figure (ratio 2), next to species_tree.py: same height, square panels filling it. One row per event, three
maze panels. A node of the tree (src/analysis/species_tree.py) is a cluster at a clustering time; its territory is the
niches of the CVT partition it held during the window (opacity: share of the window). EVENTS gives, per row, the three panels as lists of (node, color) drawn on top of each other (blended where they
share a niche), and the color of the event, which marks the row and the nodes shown on the tree.
"""
import numpy as np
from plotly.subplots import make_subplots

from scripts.figures.species_distributions import axis
from scripts.figures.species_map import RUN
from scripts.figures.species_niches import bounded_voronoi
from src.analysis.species_tree import load_tree
from src.experiment import load_run
from src.figures.theme import AQUA, INK, MUTED, VIOLET, WIDTH, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

ANCESTOR = "#555555"
SISTER = "#a8ddd0"          # light AQUA: a sister of the highlighted lineage
LEVELS = 5                  # opacity levels of the cells
FULL_HEIGHT = round(WIDTH / 2)                  # the whole figure: tree + events, ratio 2
TOP, BOTTOM, GAP, ROW_GAP, TITLE = 0, 4, 4, 4, 12       # px; TITLE: row title above the panels
N_EVENTS = 5
# square panels filling the height; the tree takes the rest of the width
PANEL = (FULL_HEIGHT - TOP - BOTTOM - N_EVENTS * TITLE - (N_EVENTS - 1) * ROW_GAP) / N_EVENTS
EVENTS_WIDTH = round(3 * PANEL + 2 * GAP)

# node rows of data/baseline_short/seed_9/species_tree.npz, found by scoring the events
EVENTS = [
    dict(name="Niche splitting", color="#f2a600",
         panels=[[(239, ANCESTOR)], [(306, AQUA)], [(322, VIOLET)]]),
    dict(name="New niche", color="#ee7fac",
         panels=[[(287, ANCESTOR)], [(342, AQUA)], [(344, VIOLET)]]),
    # AQUA: lineage 285 (2900) -> 323 (3100), absorbed into 326 (3200); VIOLET: the heir's lineage (271, 309); both kept
    # by the pruning (scripts/count_events.py, re-absorption, overlap 0.99). Was 348 -> 359 (a single clustering)
    dict(name="Re-absorption", color="#2f9fd6",
         panels=[[(285, AQUA), (271, VIOLET)], [(323, AQUA), (309, VIOLET)], [(326, ANCESTOR)]]),
    # at 2500 the AQUA lineage has split: 211 carries on, 206 (its largest sister, most of the corridor taken from
    # VIOLET) has no child cluster
    dict(name="Replacement", color="#c94a00",
         panels=[[(176, VIOLET), (182, AQUA)], [("next", 176, VIOLET), ("next", 182, AQUA)],
                 [(206, SISTER), (211, AQUA)]]),
    # an extinct lineage from elsewhere (75, born 1600, 3 clusters at 1700, gone after 2000, no heir) takes the upper
    # right area where VIOLET (ancestor of species 5, 17) was spread out; VIOLET keeps the diagonal corridor only
    dict(name="Partial replacement by ephemeral", color="#008a17",
         panels=[[(62, VIOLET)], [(84, VIOLET), (85, AQUA), (90, AQUA), (92, AQUA)], [(177, VIOLET)]]),
]


def follow(tree: dict, node: int, steps: int) -> int | None:
    """The node `steps` clusterings later along the lineage (largest child at each split), None if it ended."""
    for _ in range(steps):
        kids = np.flatnonzero(tree["parent"] == node)
        if not len(kids):
            return None
        node = kids[np.argmax(tree["size"][kids])]
    return node


def resolve(tree: dict, item: tuple) -> tuple[int | None, str]:
    if isinstance(item[0], str):
        return follow(tree, item[1], {"next": 1, "next2": 2}[item[0]]), item[2]
    return item


def event_nodes(tree: dict, event: dict) -> list[int]:
    """The nodes shown in the panels of an event."""
    return [node for layers in event["panels"] for node, _ in (resolve(tree, item) for item in layers)
            if node is not None]


def hex_rgb(color: str) -> np.ndarray:
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], float)


def add_cells(fig, polygons: list, colors: list[str], row: int, col: int):
    """Filled cells, one trace per color."""
    for color in set(colors):
        x, y = [], []
        for poly, c in zip(polygons, colors):
            if c == color:
                x += list(poly[:, 0]) + [poly[0, 0], None]
                y += list(poly[:, 1]) + [poly[0, 1], None]
        fig.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, line=dict(width=0.2, color="white"),
                        hoverinfo="skip", row=row, col=col)


def panel_colors(tree: dict, layers: list[tuple[int, str]]) -> list[str | None]:
    """Color of each niche: the layers' colors over white, weighted by occupancy (opacity in LEVELS steps)."""
    occ = np.stack([tree["occupancy"][node] / tree["k"] for node, _ in layers])         # layers, niches
    rgb = np.stack([hex_rgb(c) for _, c in layers])
    total = occ.sum(0)
    alpha = np.ceil(np.clip(occ.max(0), 0, 1) * LEVELS) / LEVELS
    mixed = (occ.T @ rgb) / np.maximum(total, 1e-9)[:, None]
    out = 255 + alpha[:, None] * (mixed - 255)
    return [None if a == 0 else "#%02x%02x%02x" % tuple(np.round(c).astype(int)) for a, c in zip(alpha, out)]


def events_figure(tree: dict, polygons: list, geometry: dict, width: int = EVENTS_WIDTH,
                  height: int = FULL_HEIGHT, events: list | None = None):
    """`events`: rows to draw (default EVENTS, the fig 3 panel; others: e.g. candidate events, any number of rows)."""
    if events is None:
        events = EVENTS
        assert len(events) == N_EVENTS
    n_rows = len(events)
    panel = min((height - TOP - BOTTOM - n_rows * TITLE - (n_rows - 1) * ROW_GAP) / n_rows, (width - 2 * GAP) / 3)
    side = width - 3 * panel - 2 * GAP                  # spare width, split on both sides
    plot_height = height - TOP - TITLE - BOTTOM        # the first title is in the top margin
    fig = make_subplots(n_rows, 3, horizontal_spacing=GAP / (3 * panel + 2 * GAP),
                        vertical_spacing=(ROW_GAP + TITLE) / plot_height)
    fig.update_layout(width=width, height=height, showlegend=False,
                      margin=dict(l=side / 2, r=side / 2, t=TOP + TITLE, b=BOTTOM))
    for r, event in enumerate(events):
        for c, layers in enumerate(event["panels"]):
            alive = [(node, color) for node, color in (resolve(tree, item) for item in layers) if node is not None]
            if alive:
                colors = panel_colors(tree, alive)
                shown = [i for i, col in enumerate(colors) if col is not None]
                add_cells(fig, [polygons[i] for i in shown], [colors[i] for i in shown], r + 1, c + 1)
            for x1, y1, x2, y2 in geometry["walls"]:
                fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=0.7), row=r + 1,
                                col=c + 1, cliponaxis=False, hoverinfo="skip")
            if alive:
                fig.add_annotation(text=str(int(tree["time"][alive[0][0]])), x=0.98, y=0.98, xanchor="right",
                                   yanchor="top", xref=f"{axis('x', r * 3 + c)} domain",
                                   yref=f"{axis('y', r * 3 + c)} domain", showarrow=False, borderpad=0,
                                   bgcolor="rgba(255,255,255,0.8)", font=dict(size=8, color=MUTED))
        fig.add_annotation(text=f'<span style="color:{event["color"]}">●</span> {event["name"]}', x=0, y=1,
                           xref="paper", yref=f"{axis('y', r * 3)} domain", xanchor="left", yanchor="bottom",
                           yshift=1, borderpad=0, showarrow=False, font=dict(size=9, color=INK))
    fig.update_xaxes(range=[0, 1], visible=False)
    fig.update_yaxes(range=[0, 1], visible=False)
    return fig


if __name__ == "__main__":
    run = load_run(RUN)
    tree = load_tree(run.dir)
    centroids = np.asarray(run.load_checkpoint().repertoire.centroids)
    vor = bounded_voronoi(centroids)
    polygons = [vor.vertices[vor.regions[vor.point_region[i]]] for i in range(len(centroids))]
    save(events_figure(tree, polygons, task_geometry(run.experiment.task)), "species_events", RUN)
