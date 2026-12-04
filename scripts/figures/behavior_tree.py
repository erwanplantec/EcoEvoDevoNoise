"""Behaviour x generation space of baseline_short seed 9: plots/baseline_short/seed_9/behavior_tree (png, html).

    uv run python -m scripts.figures.behavior_tree

Every point is an individual of the population record (random subset) at its descriptor (final position in the maze);
vertical axis and color: generation. The maze is drawn on the floor. Same view and style as tree.py.
"""
import numpy as np
import plotly.graph_objects as go

from scripts.figures.tree import ANGLE, CANVAS, MAX_POINTS, RUN, crop, set_view
from src.experiment import load_run
from src.figures.theme import DATA, INK, TREE, figure, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default


def behavior_tree(run, max_points: int = MAX_POINTS, size: float = 1.2) -> go.Figure:
    pop = run.population
    t, niche = np.nonzero(pop["occupied"])
    keep = np.random.default_rng(0).choice(len(t), min(max_points, len(t)), replace=False)
    t, niche = t[keep], niche[keep]
    x, y = pop["descriptors"][t, niche].astype(float).T
    gens = pop["gens"][t]
    print(f"{len(t)} points, descriptors in [{min(x.min(), y.min()):.2f}, {max(x.max(), y.max()):.2f}]")

    fig = figure(showlegend=False)
    fig.add_trace(go.Scatter3d(x=x, y=y, z=gens, mode="markers",
                               marker=dict(size=size, color=gens, colorscale=TREE, line_width=0)))
    for x1, y1, x2, y2 in task_geometry(run.experiment.task)["walls"]:
        fig.add_trace(go.Scatter3d(x=[x1, x2], y=[y1, y2], z=[0, 0], mode="lines", line=dict(color=INK, width=3)))
    axis = dict(showticklabels=False, nticks=5, title_font_size=10, range=[0, 1])
    return fig.update_layout(width=CANVAS, height=CANVAS, margin=dict(l=0, r=0, t=0, b=0), scene=dict(
        aspectmode="manual", aspectratio=dict(x=1.05, y=1.05, z=1.05),
        xaxis=dict(title_text="x", **axis), yaxis=dict(title_text="y", **axis),
        zaxis=dict(title_text="", showticklabels=False, range=[0, 5050], tickvals=list(range(0, 5001, 1000)))))


if __name__ == "__main__":
    fig = behavior_tree(load_run(DATA.parent / RUN))
    set_view(fig, ANGLE)
    crop(save(fig, "behavior_tree", RUN, formats=("png", "html"), scale=10).with_suffix(".png"))
