"""Genotype tree of baseline_short seed 9 plots/baseline_short/seed_9/tree (png, interactive html).

    uv run python -m scripts.figures.tree

Every point is an individual of the population record (random subset), in the first two principal components of the
projected genotypes; vertical axis and color: generation. 3D plots are images even in a PDF: PNG only (+ html).
"""
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from src.experiment import load_run
from src.figures.theme import DATA, HALF, MUTED, TREE, figure, save

RUN = "data/baseline_short/seed_9"
MAX_POINTS = 60_000
ANGLE = 225                     # azimuth of the camera, degrees
ELEVATION = 15                  # degrees above the horizontal


def camera(azimuth: float, distance: float = 2.0) -> dict:
    a, e = np.radians(azimuth), np.radians(ELEVATION)
    return dict(eye=dict(x=distance * np.cos(e) * np.cos(a), y=distance * np.cos(e) * np.sin(a),
                         z=distance * np.sin(e)), projection_type="orthographic",
                center=dict(x=0, y=0, z=-0.05))


def tree() -> go.Figure:
    pop = load_run(DATA.parent / RUN).population
    t, niche = np.nonzero(pop["occupied"])
    keep = np.random.default_rng(0).choice(len(t), min(MAX_POINTS, len(t)), replace=False)
    t, niche = t[keep], niche[keep]
    pca = PCA(2, random_state=0)
    pcs = pca.fit_transform(pop["genotypes"][t, niche].astype(np.float32))
    print(f"{len(t)} points, explained variance: {pca.explained_variance_ratio_.round(3)}")
    gens = pop["gens"][t]

    fig = figure()
    fig.add_trace(go.Scatter3d(x=pcs[:, 0], y=pcs[:, 1], z=gens, mode="markers",
                                 marker=dict(size=1.2, color=gens, colorscale=TREE, line_width=0)))
    pc_axis = dict(showticklabels=False, nticks=5)      # arbitrary units
    return fig.update_layout(width=HALF, height=HALF, margin=dict(l=16, r=0, t=0, b=0), scene=dict(
        aspectmode="manual", aspectratio=dict(x=1.05, y=1.05, z=1.05),   # cube; the size sets the zoom
        xaxis=dict(title_text="PC1", **pc_axis), yaxis=dict(title_text="PC2", **pc_axis),
        zaxis=dict(title_text="", tickangle=0,       # gridlines every 1000, two labels
                   tickvals=list(range(0, 5001, 1000)), ticktext=["0", "", "", "", "", "5k"])))


if __name__ == "__main__":
    fig = tree()
    fig.update_layout(scene_camera=camera(ANGLE))
    # the title of the 3D axis cannot be placed: vertical label next to the axis, for this angle and size
    fig.add_annotation(text="Generation", textangle=-90, xref="paper", yref="paper", x=0.07, y=0.53, xanchor="center",
                       yanchor="middle", showarrow=False, font=dict(size=13, color=MUTED))
    save(fig, "tree", RUN, formats=("png",), scale=10)
    fig.update_layout(annotations=[], width=800, height=800, scene_zaxis_title_text="Generation")
    save(fig, "tree", RUN, formats=("html",))
