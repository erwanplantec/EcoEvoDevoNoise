"""Genotype tree of baseline_short seed 9: plots/baseline_short/seed_9/tree (png, interactive html), tree_species.

    uv run python -m scripts.figures.tree

Every point is an individual of the population record (random subset), in the first two principal components of the
projected genotypes; vertical axis and color: generation. tree_species: same, with one dot per species at its
centroid, in the colors of species_map.py.
3D plots are images even in a PDF: PNG only (+ html).
"""
import numpy as np
import plotly.graph_objects as go
from PIL import Image
from sklearn.decomposition import PCA

from scripts.figures.species_map import K, densities, species_colors
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import DATA, MUTED, TREE, figure, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

RUN = "data/baseline_short/seed_9"
MAX_POINTS = 60_000
ANGLE = 195                     # azimuth of the camera, degrees
CANVAS = 410                    # px before cropping; the cropped image is about HALF wide
PX_PER_UNIT = 204               # of the scene, measured on the image (CANVAS, camera distance)
DOT_SIZE, DOT_DISTANCE, DOT_LIFT = 13, 8, 5     # species dots, px: font size, spacing, height above the tips
ELEVATION = 15                  # degrees above the horizontal


def camera(azimuth: float, distance: float = 2.0) -> dict:
    a, e = np.radians(azimuth), np.radians(ELEVATION)
    return dict(eye=dict(x=distance * np.cos(e) * np.cos(a), y=distance * np.cos(e) * np.sin(a),
                         z=distance * np.sin(e)), projection_type="orthographic",
                center=dict(x=0, y=0, z=-0.05))


def spread(points: np.ndarray, distance: float) -> np.ndarray:
    """Move 2D points apart until they are all at least `distance` from each other."""
    points = points + np.random.default_rng(0).normal(0, 0.01, points.shape)
    for _ in range(5000):
        delta = points[:, None] - points[None]
        norm = np.linalg.norm(delta, axis=-1) + 1e9 * np.eye(len(points))
        if norm.min() >= distance:
            break
        push = np.clip(1.01 * distance - norm, 0, None) / 2
        points = points + 0.5 * (delta / norm[..., None] * push[..., None]).sum(1)
    return points


def add_species(fig: go.Figure, run, pca: PCA):
    """One dot per species of species_map.py (last K generations), at the centroid of its genotypes, on top of the
    tree. Dots that would overlap are moved apart on the screen. Call after set_view(fig, ANGLE)."""
    data = pooled_species(run.dir, K)
    labels = data["labels"]
    walls = task_geometry(run.experiment.task)["walls"]
    colors = species_colors(densities(data["descriptors"], labels, walls, 0.02))
    pcs = pca.transform(data["genotypes"].astype(np.float32))
    centroids = np.array([pcs[labels == k].mean(0) for k in range(len(colors))])
    # position on the screen, px (orthographic camera; all at the same height z)
    scene, a, e = fig.layout.scene, np.radians(ANGLE), np.radians(ELEVATION)
    x, y = [scene.aspectratio[c] * (v - r[0]) / (r[1] - r[0])
            for c, v, r in zip("xy", centroids.T, (scene.xaxis.range, scene.yaxis.range))]
    screen = PX_PER_UNIT * np.c_[-np.sin(a) * x + np.cos(a) * y, -np.sin(e) * (np.cos(a) * x + np.sin(a) * y)]
    shift = spread(screen, DOT_DISTANCE) - screen
    print(f"{len(colors)} species, dots moved by {np.linalg.norm(shift, axis=1).mean():.1f} px on average, "
          f"at most {np.linalg.norm(shift, axis=1).max():.1f}")
    dots = [dict(x=cx, y=cy, z=5000, text="\u25cf", showarrow=False, font=dict(size=DOT_SIZE, color=color),
                 xshift=dx, yshift=dy + DOT_LIFT, xanchor="center", yanchor="middle")
            for (cx, cy), color, (dx, dy) in zip(centroids, colors, shift)]
    fig.layout.scene.annotations = [*scene.annotations, *dots]


def tree(run) -> tuple[go.Figure, PCA]:
    """Figure colored by generation, and the projection of its points."""
    pop = run.population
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
    ranges = [[v.min() - 0.02 * np.ptp(v), v.max() + 0.02 * np.ptp(v)] for v in pcs.T]
    # arbitrary units; text of the 3D axes is drawn larger than its nominal size (10 looks like 13)
    pc_axis = dict(showticklabels=False, nticks=5, title_font_size=10)
    fig.update_layout(width=CANVAS, height=CANVAS, margin=dict(l=0, r=0, t=0, b=0), scene=dict(
        aspectmode="manual", aspectratio=dict(x=1.05, y=1.05, z=1.05),   # cube; the size sets the zoom
        xaxis=dict(title_text="PC1", range=ranges[0], **pc_axis),
        yaxis=dict(title_text="PC2", range=ranges[1], **pc_axis),
        zaxis=dict(title_text="", showticklabels=False, range=[0, 5050], tickvals=list(range(0, 5001, 1000)))))
    return fig, pca


def set_view(fig: go.Figure, azimuth: float):
    """Camera, and generation labels next to the left vertical edge of the box (the generation axis)."""
    a = np.radians(azimuth)
    corners = [(i, j) for i in (0, 1) for j in (0, 1)]
    i, j = min(corners, key=lambda c: -np.sin(a) * c[0] + np.cos(a) * c[1])     # leftmost on the screen
    corner = dict(x=fig.layout.scene.xaxis.range[i], y=fig.layout.scene.yaxis.range[j], showarrow=False)
    font = dict(size=12, color=MUTED)
    fig.update_layout(scene_camera=camera(azimuth), scene_annotations=[
        dict(corner, z=0, text="0", xanchor="right", xshift=-4, font=font),
        dict(corner, z=5000, text="5k", xanchor="right", xshift=-4, font=font),
        dict(corner, z=2500, text="Generation", textangle=-90, xanchor="center", xshift=-13,
             font=dict(size=13, color=MUTED))])


def crop(path, pad: int = 20):
    """Cut the transparent margins of a png."""
    with Image.open(path) as image:
        x0, y0, x1, y1 = image.getchannel("A").getbbox()
        image.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, image.width), min(y1 + pad, image.height))
                   ).save(path, dpi=image.info["dpi"])


if __name__ == "__main__":
    run = load_run(DATA.parent / RUN)
    fig, pca = tree(run)
    set_view(fig, ANGLE)
    crop(save(fig, "tree", RUN, formats=("png",), scale=10).with_suffix(".png"))
    fig.update_layout(width=800, height=800)
    save(fig, "tree", RUN, formats=("html",))

    fig.update_layout(width=CANVAS, height=CANVAS)
    add_species(fig, run, pca)
    crop(save(fig, "tree_species", RUN, formats=("png",), scale=10).with_suffix(".png"))
    fig.data[0].marker = dict(size=1.2, color="#c8c8c8", line_width=0)
    crop(save(fig, "tree_species_grey", RUN, formats=("png",), scale=10).with_suffix(".png"))
