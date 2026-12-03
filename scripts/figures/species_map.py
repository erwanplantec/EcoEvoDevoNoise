"""Species in the ecological (descriptor) space: plots/baseline_short/seed_9/species_map.

    uv run python -m scripts.figures.species_map

Every distinct individual of the last K generations at its descriptor (final position in the maze), colored by its
HDBSCAN cluster in genotype space (clustering does not use the descriptors). Light grey: noise.
"""
import colorsys

import colorcet as cc
import numpy as np

from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import INK, SURFACE, figure, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default

RUN = "data/baseline_short/seed_9"
K = 50
TITLE = "Species distribution"
NOISE_COLOR = "#dddddd"
GRID = 300              # cells of the KDE, used to distribute the colors


def oklab(c) -> np.ndarray:
    """sRGB in [0, 1] -> OKLab (perceptual distances)."""
    c = np.asarray(c, float)
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(c @ np.array([[0.4122214708, 0.2119034982, 0.0883024619], [0.5363325363, 0.6806995451, 0.2817188376],
                                [0.0514459929, 0.1073969566, 0.6299787005]]))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371], [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


def species_colors(densities: np.ndarray) -> list[str]:
    """One categorical color per species (more than CATEGORICAL allows): identity only, no meaning of their own.
    The colors are distributed so that species that overlap or touch in the maze are easy to tell apart."""
    n = len(densities)
    palette = []
    for c in cc.glasbey_bw_minc_20_minl_30:
        _, lightness, saturation = colorsys.rgb_to_hls(*c)
        if saturation > 0.45 and 0.3 < lightness < 0.75:        # no greys (noise), nothing close to black or white
            palette.append(c)
    palette = np.array(palette[:n])
    lab = oklab(palette)
    closeness = 1 / (np.linalg.norm(lab[:, None] - lab[None], axis=-1) + np.eye(n)) ** 2
    overlap = densities.reshape(n, -1) ** 0.5
    overlap = overlap @ overlap.T * (1 - np.eye(n))             # Bhattacharyya coefficient
    cost = lambda perm: (overlap * closeness[np.ix_(perm, perm)]).sum()
    rng, best = np.random.default_rng(0), None
    for _ in range(20):                                         # hill climbing on swaps, from random starts
        perm, improved = rng.permutation(n), True
        while improved:
            improved = False
            for a in range(n):
                for b in range(a):
                    swapped = perm.copy()
                    swapped[[a, b]] = swapped[[b, a]]
                    if cost(swapped) < cost(perm) - 1e-9:
                        perm, improved = swapped, True
        best = perm if best is None or cost(perm) < cost(best) else best
    return ["#%02x%02x%02x" % tuple(int(255 * v) for v in palette[k]) for k in best]


def base_map():
    """Empty panel; `add_maze` draws the walls on top of the species."""
    fig = figure(y=TITLE, width=12 + 194 + 12, height=250, showlegend=False, margin=dict(l=12, r=12, t=44, b=12))
    axis = dict(range=[0, 1], visible=False, automargin=False)
    return fig.update_layout(xaxis=axis, yaxis=axis)


def add_maze(fig, geometry: dict):
    for x1, y1, x2, y2 in geometry["walls"]:
        fig.add_scatter(x=[x1, x2], y=[y1, y2], mode="lines", line=dict(color=INK, width=2), cliponaxis=False)
    fig.add_scatter(x=geometry["start"][:1], y=geometry["start"][1:], mode="markers",
                    marker=dict(size=8, color=SURFACE, line=dict(color=INK, width=2)))
    return fig


def species_map(data: dict, geometry: dict, colors: list[str]):
    """One dot per individual."""
    labels, xy = data["labels"], data["descriptors"]
    colors = np.array(colors + [NOISE_COLOR])
    fig = base_map()
    # one trace in random order: no species systematically on top
    order = np.random.default_rng(0).permutation(len(labels))
    order = order[np.argsort(labels[order] >= 0, kind="stable")]        # noise below
    fig.add_scatter(x=xy[order, 0], y=xy[order, 1], mode="markers",
                    marker=dict(size=2.5, color=colors[labels[order]], line_width=0))
    return add_maze(fig, geometry)


def crosses(p: np.ndarray, q: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Whether the segments p-q (..., 2) cross any wall (x1, y1, x2, y2)."""
    side = lambda a, b, c: (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])
    out = np.zeros(np.broadcast_shapes(p.shape, q.shape)[:-1], bool)
    for w in np.asarray(walls, float):
        a, b = w[:2], w[2:]
        out |= (side(a, b, p) * side(a, b, q) < 0) & (side(p, q, a) * side(p, q, b) <= 0)
    return out


def densities(xy: np.ndarray, labels: np.ndarray, walls: np.ndarray, bandwidth: float) -> np.ndarray:
    """KDE of each species on a GRID x GRID grid of [0, 1]^2, (species, y, x), each summing to 1. The kernel is the
    heat kernel of the maze: Gaussian of standard deviation `bandwidth` in open space, reflected by the walls
    (explicit diffusion, no flux between two cells separated by a wall)."""
    centers = (np.arange(GRID) + 0.5) / GRID
    grid = np.stack(np.meshgrid(centers, centers), -1)                          # [y, x] -> (x, y)
    open_x = ~crosses(grid[:, :-1], grid[:, 1:], walls)
    open_y = ~crosses(grid[:-1], grid[1:], walls)
    # cell of each individual: the nearest one that is on its side of the walls
    cell = np.clip((xy * GRID).astype(int), 0, GRID - 1)
    offsets = np.array([(i, j) for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)])
    candidates = np.clip(cell[:, None] + offsets, 0, GRID - 1)
    target = (candidates + 0.5) / GRID
    distance = np.linalg.norm(target - xy[:, None], axis=-1) + 10 * crosses(xy[:, None], target, walls)
    cell = candidates[np.arange(len(xy)), distance.argmin(1)]

    d = np.zeros((labels.max() + 1, GRID, GRID))
    kept = labels >= 0
    np.add.at(d, (labels[kept], cell[kept, 1], cell[kept, 0]), 1)
    d /= d.sum((1, 2), keepdims=True)
    variance = (bandwidth * GRID) ** 2
    steps = int(np.ceil(variance / (2 * 0.2)))
    rate = variance / (2 * steps)
    for _ in range(steps):
        flow_x = rate * open_x * (d[:, :, 1:] - d[:, :, :-1])
        flow_y = rate * open_y * (d[:, 1:] - d[:, :-1])
        d[:, :, :-1] += flow_x
        d[:, :, 1:] -= flow_x
        d[:, :-1] += flow_y
        d[:, 1:] -= flow_y
    return d


if __name__ == "__main__":
    run = load_run(RUN)
    data = pooled_species(RUN, K)
    labels = data["labels"]
    print(f"{len(labels)} individuals, {labels.max() + 1} species (min size {data['min_cluster_size']}), "
          f"noise {(labels < 0).mean():.1%}, sizes {np.bincount(labels[labels >= 0])}")
    geometry = task_geometry(run.experiment.task)
    colors = species_colors(densities(data["descriptors"], labels, geometry["walls"], 0.02))
    save(species_map(data, geometry, colors), "species_map", RUN)
