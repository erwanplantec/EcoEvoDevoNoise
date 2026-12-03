"""Dominant species of each niche of the CVT partition: plots/baseline_short/seed_9/species_dominant.

    uv run python -m scripts.figures.species_niches

Distinct individuals of the last K generations, counted in the niche of their descriptor (same species and colors as
scripts/figures/species_map.py; individuals in no cluster are left out). Color: most frequent species, paler when its
share is low. Also prints the effective number of species per niche, exp(Shannon entropy of the shares).
"""
import numpy as np
from scipy.spatial import Voronoi, cKDTree

from scripts.figures.species_map import K, RUN, add_maze, base_map, densities, species_colors
from src.analysis.speciation import pooled_species
from src.experiment import load_run
from src.figures.theme import EMPTY, SURFACE, save
from webui.explorer import task_geometry        # sets JAX to the CPU by default


def bounded_voronoi(centroids: np.ndarray) -> Voronoi:
    """Voronoi diagram of the centroids and their mirror images: the cells of the first len(centroids) points are
    exactly the niches, cut at the borders of [0, 1]^2."""
    x, y = centroids.T
    return Voronoi(np.concatenate([centroids, np.c_[-x, y], np.c_[2 - x, y], np.c_[x, -y], np.c_[x, 2 - y]]))


def mix(color: str, share: float) -> str:
    """`color` over white with opacity `share`."""
    rgb = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "rgb(%d,%d,%d)" % tuple(round(255 + share * (c - 255)) for c in rgb)


def draw_cells(fig, vor: Voronoi, colors: list[str]):
    for i, color in enumerate(colors):
        x, y = vor.vertices[vor.regions[vor.point_region[i]]].T
        fig.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, hoverinfo="skip",
                        line=dict(color=SURFACE, width=0.5))


if __name__ == "__main__":
    run = load_run(RUN)
    geometry = task_geometry(run.experiment.task)
    centroids = np.asarray(run.load_checkpoint().repertoire.centroids)
    data = pooled_species(RUN, K)
    labels, xy = data["labels"], data["descriptors"]
    colors = species_colors(densities(xy, labels, geometry["walls"], 0.02))

    counts = np.zeros((len(centroids), len(colors)), int)
    kept = labels >= 0
    np.add.at(counts, (cKDTree(centroids).query(xy[kept])[1], labels[kept]), 1)
    total = counts.sum(1)
    shares = counts / np.maximum(total, 1)[:, None]
    dominant = np.where(total > 0, counts.argmax(1), -1)
    share = shares.max(1)
    richness = np.exp(-(shares * np.log(np.where(shares > 0, shares, 1))).sum(1))
    used = total > 0
    print(f"{used.sum()} / {len(used)} niches used; individuals per used niche: quantiles 10/50/90% "
          f"{np.quantile(total[used], [.1, .5, .9])}, fewer than 5: {(total[used] < 5).sum()}\n"
          f"share of the dominant species: mean {share[used].mean():.2f}, weighted by individuals "
          f"{counts.max(1).sum() / total.sum():.2f}; niches with a single species {(share[used] == 1).mean():.2f}\n"
          f"effective species per niche: mean {richness[used].mean():.2f}, max {richness[used].max():.2f}; "
          f"dominant somewhere: {len(set(dominant[used]))} species")

    vor = bounded_voronoi(centroids)
    fig = base_map()
    draw_cells(fig, vor, [mix(colors[s], p) if s >= 0 else EMPTY for s, p in zip(dominant, share)])
    save(add_maze(fig, geometry), "species_dominant", RUN)
