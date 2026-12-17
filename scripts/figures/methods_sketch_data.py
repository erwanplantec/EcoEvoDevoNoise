"""Data of scripts/figures/methods_sketch.tex: maze, coarse CVT partition and one generation of the algorithm.

    uv run python -m scripts.figures.methods_sketch_data        -> scripts/figures/methods_sketch_data.tex

Walls and start position of the standard Kheperax maze in descriptor space (as webui.explorer.task_geometry gives them
for data/baseline_short/seed_9; copied here so that no run nor JAX is needed). Niches: a CVT of the unit square with
few centroids, for legibility (the runs have 512). Generation: three occupied niches around the start (warmup), one color each; each
elite produces offspring, whose descriptors spread around it (no wall crossed); each offspring enters the niche of its
descriptor if empty, or competes with its occupant (it wins with probability 1/2).
Variation: smooth trajectories of the robot in the whole maze (hand-drawn style: splines through jittered waypoints, no
wall crossed): one trajectory (black) through the narrow corridor into the wide area at the top right, developments
of the same genotype (blue: small jitter) and of its mutants (red: larger jitter, some "dumb": stuck before the gap
right of the start, or stopping at the bottom right).
"""
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.interpolate import make_interp_spline
from scipy.spatial import Voronoi

WALLS = np.array([[0.25, 0.25, 0.25, 0.75], [0.14, 0.45, 0.0, 0.65], [0.25, 0.75, 0.0, 0.8], [0.25, 0.75, 0.66, 0.875],
                  [0.355, 0.0, 0.525, 0.185], [0.25, 0.5, 0.75, 0.215], [1.0, 0.25, 0.435, 0.55]])   # inner walls
START = np.array([0.15, 0.15])
ELITES = np.array([[0.08, 0.1], [0.12, 0.36], [0.33, 0.27]])     # starting elites, around the start
LINEAGES = ["aqua", "violet", "yellow"]                           # their colors (TikZ names)
CONTESTED = np.array([0.23, 0.19])     # an empty niche where an offspring of aqua and one of yellow both end up
N_CENTROIDS = 64
N_OFFSPRING = 3         # per elite
MIN_DISTANCE = 0.07     # between two offspring or an offspring and an elite (legibility)
SPREAD = 0.12           # std of the offspring descriptors around their parent's
# the black trajectory: through the gap right of the start, around the end of the lower diagonal wall, up the narrow
# corridor between the two diagonal walls, into the wide area at the top right
WAYPOINTS = np.array([[0.15, 0.15], [0.3, 0.19], [0.46, 0.25], [0.64, 0.2], [0.8, 0.22], [0.83, 0.29], [0.65, 0.37],
                      [0.47, 0.46], [0.38, 0.56], [0.5, 0.66], [0.68, 0.7]])
# "dumb" mutants: stuck before the gap; stopping in the area at the bottom right
DUMB = [np.array([[0.15, 0.15], [0.24, 0.12], [0.3, 0.06]]),
        np.array([[0.15, 0.15], [0.3, 0.19], [0.46, 0.25], [0.64, 0.2], [0.82, 0.12]])]
DEV_JITTER, MUT_JITTER = 0.055, 0.08      # std of the waypoints of a development, of a mutant (growing along the path)
N_DEV, N_MUT, N_DUMB = 6, 6, 2            # developments (blue); mutants (red) along the route, dumb ones of each kind
OUT = Path(__file__).with_suffix(".tex")


def cells(centroids: np.ndarray) -> list[np.ndarray]:
    """Voronoi cells of the centroids clipped to the unit square (the points mirrored across its 4 edges)."""
    mirrored = [centroids] + [np.column_stack([f(centroids[:, 0]), g(centroids[:, 1])]) for f, g in
                              [(lambda x: -x, lambda y: y), (lambda x: 2 - x, lambda y: y),
                               (lambda x: x, lambda y: -y), (lambda x: x, lambda y: 2 - y)]]
    vor = Voronoi(np.concatenate(mirrored))
    out = []
    for i in range(len(centroids)):
        poly = vor.vertices[vor.regions[vor.point_region[i]]]
        center = poly.mean(0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - center[1], poly[:, 0] - center[0]))]
        out.append(np.clip(poly, 0, 1))
    return out


def crosses(p: np.ndarray, q: np.ndarray) -> bool:
    """Does the segment p-q cross a wall?"""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
    for x1, y1, x2, y2 in WALLS:
        a, b = np.array([x1, y1]), np.array([x2, y2])
        if ccw(p, q, a) * ccw(p, q, b) < 0 and ccw(a, b, p) * ccw(a, b, q) < 0:
            return True
    return False


def spline(points: np.ndarray, n: int = 150) -> np.ndarray:
    """Smooth path through the points (cubic spline, chord-length parametrization)."""
    t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    k = min(3, len(points) - 1)
    return make_interp_spline(t, points, k=k, bc_type="natural" if k == 3 else None)(np.linspace(0, t[-1], n))


def trajectory(rng: np.random.Generator, waypoints: np.ndarray, std: float) -> np.ndarray:
    """A smooth path through the waypoints, jittered (std: 0 at the start, 0.25 std along the route, growing to
    1.5 std over the last three waypoints: the walls channel the robot, the open area does not), crossing no wall."""
    weights = np.full(len(waypoints), 0.25)
    n = min(3, len(waypoints) - 1)
    weights[0], weights[-n:] = 0, np.array([0.5, 1, 1.5])[-n:]
    scale = std * weights[:, None]
    while True:
        jittered = waypoints + scale * rng.normal(0, 1, waypoints.shape)
        path = spline(jittered)
        if (path > 0.02).all() and (path < 0.98).all() and \
                not any(crosses(a, b) for a, b in zip(path[:-1], path[1:])):
            return path


def niche(centroids: np.ndarray, x: np.ndarray) -> int:
    return int(np.argmin(((centroids - x) ** 2).sum(1)))


def point(x: np.ndarray) -> str:
    return f"({x[0]:.3f}, {x[1]:.3f})"


if __name__ == "__main__":
    rng = np.random.default_rng(6)
    centroids, _ = kmeans2(rng.random((20000, 2)), N_CENTROIDS, seed=3, minit="++")
    polys = cells(centroids)

    # occupied niches at the start: three elites, spread around the start, one color (lineage) each
    elites = {niche(centroids, x): (x, c) for x, c in zip(ELITES, LINEAGES)}
    assert len(elites) == len(ELITES), "two starting elites in the same niche"

    # competition: one offspring of aqua and one of yellow in the same empty niche (the one of CONTESTED)
    contested = niche(centroids, CONTESTED)
    assert contested not in elites
    offspring = [(CONTESTED + d, c) for d, c in [(np.array([-0.025, 0.012]), "aqua"),
                                                    (np.array([0.022, -0.01]), "yellow")]]   # (descriptor, lineage)
    for y, c in offspring:
        assert niche(centroids, y) == contested and not crosses(ELITES[LINEAGES.index(c)], y)
    for k, (x, c) in elites.items():
        n = sum(c == o for _, o in offspring)
        while n < N_OFFSPRING:
            y = x + rng.normal(0, SPREAD, 2)
            if (y < 0.02).any() or (y > 0.98).any() or crosses(x, y) or \
                    min(np.linalg.norm(y - z) for z in [o for o, _ in offspring] + list(ELITES)) < MIN_DISTANCE:
                continue
            offspring.append((y, c))
            n += 1

    new = dict(elites)      # next repertoire
    status = []             # per offspring: new niche, won or lost its competition
    for y, c in offspring:
        j = niche(centroids, y)
        if j not in new:
            new[j] = (y, c)
            status.append("new")
        elif rng.random() < 0.5:
            new[j] = (y, c)
            status.append("won")
        else:
            status.append("lost")

    lines = [f"% generated by {Path(__file__).name}: do not edit", "\\def\\mazewalls{"]
    lines += [f"    \\draw[wall] {point(w[:2])} -- {point(w[2:])};" for w in WALLS] + ["}"]
    lines.append(f"\\def\\startpos{{{point(START)}}}")
    lines.append("\\def\\cells{")
    lines += [f"    \\draw[cell] {' -- '.join(point(v) for v in p)} -- cycle;" for p in polys] + ["}"]
    for name, rep in [("before", elites), ("after", new)]:
        lines.append(f"\\def\\occupied{name}{{")
        lines += [f"    \\fill[occupied, fill={c}!25] {' -- '.join(point(v) for v in polys[k])} -- cycle;"
                  for k, (_, c) in rep.items()] + ["}"]
        lines.append(f"\\def\\elites{name}{{")
        lines += [f"    \\fill[elite, {c}!80!ink] {point(x)} circle (\\eliteradius);" for x, c in rep.values()] + ["}"]
    lines.append("\\def\\offspring{")
    lines += [f"    \\draw[offspring, draw={c}!80!ink, {s}] {point(y)} circle (\\offspringradius);"
              for (y, c), s in zip(offspring, status)] + ["}"]
    # variation: one trajectory, its developmental and mutational variations
    rng = np.random.default_rng(1)
    waypoints = WAYPOINTS.copy()
    waypoints[-1] = centroids[niche(centroids, WAYPOINTS[-1])]     # the black trajectory ends at a niche's center
    main = spline(waypoints)
    assert not any(crosses(a, b) for a, b in zip(main[:-1], main[1:]))
    dev = [trajectory(rng, waypoints, DEV_JITTER) for _ in range(N_DEV)]
    mut = [trajectory(rng, waypoints, MUT_JITTER) for _ in range(N_MUT)] + \
          [trajectory(rng, w, MUT_JITTER) for w in DUMB for _ in range(N_DUMB)]
    lines.append("\\def\\reached{")
    lines.append(f"    \\fill[reached] {' -- '.join(point(v) for v in polys[niche(centroids, main[-1])])} -- cycle;")
    lines.append("}")
    for name, paths in [("dev", dev), ("mut", mut), ("main", [main])]:
        lines.append(f"\\def\\traj{name}{{")
        lines += [f"    \\draw[traj {name}] plot[smooth] coordinates {{{' '.join(point(x) for x in p[::8])} {point(p[-1])}}};"
                  for p in paths]
        lines += [f"    \\fill[end {name}] {point(p[-1])} circle (\\endradius);" for p in paths]
        lines.append("}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{OUT}: {len(elites)} elites, {len(offspring)} offspring ({status.count('new')} new niches, "
          f"{status.count('won')} won, {status.count('lost')} lost)")
