"""Exact ancestry from the genealogy record of a run (see src/qd/record.py).

    g = load_run(run_dir).genealogy
    niches = np.flatnonzero(g["occupied"][5000])
    trace_ancestors(g, 5000, niches, 4000)    # niche, at generation 4000, of the ancestor of each individual
"""
import numpy as np


def trace_ancestors(genealogy: dict[str, np.ndarray], gen: int, niches: np.ndarray, to_gen: int) -> np.ndarray:
    """Niches occupied at generation `to_gen` <= `gen` by the ancestors (or the individuals themselves,
    if already born) of the occupants of `niches` at generation `gen`."""
    niches = np.asarray(niches)
    if not genealogy["occupied"][gen][niches].all():
        raise ValueError(f"Some of the niches are empty at generation {gen}.")
    for g in range(gen, to_gen, -1):
        parent = genealogy["parent"][g][niches]
        niches = np.where(parent >= 0, parent, niches)
    return niches
