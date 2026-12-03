"""Loading a run to explore its samples and its population (used by server.py; the only part of the web UI that runs JAX).

The experiment is rebuilt from the config of the run (src/experiment.py, a few seconds), then each sample
takes a few milliseconds. The last `MAX_RUNS` runs stay in memory. Runs on the CPU unless JAX_PLATFORMS is set.
"""
import base64, os, threading, zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax, jax.random as jr
import numpy as np

from src.experiment import Run, load_run, make_algo
from src.log import saved_gens
from src.plot import get_voronoi_finite_polygons_2d
from src.qd.evaluation import eval_developmental_distribution, eval_mutational_distribution
from src.qd.record import project_genotypes

MAX_RUNS = 4
MAX_EVALS = 4096   # per distribution
MAX_POINTS = 200_000   # of the tree
NEAR_SAMPLES = 10      # sample generations searched for the closest individual of a point of the tree


def population_pca(folder: Path, max_points: int = MAX_POINTS) -> dict:
    """First 3 principal components of the projected genotypes of a population/ folder (src/qd/record.py).

    Points: (individual alive, recorded generation) pairs, at most `max_points` drawn uniformly without
    replacement (fixed seed), sorted by generation. The PCA is fitted on the points drawn. The columns are
    given one after the other, as base64 of little-endian float32."""
    files = [folder / f"gen-{g}.npz" for g in saved_gens(folder)]
    if not files:
        raise ValueError("this run has no population record (config section `population`)")

    def read(fn):
        def safe(*args):
            try:
                return fn(*args)
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):   # truncated, deleted...
                return None
        return safe

    @read
    def occupied(file):
        with np.load(file) as f:
            return np.flatnonzero(f["occupied"])   # flat (time, niche) indices

    @read
    def rows(file, at):
        with np.load(file) as f:
            t, niche = np.unravel_index(at, f["occupied"].shape)
            info = [f["gens"][t], niche, f["fitnesses"][t, niche], f["ages"][t, niche], *f["descriptors"][t, niche, :2].T]
            return f["genotypes"][t, niche].astype(np.float32), np.stack(info, 1).astype(np.float32)

    with ThreadPoolExecutor(8) as pool:
        alive = list(pool.map(occupied, files))
        unreadable = sum(a is None for a in alive)
        files, alive = zip(*[(f, a) for f, a in zip(files, alive) if a is not None and len(a)] or [((), ())])
        total = sum(map(len, alive))
        if total < 2:
            raise ValueError("no living individual in the population record")
        drawn = np.arange(total)
        if total > max_points:
            drawn = np.sort(np.random.default_rng(0).choice(total, max_points, replace=False))
        start = np.cumsum([0, *map(len, alive)])
        cut = np.searchsorted(drawn, start)
        jobs = [(f, a[drawn[i:j] - s]) for f, a, s, i, j in zip(files, alive, start, cut, cut[1:]) if j > i]
        got = list(pool.map(lambda job: rows(*job), jobs))
    unreadable += sum(g is None for g in got)
    got = [g for g in got if g is not None]
    if not got:
        raise ValueError("unreadable population record")
    Z, info = (np.concatenate(x) for x in zip(*got))
    if Z.shape[1] < 3:
        raise ValueError("needs population.projection_dim >= 3")
    Z = Z - Z.mean(0, dtype=np.float64)
    var, axes = np.linalg.eigh(Z.T @ Z / len(Z))   # ascending
    var, axes = var[::-1].clip(0), axes[:, ::-1][:, :3]
    axes = axes * np.where(axes[np.abs(axes).argmax(0), range(3)] < 0, -1, 1)   # sign: arbitrary but fixed
    data = np.concatenate([info, Z @ axes], axis=1).astype("<f4")
    return {"n": len(data), "total": total, "unreadable": unreadable,
            "explained": (var[:3] / max(var.sum(), 1e-30)).tolist(),
            "columns": ["gen", "niche", "fitness", "age", "d0", "d1", "pc1", "pc2", "pc3"],
            "data": base64.b64encode(data.T.tobytes()).decode()}


def task_geometry(task) -> dict | None:
    """Kheperax: walls [x1, y1, x2, y2] and start position, in descriptor space (descriptor = final
    position of the robot). None for the other tasks."""
    if getattr(task, "descriptor", None) != "xy" or not hasattr(task, "env"):
        return None
    cfg = task.env.kheperax_config
    w, p = cfg.maze.walls, cfg.robot.posture
    to_descriptor = lambda x: (x + 1.0) * 0.5 if task.make_quad else x   # as in KheperaxQDTask.eval
    walls = to_descriptor(np.stack([w.p1.x, w.p1.y, w.p2.x, w.p2.y], axis=1).astype(float))
    return {"walls": walls.tolist(), "start": [float(to_descriptor(p.x)), float(to_descriptor(p.y))]}


class Explorer:
    # ---
    def __init__(self, root: Path):
        self.root = root
        self.runs: OrderedDict[str, Run] = OrderedDict()
        self.lock = threading.Lock()   # requests are served by several threads: build a run only once
        self.tree_lock = threading.Lock()
    # ---
    def get(self, rel: str) -> Run:
        with self.lock:
            run = self.runs.get(rel)
            config = (self.root / rel / "config.yaml").read_text()
            if run is None or run.config_text != config:   # e.g. folder replaced by a new run
                run = load_run(self.root / rel)
                run.config_text = config
                if not run.samples:
                    raise ValueError(f"no samples in {rel!r}")
                run.experiment.sample_like   # build everything now
                _, run.mutation_fn, run.centroids = make_algo(run.config)
                run.distribution_fns = {}    # (kind, n) -> jitted function
                run.tree = None              # (population files, population_pca of them)
                self.runs[rel] = run
            self.runs.move_to_end(rel)
            while len(self.runs) > MAX_RUNS:
                self.runs.popitem(last=False)
            return run
    # ---
    def load(self, rel: str) -> dict:
        """What does not depend on the generation: partition, maze, generations with a sample."""
        run = self.get(rel)
        # A sample only has the centroids of its individuals. Recomputed ones are those of the run (~1e-7).
        centroids = np.asarray(run.centroids)
        regions, vertices = get_voronoi_finite_polygons_2d(centroids)
        return {"path": rel, "gens": run.samples, "centroids": centroids.round(5).tolist(),
                "cells": [vertices[r].round(5).tolist() for r in regions],
                "maze": task_geometry(run.experiment.task), "map": run.config["task"].get("map"),
                "train_steps": run.config["train_steps"], "population": bool(saved_gens(run.dir / "population"))}
    # ---
    def tree(self, rel: str) -> dict:
        """`population_pca` of the run, computed again if files were added (a run that trains)."""
        run = self.get(rel)
        with self.tree_lock:
            gens = saved_gens(run.dir / "population")
            if run.tree is None or run.tree[0] != gens:
                run.tree = (gens, population_pca(run.dir / "population"))
            return run.tree[1]
    # ---
    def closest(self, rel: str, gen: int, niche: int) -> dict:
        """Sampled individual closest to the occupant of `niche` at generation `gen` of the population record:
        smallest distance between projected genotypes, among the NEAR_SAMPLES samples nearest in time.
        `same`: it is this individual (samples hold full genotypes, the population only projections)."""
        run = self.get(rel)
        folder = run.dir / "population"
        file = next((g for g in saved_gens(folder) if g >= gen), None)   # named after their last generation
        if file is None:
            raise FileNotFoundError(f"no population record at generation {gen}")
        with np.load(folder / f"gen-{file}.npz") as f:
            t = np.flatnonzero(f["gens"] == gen)
            if not len(t) or not 0 <= niche < f["occupied"].shape[1] or not f["occupied"][t[0], niche]:
                raise FileNotFoundError(f"no individual in niche {niche} at generation {gen} of the population record")
            z, descriptor, fitness = (f[k][t[0], niche] for k in ("genotypes", "descriptors", "fitnesses"))
        z, found, distances = z.astype(np.float32), [], []
        for g in sorted(run.samples, key=lambda g: abs(g - gen))[:NEAR_SAMPLES]:
            try:
                r = run.load_sample(g).repertoire
            except Exception:   # truncated file
                continue
            alive = np.flatnonzero(np.isfinite(r.fitnesses))
            rows = alive[np.unique(r.niche_ids[alive], return_index=True)[1]]   # as in `sample`
            if not len(rows):
                continue
            d = np.linalg.norm(np.asarray(project_genotypes(r.genotypes, len(z)))[rows] - z, axis=1)
            same = (r.niche_ids[rows] == niche) & (r.descriptors[rows] == descriptor).all(1) & (r.fitnesses[rows] == fitness)
            distances += d.tolist()
            found += [(not s, float(x), abs(g - gen), g, int(i), int(r.niche_ids[i]), r.descriptors[i].astype(float).tolist())
                      for s, x, i in zip(same, d, rows)]
        if not found:
            raise ValueError("no living individual in the nearest samples")
        other, distance, _, g, index, n, bd = min(found)
        return {"gen": g, "index": index, "niche": n, "descriptor": bd, "distance": distance, "same": not other,
                "median": float(np.median(distances)), "candidates": len(found)}
    # ---
    def samples(self, rel: str, gens: list[int]) -> list[dict]:
        """`sample` for several generations; an unreadable file only affects its own generation."""
        out = []
        for gen in gens:
            try:
                out.append(self.sample(rel, gen))
            except Exception as e:
                out.append({"gen": gen, "error": f"{type(e).__name__}: {e}", "drawn": 0, "individuals": []})
        return out
    # ---
    def sample(self, rel: str, gen: int) -> dict:
        """Individuals of the sample of generation `gen`. Samples are drawn with replacement: each
        individual (one per niche) is given once, with the number of times it was drawn (`count`)."""
        run = self.get(rel)
        if gen not in run.samples:
            raise FileNotFoundError(f"no sample at generation {gen}")
        r = run.load_sample(gen).repertoire
        alive = np.flatnonzero(np.isfinite(r.fitnesses))   # all dead if the repertoire was extinct
        niches, first, count = np.unique(r.niche_ids[alive], return_index=True, return_counts=True)
        i = alive[first]
        return {"gen": gen, "drawn": len(r.fitnesses), "individuals": [
            {"index": int(k), "niche": int(n), "count": int(c), "descriptor": r.descriptors[k].astype(float).tolist(),
             "fitness": float(r.fitnesses[k]), "age": int(r.genotype_infos.age[k]),
             "generation": int(r.genotype_infos.generation[k])}
            for k, n, c in zip(i, niches, count)]}
    # ---
    def distribution(self, rel: str, gen: int, index: int, kind: str, n: int) -> dict:
        """Descriptors of `n` evaluations of individual `index` (row of the sample of generation `gen`):
        kind "d": the same genotype developed n times, "m": n mutants, each developed once.
        Same functions as the d: / m: metrics of the run. Fixed random key: same request, same answer."""
        if kind not in ("d", "m") or not 1 <= n <= MAX_EVALS:
            raise ValueError(f"kind must be d or m, and the number of samples between 1 and {MAX_EVALS}")
        run = self.get(rel)
        if gen not in run.samples:
            raise FileNotFoundError(f"no sample at generation {gen}")
        state = run.load_sample(gen)
        r, task = state.repertoire, run.experiment.task
        if not 0 <= index < len(r.fitnesses):
            raise ValueError(f"no individual {index} in this sample")
        if (kind, n) not in run.distribution_fns:
            run.distribution_fns[kind, n] = jax.jit(
                (lambda g, g_infos, key, infos: eval_developmental_distribution(g, key, infos, n, task)) if kind == "d" else
                (lambda g, g_infos, key, infos: eval_mutational_distribution(g, g_infos, key, infos, n, task, run.mutation_fn)))
        genotype, genotype_infos = jax.tree.map(lambda x: x[index], (r.genotypes, r.genotype_infos))
        infos = {"intervention": state.intervention_prms, "parent_bd": r.descriptors[index]}
        metrics, descriptors = run.distribution_fns[kind, n](genotype, genotype_infos, jr.key("dm".index(kind)), infos)
        return {"kind": kind, "n": n, "descriptors": np.asarray(descriptors).astype(float).round(5).tolist(),
                "H": float(metrics["B:H_128"])}
