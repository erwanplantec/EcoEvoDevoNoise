"""Loading a run to explore its samples (used by server.py; the only part of the web UI that runs JAX).

The experiment is rebuilt from the config of the run (src/experiment.py, a few seconds), then each sample
takes a few milliseconds. The last `MAX_RUNS` runs stay in memory. Runs on the CPU unless JAX_PLATFORMS is set.
"""
import os, threading
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax, jax.random as jr
import numpy as np

from src.experiment import Run, load_run, make_algo
from src.plot import get_voronoi_finite_polygons_2d
from src.qd.evaluation import eval_developmental_distribution, eval_mutational_distribution

MAX_RUNS = 4
MAX_EVALS = 4096   # per distribution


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
                "train_steps": run.config["train_steps"]}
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
