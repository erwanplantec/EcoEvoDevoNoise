"""Build an experiment from its config, and read runs back.

One experiment = one config file. configs/<xx>/<cfg>.yml writes to data/<xx>/<cfg>/ and is
documented in notes/experiments/<xx>/<cfg>.md.
"""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax.flatten_util import ravel_pytree

from .config import check_config, load_config, section
from .intervention import INTERVENTIONS, Intervention
from .log import load_tree, read_metrics, read_records, saved_gens, unwrap_keys
from .policy import POLICIES
from .qd import (CROSSOVERS, METRICS, MUTATIONS, PAIRINGS, REPERTOIRES, compute_cvt_centroids,
                 make_evaluation_fn)
from .qd.record import genealogy_record, population_record
from .qd.train import TrainState, make_train_fn
from .tasks import TASKS, Task


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------

def get_kwargs(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "which"}


def _lookup(registry: dict, cfg: dict, name: str):
    which = cfg[name]["which"]
    if which not in registry:
        raise ValueError(f"Unknown {name} '{which}', available: {sorted(registry)}.")
    return registry[which]


def make_algo(cfg: dict):
    repertoire_cls = _lookup(REPERTOIRES, cfg, "repertoire")
    mutation_fn = _lookup(MUTATIONS, cfg, "mutation")(**get_kwargs(cfg["mutation"]))
    centroids = compute_cvt_centroids(2, 10_000, cfg.get("nb_centroids", 1024), 0.0, 1.0, key=jr.key(0))
    return repertoire_cls, mutation_fn, centroids


def make_policy(cfg: dict, has_evolvable_mutation_rate: bool = False):
    _policy_cls = _lookup(POLICIES, cfg, "policy")
    if has_evolvable_mutation_rate:
        class policy_cls(_policy_cls):
            sigma_mut: jax.Array
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.sigma_mut = jnp.asarray(cfg["mutation"]["sigma_mut"])
    else:
        policy_cls = _policy_cls
    policy = policy_cls(**get_kwargs(cfg["policy"]), key=jr.key(0))
    policy_fctry = lambda key: eqx.filter(policy_cls(**get_kwargs(cfg["policy"]), key=key), eqx.is_array)

    prms, _ = ravel_pytree(eqx.filter(policy, eqx.is_array))
    print(f"Number of policy parameters: {len(prms)}")
    return policy, policy_fctry


def make_task(cfg: dict, policy) -> Task:
    _, sttcs = eqx.partition(policy, eqx.is_array)
    prms_to_policy = lambda prms: eqx.combine(prms, sttcs)
    return _lookup(TASKS, cfg, "task")(prms_to_policy, **get_kwargs(cfg["task"]))


def _make_optional(registry: dict, cfg: dict, name: str):
    return _lookup(registry, cfg, name)(**get_kwargs(cfg[name])) if cfg.get(name) else None


def make_crossover_fn(cfg: dict):
    return _make_optional(CROSSOVERS, cfg, "crossover")


def make_pairing_fn(cfg: dict):
    return _make_optional(PAIRINGS, cfg, "pairing")


def make_intervention_fn(cfg: dict, task: Task) -> Intervention | None:
    """`center: "start"` stands for the start position of the robot, in descriptor space (kpx only)."""
    intervention = cfg.get("intervention")
    if intervention and intervention.get("center") == "start":
        if not hasattr(task, "start_descriptor"):
            raise ValueError(f"intervention.center: 'start' is not available for task '{cfg['task']['which']}'.")
        cfg = {**cfg, "intervention": {**intervention, "center": task.start_descriptor}}
    return _make_optional(INTERVENTIONS, cfg, "intervention")


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

@dataclass
class Experiment:
    config: dict[str, Any]
    init_fn: Callable[[jax.Array], TrainState]
    train_chunk: Callable          # (state, n) -> (state, metrics, eval_metrics, recorded), see make_train_fn
    records: dict[str, tuple[int, Callable]]   # name -> (every, fn(state)): population, genealogy
    policy: Any
    task: Task
    # ---
    @cached_property
    def state_like(self) -> TrainState:
        """Structure, shapes and dtypes of a TrainState (nothing is computed)."""
        return jax.eval_shape(self.init_fn, jr.key(0))
    # ---
    @cached_property
    def sample_fn(self) -> Callable[[TrainState], TrainState]:
        """state -> state with a repertoire of `samples.size` individuals drawn (with replacement)
        by `repertoire.select`. Does not affect the evolution."""
        cfg = section(self.config, "samples")
        if cfg is None:
            raise ValueError("This experiment has no `samples` section.")
        size = cfg["size"]
        return jax.jit(lambda state: state.replace(
            repertoire=state.repertoire.select(jr.fold_in(state.key, 1), size)))
    # ---
    @cached_property
    def sample_like(self) -> TrainState:
        return jax.eval_shape(self.sample_fn, self.state_like)


def build(config: dict[str, Any]) -> Experiment:
    """Build everything from a resolved config (no `sweep_on`)."""
    check_config(config)
    repertoire_cls, mutation_fn, centroids = make_algo(config)
    policy, policy_fctry = make_policy(config, config["mutation"]["which"] == "evolvable")
    task = make_task(config, policy)
    intervention_fn = make_intervention_fn(config, task)

    evaluation = section(config, "evaluation")
    evaluation_fn = None
    if evaluation is not None:
        K = config["K"] if evaluation["K"] is None else evaluation["K"]
        evaluation_fn = make_evaluation_fn({**config, "evaluation": {**evaluation, "K": K}},
                                           task, mutation_fn, intervention_fn)

    records = {}
    population = section(config, "population")
    if population is not None:
        records["population"] = (population["every"],
                                 lambda state: population_record(state, population["projection_dim"]))
    if config.get("genealogy"):
        records["genealogy"] = (1, genealogy_record)

    init_fn, train_chunk = make_train_fn(
        repertoire_cls, mutation_fn, task, policy_fctry,
        N=config["N"], K=config["K"], centroids=centroids,
        nb_init_genotypes=config.get("nb_init_genotypes", config["N"]),
        crossover_fn=make_crossover_fn(config),
        pairing_fn=make_pairing_fn(config),
        metrics_fn=_lookup(METRICS, config, "repertoire"),
        intervention_fn=intervention_fn,
        metrics_every=section(config, "logging")["every"],
        evaluation_fn=evaluation_fn,
        evaluation_every=evaluation["every"] if evaluation else 1,
        records=records,
        repertoire_kwargs=get_kwargs(config["repertoire"]))
    return Experiment(config, init_fn, train_chunk, records, policy, task)


# ---------------------------------------------------------------------------
# Reading runs back
# ---------------------------------------------------------------------------

@dataclass
class Run:
    """A run folder (.../seed_<N>). States are returned with numpy leaves (raw PRNG key data)."""
    dir: Path
    config: dict[str, Any]
    # ---
    @cached_property
    def experiment(self) -> Experiment:
        return build(self.config)
    # ---
    @property
    def metrics(self):
        """metrics.jsonl as a DataFrame (evaluation columns are NaN between evaluations)."""
        import pandas as pd
        return pd.DataFrame(read_metrics(self.dir))
    # ---
    @cached_property
    def population(self) -> dict[str, np.ndarray]:
        """Compressed whole population (src/qd/record.py), arrays (T, niches, ...) + `gens` (T,)."""
        return read_records(self.dir / "population")
    # ---
    @cached_property
    def genealogy(self) -> dict[str, np.ndarray]:
        """`occupied`, `parent` (generations, niches), row g = generation g (src/qd/record.py)."""
        return read_records(self.dir / "genealogy")
    # ---
    @property
    def checkpoints(self) -> list[int]:
        return saved_gens(self.dir / "ckpts")
    # ---
    @property
    def samples(self) -> list[int]:
        return saved_gens(self.dir / "samples")
    # ---
    def load_checkpoint(self, gen: int | None = None) -> TrainState:
        """Full state after `gen` generations (default: the last checkpoint)."""
        gen = self.checkpoints[-1] if gen is None else gen
        return _to_numpy(load_tree(self.dir / "ckpts" / f"gen-{gen}.eqx", self.experiment.state_like))
    # ---
    def load_sample(self, gen: int) -> TrainState:
        return _to_numpy(load_tree(self.dir / "samples" / f"gen-{gen}.eqx", self.experiment.sample_like))


def _to_numpy(tree):
    return jax.tree.map(np.asarray, unwrap_keys(tree))


def load_run(run_dir: str | Path) -> Run:
    run_dir = Path(run_dir)
    return Run(run_dir, load_config(run_dir / "config.yaml"))


def find_runs(folder: str | Path) -> list[Path]:
    """All run folders under an experiment, a combo, or a run folder, sorted by (combo, seed)."""
    folder = Path(folder)
    if (folder / "config.yaml").exists():
        return [folder]
    runs = [p.parent for p in folder.glob("**/seed_*/config.yaml")]
    return sorted(runs, key=lambda p: (str(p.parent), int(p.name.removeprefix("seed_"))))
