from typing import Callable
from .core import Task

import jax, jax.numpy as jnp, jax.random as jr
import equinox as eqx
from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree


# ---------------------------------------------------------------------------
# Dynamical GRN task
# ---------------------------------------------------------------------------

lb = -1e-4
ub = 1 + 1e-4

class GRNDynamicalTask(Task):
    """
    Runs a GRN policy for T steps, integrating ds into s.
    Fitness  = mean fraction of activated genes across all steps.
    Descriptor = mean expression of two dedicated BD gene groups, normalised to [0,1].
    Maze walls constrain moves in BD expression space (same collision rule as kheperax).
    """
    walls: PyTree          # kheperax Segment with batched p1/p2 arrays
    n_bd_genes: int
    T: int
    dt: float
    low_bound: float
    high_bound: float
    threshold: float
    count_mode: str
    wall_mode: str         # "block" | "fail"
    # ------------------------------------------------------------------
    def __init__(self, prms_to_policy: Callable, n_bd_genes: int, T: int,
                 threshold: float = 0.5, count_mode: str = "threshold",
                 maze: str = "empty", dt: float=0.03, low_bound: float=lb,
                 high_bound: float=ub, wall_mode: str = "block"):
        super().__init__(prms_to_policy)
        self.n_bd_genes = n_bd_genes
        self.T = T
        self.dt = dt
        self.low_bound = low_bound
        self.high_bound = high_bound
        self.threshold = threshold
        self.count_mode = count_mode
        self.wall_mode = wall_mode
        from kheperax.tasks.main import KheperaxConfig
        cfg = KheperaxConfig.get_default_for_map(maze)
        self.walls = cfg.maze.walls
    # ------------------------------------------------------------------
    def _apply_walls(self, s_old: jax.Array, s_new: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Check wall crossing; revert BD genes and return (s_constrained, crossed)."""
        from kheperax.simu.geoms import Segment, Pos
        n = self.n_bd_genes
        p_old = Pos(x=s_old[:n].mean(), y=s_old[n:2*n].mean())  #type:ignore
        p_new = Pos(x=s_new[:n].mean(), y=s_new[n:2*n].mean())  #type:ignore
        move_seg = Segment(p1=p_old, p2=p_new)
        crossed = jnp.any(jax.vmap(move_seg.check_intersection_with)(self.walls))
        s_reverted = s_new.at[:2*n].set(s_old[:2*n])
        return jax.lax.select(crossed, s_reverted, s_new), crossed
    # ------------------------------------------------------------------
    def eval(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree) -> tuple[jax.Array, jax.Array, PyTree | None]:
        grn = self.prms_to_policy(policy_prms)
        key_init, key_scan = jr.split(key)
        s0 = grn.init(key_init, outer_infos)

        if self.wall_mode == "block":
            def _step(s, k):
                ds = grn(None, s, k)
                s_new = jnp.clip(s + self.dt * ds, self.low_bound, self.high_bound)
                s_new, _ = self._apply_walls(s, s_new)
                return s_new, s_new

            s_final, trace = jax.lax.scan(_step, s0, jr.split(key_scan, self.T))
            ever_failed = jnp.zeros((), dtype=jnp.bool)

        else:  # "fail"
            def _step_fail(carry, k):  # type: ignore[misc]
                s, ever_crossed = carry
                ds = grn(None, s, k)
                s_new = jnp.clip(s + self.dt * ds, self.low_bound, self.high_bound)
                s_new, crossed = self._apply_walls(s, s_new)
                return (s_new, ever_crossed | crossed), s_new

            (s_final, ever_failed), trace = jax.lax.scan(
                _step_fail, (s0, jnp.zeros((), dtype=jnp.bool)), jr.split(key_scan, self.T)
            )

        # trace: (T, M)
        fitness = jnp.exp(-trace.mean())

        n = self.n_bd_genes
        bd0 = s_final[:n].mean()
        bd1 = s_final[n:2*n].mean()
        bd = jnp.asarray([bd0, bd1])

        # in fail mode, zero out fitness and BD if any wall was touched
        fitness = jax.lax.select(ever_failed, jnp.zeros(()), fitness)
        bd = jax.lax.select(ever_failed, jnp.zeros((2,)), bd)

        return fitness, bd, {"phenotype": s_final}
    # ------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Original static GRN task (kept for backward compatibility)
# ---------------------------------------------------------------------------

class GRNTask(Task):
    # ------------------------------------------------------------------
    def __init__(self, prms_to_policy: Callable, fitness_genes: int, behavioural_genes: jax.Array, extra_genes: int, count_mode: str="threshold"):
        super().__init__(prms_to_policy)
        _, self.genes_shaper = ravel_pytree(
            jax.tree.map(lambda n: jnp.zeros(n), [fitness_genes, behavioural_genes, behavioural_genes, extra_genes])
        )
        self.count_mode = count_mode
    # ------------------------------------------------------------------
    def eval(self, policy_prms: PyTree, key: jax.Array, outer_infos: PyTree) -> tuple[jax.Array, jax.Array, PyTree | None]:
        grn = self.prms_to_policy(policy_prms)
        s = grn.init(key, outer_infos)
        fitness_genes, b0_genes, b1_genes, _ = self.genes_shaper(s)
        if self.count_mode=="threshold":
            fitness = jnp.sum(fitness_genes>0.) / len(fitness_genes)
            bd = jnp.asarray([jnp.sum(b0_genes>0.)/len(b0_genes), jnp.sum(b1_genes>0.)/len(b1_genes)])
        elif self.count_mode=="sum":
            fitness = jnp.sum(fitness_genes) / len(fitness_genes)
            bd = jnp.asarray([jnp.sum(b0_genes)/len(b0_genes), jnp.sum(b1_genes)/len(b1_genes)])
        else:
            raise ValueError
        return fitness, bd, {"phenotype": s}
    # ------------------------------------------------------------------
