from typing import Callable
from .core import Task

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree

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
        return fitness, bd, {"phenotype": s}
    # ------------------------------------------------------------------