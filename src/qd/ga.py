from .mapelites import MapElitesRepertoire, ParentData

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree


class GeneticAlgorithmRepertoire(MapElitesRepertoire):
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def select(self, key: jax.Array, num_samples: int, selector=None):
        return super().select(key, num_samples, selector)
    # ------------------------------------------------------------------
    def add(self, batch_of_genotypes: PyTree, batch_of_fitnesses: jax.Array, batch_of_descriptors: jax.Array, batch_of_task_extra_scores: PyTree, batch_of_parents_infos: ParentData, key: jax.Array):
        return super().add(batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores, batch_of_parents_infos, key)
    # ------------------------------------------------------------------
    @classmethod
    def init(cls, batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, centroids, batch_of_task_extra_scores, key, **kwargs):
        return super().init(batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, centroids, batch_of_task_extra_scores, key, **kwargs)