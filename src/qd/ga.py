from .mapelites import MapElitesRepertoire, ParentData

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree


class GeneticAlgorithmRepertoire(MapElitesRepertoire):
    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def select(self, key: jax.Array, num_samples: int, selector=None):
        return super().select(key, num_samples, selector)
    # ------------------------------------------------------------------
    def add(self, batch_of_genotypes: PyTree, batch_of_fitnesses: jax.Array, batch_of_descriptors: jax.Array, batch_of_task_extra_scores: PyTree, batch_of_parents_infos: ParentData, key: jax.Array): #type:ignore
        if batch_of_fitnesses.ndim==2:
            N, K, _ = batch_of_descriptors.shape
            batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
                lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
                [batch_of_genotypes, batch_of_parents_infos]
            )
            batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
                lambda x: x.reshape(N*K, *x.shape[2:]),
                [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
            )

        all_fitnesses, all_descriptors,  all_genotypes, all_parent_infos, all_task_extra_scores = jax.tree.map(
            lambda a, b: jnp.concat([a,b], axis=0),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_genotypes, batch_of_parents_infos, batch_of_task_extra_scores],
            [self.fitnesses, self.descriptors, self.genotypes, self.parents_infos, self.task_extra_scores]
        )

        ages = jnp.concatenate([jnp.zeros_like(batch_of_fitnesses), self.genotype_infos.age], axis=0)
        all_fitnesses = ...
        best_ids = jnp.argsort(all_fitnesses)

    # ------------------------------------------------------------------
    @classmethod
    def init(cls, batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, centroids, batch_of_task_extra_scores, key, **kwargs): #type:ignore
        pass
    # ------------------------------------------------------------------