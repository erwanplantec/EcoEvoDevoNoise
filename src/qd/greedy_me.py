import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree

from .mapelites import MapElitesRepertoire, ParentData

class GreedyMapElites(MapElitesRepertoire):

    def add(self, batch_of_genotypes: PyTree, batch_of_fitnesses: jax.Array, batch_of_descriptors: jax.Array, 
            batch_of_task_extra_scores: PyTree, batch_of_parents_infos: ParentData, key: jax.Array):
        
        N, K, B = batch_of_descriptors.shape
        batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            [batch_of_genotypes, batch_of_parents_infos]
        )
        batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
            lambda x: x.reshape(N*K, *x.shape[2:]),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
        )
        return super().add(batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores, batch_of_parents_infos, key)