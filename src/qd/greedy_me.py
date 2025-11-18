import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree

from .mapelites import MapElitesRepertoire, ParentData

class GreedyMapElitesRepertoire(MapElitesRepertoire):
    """Greedily consider all K repetitions as potential additons for each of the N genotypes.
    Simply reshape (N, K, ...) shaped arrays into (N*K, ...) and add it as in classical MapElites rpertoire
    """
    def add(self, batch_of_genotypes: PyTree, batch_of_fitnesses: jax.Array, batch_of_descriptors: jax.Array, 
            batch_of_task_extra_scores: PyTree, batch_of_parents_infos: ParentData, key: jax.Array):
        
        N, K, _ = batch_of_descriptors.shape
        batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            [batch_of_genotypes, batch_of_parents_infos]
        )
        batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
            lambda x: x.reshape(N*K, *x.shape[2:]),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
        )
        new_repertoire, update_infos = super().add(batch_of_genotypes=batch_of_genotypes, 
                                                   batch_of_fitnesses=batch_of_fitnesses, 
                                                   batch_of_descriptors=batch_of_descriptors, 
                                                   batch_of_task_extra_scores=batch_of_task_extra_scores, 
                                                   batch_of_parents_infos=batch_of_parents_infos, 
                                                   key=key)
        return new_repertoire, update_infos
        
