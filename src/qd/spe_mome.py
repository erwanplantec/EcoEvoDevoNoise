import jax
import jax.numpy as jnp
import jax.random as jr
from abc import ABC

from .mapelites import MapElitesRepertoire

def _check_if_dominated(criteria, others_criteria):
    return jnp.any(jnp.all(others_criteria>criteria[None], axis=-1))

def _update_front(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):

    front_length, nb_criterion = front_criteria.shape

    is_dominated = _check_if_dominated(new_criteria, front_criteria)

    def _if_dominated(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):
        return front_criteria, front_descriptors, front_genotypes

    def _if_not_dominated(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):
        criteria, descriptors, genotypes = jax.tree.map(lambda a, b: jnp.concatenate([a,b[None]], axis=0),
                                                        [front_criteria, front_descriptors, front_genotypes],
                                                        [new_criteria, new_descriptors, new_genotype])
        is_dominated = jax.vmap(_check_if_dominated, in_axes=(0,None))(criteria, criteria)
        is_on_front = ~is_dominated
        on_front, indices = jax.lax.approx_max_k(is_on_front, front_length)

        new_criteria = jnp.where(on_front[:,None], criteria[indices], -jnp.inf)
        new_descriptors = jnp.where(on_front[:,None], descriptors[indices], -jnp.inf)
        new_genotypes = jax.tree.map(
            lambda x: jnp.where(on_front[:,None], x[indices], jnp.nan), genotypes
        )
        return new_criteria, new_descriptors, new_genotypes

    criteria, descriptors, genotypes = jax.lax.cond(is_dominated,
                                                    _if_dominated,
                                                    _if_not_dominated)

    return criteria, descriptors, genotypes



    

class SpeMOME(MapElitesRepertoire):

    spe_scores: jax.Array

    def add(self, batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, batch_of_extra_scores):

        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        dists_bds = jnp.linalg.norm(batch_of_descriptors[:,None]-batch_of_descriptors[:,:,None], axis=-1) #N, K, B
        batch_of_spe_scores = jnp.exp(-dists_bds/0.1).sum(2) / K #N, K

        criteria = jnp.stack([batch_of_fitnesses,batch_of_spe_scores], axis=2).reshape(-1, 2) # N*K, 2

        current_criteria = jnp.stack([self.fitnesses, self.spe_scores])



    @classmethod
    def init(cls, 
             batch_of_genotypes, 
             batch_of_fitnesses, 
             batch_of_descriptors, 
             centroids, 
             pareto_length: int=8,
             batch_of_extra_scores=None):
        
        nb_centroids = centroids.shape[0]
        default_fitnesses = jnp.full(nb_centroids, -jnp.inf)
        default_genotypes = ...

    
