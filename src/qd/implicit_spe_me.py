from .mapelites import (MapElitesRepertoire, 
                        ParentData, 
                        get_cells_indices, 
                        GenotypeInfos, 
                        NicheInfos)
from ..utils import pytree_repeat

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree


class ImplicitSpecialisationMapElites(MapElitesRepertoire):
    # ---
    sigma_plus: float
    sigma_minus: float
    # ---
    def add(self, 
            batch_of_genotypes: PyTree, 
            batch_of_fitnesses: jax.Array, 
            batch_of_descriptors: jax.Array, 
            batch_of_task_extra_scores: PyTree, 
            batch_of_parents_infos: ParentData, 
            key: jax.Array):

        N, K, B = batch_of_descriptors.shape
        batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            [batch_of_genotypes, batch_of_parents_infos]
        )
        batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
            lambda x: x.reshape(N*K, *x.shape[2:]),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
        )

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)
        
        on_own_niche = batch_of_indices == batch_of_parents_infos.niche_ids
        key, key_plus, key_minus = jr.split(key, 3)
        batch_of_fitnesses = jnp.where(on_own_niche, 
                                       jr.lognormal(key_plus,  sigma=self.sigma_plus, shape=(N*K,)),
                                       jr.lognormal(key_minus, sigma=self.sigma_minus, shape=(N*K,)))
        new_me_repertoire, update_infos = super().add(batch_of_genotypes=batch_of_genotypes,
                                                      batch_of_fitnesses=batch_of_fitnesses,
                                                      batch_of_descriptors=batch_of_descriptors,
                                                      batch_of_task_extra_scores=batch_of_task_extra_scores,
                                                      batch_of_parents_infos=batch_of_parents_infos,
                                                      key=key)
        new_repertoire = self.replace(genotypes=new_me_repertoire.genotypes,
                                      fitnesses=new_me_repertoire.fitnesses,
                                      descriptors=new_me_repertoire.descriptors,
                                      task_extra_scores=new_me_repertoire.task_extra_scores,
                                      niche_infos=new_me_repertoire.niche_infos,
                                      parents_infos=new_me_repertoire.parents_infos,
                                      genotype_infos=new_me_repertoire.genotype_infos,
                                      step=new_me_repertoire.step)
        return new_repertoire, update_infos
    # ---
    @classmethod
    def init(cls, 
             batch_of_genotypes, 
             batch_of_fitnesses, 
             batch_of_descriptors, 
             centroids, 
             batch_of_task_extra_scores, 
             key,
             sigma_plus: float=1.0,
             sigma_minus: float=0.1):

        task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores
        N, *_, B = batch_of_descriptors.shape

        take_one = lambda tree: jax.tree.map(lambda x: x[0], tree)
        repertoire = cls.init_default(genotype=take_one(batch_of_genotypes),
                                      centroids=centroids, 
                                      task_extra_score=take_one(task_extra_scores))
        repertoire, _ = repertoire.add(batch_of_genotypes=batch_of_genotypes,
                                       batch_of_fitnesses=batch_of_fitnesses,
                                       batch_of_descriptors=batch_of_descriptors,
                                       batch_of_task_extra_scores=task_extra_scores,
                                       batch_of_parents_infos=pytree_repeat(ParentData.default(), N),
                                       key=key)
        return repertoire
    # ---
    @classmethod
    def init_default(cls, 
                     genotype, 
                     centroids, 
                     task_extra_score,
                     sigma_plus: float=1.0,
                     sigma_minus: float=0.1):
        num_centroids, B = centroids.shape

        # default fitness is -inf
        default_fitnesses = -jnp.inf * jnp.ones(shape=num_centroids)

        # default genotypes is all 0
        default_genotypes = jax.tree_util.tree_map(
            lambda x: jnp.zeros(shape=(num_centroids,) + x.shape, dtype=x.dtype),
            genotype,
        )

        # default descriptor is all zeros
        default_descriptors = jnp.zeros_like(centroids)

        default_niche_infos = NicheInfos(
            discovery_step=jnp.full(num_centroids, jnp.inf),
            discovery_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32),
            last_addition_step=jnp.full(num_centroids, jnp.inf),
            last_addition_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32)
        )

        default_task_extra_scores = jax.tree.map(
            lambda x: jnp.zeros((num_centroids, *x.shape)),
            task_extra_score
        )
    
        return cls(
            genotypes=default_genotypes,
            fitnesses=default_fitnesses,
            descriptors=default_descriptors,
            centroids=centroids,
            task_extra_scores=default_task_extra_scores,
            parents_infos=pytree_repeat(ParentData.default(), num_centroids),
            niche_infos=default_niche_infos,
            step=jnp.zeros((), dtype=jnp.uint32),
            niche_ids=jnp.arange(num_centroids, dtype=jnp.uint32),
            genotype_infos=GenotypeInfos(generation=jnp.full(num_centroids, 0, dtype=jnp.uint32)),
            sigma_plus=sigma_plus, 
            sigma_minus=sigma_minus
        )


