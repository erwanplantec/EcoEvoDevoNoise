from .mapelites import (MapElitesRepertoire, 
                        ParentData, 
                        get_cells_indices, 
                        GenotypeInfos, 
                        NicheInfos)
from .spe_mapelites import compute_specialisation
from ..utils import pytree_repeat

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree


class ImplicitSpecialisationMapElites(MapElitesRepertoire):
    # ---
    exponent: float
    # ---
    def add(self, 
            batch_of_genotypes: PyTree, 
            batch_of_fitnesses: jax.Array, 
            batch_of_descriptors: jax.Array, 
            batch_of_task_extra_scores: PyTree, 
            batch_of_parents_infos: ParentData, 
            key: jax.Array):

        N, K, B = batch_of_descriptors.shape
        
        specialisation_scores = jax.vmap(compute_specialisation)(batch_of_descriptors).reshape(N*K) #N*K
        
        batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            [batch_of_genotypes, batch_of_parents_infos]
        )
        batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
            lambda x: x.reshape(N*K, *x.shape[2:]),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
        )

        key, key_fit = jr.split(key)
        
        # if self.fitness=="lognormal":
        #     sigmas = jnp.pow(specialisation_scores, self.exponent)
        #     batch_of_fitnesses = jr.lognormal(key_fit, sigma=sigmas)
        # elif self.fitness=="normal":
        means = jnp.pow(specialisation_scores, self.exponent)
        batch_of_fitnesses = jr.normal(key_fit)*0.1 + means
        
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
    # @classmethod
    # def init(cls, 
    #          batch_of_genotypes, 
    #          batch_of_fitnesses, 
    #          batch_of_descriptors, 
    #          centroids, 
    #          batch_of_task_extra_scores, 
    #          key,
    #          exponent: float=1.0,
    #          **kwargs):

    #     task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores
    #     N, *_, B = batch_of_descriptors.shape

    #     take_one = lambda tree: jax.tree.map(lambda x: x[0], tree)
    #     repertoire = cls.init_default(genotype=take_one(batch_of_genotypes),
    #                                   centroids=centroids, 
    #                                   task_extra_score=take_one(task_extra_scores),
    #                                   exponent=exponent)
    #     repertoire, _ = repertoire.add(batch_of_genotypes=batch_of_genotypes,
    #                                    batch_of_fitnesses=batch_of_fitnesses,
    #                                    batch_of_descriptors=batch_of_descriptors,
    #                                    batch_of_task_extra_scores=task_extra_scores,
    #                                    batch_of_parents_infos=pytree_repeat(ParentData.default(), N),
    #                                    key=key)
    #     return repertoire
    # ---
    # @classmethod
    # def init_default(cls, 
    #                  genotype, 
    #                  centroids, 
    #                  task_extra_score,
    #                  max_age: int|float=100000, 
    #                  replace_probability=0.0,
    #                  extinction_probability=0.0,
    #                  exponent: float=1.0,
    #                  **kwargs):
    #     num_centroids, B = centroids.shape

    #     # default fitness is -inf
    #     default_fitnesses = -jnp.inf * jnp.ones(shape=num_centroids)

    #     # default genotypes is all 0
    #     default_genotypes = jax.tree_util.tree_map(
    #         lambda x: jnp.zeros(shape=(num_centroids,) + x.shape, dtype=x.dtype),
    #         genotype,
    #     )

    #     # default descriptor is all zeros
    #     default_descriptors = jnp.zeros_like(centroids)

    #     default_niche_infos = pytree_repeat(NicheInfos.default(), num_centroids
    #                                         )
    #     default_task_extra_scores = jax.tree.map(
    #         lambda x: jnp.zeros((num_centroids, *x.shape)),
    #         task_extra_score
    #     )

    #     default_parents_infos = pytree_repeat(ParentData.default(), num_centroids)

    #     default_genotype_infos = pytree_repeat(GenotypeInfos.default(), num_centroids)
    
    #     return cls(
    #         genotypes=default_genotypes,
    #         fitnesses=default_fitnesses,
    #         descriptors=default_descriptors,
    #         centroids=centroids,
    #         task_extra_scores=default_task_extra_scores,
    #         parents_infos=default_parents_infos,
    #         niche_infos=default_niche_infos,
    #         step=jnp.zeros((), dtype=jnp.uint32),
    #         niche_ids=jnp.arange(num_centroids, dtype=jnp.uint32),
    #         genotype_infos=default_genotype_infos,
    #         max_age=max_age,
    #         replace_probability=replace_probability,
    #         extinction_probability=extinction_probability,
    #         exponent=exponent,
    #     )


