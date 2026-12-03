from __future__ import generators
from qdax.core.containers.mapelites_repertoire import get_cells_indices

from .mapelites import GenotypeInfos, MapElitesRepertoire, ParentData, UpdateInfos

import jax, jax.numpy as jnp, jax.random as jr, jax.nn as jnn
from jaxtyping import PyTree


class FitnessMapElites(MapElitesRepertoire):
    """
    MapElites with fitness-proportional parent selection.

    Identical to MapElitesRepertoire in every respect except that `select`
    samples parents with probability proportional to exp(fitness) (softmax)
    rather than uniformly from occupied niches.  Unoccupied niches have
    fitness -inf and therefore receive probability zero automatically.
    """

    def select(self, key: jax.Array, num_samples: int, selector=None):
        p = jnn.softmax(self.fitnesses)   # -inf → 0; occupied niches weighted by fitness
        indices = jr.choice(key, self.centroids.shape[0], (num_samples,), p=p)
        return jax.tree.map(lambda x: x[indices] if x.shape else x, self)


class GeneticAlgorithmRepertoire(MapElitesRepertoire):
    """
    Population without niches: the best individuals among the offspring and the living population survive
    (truncation), whatever their descriptors. Population size = number of centroids. The rows are sorted by fitness
    and are not niches: `niche_ids`, `niche_infos` are meaningless; centroids only serve to measure the diversity.
    Parents are drawn uniformly. As in MapElitesRepertoire, `max_age` is the oldest age present (newborn = 1).
    """
    # ------------------------------------------------------------------
    def cell_ids(self)->jax.Array:
        return get_cells_indices(self.descriptors, self.centroids)
    def niche_fitnesses(self)->jax.Array:
        return jnp.full(self.centroids.shape[0], -jnp.inf).at[self.cell_ids()].max(self.fitnesses)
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
        else:
            N, K = len(batch_of_fitnesses), 1

        all_fitnesses, all_descriptors,  all_genotypes, all_parent_infos, all_task_extra_scores = jax.tree.map(
            lambda a, b: jnp.concat([a,b], axis=0),
            [batch_of_fitnesses, batch_of_descriptors, batch_of_genotypes, batch_of_parents_infos, batch_of_task_extra_scores],
            [self.fitnesses, self.descriptors, self.genotypes, self.parents_infos, self.task_extra_scores]
        )

        ages = jnp.concatenate([jnp.zeros(batch_of_fitnesses.shape, dtype=self.genotype_infos.age.dtype), self.genotype_infos.age], axis=0)
        all_fitnesses = jnp.where(ages+1>self.max_age, -jnp.inf, all_fitnesses); assert isinstance(all_fitnesses, jax.Array)

        best_ids = jnp.argsort(all_fitnesses, descending=True)[:len(self.fitnesses)]

        new_fitnesses, new_descriptors,  new_genotypes, new_parent_infos, new_task_extra_scores, new_ages = jax.tree.map(
            lambda x: x[best_ids],
            [all_fitnesses, all_descriptors,  all_genotypes, all_parent_infos, all_task_extra_scores, ages+1] 
        )

        all_generations = jnp.concatenate([batch_of_parents_infos.infos.generation+1, self.genotype_infos.generation])
        new_generations = all_generations[best_ids]

        new_genotype_infos = GenotypeInfos(age=new_ages, generation=new_generations)

        repertoire = GeneticAlgorithmRepertoire(fitnesses=new_fitnesses, 
                                                descriptors=new_descriptors,
                                                task_extra_scores=new_task_extra_scores,
                                                genotypes=new_genotypes,
                                                parents_infos=new_parent_infos,
                                                genotype_infos=new_genotype_infos,
                                                max_age=self.max_age,
                                                replace_probability=self.replace_probability,
                                                extinction_probability=self.extinction_probability,
                                                centroids=self.centroids,
                                                niche_ids=self.niche_ids,
                                                niche_infos=self.niche_infos,
                                                step=self.step+1)

        added = jnp.zeros(len(all_fitnesses), dtype=jnp.bool).at[best_ids].set(True) & ~jnp.isinf(all_fitnesses)
        update_infos = UpdateInfos(added=added[:N*K], discovered_new_niches=jnp.zeros(N*K,), added_where=jnp.zeros(N*K,))

        return repertoire, update_infos


    # ------------------------------------------------------------------