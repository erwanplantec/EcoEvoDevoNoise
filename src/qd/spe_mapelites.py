import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from typing import Optional
from jaxtyping import PyTree, Float
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, MapElitesRepertoire, get_cells_indices
from flax.struct import PyTreeNode

from .mapelites import MapElitesRepertoire, NicheInfos, ParentData

def compute_specialisation(descriptors, decay_rate: float=0.1):
    K, B = descriptors.shape
    dists = jnp.linalg.norm(descriptors[:,None]-descriptors[None], axis=-1)
    effects = jnp.where(jnp.identity(K, dtype=jnp.bool), 0.0, jnp.exp(-dists/decay_rate))
    scores = (1/K) * jnp.sum(effects, axis=0)
    return scores

class GenotypeInfos(PyTreeNode):
    min_spe: jax.Array
    max_spe: jax.Array
    avg_spe: jax.Array

specialisation_thresholds = jnp.linspace(0.0, 1.0, 10)

class SpecialisationRepertoire(MapElitesRepertoire):
    # ---
    spe_scores: jax.Array
    genotype_infos: GenotypeInfos
    # ---
    def add(self, #type:ignore
            batch_of_genotypes: Float[PyTree, "N ..."], 
            batch_of_fitnesses: Float[jax.Array, "N K"], 
            batch_of_descriptors: Float[jax.Array, "N K B"],
            batch_of_task_extra_scores: PyTree|None,
            batch_of_parents_infos: ParentData,
            key=None):
        
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        batch_of_spe_scores_NK = jax.vmap(compute_specialisation)(batch_of_descriptors)
        
        batch_of_fitnesses = batch_of_fitnesses.reshape(N * K)
        batch_of_descriptors = batch_of_descriptors.reshape(N * K, B)
        batch_of_spe_scores = batch_of_spe_scores_NK.reshape(N*K)
        batch_of_genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
        )
        batch_of_task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores
        batch_of_task_extra_scores = jax.tree.map(lambda x: x.reshape(N*K, *x.shape[2:]), batch_of_task_extra_scores)
        batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_parents_infos
        )

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        # get addition condition
        current_fitnesses = jnp.take_along_axis(
            self.fitnesses, batch_of_indices, 0
        )
        current_spe_scores = jnp.take_along_axis(
            self.spe_scores, batch_of_indices, 0
        )

        addition_condition = (batch_of_fitnesses >= current_fitnesses) & (batch_of_spe_scores >= current_spe_scores)

        # assign fake position when relevant : num_centroids is out of bound
        batch_of_fitnesses = jnp.where(addition_condition, batch_of_fitnesses, -jnp.inf)

        def _keep_best_of_var(select_var):
            # keep best fitnesses
            max_vals = jax.ops.segment_max(
                select_var,
                batch_of_indices.astype(jnp.int32),
                num_segments=num_centroids,
            )
            cond_values = jnp.take_along_axis(max_vals, batch_of_indices, 0)
            is_selected = select_var == cond_values
            return is_selected
        
        nb_candidates = jax.ops.segment_sum(addition_condition.astype(int), batch_of_indices.astype(int), num_centroids)

        is_selected = jax.lax.cond(jnp.any(nb_candidates>1),
                                   _keep_best_of_var,
                                   lambda *_: jnp.ones(N*K, dtype=bool),
                                   batch_of_fitnesses)
        # update addition mask and scores
        addition_condition = addition_condition & is_selected
        batch_of_fitnesses = jnp.where(
            addition_condition, batch_of_fitnesses, -jnp.inf
        )
        batch_of_spe_scores = jnp.where(
            addition_condition, batch_of_spe_scores, 0.0
        )

        nb_candidates = jax.ops.segment_sum(addition_condition.astype(int), batch_of_indices.astype(int), num_centroids)

        is_selected = jax.lax.cond(jnp.any(nb_candidates>1),
                                   _keep_best_of_var,
                                   lambda *_: jnp.ones(N*K, dtype=bool),
                                   batch_of_spe_scores)
        # update addition mask and scores
        addition_condition = addition_condition & is_selected

        new_repertoire = self._update(addition_condition=addition_condition, 
                                      batch_of_indices=batch_of_indices,
                                      batch_of_fitnesses=batch_of_fitnesses,
                                      batch_of_descriptors=batch_of_descriptors,
                                      batch_of_genotypes=batch_of_genotypes,
                                      batch_of_parents_infos=batch_of_parents_infos,
                                      batch_of_spe_scores_NK=batch_of_spe_scores_NK,
                                      batch_of_task_extra_scores=batch_of_task_extra_scores)

        added = addition_condition.reshape(N,K)
        infos = {
            "added": jnp.any(added, axis=-1),
            "nb_added": jnp.sum(added, axis=-1),
            "added_full": added
        }
        return new_repertoire, infos
    
    def _update(self, 
                addition_condition, 
                batch_of_indices,
                batch_of_fitnesses,
                batch_of_genotypes,
                batch_of_spe_scores_NK, 
                batch_of_descriptors,
                batch_of_task_extra_scores,
                batch_of_parents_infos):
        
        num_centroids = self.centroids.shape[0]
        # assign fake positions to non selected
        batch_of_indices = jnp.where(
            addition_condition, batch_of_indices, num_centroids
        )
        batch_of_spe_scores = batch_of_spe_scores_NK.reshape(-1)

        # create new repertoire
        new_repertoire_genotypes = jax.tree.map(
            lambda repertoire_genotypes, new_genotypes: repertoire_genotypes.at[
                batch_of_indices
            ].set(new_genotypes),
            self.genotypes,
            batch_of_genotypes,
        )

        # compute new fitness and descriptors
        new_fitnesses = self.fitnesses.at[batch_of_indices].set(
            batch_of_fitnesses
        )
        new_descriptors = self.descriptors.at[batch_of_indices].set(
            batch_of_descriptors
        )

        new_spe_scores = self.spe_scores.at[batch_of_indices].set(
            batch_of_spe_scores
        )

        new_task_extra_scores = jax.tree.map(
            lambda a, b: a.at[batch_of_indices].set(b), self.task_extra_scores, batch_of_task_extra_scores
        )

        discovered_niches = jnp.isinf(self.fitnesses) & ~jnp.isinf(new_fitnesses)
        updated_from = jnp.zeros_like(self.niche_ids).at[batch_of_indices].set(batch_of_parents_infos.niche_ids)
        is_updated = jnp.zeros(num_centroids, dtype=jnp.bool).at[batch_of_indices].set(True)

        new_niche_infos = NicheInfos(
            discovery_step=jnp.where(discovered_niches, self.step, self.niche_infos.discovery_step), #type:ignore
            discovery_from=jnp.where(discovered_niches, updated_from, self.niche_infos.discovery_from),
            last_addition_step=jnp.where(is_updated, self.step, self.niche_infos.last_addition_step), #type:ignore
            last_addition_from=jnp.where(is_updated, updated_from, self.niche_infos.last_addition_from)
        )

        N, K = batch_of_spe_scores_NK.shape
        min_spe_scores = batch_of_spe_scores_NK.min(-1, keepdims=True).repeat(K, axis=-1).reshape(N*K)
        avg_spe_scores = batch_of_spe_scores_NK.mean(-1, keepdims=True).repeat(K, axis=-1).reshape(N*K)
        max_spe_scores = batch_of_spe_scores_NK.max(-1, keepdims=True).repeat(K, axis=-1).reshape(N*K)

        new_genotype_infos = GenotypeInfos(min_spe=self.genotype_infos.min_spe.at[batch_of_indices].set(min_spe_scores),
                                           avg_spe=self.genotype_infos.avg_spe.at[batch_of_indices].set(avg_spe_scores),
                                           max_spe=self.genotype_infos.max_spe.at[batch_of_indices].set(max_spe_scores))

        new_parents_infos = jax.tree.map(
            lambda a, b: a.at[batch_of_indices].set(b), self.parents_infos, batch_of_parents_infos
        )

        new_repertoire = SpecialisationRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            spe_scores=new_spe_scores,
            task_extra_scores=new_task_extra_scores,
            niche_infos=new_niche_infos,
            genotype_infos=new_genotype_infos,
            step=self.step+1,
            niche_ids=self.niche_ids,
            parents_infos=new_parents_infos
        )

        return new_repertoire
        


    @classmethod
    def init_default(cls, genotype, centroids, task_extra_score=None):
        num_centroids = centroids.shape[0]

        # default fitness is -inf
        default_fitnesses = -jnp.inf * jnp.ones(shape=num_centroids)

        # default genotypes is all 0
        default_genotypes = jax.tree_util.tree_map(
            lambda x: jnp.zeros(shape=(num_centroids,) + x.shape, dtype=x.dtype),
            genotype,
        )

        # default descriptor is all zeros
        default_descriptors = jnp.zeros_like(centroids)

        default_spe_scores = jnp.full_like(default_fitnesses, -jnp.inf)

        default_niche_infos = NicheInfos(
            discovery_step=jnp.full(num_centroids, jnp.inf),
            discovery_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32),
            last_addition_step=jnp.full(num_centroids, jnp.inf),
            last_addition_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32)
        )

        default_genotype_infos = GenotypeInfos(min_spe=jnp.full(num_centroids, -jnp.inf),
                                               avg_spe=jnp.full(num_centroids, -jnp.inf),
                                               max_spe=jnp.full(num_centroids, -jnp.inf))

        default_task_extra_scores = jax.tree.map(
            lambda x: jnp.zeros((num_centroids, *x.shape)),
            task_extra_score
        )

        default_parent_infos = cls.default_parents_infos(num_centroids)

        return cls(
            genotypes=default_genotypes,
            fitnesses=default_fitnesses,
            spe_scores=default_spe_scores,
            descriptors=default_descriptors,
            centroids=centroids,
            task_extra_scores=default_task_extra_scores,
            parents_infos=default_parent_infos,
            niche_infos=default_niche_infos,
            step=jnp.zeros((), dtype=jnp.uint32),
            niche_ids=jnp.arange(num_centroids, dtype=jnp.uint32),
            genotype_infos=default_genotype_infos
        )
    
    @classmethod
    def default_parents_infos(cls, N, B=2):
        default_genotype_infos = GenotypeInfos(min_spe=jnp.full(N, -jnp.inf),
                                               avg_spe=jnp.full(N, -jnp.inf),
                                               max_spe=jnp.full(N, -jnp.inf))
         
        return ParentData(
            niche_ids=jnp.full(N, N, dtype=jnp.uint32),
            descriptors=jnp.full((N,B), -jnp.inf),
            fitnesses=jnp.full(N, -jnp.inf),
            spe_scores=jnp.full(N, jnp.nan),
            infos=default_genotype_infos
        )
    

class StochasticSpecialisationRepertoire(SpecialisationRepertoire):
    def add(self, #type:ignore
            batch_of_genotypes: Float[PyTree, "N ..."], 
            batch_of_fitnesses: Float[jax.Array, "N K"], 
            batch_of_descriptors: Float[jax.Array, "N K B"],
            batch_of_task_extra_scores: PyTree|None,
            batch_of_parents_infos: ParentData,
            key: jax.Array):
        
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        batch_of_spe_scores_NK = jax.vmap(compute_specialisation)(batch_of_descriptors)
        
        batch_of_fitnesses = batch_of_fitnesses.reshape(N * K)
        batch_of_descriptors = batch_of_descriptors.reshape(N * K, B)
        batch_of_spe_scores = batch_of_spe_scores_NK.reshape(N*K)
        batch_of_genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
        )
        batch_of_task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores
        batch_of_task_extra_scores = jax.tree.map(lambda x: x.reshape(N*K, *x.shape[2:]), batch_of_task_extra_scores)
        batch_of_parents_infos = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_parents_infos
        )
        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        k1, k2 = jr.split(key)
        current_spe_scores = self.spe_scores
        current_fitnesses = jnp.where(jr.bernoulli(k1, p=current_spe_scores), self.fitnesses, -jnp.inf)
        current_fitnesses = current_fitnesses[batch_of_indices]

        addition_condition = (
            jnp.where(jr.bernoulli(k2, p=batch_of_spe_scores), batch_of_fitnesses, -jnp.inf) > current_fitnesses
        )

        def _keep_best_of_var(select_var):
            # keep best fitnesses
            max_vals = jax.ops.segment_max(
                select_var,
                batch_of_indices.astype(jnp.int32),
                num_segments=num_centroids,
            )
            cond_values = jnp.take_along_axis(max_vals, batch_of_indices, 0)
            is_selected = select_var == cond_values
            return is_selected
        
        batch_of_fitnesses = jnp.where(addition_condition, batch_of_fitnesses, -jnp.inf)
        nb_candidates = jax.ops.segment_sum(addition_condition.astype(int), batch_of_indices.astype(int), num_centroids)
        is_selected = jax.lax.cond(jnp.any(nb_candidates>1),
                                   _keep_best_of_var,
                                   lambda *_: jnp.ones(N*K, dtype=bool),
                                   batch_of_fitnesses)
        addition_condition = addition_condition&is_selected

        batch_of_spe_scores = jnp.where(addition_condition, batch_of_spe_scores, 0.0)
        nb_candidates = jax.ops.segment_sum(addition_condition.astype(int), batch_of_indices.astype(int), num_centroids)
        is_selected = jax.lax.cond(jnp.any(nb_candidates>1),
                                   _keep_best_of_var,
                                   lambda *_: jnp.ones(N*K, dtype=bool),
                                   batch_of_spe_scores)
        addition_condition = addition_condition&is_selected

        new_repertoire = self._update(addition_condition=addition_condition, 
                                      batch_of_indices=batch_of_indices,
                                      batch_of_fitnesses=batch_of_fitnesses,
                                      batch_of_descriptors=batch_of_descriptors,
                                      batch_of_genotypes=batch_of_genotypes,
                                      batch_of_parents_infos=batch_of_parents_infos,
                                      batch_of_spe_scores_NK=batch_of_spe_scores_NK,
                                      batch_of_task_extra_scores=batch_of_task_extra_scores)

        added = addition_condition.reshape(N,K)
        infos = {
            "added": jnp.any(added, axis=-1),
            "nb_added": jnp.sum(added, axis=-1),
            "added_full": added
        }
        return new_repertoire, infos


