import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from typing import Optional
from jaxtyping import PyTree, Float
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, MapElitesRepertoire, get_cells_indices

from .mapelites import MapElitesRepertoire

def compute_specialisation(descriptors, decay_rate: float=0.1):
    K, B = descriptors.shape
    dists = jnp.linalg.norm(descriptors[:,None]-descriptors[None], axis=-1)
    effects = jnp.where(jnp.identity(K, dtype=jnp.bool), 0.0, jnp.exp(-dists/decay_rate))
    scores = (1/K) * jnp.sum(effects, axis=0)
    return scores

class SpecialisationRepertoire(MapElitesRepertoire):
    # ---
    spe_scores: jax.Array
    # ---
    def add(self, #type:ignore
            batch_of_genotypes: Float[PyTree, "N ..."], 
            batch_of_fitnesses: Float[jax.Array, "N K"], 
            batch_of_descriptors: Float[jax.Array, "N K B"],
            batch_of_extra_scores: PyTree,
            key=None):
        
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        batch_of_spe_scores = jax.vmap(compute_specialisation)(batch_of_descriptors)
        
        batch_of_fitnesses = batch_of_fitnesses.reshape(N * K)
        batch_of_descriptors = batch_of_descriptors.reshape(N * K, B)
        batch_of_spe_scores = batch_of_spe_scores.reshape(N*K)
        batch_of_genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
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

        # assign fake positions to non selected
        batch_of_indices = jnp.where(
            addition_condition, batch_of_indices, num_centroids
        )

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

        batch_of_extra_scores = {} if batch_of_extra_scores is None else batch_of_extra_scores
        batch_of_extra_scores = eqx.tree_at(
            lambda tree: [tree["task"], tree["parents"]],
            batch_of_extra_scores,
            [
                jax.tree.map(lambda x: jnp.reshape(x, (N*K, *x.shape[2:])), 
                             batch_of_extra_scores["task"]),
                jax.tree.map(lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]), 
                             batch_of_extra_scores["parents"])
            ]
        )
        new_extra_scores = jax.tree.map(    
            lambda a, b: a.at[batch_of_indices].set(b), 
            self.extra_scores, batch_of_extra_scores
        )

        new_repertoire = SpecialisationRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            spe_scores=new_spe_scores,
            extra_scores=new_extra_scores
        )

        nb_added_per_genotype = jnp.reshape(addition_condition, (N,K)).sum(-1)
        added_to_new_niches = addition_condition & jnp.isinf(self.fitnesses[batch_of_indices])
        nb_discovered_niches = jnp.reshape(added_to_new_niches, (N,K)).sum(-1)
        infos = {
            "nb_added": nb_added_per_genotype, #number of times each gemotype has been added
            "added": nb_added_per_genotype>0, #if genotypoe has been added at least once
            "added_full": jnp.reshape(addition_condition, (N,K)), # all K additions for N genotypes
            "has_discovered_new_niches": nb_discovered_niches>0, # if has been added to unoccupied niche
            "nb_dicovered_niches": nb_discovered_niches # number of new niches discovered
        }

        return new_repertoire, infos


    @classmethod
    def init_default(cls, genotype, centroids, extra_score=None):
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

        extra_scores = {} if extra_score is None else jax.tree.map(
           lambda x: jnp.zeros((num_centroids, *x.shape), dtype=x.dtype),
           extra_score
       )


        return cls(
            genotypes=default_genotypes,
            fitnesses=default_fitnesses,
            descriptors=default_descriptors,
            centroids=centroids,
            spe_scores=default_spe_scores,
            extra_scores=extra_scores
        )
    

class StochasticSpecialisationRepertoire(SpecialisationRepertoire):
    def add(self, batch_of_genotypes: Float[PyTree, "N ..."], batch_of_fitnesses: jax.Array, batch_of_descriptors: jax.Array, batch_of_extra_scores: PyTree, key: jax.Array):
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        batch_of_spe_scores = jax.vmap(compute_specialisation)(batch_of_descriptors)
        
        batch_of_fitnesses = batch_of_fitnesses.reshape(N * K)
        batch_of_descriptors = batch_of_descriptors.reshape(N * K, B)
        batch_of_spe_scores = batch_of_spe_scores.reshape(N*K)
        batch_of_genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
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

         # assign fake positions to non selected
        batch_of_indices = jnp.where(
            addition_condition, batch_of_indices, num_centroids
        )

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

        batch_of_extra_scores = {} if batch_of_extra_scores is None else batch_of_extra_scores
        batch_of_extra_scores = eqx.tree_at(
            lambda tree: [tree["task"], tree["parents"]],
            batch_of_extra_scores,
            [
                jax.tree.map(lambda x: jnp.reshape(x, (N*K, *x.shape[2:])), 
                             batch_of_extra_scores["task"]),
                jax.tree.map(lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]), 
                             batch_of_extra_scores["parents"])
            ]
        )
        new_extra_scores = jax.tree.map(    
            lambda a, b: a.at[batch_of_indices].set(b), 
            self.extra_scores, batch_of_extra_scores
        )

        new_repertoire = StochasticSpecialisationRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            spe_scores=new_spe_scores,
            extra_scores=new_extra_scores
        )

        nb_added_per_genotype = jnp.reshape(addition_condition, (N,K)).sum(-1)
        added_to_new_niches = addition_condition & jnp.isinf(self.fitnesses[batch_of_indices])
        nb_discovered_niches = jnp.reshape(added_to_new_niches, (N,K)).sum(-1)
        infos = {
            "nb_added": nb_added_per_genotype, #number of times each gemotype has been added
            "added": nb_added_per_genotype>0, #if genotypoe has been added at least once
            "added_full": jnp.reshape(addition_condition, (N,K)), # all K additions for N genotypes
            "has_discovered_new_niches": nb_discovered_niches>0, # if has been added to unoccupied niche
            "nb_dicovered_niches": nb_discovered_niches # number of new niches discovered
        }

        return new_repertoire, infos


