import jax
import jax.numpy as jnp
import jax.random as jr

from typing import Optional
from jaxtyping import PyTree, Float
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, MapElitesRepertoire, get_cells_indices

from .mapelites import MapElitesRepertoire

class SpecializationRepertoire(MapElitesRepertoire):
    # ---
    spe_scores: jax.Array
    # ---
    def add(self, #type:ignore
            batch_of_genotypes: Float[PyTree, "N ..."], 
            batch_of_fitnesses: Float[jax.Array, "N K"], 
            batch_of_descriptors: Float[jax.Array, "N K B"],
            batch_of_extra_scores: PyTree):
        
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        dists_bds = jnp.linalg.norm(batch_of_descriptors[:,None]-batch_of_descriptors[:,:,None], axis=-1) #N, K, B
        batch_of_spe_scores = jnp.exp(-dists_bds/0.1).sum(2) / K #N, K
        
        #fitness_weights = batch_of_spe_scores / jnp.sum(batch_of_spe_scores, axis=-1, keepdims=True)
        #batch_of_fitnesses = jnp.sum(batch_of_fitnesses * fitness_weights, axis=1, keepdims=True).repeat(K, 1).reshape(N*K)
        #batch_of_fitnesses = batch_of_fitnesses.mean(1, keepdims=True).repeat(K, axis=1).reshape(N*K) #N*K
        batch_of_fitnesses = batch_of_fitnesses.reshape(N * K)
        batch_of_descriptors = batch_of_descriptors.reshape(N * K, B)
        batch_of_spe_scores = batch_of_spe_scores.reshape(N*K)
        batch_of_genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
        )

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        # get fitness segment max
        select_var = batch_of_fitnesses
        max_vals = jax.ops.segment_max(
            select_var,
            batch_of_indices.astype(jnp.int32),
            num_segments=num_centroids,
        )
        cond_values = jnp.take_along_axis(max_vals, batch_of_indices, 0)
        # put dominated to -jnp.inf
        batch_of_fitnesses = jnp.where(
            select_var == cond_values, batch_of_fitnesses, -jnp.inf
        )
        batch_of_spe_scores = jnp.where(
            select_var==cond_values, batch_of_spe_scores, 0.0
        )

        # get addition condition
        repertoire_fitnesses = self.fitnesses
        current_fitnesses = jnp.take_along_axis(
            repertoire_fitnesses, batch_of_indices, 0
        )
        repertoire_spe_scores = self.spe_scores
        current_spe_scores = jnp.take_along_axis(
            repertoire_spe_scores, batch_of_indices, 0
        )

        #addition_condition = batch_of_fitnesses >= current_fitnesses

        #addition_condition = (batch_of_fitnesses > current_fitnesses) | ((batch_of_fitnesses >= current_fitnesses)&(batch_of_spe_scores >= current_spe_scores))

        addition_condition = (
            ((batch_of_fitnesses>current_fitnesses)&(batch_of_spe_scores>=current_spe_scores))
            |
            ((batch_of_spe_scores>current_spe_scores)&(batch_of_fitnesses>=current_fitnesses))
        )

        # batch_corrected_fitnesses = batch_of_fitnesses*batch_of_spe_scores
        # current_corrected_fitnesses = current_fitnesses*current_spe_scores
        # addition_condition =  batch_corrected_fitnesses >= jnp.where(~jnp.isinf(current_corrected_fitnesses), current_corrected_fitnesses, -jnp.inf) 

        #addition_condition = batch_of_spe_scores >= current_spe_scores

        #addition_condition = (batch_of_spe_scores > current_spe_scores) | ((batch_of_fitnesses > current_fitnesses)&(batch_of_spe_scores >= current_spe_scores))

        # assign fake position when relevant : num_centroids is out of bound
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
        new_extra_scores = jax.tree.map(    
            lambda a, b: a.at[batch_of_indices].set(b), 
            self.extra_scores, batch_of_extra_scores
        )

        new_repertoire = SpecializationRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            spe_scores=new_spe_scores,
            extra_scores=new_extra_scores
        )

        infos = {
            "added": jnp.reshape(addition_condition, (N,K)).any(-1),
            "added_full": jnp.reshape(addition_condition, (N,K))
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
