import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree

from qdax.core.containers.repertoire import Repertoire
from qdax.core.containers.mapelites_repertoire import get_cells_indices


class MapElitesRepertoire(Repertoire):
    # ---
    genotypes: PyTree
    fitnesses: jax.Array
    descriptors: jax.Array
    centroids: jax.Array
    extra_scores: PyTree|None
    # ---
    def select(self, key: jax.Array, num_samples: int, selector=None):
        num_centroids = self.centroids.shape[0]
        occupied = ~jnp.isinf(self.fitnesses)
        p = occupied / occupied.sum()
        indices = jr.choice(key, num_centroids, (num_samples,), p=p)
        return jax.tree.map(lambda x: x[indices], self)
    # ---
    def add(self, #type:ignore
            batch_of_genotypes,
            batch_of_fitnesses,
            batch_of_descriptors,
            batch_of_extra_scores):

        if batch_of_extra_scores is None:
            batch_of_extra_scores = {}

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)
        batch_of_indices = jnp.expand_dims(batch_of_indices, axis=-1)

        num_centroids = self.centroids.shape[0]
        batch_of_fitnesses = jnp.reshape(
            batch_of_fitnesses, (batch_of_descriptors.shape[0], 1)
        )

        # get fitness segment max
        best_fitnesses = jax.ops.segment_max(
            batch_of_fitnesses,
            batch_of_indices.astype(jnp.int32).squeeze(axis=-1),
            num_segments=num_centroids,
        )

        cond_values = jnp.take_along_axis(best_fitnesses, batch_of_indices, 0)

        # put dominated fitness to -jnp.inf
        batch_of_fitnesses = jnp.where(
            batch_of_fitnesses == cond_values, batch_of_fitnesses, -jnp.inf
        )

        # get addition condition
        current_fitnesses = jnp.take_along_axis(self.fitnesses, batch_of_indices, 0)
        addition_condition = batch_of_fitnesses > current_fitnesses

        # assign fake position when relevant : num_centroids is out of bound
        batch_of_indices = jnp.where(
            addition_condition, batch_of_indices, num_centroids
        )

        # create new repertoire
        new_repertoire_genotypes = jax.tree.map(
            lambda repertoire_genotypes, new_genotypes: repertoire_genotypes.at[
                batch_of_indices.squeeze(axis=-1)
            ].set(new_genotypes),
            self.genotypes,
            batch_of_genotypes,
        )

        # compute new fitness and descriptors
        new_fitnesses = self.fitnesses.at[batch_of_indices.squeeze(axis=-1)].set(
            batch_of_fitnesses
        )
        new_descriptors = self.descriptors.at[batch_of_indices.squeeze(axis=-1)].set(
            batch_of_descriptors
        )

        # update extra scores
        new_extra_scores = jax.tree.map(
            lambda repertoire_scores, new_scores: repertoire_scores.at[
                batch_of_indices.squeeze(axis=-1)
            ].set(new_scores),
            self.extra_scores,
            batch_of_extra_scores,
        )

        new_repertoire = MapElitesRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            extra_scores=new_extra_scores
        )

        infos = {
            "added": addition_condition
        }

        return new_repertoire, infos
    # ---
    @classmethod
    def init(cls, 
             batch_of_genotypes, #type:ignore
             batch_of_fitnesses,
             batch_of_descriptors,
             centroids,
             batch_of_extra_scores=None):

        extra_scores = {} if batch_of_extra_scores is None else batch_of_extra_scores

        take_one = lambda tree: jax.tree.map(lambda x: x[0], tree)
        repertoire = cls.init_default(take_one(batch_of_genotypes),
                                      centroids, 
                                      take_one(extra_scores))
        repertoire, _ = repertoire.add(batch_of_genotypes,
                                    batch_of_fitnesses,
                                    batch_of_descriptors,
                                    extra_scores)
        return repertoire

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

        extra_scores = {} if extra_score is None else jax.tree.map(
        lambda x: jnp.zeros((num_centroids, *x.shape), dtype=x.dtype),
        extra_score
        )

        return cls(
        genotypes=default_genotypes,
        fitnesses=default_fitnesses,
        descriptors=default_descriptors,
        centroids=centroids,
        extra_scores=extra_scores
        )

