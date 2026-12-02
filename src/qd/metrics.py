from jax.flatten_util import ravel_pytree

from .mapelites import ParentData as MEParentData, UpdateInfos
from .train import TrainState, Genotype

import jax
import jax.numpy as jnp

def avg_genetic_distance(state: TrainState) -> jax.Array:
    """Mean pairwise Euclidean distance between all occupied genotypes."""
    repertoire = state.repertoire
    occupied = ~jnp.isinf(repertoire.fitnesses)  # (C,)
    flat_genotypes = jax.vmap(lambda g: ravel_pytree(g)[0])(repertoire.genotypes)  # (C, G)
    # zero out unoccupied so they don't contribute to the sum
    flat_genotypes = jnp.where(occupied[:, None], flat_genotypes, 0.0)
    # pairwise squared distances (C, C)
    dists = jnp.sqrt(jnp.sum(
        (flat_genotypes[:, None, :] - flat_genotypes[None, :, :]) ** 2,
        axis=-1,
    ))
    # mask out pairs involving unoccupied cells
    pair_mask = occupied[:, None] & occupied[None, :]  # (C, C)
    nb_occupied = occupied.sum()
    nb_pairs = nb_occupied * (nb_occupied - 1)
    return jnp.where(nb_pairs > 0,
                     jnp.sum(jnp.where(pair_mask, dists, 0.0)) / nb_pairs,
                     0.0)


def default_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: UpdateInfos, parents_infos: MEParentData, fitness_offset: float=0.0):
    """"""
    repertoire = state.repertoire

    occupied = ~jnp.isinf(repertoire.fitnesses)
    nb_occupied = occupied.sum()
    coverage = nb_occupied / occupied.shape[0]

    qd_score = jnp.sum(jnp.where(occupied, repertoire.fitnesses+fitness_offset, 0.0))
    exp_qd_score = jnp.sum(jnp.where(occupied, jnp.exp(repertoire.fitnesses), 0.0))
    best_fitness = jnp.max(repertoire.fitnesses)
    avg_fitness = qd_score / nb_occupied
    nb_genotypes_added = repertoire_infos.added.sum()
    
    discovery_dists = jnp.linalg.norm(
        repertoire.centroids[repertoire.niche_infos.discovery_from] - repertoire.centroids, axis=-1
    )
    avg_discovery_dist = jnp.sum(jnp.where(occupied, discovery_dists, 0.0)) / nb_occupied #type:ignore

    last_addition_dists = jnp.linalg.norm(
        repertoire.centroids[repertoire.niche_infos.last_addition_from] - repertoire.centroids, axis=-1
    )
    avg_addition_dist = jnp.sum(jnp.where(occupied, last_addition_dists, 0.0)) / nb_occupied #type:ignore

    max_gen = repertoire.genotype_infos.generation.max()
    sum_gen = jnp.sum(repertoire.genotype_infos.generation*occupied)
    avg_gen = sum_gen / nb_occupied

    metrics = {
        "coverage": coverage,
        "qd_score": qd_score,
        "exp_qd_score": exp_qd_score,
        "avg_fitness": avg_fitness,
        "best_fitness": best_fitness,
        "nb_genotypes_added": nb_genotypes_added,
        "avg_discovery_dist": avg_discovery_dist,
        "avg_addition_dist": avg_addition_dist,
        "max_generation": max_gen,
        "sum_generation": sum_gen,
        "avg_generation": avg_gen,
        "avg_genetic_distance": avg_genetic_distance(state),
    }

    if hasattr(genotypes, "sigma"):
        if genotypes.sigma is not None:
            sigmas = jnp.where(occupied, jnp.clip(repertoire.genotypes.sigma, 1e-6), 0.0)
            metrics["avg_sigma"] = jnp.sum(sigmas)/nb_occupied
            metrics["var_sigma"] = jnp.var(sigmas, where=occupied)

    if hasattr(genotypes, "sigma_mut"):
        if genotypes.sigma_mut is not None:
            sigmas = jnp.where(occupied, jnp.clip(repertoire.genotypes.sigma_mut, 1e-6), 0.0)
            metrics["avg_sigma_mut"] = jnp.sum(sigmas)/nb_occupied
            metrics["var_sigma_mut"] = jnp.var(sigmas, where=occupied)

    return metrics
