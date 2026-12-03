from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree

from .mapelites import ParentData as MEParentData, UpdateInfos
from .train import TrainState, Genotype

import jax
import jax.numpy as jnp

def avg_pairwise_distance(trees: PyTree, occupied: jax.Array) -> jax.Array:
    """Mean pairwise Euclidean distance between the occupied entries of a batched pytree
    (leading axis C, each entry flattened to a vector)."""
    xs = jax.vmap(lambda t: ravel_pytree(t)[0])(trees)  # (C, D)
    # zero out unoccupied so they don't contribute to the sum
    xs = jnp.where(occupied[:, None], xs, 0.0)
    # pairwise distances (C, C)
    dists = jnp.sqrt(jnp.sum((xs[:, None, :] - xs[None, :, :]) ** 2, axis=-1))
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
    # niches: the individuals themselves, except in a `ga` population (several or no individuals per niche)
    niche_fitnesses = repertoire.niche_fitnesses()
    niche_occupied = ~jnp.isinf(niche_fitnesses)
    coverage = niche_occupied.sum() / niche_occupied.shape[0]

    qd_score = jnp.sum(jnp.where(niche_occupied, niche_fitnesses+fitness_offset, 0.0))
    exp_qd_score = jnp.sum(jnp.where(niche_occupied, jnp.exp(niche_fitnesses), 0.0))
    best_fitness = jnp.max(repertoire.fitnesses)
    avg_fitness = jnp.sum(jnp.where(occupied, repertoire.fitnesses+fitness_offset, 0.0)) / nb_occupied
    nb_genotypes_added = repertoire_infos.added.sum()
    
    max_gen = repertoire.genotype_infos.generation.max()
    sum_gen = jnp.sum(repertoire.genotype_infos.generation*occupied)
    avg_gen = sum_gen / nb_occupied

    metrics = {
        "coverage": coverage,
        "population_size": nb_occupied,
        "qd_score": qd_score,
        "exp_qd_score": exp_qd_score,
        "avg_fitness": avg_fitness,
        "best_fitness": best_fitness,
        "nb_genotypes_added": nb_genotypes_added,
        "max_generation": max_gen,
        "sum_generation": sum_gen,
        "avg_generation": avg_gen,
        "avg_genetic_distance": avg_pairwise_distance(repertoire.genotypes, occupied),
    }

    # phenotype = developed network of each occupant (the development it was added with)
    extra_scores = repertoire.task_extra_scores
    if isinstance(extra_scores, dict) and extra_scores.get("phenotype", None) is not None:
        metrics["avg_phenotypic_distance"] = avg_pairwise_distance(extra_scores["phenotype"], occupied)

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
