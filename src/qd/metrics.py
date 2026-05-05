from jaxtyping import PyTree
from numpy import exp
from jax.flatten_util import ravel_pytree

from .mapelites import MapElitesRepertoire, ParentData as MEParentData, UpdateInfos
from .spe_mapelites import SpecialisationRepertoire, SpeUpdateInfos, ParentData as SpeParentData
from .spe_mome import SpeMOME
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

specialisation_thresholds = [float(s) for s in jnp.linspace(0.0, 1.0, 10)]

def spe_me_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: SpeUpdateInfos, parents_infos: SpeParentData, fitness_offset: float=0.0):
    """"""
    metrics = default_metrics(state=state, 
                              genotypes=genotypes, 
                              fitnesses=fitnesses, 
                              descriptors=descriptors, 
                              repertoire_infos=repertoire_infos, 
                              parents_infos=parents_infos,
                              fitness_offset=fitness_offset)
    repertoire = state.repertoire; assert isinstance(repertoire, SpecialisationRepertoire)
    assert isinstance(parents_infos, SpeParentData)
    occupied = ~jnp.isinf(repertoire.fitnesses)
    nb_occupied = occupied.sum()

    metrics["specialisation_diversity"] = jnp.sum(repertoire.spe_scores * occupied)

    metrics["avg_repertoire_spe"] = jnp.sum(occupied * repertoire.spe_scores) / nb_occupied
    metrics["avg_genotype_spe"] = jnp.sum(repertoire.genotype_infos.avg_spe * occupied) / nb_occupied

    metrics["total_additions"] = jnp.sum(repertoire_infos.added_full)
    metrics["max_nb_additions_pg"] = jnp.max(repertoire_infos.nb_added)
    metrics["avg_nb_additions_pg"] = jnp.sum(repertoire_infos.nb_added) / metrics["nb_genotypes_added"]

    added_NK = repertoire_infos.added_full
    N, K = added_NK.shape
    added = added_NK.reshape(-1)
    total_added = added_NK.sum()
    metrics["avg_added_spe"] = jnp.sum(repertoire_infos.spe_scores*added_NK) / (total_added+1e-6) #avg spe_score of added
    metrics["avg_added_gspe"] = jnp.sum(repertoire_infos.spe_scores.mean(-1) * repertoire_infos.nb_added) / (repertoire_infos.nb_added.sum()+1e-6)
    metrics["avg_gen_spe"] = jnp.mean(repertoire_infos.spe_scores) #avg avg spe_score of gen

    metrics["avg_parents_spe"] = jnp.sum(parents_infos.infos.avg_spe[:,None].repeat(K, axis=1).reshape(-1)*added) / (total_added+1e-6) 

    metrics["avg_spe_delta"] = jnp.mean(parents_infos.infos.avg_spe - repertoire_infos.spe_scores.mean(-1))

    canonical_descriptors = repertoire.centroids[repertoire.genotype_infos.canonical_niche]
    dist_to_cd_from_d = jnp.linalg.norm(
        canonical_descriptors - repertoire.centroids,
        axis=-1
    )
    parents_canonical_descriptors = repertoire.centroids[repertoire.parents_infos.infos.canonical_niche] 
    dist_to_pcd_from_d = jnp.linalg.norm(
        repertoire.descriptors - parents_canonical_descriptors,
        axis=-1
    )
    dist_to_pcd_from_cd = jnp.linalg.norm(
        canonical_descriptors - parents_canonical_descriptors,
        axis=-1
    )

    metrics["D(cd, d) (avg)"] = jnp.sum(dist_to_cd_from_d * occupied) / nb_occupied
    metrics["D(pcd, d) (avg)"] = jnp.sum(dist_to_pcd_from_d * occupied) / nb_occupied
    metrics["D(pcd, cd)) (avg)"] = jnp.sum(dist_to_pcd_from_cd * occupied) / nb_occupied

    for s in specialisation_thresholds:
        is_above = (repertoire.spe_scores>s)&occupied
        n = is_above.sum() + 1e-6
        metrics[f"D(pcd, d) | s>{s:.2f}(avg)"] = jnp.sum(dist_to_pcd_from_d * is_above) / n
        metrics[f"D(pcd, cd) | s>{s:.2f}(avg)"] = jnp.sum(dist_to_pcd_from_cd * is_above) / n

    return metrics

def deep_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: UpdateInfos, parents_infos: MEParentData, fitness_offset: float=0.0):
    """"""
    repertoire = state.repertoire
    C, D, B = repertoire.descriptors.shape
    occupied = jnp.any(~jnp.isinf(repertoire.fitnesses), axis=-1)
    nb_occupied = occupied.sum()
    coverage = nb_occupied / C

    qd_score = jnp.sum(jnp.where(repertoire.is_occupied(), repertoire.fitnesses+fitness_offset, 0.0))
    best_fitness = jnp.max(repertoire.fitnesses)
    avg_fitness = qd_score / nb_occupied
    nb_genotypes_added = repertoire_infos.added.sum()

    max_gen = repertoire.genotype_infos.generation.max()
    sum_gen = jnp.sum(repertoire.genotype_infos.generation*repertoire.is_occupied())
    avg_gen = sum_gen / repertoire.is_occupied().sum()

    metrics = {
        "coverage": coverage, 
        "qd_score": qd_score,
        "avg_fitness": avg_fitness, 
        "best_fitness": best_fitness, 
        "nb_genotypes_added": nb_genotypes_added,
        "max_generation": max_gen,
        "sum_generation": sum_gen,
        "avg_generation": avg_gen
    }

    if hasattr(genotypes, "sigma"):
        if genotypes.sigma is not None:
            metrics["avg_sigma"] = jnp.mean(jnp.abs(genotypes.sigma))

    return metrics


def spe_mome_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: PyTree, fitness_offset: float=0.0):
    
    repertoire = state.repertoire; assert isinstance(repertoire, SpeMOME)

    occupied = ~jnp.isinf(repertoire.fitnesses) #N, F
    N, F = occupied.shape
    occupied_reduced = jnp.any(occupied, axis=-1) #N
    front_sizes = jnp.sum(occupied, axis=-1)
    nb_occupied = occupied_reduced.sum()
    coverage = nb_occupied / occupied_reduced.shape[0]
    avg_best_spe = jnp.where(occupied_reduced,
                             jnp.max(repertoire.spe_scores, axis=-1),
                             0.0).sum()
    avg_best_spe = avg_best_spe / nb_occupied
    
    avg_spe = jnp.where(occupied_reduced,
                        jnp.sum(jnp.where(occupied, repertoire.spe_scores, 0.0), axis=-1)/(front_sizes+1e-5),
                        0.0).sum()
    avg_spe = avg_spe / nb_occupied
    
    fit_reduced = jnp.max(repertoire.fitnesses, axis=-1)
    
    qd_score = jnp.sum(jnp.where(occupied_reduced, fit_reduced, 0.0))
    
    avg_best_fitness = qd_score/nb_occupied
    
    avg_fitness = jnp.sum(jnp.where(occupied, repertoire.fitnesses, 0.0), axis=-1) / (front_sizes+1e-5)
    avg_fitness = jnp.sum(avg_fitness) / nb_occupied    
    avg_front_size = jnp.sum(front_sizes)/nb_occupied
    
    best_fitness_idx = jnp.argmax(repertoire.fitnesses, axis=-1)
    
    spe_of_bests = jnp.where(occupied_reduced, 
                             jnp.take_along_axis(repertoire.spe_scores, best_fitness_idx[:,None], axis=-1).squeeze(-1),
                             0.0)
    avg_spe_of_bests= jnp.sum(spe_of_bests)/nb_occupied
    best_spe_ids = jnp.argmax(repertoire.spe_scores, axis=-1)
    fit_of_spes = jnp.where(occupied_reduced,
                            jnp.take_along_axis(repertoire.fitnesses, best_spe_ids[:,None], axis=-1).squeeze(-1),
                            0.0)
    avg_fit_of_spes = jnp.sum(fit_of_spes)/nb_occupied

    return {"coverage": coverage,
            "nb_occupied": nb_occupied,
            "avg_best_spe": avg_best_spe,
            "avg_spe": avg_spe,
            "avg_best_fitness": avg_best_fitness,
            "avg_fitness": avg_fitness,
            "qd_score": qd_score,
            "avg_front_size": avg_front_size,
            "avg_best_fitness_spe": avg_spe_of_bests,
            "avg_fit_of_spes": avg_fit_of_spes,}
