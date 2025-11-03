from jaxtyping import PyTree

from .spe_mapelites import SpecializationRepertoire
from .train import TrainState, Genotype

import jax
import jax.numpy as jnp

def default_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: PyTree, fitness_offset: float=0.0):
	""""""
	repertoire = state.repertoire
	occupied = ~jnp.isinf(repertoire.fitnesses)
	coverage = occupied.sum() / occupied.shape[0]
	qd_score = jnp.sum(jnp.where(occupied, repertoire.fitnesses+fitness_offset, 0.0))
	best_fitness = jnp.max(repertoire.fitnesses)
	avg_fitness = qd_score / occupied.sum()

	return {"coverage": coverage, "qd_score": qd_score, "avg_fitness": avg_fitness, "best_fitness": best_fitness}

def spe_me_metrics(state: TrainState, genotypes: Genotype, fitnesses: jax.Array, descriptors: jax.Array,
                    repertoire_infos: PyTree, fitness_offset: float=0.0):
	""""""
	metrics = default_metrics(state, genotypes, fitnesses, repertoire_infos, fitness_offset)

	repertoire = state.repertoire; assert isinstance(repertoire, SpecializationRepertoire)
	occupied = ~jnp.isinf(repertoire.fitnesses)
	avg_spe = jnp.sum(jnp.where(occupied, repertoire.spe_scores, 0.0)) / occupied.sum()
	metrics["avg_spe"] = avg_spe

	return metrics