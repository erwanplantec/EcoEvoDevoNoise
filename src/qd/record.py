"""Records of the whole repertoire over time (config sections `population` and `genealogy`).

population: every occupant, its genotype compressed by a fixed random projection (Gaussian, entries
    N(0, 1/D)), which approximately preserves Euclidean distances. For clustering after the run.
genealogy:  at every generation, which niches are occupied and the parent niche of each newborn.
    An individual is identified by (generation, niche):
      parent[g, i] >= 0: the individual in niche i was born at generation g; its parent was the occupant
                         of niche parent[g, i] at generation g - 1
      parent[g, i] = -1: no birth; if occupied[g, i], same individual as at generation g - 1
    A newborn removed within its generation (intervention, extinction) has a parent but occupied is False.
    With crossover only the first parent (the one that is selected and mutated) is recorded.
    If the whole repertoire went extinct at g - 1, `select` still returns a (dead) niche: the parent is then
    not occupied at g - 1. Check `occupied.any(1)` before interpreting lineages across such a generation.
    See src/analysis/genealogy.py to trace ancestors.
"""
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.flatten_util import ravel_pytree
from jaxtyping import PyTree


def projection_matrix(nb_prms: int, dim: int)->jax.Array:
    """(nb_prms, dim). Same for all runs with the same number of parameters and dim, so that their
    projections are comparable."""
    return jr.normal(jr.key(0), (nb_prms, dim)) / jnp.sqrt(dim)


def project_genotypes(genotypes: PyTree, dim: int)->jax.Array:
    """Batched genotypes (leading axis C) -> (C, dim), as in the population record."""
    flat = jax.vmap(lambda g: ravel_pytree(g)[0])(genotypes)
    return flat @ projection_matrix(flat.shape[-1], dim)


def population_record(state, dim: int)->dict[str, jax.Array]:
    """One row per niche; rows of empty niches are zeros."""
    r = state.repertoire
    occupied = r.fitnesses > -jnp.inf
    mask = lambda x: jnp.where(occupied.reshape(-1, *[1]*(x.ndim-1)), x, 0)
    return {"occupied": occupied,
            "genotypes": mask(project_genotypes(r.genotypes, dim)).astype(jnp.float16),
            "descriptors": mask(r.descriptors),
            "fitnesses": mask(r.fitnesses),
            "ages": mask(r.genotype_infos.age)}


def genealogy_record(state)->dict[str, jax.Array]:
    r = state.repertoire
    born = r.niche_infos.last_addition_step == r.step-1   # r.step was incremented by `add`
    parent = jnp.where(born & (state.steps>0), r.niche_infos.last_addition_from.astype(jnp.int32), -1)
    return {"occupied": r.fitnesses > -jnp.inf, "parent": parent}
