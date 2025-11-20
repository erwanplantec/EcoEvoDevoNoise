from .mapelites import MapElitesRepertoire, ParentData, NicheInfos, GenotypeInfos, UpdateInfos
from .utils import do_hierarchical_selection, get_cells_indices
from ..utils import pytree_repeat

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree
import equinox as eqx

class DeepMapElitesRepertoire(MapElitesRepertoire):
    # ---
    def select(self, key: jax.Array, num_samples: int, selector=None):
        C, D = self.fitnesses.shape
        flat_repertoire: DeepMapElitesRepertoire = jax.tree.map(lambda x: jnp.reshape(x, (-1, *x.shape[2:])), self.replace(niche_infos=None))
        occupied = flat_repertoire.is_occupied()
        p = occupied / occupied.sum()
        indices = jr.choice(key, C*D, (num_samples,), p=p)
        return jax.tree.map(lambda x: x[indices] if x.shape else x, flat_repertoire)
    # ---
    def add(self, 
            batch_of_genotypes: PyTree, 
            batch_of_fitnesses: jax.Array, 
            batch_of_descriptors: jax.Array, 
            batch_of_task_extra_scores: PyTree, 
            batch_of_parents_infos: ParentData, 
            key: jax.Array):
        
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

        def _update(repertoire, solution):
            genotype, fitness, descriptor, task_extra_score, pinfos, ginfos, niche_id = solution
            niche_fitnesses = repertoire.fitnesses[niche_id]
            addition_condition = fitness > jnp.min(niche_fitnesses)

            def _update_niche(repertoire, genotype, fitness, descriptor, task_extra_score, pinfos, ginfos, niche_id):
                j = jnp.argmin(repertoire.fitnesses[niche_id])
                return repertoire.replace(fitnesses=repertoire.fitnesses.at[niche_id, j].set(fitness),
                                          descriptors=repertoire.descriptors.at[niche_id, j].set(descriptor),
                                          genotypes=jax.tree.map(lambda a, b: a.at[niche_id,j].set(b), repertoire.genotypes, genotype),
                                          task_extra_scores=jax.tree.map(lambda a, b: a.at[niche_id,j].set(b), repertoire.task_extra_scores, task_extra_score),
                                          parents_infos=jax.tree.map(lambda a, b: a.at[niche_id,j].set(b), repertoire.parents_infos, pinfos),
                                          genotype_infos=jax.tree.map(lambda a, b: a.at[niche_id,j].set(b), repertoire.genotype_infos, ginfos))

            repertoire = jax.lax.cond(addition_condition,
                                      _update_niche,
                                      lambda repertoire, *a: repertoire,
                                      repertoire, *solution)

            return repertoire, addition_condition

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        genotype_infos = GenotypeInfos(generation=batch_of_parents_infos.infos.generation+1)
        solutions = [batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores,
                     batch_of_parents_infos, genotype_infos, batch_of_indices]
        new_repertoire, added = jax.lax.scan(_update, self, solutions)

        niche_is_discovered = jnp.all(jnp.isinf(self.fitnesses), axis=-1) & jnp.any(~jnp.isinf(new_repertoire.fitnesses), axis=-1)
        updated_from = jnp.zeros_like(self.niche_ids).at[batch_of_indices].set(batch_of_parents_infos.niche_ids)
        is_updated = jnp.zeros(self.num_centroids, dtype=jnp.bool).at[batch_of_indices].set(True)

        niche_infos = NicheInfos(
            discovery_step=jnp.where(niche_is_discovered, self.step, self.niche_infos.discovery_step), #type:ignore
            discovery_from=jnp.where(niche_is_discovered, updated_from, self.niche_infos.discovery_from),
            last_addition_step=jnp.where(is_updated, self.step, self.niche_infos.last_addition_step), #type:ignore
            last_addition_from=jnp.where(is_updated, updated_from, self.niche_infos.last_addition_from)
        )

        discovered_new_niches = jnp.all(jnp.isinf(self.fitnesses), axis=-1)[batch_of_indices] & added
        update_infos = UpdateInfos(added=added, 
                                   discovered_new_niches=discovered_new_niches,
                                   added_where=batch_of_indices)

        return new_repertoire, update_infos
    # ---
    @classmethod
    def init(cls, 
             batch_of_genotypes, 
             batch_of_fitnesses, 
             batch_of_descriptors, 
             centroids, 
             batch_of_task_extra_scores, 
             key,
             niche_depth=16,
             **kwargs):
        return super().init(batch_of_genotypes=batch_of_genotypes, 
                            batch_of_fitnesses=batch_of_fitnesses, 
                            batch_of_descriptors=batch_of_descriptors, 
                            centroids=centroids, 
                            batch_of_task_extra_scores=batch_of_task_extra_scores, 
                            niche_depth=niche_depth,
                            key=key)
    # ---
    @classmethod
    def init_default(cls, genotype, centroids, task_extra_score, niche_depth=16, **kwargs):
        C, B = centroids.shape
        D = niche_depth
        default_fitnesses = jnp.full((C, D), -jnp.inf)
        default_descriptors = jnp.full((C, D, B), -jnp.inf)
        default_genotypes = jax.tree.map(
            lambda x: jnp.full((C, D, *x.shape), jnp.nan),
            genotype 
        )
        default_extra_scores = jax.tree.map(
            lambda x: jnp.full((C, D, *x.shape), jnp.nan),
            task_extra_score
        )

        repeat_fn = lambda tree: pytree_repeat(pytree_repeat(tree, k=D), k=C)

        default_niche_infos = pytree_repeat(NicheInfos.default(), k=C)

        default_genotype_infos = repeat_fn(GenotypeInfos.default())

        default_parent_infos = repeat_fn(ParentData.default())

        niche_ids = jnp.arange(C, dtype=jnp.uint32)

        step = jnp.zeros((), dtype=jnp.uint32)

        return cls(genotypes=default_genotypes,
                   fitnesses=default_fitnesses,
                   descriptors=default_descriptors,
                   task_extra_scores=default_extra_scores,
                   niche_infos=default_niche_infos,
                   genotype_infos=default_genotype_infos,
                   parents_infos=default_parent_infos,
                   centroids=centroids,
                   niche_ids=niche_ids,
                   step=step)









