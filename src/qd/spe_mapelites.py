import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from typing import Optional
from jaxtyping import PyTree, Float
from qdax.core.containers.mapelites_repertoire import compute_cvt_centroids, MapElitesRepertoire, get_cells_indices
from flax.struct import PyTreeNode
from functools import partial

from .mapelites import MapElitesRepertoire, NicheInfos, ParentData as _ParentData, UpdateInfos, GenotypeInfos as _GenotypeInfos
from .utils import do_hierarchical_selection
from ..utils import pytree_repeat

def compute_specialisation(descriptors, decay_rate: float=0.1)->Float:
    K, B = descriptors.shape
    dists = jnp.linalg.norm(descriptors[:,None]-descriptors[None], axis=-1) #(K,K)
    effects = jnp.where(jnp.identity(K, dtype=jnp.bool), 0.0, jnp.exp(-dists/decay_rate))
    if K>1:
        scores = (1/(K-1)) * jnp.sum(effects, axis=0)
    else :
        scores = 1.0
    return scores

class GenotypeInfos(_GenotypeInfos):
    # ---
    min_spe: jax.Array
    max_spe: jax.Array
    avg_spe: jax.Array
    canonical_niche: jax.Array
    # ---
    @classmethod
    def default(cls):
        _infos = _GenotypeInfos.default()
        return GenotypeInfos(min_spe=jnp.full((), -jnp.inf),
                             avg_spe=jnp.full((), -jnp.inf),
                             max_spe=jnp.full((), -jnp.inf),
                             canonical_niche=jnp.full((), 0, dtype=jnp.uint32),
                             generation=_infos.generation,
                             age=_infos.age)
    
class ParentData(_ParentData):
    spe_scores: jax.Array
    infos: GenotypeInfos #type:ignore
    @classmethod
    def default(cls):
        default = _ParentData.default()
        return ParentData(niche_ids=default.niche_ids,
                          fitnesses=default.fitnesses,
                          infos=GenotypeInfos.default(),
                          spe_scores=jnp.full((), -jnp.inf))


class SpeUpdateInfos(UpdateInfos):
    nb_added: jax.Array #number cells each genotype has been added to (N,)
    added_full: jax.Array #complete additions mask (N,k)
    spe_scores: jax.Array #(N,k)

class SpecialisationRepertoire(MapElitesRepertoire):
    # ---
    spe_scores: jax.Array
    genotype_infos: GenotypeInfos #type:ignore
    parents_infos: ParentData     #type:ignore
    alpha: float
    # ---
    @classmethod
    def extract_parents_data(cls, repertoire: PyTree)->ParentData:
        data =  ParentData(
            niche_ids=repertoire.niche_ids,
            fitnesses=repertoire.fitnesses,
            infos=repertoire.genotype_infos,
            spe_scores=repertoire.spe_scores
        )
        return data
    # ---
    def add(self, #type:ignore
            batch_of_genotypes: Float[PyTree, "N ..."], 
            batch_of_fitnesses: Float[jax.Array, "N K"], 
            batch_of_descriptors: Float[jax.Array, "N K B"],
            batch_of_task_extra_scores: PyTree|None,
            batch_of_parents_infos: ParentData,
            key: jax.Array):
        
        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        batch_of_spe_scores_NK = jax.vmap(partial(compute_specialisation, decay_rate=self.alpha))(batch_of_descriptors)
        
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
            jnp.where(self.is_occupied(), self.spe_scores, -jnp.inf), batch_of_indices, 0
        )

        addition_condition = (batch_of_fitnesses >= current_fitnesses) & (batch_of_spe_scores >= current_spe_scores)

        selection_vars=jnp.stack([batch_of_fitnesses, batch_of_spe_scores, jr.uniform(key, (N*K,))], axis=0)
        addition_condition = do_hierarchical_selection(selection_mask=addition_condition,
                                                       selection_vars=selection_vars,
                                                       indices=batch_of_indices,
                                                       num_centroids=num_centroids)
        
        batch_of_indices = jnp.where(addition_condition,
                                     batch_of_indices,
                                     num_centroids)

        new_repertoire = self._update(batch_of_indices=batch_of_indices,
                                      batch_of_fitnesses=batch_of_fitnesses,
                                      batch_of_descriptors=batch_of_descriptors,
                                      batch_of_genotypes=batch_of_genotypes,
                                      batch_of_parents_infos=batch_of_parents_infos,
                                      batch_of_spe_scores_NK=batch_of_spe_scores_NK,
                                      batch_of_task_extra_scores=batch_of_task_extra_scores)

        added = addition_condition.reshape(N,K)
        discovered_new_niches = addition_condition & jnp.isinf(self.fitnesses)[batch_of_indices]
        update_infos = SpeUpdateInfos(
            added=jnp.any(added, axis=-1),
            nb_added=jnp.sum(added, axis=-1),
            added_full=added,
            spe_scores=batch_of_spe_scores_NK,
            discovered_new_niches=discovered_new_niches,
            added_where=batch_of_indices
        )
        return new_repertoire, update_infos
    
    def _update(self, 
                batch_of_indices,
                batch_of_fitnesses,
                batch_of_genotypes,
                batch_of_spe_scores_NK, 
                batch_of_descriptors,
                batch_of_task_extra_scores,
                batch_of_parents_infos):
        
        num_centroids = self.centroids.shape[0]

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
        generations = batch_of_parents_infos.infos.generation + 1
        canonical_niches = jnp.take_along_axis(batch_of_indices.reshape(N,K), 
                                               jnp.argmax(batch_of_spe_scores_NK, axis=1, keepdims=True), 
                                               axis=1) #N,
        canonical_niches = canonical_niches.repeat(K, axis=1).reshape(N*K)
        updated_ages = self.genotype_infos.age + self.is_occupied().astype(jnp.uint32).at[batch_of_indices].set(1)

        new_genotype_infos = GenotypeInfos(min_spe=self.genotype_infos.min_spe.at[batch_of_indices].set(min_spe_scores),
                                           avg_spe=self.genotype_infos.avg_spe.at[batch_of_indices].set(avg_spe_scores),
                                           max_spe=self.genotype_infos.max_spe.at[batch_of_indices].set(max_spe_scores),
                                           generation=self.genotype_infos.generation.at[batch_of_indices].set(generations),
                                           canonical_niche=self.genotype_infos.canonical_niche.at[batch_of_indices].set(canonical_niches),
                                           age=updated_ages)

        new_parents_infos = jax.tree.map(
            lambda a, b: a.at[batch_of_indices].set(b), self.parents_infos, batch_of_parents_infos
        )

        new_repertoire = self.replace(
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
    def init(cls, 
             batch_of_genotypes, #type:ignore
             batch_of_fitnesses,
             batch_of_descriptors,
             centroids,
             batch_of_task_extra_scores,
             key,
             **kwargs):

        task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores
        N, *_, B = batch_of_descriptors.shape

        take_one = lambda tree: jax.tree.map(lambda x: x[0], tree)
        repertoire = cls.init_default(genotype=take_one(batch_of_genotypes),
                                      centroids=centroids, 
                                      task_extra_score=take_one(task_extra_scores),
                                      **kwargs)
        repertoire, _ = repertoire.add(batch_of_genotypes=batch_of_genotypes,
                                       batch_of_fitnesses=batch_of_fitnesses,
                                       batch_of_descriptors=batch_of_descriptors,
                                       batch_of_task_extra_scores=task_extra_scores,
                                       batch_of_parents_infos=pytree_repeat(ParentData.default(), N),
                                       key=key)
        return repertoire
        
    @classmethod
    def init_default(cls, genotype, centroids, task_extra_score=None, alpha=0.1, **kwargs):
        num_centroids, B = centroids.shape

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
                                               max_spe=jnp.full(num_centroids, -jnp.inf),
                                               generation=jnp.full(num_centroids, 0, dtype=jnp.uint32),
                                               canonical_niche=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32))

        default_task_extra_scores = jax.tree.map(
            lambda x: jnp.zeros((num_centroids, *x.shape)),
            task_extra_score
        )

        default_parent_infos = pytree_repeat(ParentData.default(), num_centroids)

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
            genotype_infos=default_genotype_infos,
            alpha=alpha,
            **kwargs
        )
    


