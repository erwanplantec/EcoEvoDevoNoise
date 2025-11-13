import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree, UInt32
from flax.struct import PyTreeNode

from qdax.core.containers.repertoire import Repertoire
from qdax.core.containers.mapelites_repertoire import get_cells_indices

from .utils import do_hierarchical_selection

class ParentData(PyTreeNode):
    niche_ids: jax.Array
    descriptors: jax.Array
    fitnesses: jax.Array
    spe_scores: jax.Array|None
    infos: PyTree

class GenotypeInfos(PyTreeNode):
    generation: jax.Array


def extract_parents_data(repertoire: PyTree)->ParentData:
    if hasattr(repertoire, "spe_scores"):
        spe_scores = repertoire.spe_scores #type:ignore
    else:
        N = len(repertoire.fitnesses)
        spe_scores = jnp.full(N, jnp.nan)
    data =  ParentData(
        niche_ids=repertoire.niche_ids,
        descriptors=repertoire.descriptors,
        fitnesses=repertoire.fitnesses,
        spe_scores=spe_scores,
        infos=repertoire.genotype_infos
    )
    return data

class ExtraScore(PyTreeNode):
    parent: ParentData
    task: PyTree

class NicheInfos(PyTreeNode):
    discovery_step: jax.Array
    discovery_from: jax.Array
    last_addition_step: jax.Array
    last_addition_from: jax.Array

class UpdateInfos(PyTreeNode):
    added: jax.Array # mask of added genotypes in current gen (N,)
    discovered_new_niches: jax.Array # mask of genotyoes having disc new niche (N,)
    added_where: jax.Array

class MapElitesRepertoire(Repertoire):
    # ---
    genotypes: PyTree
    fitnesses: jax.Array
    descriptors: jax.Array
    centroids: jax.Array
    niche_ids: jax.Array
    task_extra_scores: ExtraScore
    niche_infos: NicheInfos
    parents_infos: ParentData
    genotype_infos: GenotypeInfos
    step: UInt32
    # ---
    def select(self, key: jax.Array, num_samples: int, selector=None):
        num_centroids = self.centroids.shape[0]
        occupied = ~jnp.isinf(self.fitnesses)
        p = occupied / occupied.sum()
        indices = jr.choice(key, num_centroids, (num_samples,), p=p)
        return jax.tree.map(lambda x: x[indices] if x.shape else x, self)
    # ---
    def add(self, #type:ignore
            batch_of_genotypes: PyTree,
            batch_of_fitnesses: jax.Array,
            batch_of_descriptors: jax.Array,
            batch_of_task_extra_scores: PyTree,
            batch_of_parents_infos: ParentData,
            key: jax.Array):

        if batch_of_fitnesses.ndim==2:
            batch_of_fitnesses = batch_of_fitnesses.mean(-1)
            batch_of_descriptors = batch_of_descriptors.mean(1)
    

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        num_centroids = self.centroids.shape[0]

        current_fitnesses = self.fitnesses[batch_of_indices]
        addition_condition = batch_of_fitnesses > current_fitnesses

        addition_condition = do_hierarchical_selection(addition_condition, 
                                                       jnp.stack([batch_of_fitnesses,
                                                                  jr.uniform(key, batch_of_fitnesses.shape)], axis=0),
                                                       batch_of_indices,
                                                       num_centroids)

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

        # update extra scores
        new_task_extra_scores = jax.tree.map(
            lambda repertoire_scores, new_scores: repertoire_scores.at[
                batch_of_indices
            ].set(new_scores),
            self.task_extra_scores,
            batch_of_task_extra_scores if batch_of_task_extra_scores is not None else {},
        )

        discovered_niches = jnp.isinf(self.fitnesses) & ~jnp.isinf(new_fitnesses)
        updated_from = jnp.zeros_like(self.niche_ids).at[batch_of_indices].set(batch_of_parents_infos.niche_ids)
        is_updated = jnp.zeros(num_centroids, dtype=jnp.bool).at[batch_of_indices].set(True)

        niche_infos = NicheInfos(
            discovery_step=jnp.where(discovered_niches, self.step, self.niche_infos.discovery_step), #type:ignore
            discovery_from=jnp.where(discovered_niches, updated_from, self.niche_infos.discovery_from),
            last_addition_step=jnp.where(is_updated, self.step, self.niche_infos.last_addition_step), #type:ignore
            last_addition_from=jnp.where(is_updated, updated_from, self.niche_infos.last_addition_from)
        )

        new_parents_infos = jax.tree.map(lambda a, b: a.at[batch_of_indices].set(b),
                                         self.parents_infos,
                                         batch_of_parents_infos)
        
        batch_of_genotype_infos = GenotypeInfos(generation=batch_of_parents_infos.infos.generation+1)
        new_genotype_infos = jax.tree.map(lambda a, b: a.at[batch_of_indices].set(b),
                                          self.genotype_infos,
                                          batch_of_genotype_infos)

        new_repertoire = MapElitesRepertoire(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            centroids=self.centroids,
            task_extra_scores=new_task_extra_scores,
            parents_infos=new_parents_infos,
            niche_infos=niche_infos,
            step=self.step+1,
            niche_ids=self.niche_ids,
            genotype_infos=new_genotype_infos
        )

        discovered_new_niches = addition_condition & jnp.isinf(self.fitnesses)[batch_of_indices]
        update_infos = UpdateInfos(added=addition_condition, 
                                   discovered_new_niches=discovered_new_niches,
                                   added_where=batch_of_indices)

        return new_repertoire, update_infos
    # ---
    @classmethod
    def init(cls, 
             batch_of_genotypes, #type:ignore
             batch_of_fitnesses,
             batch_of_descriptors,
             centroids,
             batch_of_parents_infos,
             batch_of_task_extra_scores,
             key,
             **kwargs):

        task_extra_scores = {} if batch_of_task_extra_scores is None else batch_of_task_extra_scores

        take_one = lambda tree: jax.tree.map(lambda x: x[0], tree)
        repertoire = cls.init_default(genotype=take_one(batch_of_genotypes),
                                      centroids=centroids, 
                                      task_extra_score=take_one(task_extra_scores),
                                      **kwargs)
        repertoire, _ = repertoire.add(batch_of_genotypes=batch_of_genotypes,
                                       batch_of_fitnesses=batch_of_fitnesses,
                                       batch_of_descriptors=batch_of_descriptors,
                                       batch_of_task_extra_scores=task_extra_scores,
                                       batch_of_parents_infos=batch_of_parents_infos,
                                       key=key)
        return repertoire

    @classmethod
    def init_default(cls, genotype, centroids, task_extra_score):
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

        default_niche_infos = NicheInfos(
            discovery_step=jnp.full(num_centroids, jnp.inf),
            discovery_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32),
            last_addition_step=jnp.full(num_centroids, jnp.inf),
            last_addition_from=jnp.full(num_centroids, num_centroids, dtype=jnp.uint32)
        )

        default_task_extra_scores = jax.tree.map(
            lambda x: jnp.zeros((num_centroids, *x.shape)),
            task_extra_score
        )
    
        return cls(
            genotypes=default_genotypes,
            fitnesses=default_fitnesses,
            descriptors=default_descriptors,
            centroids=centroids,
            task_extra_scores=default_task_extra_scores,
            parents_infos=cls.default_parents_infos(num_centroids),
            niche_infos=default_niche_infos,
            step=jnp.zeros((), dtype=jnp.uint32),
            niche_ids=jnp.arange(num_centroids, dtype=jnp.uint32),
            genotype_infos=GenotypeInfos(generation=jnp.full(num_centroids, 0, dtype=jnp.uint32))
        )

    @classmethod
    def default_parents_infos(cls, N, B=2):
        return ParentData(
            niche_ids=jnp.full(N, N, dtype=jnp.uint32),
            descriptors=jnp.full((N,B), -jnp.inf),
            fitnesses=jnp.full(N, -jnp.inf),
            spe_scores=jnp.full(N, jnp.nan),
            infos={}
        )


