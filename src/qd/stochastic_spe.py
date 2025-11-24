import jax
from jax._src.source_info_util import current
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float, PyTree
from functools import partial

from .mapelites import ParentData, get_cells_indices
from .spe_mapelites import SpecialisationRepertoire, SpeUpdateInfos, compute_specialisation
from .utils import do_hierarchical_selection

class StoSpeUpdateInfos(SpeUpdateInfos):
    true_additions: jax.Array

class StochasticSpecialisationRepertoire(SpecialisationRepertoire):
    # --
    exponent: float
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

        k1, k2, k3 = jr.split(key, 3)
        current_spe_scores = jnp.where(self.is_occupied(), self.spe_scores, -jnp.inf)
        compete_probas = jnp.pow(current_spe_scores, self.exponent)
        current_fitnesses = jnp.where(jr.bernoulli(k1, p=compete_probas), self.fitnesses, -jnp.inf)
        current_fitnesses = current_fitnesses[batch_of_indices]

        addition_condition = (
            jnp.where(jr.bernoulli(k2, p=jnp.pow(batch_of_spe_scores, self.exponent)), batch_of_fitnesses, -jnp.inf) >= current_fitnesses
        )

        selection_vars=jnp.stack([batch_of_fitnesses, batch_of_spe_scores, jr.uniform(k3, (N*K,))], axis=0)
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
        spe_addition_condition = addition_condition = (batch_of_fitnesses >= self.fitnesses[batch_of_indices]) & (batch_of_spe_scores >= self.spe_scores[batch_of_indices])
        update_infos = StoSpeUpdateInfos(
            added=jnp.any(added, axis=-1),
            nb_added=jnp.sum(added, axis=-1),
            added_full=added,
            spe_scores=batch_of_spe_scores_NK,
            discovered_new_niches=discovered_new_niches,
            true_additions=added & spe_addition_condition.reshape(N,K),
            added_where=batch_of_indices
        )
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
             exponent=1.0,
             **kwargs):
        return super().init(batch_of_genotypes=batch_of_genotypes, 
                            batch_of_fitnesses=batch_of_fitnesses, 
                            batch_of_descriptors=batch_of_descriptors, 
                            centroids=centroids, 
                            batch_of_task_extra_scores=batch_of_task_extra_scores, 
                            exponent=exponent,
                            key=key, 
                            **kwargs)



if __name__ == '__main__':
    N, K, B = 16, 4, 2
    bog = jnp.zeros((N,1))
    bof = jnp.zeros((N, K))
    bod = jnp.zeros((N, K, B))
    centroids = jnp.mgrid[:16,:16].reshape(2,-1).T
    rep = StochasticSpecialisationRepertoire.init(bog, bof, bod, centroids, {}, jr.key(1), exponent=0.2)
    print(type(rep))
    print(rep.exponent)








