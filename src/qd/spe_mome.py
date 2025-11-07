import jax
import jax.numpy as jnp
import jax.random as jr
from abc import ABC
from flax.struct import PyTreeNode

from .mapelites import MapElitesRepertoire, get_cells_indices

def _get_top_k_ranks(criteria, on_front, k):
    n, c = criteria.shape
    criteria = jnp.where(on_front[:,None], criteria, -jnp.inf); assert isinstance(criteria, jax.Array)
    sorted_indices = jnp.argsort(criteria, axis=0)
    ranks = jnp.stack(
    [jax.ops.segment_sum(jnp.arange(n), sorted_indices[:,0], num_segments=n),
    jax.ops.segment_sum(jnp.arange(n), sorted_indices[:,1], num_segments=n)],
    axis=1)
    best_ranks = ranks.max(-1)
    _, indices = jax.lax.top_k(best_ranks.astype(float), k)
    return indices

def _check_if_dominated(criteria, others_criteria):
    return jnp.any(jnp.all(others_criteria>criteria[None], axis=-1))

def _update_front(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):

    front_length, nb_criterion = front_criteria.shape

    is_dominated = _check_if_dominated(new_criteria, front_criteria)

    def _if_dominated(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):
        return front_criteria, front_descriptors, front_genotypes

    def _if_not_dominated(front_criteria, front_descriptors, front_genotypes, new_criteria, new_descriptors, new_genotype):
        criteria, descriptors, genotypes = jax.tree.map(lambda a, b: jnp.concatenate([a[None],b], axis=0),
                                                        [new_criteria, new_descriptors, new_genotype],
                                                        [front_criteria, front_descriptors, front_genotypes])
        is_dominated = jax.vmap(_check_if_dominated, in_axes=(0,None))(criteria, criteria)
        is_on_front = ~is_dominated
        nb_on_front = is_on_front.sum()
        def _select_front(criteria, on_front):
            indices = _get_top_k_ranks(criteria, is_on_front, front_length)
            return [on_front[indices].astype(jnp.float16), indices]
        on_front, indices = jax.lax.cond(nb_on_front<=front_length,
                                        lambda dom: jax.lax.approx_max_k(is_on_front.astype(jnp.float16), front_length),
                                        lambda dom: _select_front(criteria, is_on_front),
                                        is_dominated)
        on_front = on_front.astype(jnp.bool)

        new_criteria = jnp.where(on_front[:,None], criteria[indices], -jnp.inf)
        new_descriptors = jnp.where(on_front[:,None], descriptors[indices], -jnp.inf)
        new_genotypes = jax.tree.map(
            lambda x: x[indices], genotypes
        )
        return new_criteria, new_descriptors, new_genotypes

    criteria, descriptors, genotypes = jax.lax.cond(is_dominated,
                                                    _if_dominated,
                                                    _if_not_dominated,
                                                    front_criteria, 
                                                    front_descriptors, 
                                                    front_genotypes, 
                                                    new_criteria,
                                                    new_descriptors,
                                                    new_genotype)

    return criteria, descriptors, genotypes

class DummyContainer(PyTreeNode):
    genotypes: PyTreeNode

class SpeMOME(MapElitesRepertoire):

    spe_scores: jax.Array

    def select(self, key: jax.Array, num_samples: int, selector=None):
        N, F, B = self.descriptors.shape

        genotypes = jax.tree.map(lambda x: x.reshape(N*F, *x.shape[2:]), self.genotypes)
        fitnesses = self.fitnesses.reshape(N*F)
        occ = ~jnp.isinf(fitnesses)
        p = occ/occ.sum()
        indices = jr.choice(key, N*F, (num_samples,), p=p)
        return DummyContainer(jax.tree.map(lambda x: x[indices], genotypes))

    def add(self, batch_of_genotypes, batch_of_fitnesses, batch_of_descriptors, batch_of_extra_scores, key=None):

        N, K, B = batch_of_descriptors.shape
        num_centroids = self.centroids.shape[0]
        dists_bds = jnp.linalg.norm(batch_of_descriptors[:,None]-batch_of_descriptors[:,:,None], axis=-1) #N, K, B
        batch_of_spe_scores = jnp.exp(-dists_bds/0.1).sum(2) / K #N, K

        def _add(repertoire, inputs):
            criteria, descriptors, genotype, niche_index = inputs
            front_fitnesses, front_spe_scores, front_descriptors, front_genotypes = jax.tree.map(
                lambda x: x[niche_index], [repertoire.fitnesses, repertoire.spe_scores, repertoire.descriptors, repertoire.genotypes]
            )
            front_criteria = jnp.stack([front_fitnesses, front_spe_scores], axis=-1)
            front_criteria, front_descriptors, front_genotypes = _update_front(
                front_criteria, front_descriptors, front_genotypes, criteria, descriptors, genotype
            )
            new_genoytpes = jax.tree.map(lambda a, b: a.at[niche_index].set(b),
                                         repertoire.genotypes,
                                         front_genotypes)
            new_fitnesses = repertoire.fitnesses.at[niche_index].set(front_criteria[:,0])
            new_spe_scores = repertoire.spe_scores.at[niche_index].set(front_criteria[:,1])
            new_descriptors = repertoire.descriptors.at[niche_index].set(front_descriptors)

            return (
                SpeMOME(genotypes=new_genoytpes,
                        fitnesses=new_fitnesses,
                        descriptors=new_descriptors,
                        centroids=self.centroids,
                        extra_scores=None,
                        spe_scores=new_spe_scores),
                None
            )
        
        N, K, B = batch_of_descriptors.shape
        criteria = jnp.stack([batch_of_fitnesses,batch_of_spe_scores], axis=2).reshape(-1, 2) # N*K, 2
        descriptors = batch_of_descriptors.reshape(N*K, B)
        genotypes = jax.tree.map(
            lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
            batch_of_genotypes
        )
        niche_indices = get_cells_indices(descriptors, self.centroids)
        new_rep, _ = jax.lax.scan(_add, self, [criteria, descriptors, genotypes, niche_indices])
        return new_rep, None


    @classmethod
    def init(cls, 
             batch_of_genotypes, 
             batch_of_fitnesses, 
             batch_of_descriptors, 
             centroids, 
             pareto_length: int=8,
             batch_of_extra_scores=None,
             key=None):
        
        nb_centroids = centroids.shape[0]
        default_fitnesses = jnp.full((nb_centroids, pareto_length), -jnp.inf)
        default_genotypes = jax.tree.map(
            lambda x: jnp.full((nb_centroids, pareto_length,  *x.shape[1:]), jnp.nan),
            batch_of_genotypes
        )
        default_descriptors = jnp.full((nb_centroids, pareto_length, batch_of_descriptors.shape[-1]), -jnp.inf)
        default_spe_scores = jnp.full_like(default_fitnesses, -jnp.inf)

        rep = SpeMOME(genotypes=default_genotypes,
                      fitnesses=default_fitnesses,
                      descriptors=default_descriptors,
                      spe_scores=default_spe_scores,
                      centroids=centroids,
                      extra_scores=None)
        
        rep, _ = rep.add(batch_of_genotypes,
                         batch_of_fitnesses,
                         batch_of_descriptors,
                         None,
                         key=key)
        
        return rep
    

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    criteria = jr.uniform(jr.key(0), (16,2))
    is_dominated = jax.vmap(_check_if_dominated, in_axes=(0,None))(criteria, criteria)
    is_on_front = ~is_dominated
    
    n=16
    k=4
    sorted_indices = jnp.argsort(criteria, axis=0) #n,2
    ranks = jnp.stack(
        [jax.ops.segment_sum(jnp.arange(n), sorted_indices[:,0], num_segments=n),
         jax.ops.segment_sum(jnp.arange(n), sorted_indices[:,1], num_segments=n)],
        axis=1)
    best_ranks = ranks.min(-1)
    _, indices = jax.lax.approx_min_k(best_ranks.astype(float), k)

    front_criteria = criteria[indices]

    plt.scatter(*criteria.T, alpha=.5)
    plt.scatter(*front_criteria.T, alpha=1.0, color="r")
    plt.show()

    
