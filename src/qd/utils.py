import jax.numpy as jnp
import jax
from flax.struct import PyTreeNode
from jaxtyping import PyTree

from qdax.core.containers.mapelites_repertoire import get_cells_indices


def do_hierarchical_selection(selection_mask, selection_vars, indices, num_centroids):
    """
    Args:
        selection_mask: pre computed slection masl
        selections_vars: variables of comparisom
        indices: indices of niches ind. compete for
        num_centroids: total number of niches
    """
    def _keep_best_of_var(select_var):
        # keep best fitnesses
        max_vals = jax.ops.segment_max(
            select_var,
            indices,
            num_segments=num_centroids,
        )
        cond_values = jnp.take_along_axis(max_vals, indices, 0)
        is_selected = select_var == cond_values
        return is_selected

    def _count_candidates_per_niche(selection_mask, indices):
        nb_candidates = jax.ops.segment_sum(selection_mask.astype(int), indices.astype(int), num_centroids)
        return nb_candidates

    def _selection_step(carry):
        selection_mask, var_id = carry
        selection_var = jnp.where(selection_mask, selection_vars[var_id], -jnp.inf)
        var_selection_mask = _keep_best_of_var(selection_var)
        selection_mask = selection_mask & var_selection_mask
        return selection_mask, var_id+1

    def _cond_fn(carry):
        selection_mask, var_id = carry
        return (var_id<selection_vars.shape[0])&(_count_candidates_per_niche(selection_mask, indices).max()>1)


    selection_mask, *_ = jax.lax.while_loop(
        cond_fun=_cond_fn, body_fun=_selection_step, init_val=(selection_mask, 0)
    )

    return selection_mask


def compute_specialisation(descriptors: jax.Array, decay_rate: float=0.1)->jax.Array|float:
    """Per-sample similarity to the K-1 other descriptors of the same genotype, (K, B) -> (K,)."""
    K, B = descriptors.shape
    dists = jnp.linalg.norm(descriptors[:,None]-descriptors[None], axis=-1) #(K,K)
    effects = jnp.where(jnp.identity(K, dtype=jnp.bool), 0.0, jnp.exp(-dists/decay_rate))
    if K>1:
        scores = (1/(K-1)) * jnp.sum(effects, axis=0)
    else :
        scores = 1.0
    return scores
