import jax
import jax.numpy as jnp
from jaxtyping import Float, Int


def linkage_to_clusters(Z: Float[jax.Array, "n-1 4"], threshold: float | jax.Array) -> Int[jax.Array, "n"]:
    """
    Assign each of n observations to a cluster given a scipy linkage matrix Z
    and a distance threshold. JIT-compatible.

    Z       : (n-1, 4) linkage matrix as returned by scipy.cluster.hierarchy.linkage
    threshold: merges with distance <= threshold are accepted

    Returns : (n,) integer array where equal values indicate same cluster.
              Labels are root node indices in the linkage tree (not relabelled to 0..k-1).
    """
    n = Z.shape[0] + 1          # number of original observations
    total = 2 * n - 1           # total nodes in the linkage tree

    # parent[i] == i means i is a root; otherwise follow parent[i] upward
    parent = jnp.arange(total, dtype=jnp.int32)

    def _merge_step(parent, i):
        a        = Z[i, 0].astype(jnp.int32)
        b        = Z[i, 1].astype(jnp.int32)
        dist     = Z[i, 2]
        new_node = jnp.int32(n + i)
        parent   = jax.lax.cond(
            dist <= threshold,
            lambda p: p.at[a].set(new_node).at[b].set(new_node),
            lambda p: p,
            parent,
        )
        return parent, None

    parent, _ = jax.lax.scan(_merge_step, parent, jnp.arange(n - 1, dtype=jnp.int32))

    # Follow parent links to find each observation's cluster root.
    # At most n-1 hops are needed (worst-case unbalanced tree).
    def _find_root(node):
        for _ in range(n - 1):
            node = parent[node]
        return node

    return jax.vmap(_find_root)(jnp.arange(n, dtype=jnp.int32))

def pytree_repeat(pytree, k: int, axis=0, unsqueeze: bool=True):
    # ---
    if unsqueeze:
        _fn = lambda x: jnp.expand_dims(x, axis=axis)
    else:
        _fn = lambda x: x
    fn = lambda x: jnp.repeat(_fn(x), k, axis=axis)
    # ---
    return jax.tree.map(fn, pytree)