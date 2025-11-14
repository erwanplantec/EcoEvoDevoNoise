import jax
import jax.numpy as jnp

def pytree_repeat(pytree, k: int, axis=0, unsqueeze: bool=True):
    # ---
    if unsqueeze:
        _fn = lambda x: jnp.expand_dims(x, axis=axis)
    else:
        _fn = lambda x: x
    fn = lambda x: jnp.repeat(_fn(x), k, axis=axis)
    # ---
    return jax.tree.map(fn, pytree)