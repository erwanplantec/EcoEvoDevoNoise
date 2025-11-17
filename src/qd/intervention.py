import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial

from .train import TrainState

def empty_cells(repertoire, del_mask):
    repertoire = repertoire.replace(
        fitnesses = jnp.where(del_mask, -jnp.inf, repertoire.fitnesses)
    )
    if hasattr(repertoire, "spe_scores"):
        repertoire = repertoire.replace(
            spe_scores = jnp.where(del_mask, -jnp.inf, repertoire.spe_scores) #type:ignore
        )
    return repertoire

class Intervention:
    def __init__(self, frequency: int=100, warmup_steps: int=1_000):
        self.frequency = frequency
        self.warmup_steps = warmup_steps

def uniform_deletion(state: TrainState, key: jax.Array, p: float=0.1, frequency: int=100, warmup_step=1_000)->TrainState:
    repertoire = state.repertoire
    del_mask = jr.bernoulli(key, p=p, shape=(repertoire.num_centroids,))
    repertoire = empty_cells(repertoire, del_mask)
    return state.replace(repertoire=repertoire)

def zone_deletion(state: TrainState, key: jax.Array, radius: float=0.1, frequency: int=100, warmup_step=1_000)->TrainState:
    repertoire = state.repertoire
    min_descr = jnp.min(repertoire.centroids, axis=0)
    max_descr = jnp.max(repertoire.centroids, axis=0)

    center = jr.uniform(key, (2,), minval=min_descr, maxval=max_descr)

    del_mask = jnp.linalg.norm(repertoire.centroids-center[None], axis=-1)<radius
    
    repertoire = jax.lax.cond((jnp.mod(state.steps, frequency)==0)&(state.steps>0))

    return state.replace(repertoire=repertoire)