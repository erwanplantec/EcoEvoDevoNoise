import jax
import jax.numpy as jnp
import jax.random as jr
from functools import partial
from abc import ABC, abstractmethod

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
    # ---
    def __init__(self, frequency: int=100, warmup_steps: int=1_000):
        self.frequency = frequency
        self.warmup_steps = warmup_steps
    # ---
    def __call__(self, state: TrainState, key: jax.Array):
        return jax.lax.cond((jnp.mod(state.steps, self.frequency)==0) & (state.steps>self.warmup_steps),
                            self.do_intervention,
                            lambda state, key: state,
                            state, key)
    # ---
    @abstractmethod
    def do_intervention(self, state: TrainState, key: jax.Array)->TrainState:
        raise NotImplementedError()

class UniformDeletionIntervention(Intervention):
    # --
    def __init__(self, p: float=0.1, frequency: int=100, warmup_steps: int=1_000):
        super().__init__(frequency, warmup_steps)
        self.p = p
    # ---
    def do_intervention(self, state: TrainState, key: jax.Array)->TrainState:
        repertoire = state.repertoire
        del_mask = jr.bernoulli(key, p=self.p, shape=(repertoire.num_centroids,))
        repertoire = empty_cells(repertoire, del_mask)
        return state.replace(repertoire=repertoire)
    # ---

class ZoneDeletionIntervention(Intervention):
    # ---
    def __init__(self, radius: float=0.1, frequency: int=100, warmup_steps: int=1_000):
        super().__init__(frequency, warmup_steps)
        self.radius = radius
    # ---
    def do_intervention(self, state: TrainState, key: jax.Array)->TrainState:
        repertoire = state.repertoire
        min_descr = jnp.min(repertoire.centroids, axis=0)
        max_descr = jnp.max(repertoire.centroids, axis=0)

        center = jr.uniform(key, min_descr.shape, minval=min_descr, maxval=max_descr)

        del_mask = jnp.linalg.norm(repertoire.centroids-center[None], axis=-1) < self.radius
        
        repertoire = empty_cells(repertoire, del_mask)

        return state.replace(repertoire=repertoire)