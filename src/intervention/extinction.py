from abc import abstractmethod

from .utils import empty_cells
from .core import Intervention, TrainState

import jax
import jax.random as jr
import jax.numpy as jnp


class ExtinctionIntervention(Intervention):
    # ---
    def __init__(self, frequency: int, warmup: int) -> None:
        self.frequency = frequency
        self.warmup = warmup
    # ---
    def __call__(self, state: TrainState, key: jax.Array):
        return jax.lax.cond((state.steps > self.warmup) & (state.steps%self.frequency==0),
                            lambda state, key: self.intervene(state, key),
                            lambda state, key: state)
    # ---
    @abstractmethod
    def intervene(self, state, key):
        raise NotImplementedError
    # ---
    def init(self, key):
        return None


class UniformExtinctionIntervention(ExtinctionIntervention):
    # ---
    def __init__(self, p: float, frequency: int, warmup: int) -> None:
        super().__init__(frequency, warmup)
        self.p = p
    # ---
    def intervene(self, state, key):
        mask = jr.bernoulli(key, shape=state.repertoire.fitnesses.shape, p=self.p)
        return state.replace(repertoire=empty_cells(state.repertoire, mask))

class ZoneDeletionIntervention(ExtinctionIntervention):
    # ---
    def __init__(self, radius: float, frequency: int, warmup: int) -> None:
        super().__init__(frequency, warmup)
        self.radius = radius
    # ---
    def intervene(self, state, key):
        repertoire = state.repertoire
        C, B = repertoire.centroids.shape
        center = jr.uniform(key, shape=(B,), minval=repertoire.centroids.min(0)+self.radius, maxval=repertoire.centroids.max(0)-self.radius)
        mask = jnp.linalg.norm(repertoire.centroids-center[None], axis=-1) < self.radius
        return state.replace(repertoire=empty_cells(repertoire, mask))