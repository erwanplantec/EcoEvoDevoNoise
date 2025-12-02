import jax
from abc import ABC, abstractmethod
from jaxtyping import PyTree

type TrainState=PyTree


class Intervention(ABC):
    # ---
    @abstractmethod
    def __call__(self, state: TrainState, key: jax.Array)->TrainState:
        raise NotImplementedError
    # ---
    @abstractmethod
    def init(self, key):
        raise NotImplementedError
    # ---
    @abstractmethod
    def sample_state(self, key: jax.Array, shape=()):
        raise NotImplementedError
