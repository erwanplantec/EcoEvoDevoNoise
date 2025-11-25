from .core import Intervention, TrainState

import jax


class ExtinctionIntervention(Intervention):
    # ---
    def __init__(self) -> None:
        super().__init__()
    # ---
    def __call__(self, state: TrainState, key: jax.Array):
        return super().__call__(state, key)
    # ---
    def init(self, key):
        return super().init(key)