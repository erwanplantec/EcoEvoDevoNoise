import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import numpy as np
import _pickle as pickle
from typing import Callable
from jaxtyping import PyTree

from .qd.train import TrainState

def ckpt_fn(state: TrainState, 
            folder: str,
            frequency: int,
            keep_previous: bool=True,
            clbk_fn: Callable[[TrainState],PyTree]|None=None,
            host_clbk_fn: Callable[[PyTree], PyTree]|None=None): 
    
    def _save_clbk(data, step):
        step = int(step)
        if keep_previous:
            filename = f"{folder}/gen-{step}.pkl"
        else:
            filename = f"{folder}/data.pkl"
        data = jax.tree.map(np.asarray, data)
        with open(filename, "wb") as file:
            pickle.dump(data, file)
        return jnp.zeros((), dtype=bool)

    if clbk_fn is not None:
        state = clbk_fn(state)
    step = state.steps
    _ = jax.lax.cond(jnp.mod(step-1, frequency)==0,
                     lambda state, step: io_callback(_save_clbk, jnp.zeros((), dtype=bool), state, step),
                     lambda state, step: jnp.zeros((), dtype=bool),
                     state, step)
    
    return None
    