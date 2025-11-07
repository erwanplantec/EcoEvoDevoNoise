import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import numpy as np
import _pickle as pickle

from .qd.train import TrainState

def ckpt_fn(state: TrainState, 
            folder: str,
            frequency: int):
    
    def _save_clbk(data, step):
        step = int(step)
        filename = f"{folder}/gen-{step}.pkl"
        data = jax.tree.map(np.asarray, data)
        with open(filename, "rb") as file:
            pickle.dump(data, file)
        return jnp.zeros((), dtype=bool)

    step = state.steps
    _ = jax.lax.cond(jnp.mod(step, frequency)==0,
                     lambda state, step: io_callback(_save_clbk, jnp.zeros((), dtype=bool), state, step),
                     lambda state, step: jnp.zeros((), dtype=bool))
    
    return None
    