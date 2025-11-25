import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from .policy import CTRNNPolicy, CTRNN

type PolicyState=CTRNN

class DirectCTRNNPolicy(CTRNNPolicy):
    #-------------------------------------------------------------------
    W: jax.Array
    tau: jax.Array
    b: jax.Array
    #-------------------------------------------------------------------
    def __init__(self, nb_neurons: int, dt: float=0.1, T: float=1.0, key: jax.Array|None=None):
        super().__init__(dt, T)
        self.W = jnp.zeros((nb_neurons,nb_neurons))
        self.tau = jnp.zeros(nb_neurons)
        self.b = jnp.zeros(nb_neurons)
    #-------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        gain = jnp.ones_like(self.b)
        return CTRNN(v=jnp.zeros_like(self.tau), W=self.W, tau=self.tau, 
                     b=self.b, gain=gain, mask=jnp.ones(self.b.shape, dtype=bool))