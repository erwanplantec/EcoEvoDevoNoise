import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import PyTree

from .policy import CTRNNPolicy, CTRNN

type PolicyState=CTRNN

class DirectCTRNNPolicy(CTRNNPolicy):
    #-------------------------------------------------------------------
    W: jax.Array
    logtau: jax.Array
    b: jax.Array
    sigma_epigenetic: float
    #-------------------------------------------------------------------
    def __init__(self, nb_neurons: int, dt: float=0.1, T: float=1.0,
                 sigma_epigenetic: float=0.0, *, key: jax.Array):
        key_tau, key_bias = jr.split(key)
        super().__init__(dt, T)
        self.W = jnp.zeros((nb_neurons, nb_neurons))
        self.logtau = jr.normal(key_tau, (nb_neurons,))
        self.b = jr.normal(key_bias, (nb_neurons,))
        self.sigma_epigenetic = sigma_epigenetic
    #-------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        gain = jnp.ones_like(self.b)
        W = self.W + jr.normal(key, self.W.shape) * self.sigma_epigenetic
        return CTRNN(v=jnp.zeros_like(self.logtau), W=W, tau=jnp.exp(self.logtau),
                     b=self.b, gain=gain, mask=jnp.ones(self.b.shape, dtype=bool))