import jax
import jax.numpy as jnp
import jax.random as jr
import jax.nn as jnn
import equinox as eqx
import equinox.nn as nn
from jaxtyping import PyTree

from .policy import *

class HyperNetworkPolicy(CTRNNPolicy):
    # ---
    network: nn.Sequential
    tau: jax.Array
    bias: jax.Array
    sigma: float|jax.Array
    latent_dims: int
    # ---
    def __init__(self, latent_dims: int=16, dt: float=0.1, T: float=1.0, sigma: float=1.0, sigma_is_parameter: bool=False, *, key: jax.Array):
        super().__init__(dt, T)
        k1, k2, k3, k4, k5, k6, k7, k8, k9 = jr.split(key, 9)
        self.latent_dims = latent_dims
        self.sigma = sigma if not sigma_is_parameter else jnp.ones(())*sigma
        act_fn = jnn.tanh
        final_act_fn = lambda x: x
        self.network = nn.Sequential([
            nn.Linear(latent_dims, 64, key=k1),
            lambda x, key: act_fn(x),
            lambda x, key: x[:,None,None],
            nn.ConvTranspose2d(64, 32, 2, 2, key=k2),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(32, 16, 2, 2, key=k3),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(16, 8, 2, 2, key=k4),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(8, 4, 2, 2, key=k5),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(4, 2, 2, 2, key=k6),
            lambda x, key: final_act_fn(x)
        ])
        self.tau = jr.uniform(k8, (32,), minval=0.01, maxval=1.0)
        self.bias = jr.normal(k9, (32,))
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        z = jr.normal(key, (self.latent_dims,))*self.sigma
        w = self.network(z)[0,...]
        tau = jnp.clip(self.tau, 0.01, jnp.inf)
        gain = jnp.ones_like(tau)
        return CTRNN(v=jnp.zeros_like(tau), W=w, b=self.bias, mask=jnp.ones(tau.shape, dtype=bool), tau=tau, gain=gain)
    # ---

class PlasticHyperNetworkPolicy(HyperNetworkPolicy):
    # ---
    W: nn.Linear
    # ---
    def __init__(self, env_dims: int=1, latent_dims: int = 16, dt: float = 0.1, T: float = 1, sigma: float = 1, sigma_is_parameter: bool = False, *, key: jax.Array):
        k1, k2 = jr.split(key)
        super().__init__(latent_dims, dt, T, sigma, sigma_is_parameter, key=k1)
        self.W = nn.Linear(env_dims, latent_dims*2, key=k2)
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        e = outer_infos.env_state
        z_mean, z_logsigma = jnp.split(self.W(e), 2, axis=-1)
        z = jr.normal(key, z_mean.shape) * jnp.exp(z_logsigma) + z_mean
        w = self.network(z)[0,...]
        tau = jnp.clip(self.tau, 0.01, jnp.inf)
        gain = jnp.ones_like(tau)
        return CTRNN(v=jnp.zeros_like(tau), W=w, b=self.bias, mask=jnp.ones(tau.shape, dtype=bool), tau=tau, gain=gain)
    # ---
