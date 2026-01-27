import jax
import jax.numpy as jnp
import jax.random as jr
import jax.nn as jnn
import equinox as eqx
import equinox.nn as nn
from jaxtyping import PyTree
from numpy import ravel

from .policy import *

class SimpleHyperNetworkPolicy(CTRNNPolicy):
    # ---
    weights_network: nn.MLP
    props_network: nn.MLP
    sigma: float|jax.Array
    latent_dims: int
    # ---
    def __init__(self, nb_neurons: int=32, latent_dims: int=2, dt=0.1, T=1, sigma: float=0.01, activation_fn=jnn.tanh, sigma_is_parameter: bool=False, *, key: jax.Array):
        super().__init__(dt, T)
        k1, k2 = jr.split(key)
        self.weights_network = nn.MLP(latent_dims, nb_neurons**2, 64, 1, key=k1)
        self.props_network = nn.MLP(latent_dims, nb_neurons*2, nb_neurons, 1, key=k2)
        self.sigma = sigma if not sigma_is_parameter else jnp.ones(())*sigma
        self.latent_dims = latent_dims
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:

        z = jr.normal(key, (self.latent_dims,)) * self.sigma

        tau, bias = jnp.split(self.props_network(z), 2, axis=-1)
        tau = jnn.relu(tau + 1.0) + 1e-4
        n = len(tau)
        W = self.weights_network(z).reshape(n, n)
        v = jnp.zeros(n)
        mask = jnp.ones((n,), dtype=bool)
        gain = jnp.ones((n,))

        return CTRNN(v=v, W=W, b=bias, mask=mask, tau=tau, gain=gain)


class HyperNetworkPolicy(CTRNNPolicy):
    # ---
    network: nn.Sequential
    tau: jax.Array
    bias: jax.Array
    sigma: float|jax.Array
    latent_dims: int
    latent_distribution: str
    # ---
    def __init__(self, latent_dims: int=16, dt: float=0.1, T: float=1.0, sigma: float=1.0, sigma_is_parameter: bool=False, latent_distribution: str="normal", *, key: jax.Array):
        super().__init__(dt, T)
        k1, k2, k3, k4, k5, k6, k7, k8, k9 = jr.split(key, 9)
        self.latent_dims = latent_dims
        self.latent_distribution = latent_distribution
        self.sigma = sigma if not sigma_is_parameter else jnp.ones(())*sigma
        act_fn = jnn.tanh
        final_act_fn = lambda x: x
        self.network = nn.Sequential([
            nn.Linear(latent_dims, 64, key=k1),
            lambda x, key: act_fn(x),
            lambda x, key: x[:,None,None],
            nn.ConvTranspose2d(64, 32, 2, 2, key=k2), #2
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(32, 16, 2, 2, key=k3), #4
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(16, 8, 2, 2, key=k4), #8
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(8, 4, 2, 2, key=k5), #16
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(4, 1, 2, 2, key=k6), #32
            lambda x, key: final_act_fn(x)
        ])
        self.tau = jr.uniform(k8, (32,), minval=0.01, maxval=1.0)
        self.bias = jr.normal(k9, (32,))
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        z = self.sample_latent(key)
        w = self.network(z)[0,...]
        tau = jnp.clip(self.tau, 0.01, jnp.inf)
        gain = jnp.ones_like(tau)
        return CTRNN(v=jnp.zeros_like(tau), W=w, b=self.bias, mask=jnp.ones(tau.shape, dtype=bool), tau=tau, gain=gain)
    # ---
    def sample_latent(self, key: jax.Array):
        if self.latent_distribution=="normal":
            z = jr.normal(key, (self.latent_dims,)) * jnp.clip(self.sigma, 1e-6)
        elif self.latent_distribution=="lognormal":
            z = jr.lognormal(key, jnp.clip(self.sigma, 1e-6), (self.latent_dims,))
        else:
            raise ValueError(f"{self.latent_distribution} is not a valid distribution")
        return z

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


if __name__ == '__main__':
    from jax.flatten_util import ravel_pytree
    policy = HyperNetworkPolicy(key=jr.key(1))
    prms = eqx.filter(policy, eqx.is_array)
    prms, _ = ravel_pytree(prms)
    print(len(prms))
