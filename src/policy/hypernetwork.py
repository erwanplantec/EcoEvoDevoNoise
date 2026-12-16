import jax
import jax.numpy as jnp
import jax.random as jr
import jax.nn as jnn
import equinox as eqx
import equinox.nn as nn
from jaxtyping import PyTree
import math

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
    logtau: jax.Array
    bias: jax.Array
    sigma: float|jax.Array
    latent_dims: int
    latent_distribution: str
    latent_is_parameter: bool
    latent_mean: jax.Array|None
    # ---
    def __init__(self, latent_dims: int=16, dt: float=0.1, T: float=1.0, sigma: float=1.0, sigma_is_parameter: bool=False, 
                 latent_distribution: str="normal", final_activation: str="id", activation: str="tanh", latent_is_parameter: bool=False, *, key: jax.Array):
        super().__init__(dt, T)
        k1, k2, k3, k4, k5, k6, k7, k8, k9 = jr.split(key, 9)
        self.latent_dims = latent_dims
        self.latent_distribution = latent_distribution
        self.sigma = sigma if not sigma_is_parameter else jnp.ones(())*sigma
        act_fn = (lambda x: x) if activation=="id" else getattr(jnn, activation)
        final_act_fn = (lambda x: x) if final_activation=="id" else getattr(jnn, final_activation)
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
        self.logtau = jr.normal(k8, (32,))
        self.bias = jr.normal(k9, (32,))
        self.latent_is_parameter = latent_is_parameter
        if latent_is_parameter:
            self.latent_mean = jnp.zeros((self.latent_dims,))
        else:
            self.latent_mean = None
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        z = self.sample_latent(key)
        w = self.network(z)[0,...]
        tau = jnp.exp(self.logtau) + 1e-3
        gain = jnp.ones_like(tau)
        return CTRNN(v=jnp.zeros_like(tau), W=w, b=self.bias, mask=jnp.ones(tau.shape, dtype=bool), tau=tau, gain=gain)
    # ---
    def sample_latent(self, key: jax.Array):
        if self.latent_is_parameter:
            zmean = self.latent_mean
        else:
            zmean = jnp.zeros((self.latent_dims,))
        if self.latent_distribution=="normal":
            z = zmean + jr.normal(key, (self.latent_dims,)) * self.sigma
        elif self.latent_distribution=="lognormal":
            z = jr.lognormal(key, jnp.clip(self.sigma, 1e-6), (self.latent_dims,))
        else:
            raise ValueError(f"{self.latent_distribution} is not a valid distribution")
        return z

class NeuronHyperNetworkPolicy(CTRNNPolicy):
    # ------------------------------------------------------------------
    latents: int
    synapse_channels: int
    tconvs: list[nn.ConvTranspose1d]
    W_in: nn.Linear
    sigma: float|jax.Array
    O: jax.Array
    # ------------------------------------------------------------------
    def __init__(self, latents: int, size: int, sigma: float=0.1, synapse_channels: int=8,
                 ctrnn_dt: float=0.1, ctrnn_T: float=1.0, init_sz: int=256, mask_bias: float=0.0, *, key: jax.Array):
        """size: number of neurons, a power of 2 (log2(size) doublings of one cell). Channel 0 of every layer
        is the growth mask (a neuron lives if it and all its ancestors have channel 0 > 0). mask_bias: added to the
        initial bias of channel 0 of every layer; at 0 about one neuron in 2^layers survives in random genotypes
        (the outputs are dead in ~98 % of them), at 1 all of them do. Only changes the initial genotypes."""
        super().__init__(ctrnn_dt, ctrnn_T)
        self.latents = latents
        self.sigma = sigma
        self.synapse_channels = synapse_channels

        key_convs, key_Win, key_O = jr.split(key, 3)
        self.W_in = nn.Linear(latents, init_sz, use_bias=False, key=key_Win)

        tconvs = []
        layers = int(math.log2(size))
        assert size >= 2 and 2**layers == size, f"size must be a power of 2 (>= 2), got {size}"
        keys = jr.split(key_convs, layers)
        sz = init_sz
        min_sz = synapse_channels+3
        for l in range(layers):
            out_sz = max(sz//2, min_sz)
            tconv = nn.ConvTranspose1d(sz, out_sz, kernel_size=2, stride=2, key=keys[l])
            tconvs.append(eqx.tree_at(lambda c: c.bias, tconv, tconv.bias.at[0].add(mask_bias)))
            sz = out_sz
        self.tconvs = tconvs
        self.O = jr.normal(key_O, (synapse_channels,)*2)
    # ------------------------------------------------------------------
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        z = self.sample_latent(key)
        x = self.W_in(z)[:,None].at[0,:].set(1.0)
        msk = jnp.ones(1, dtype=bool)
        for tconv in self.tconvs[:-1]:
            x = jnn.tanh(tconv(x))
            msk = jnp.repeat(msk[:,None], 2, -1).reshape(-1)
            msk = msk & (x[0]>0.)
        x = self.tconvs[-1](x)
        msk = jnp.repeat(msk[:,None], 2, -1).reshape(-1)
        msk = msk & (x[0]>0.)
        bias = x[1]*msk
        tau = jnp.exp(x[2])
        s = x[3:self.synapse_channels+3].T * msk[:,None]
        W = (s @ self.O @ s.T) / jnp.sqrt(s.shape[-1])
        W = W * (msk[None]*msk[:,None])
        return CTRNN(W=W, v=jnp.zeros_like(tau), b=bias, tau=tau, gain=jnp.ones_like(tau), mask=msk)
    # ------------------------------------------------------------------
    def sample_latent(self, key: jax.Array)->jax.Array:
        return jr.normal(key, (self.latents,)) * self.sigma
    # ------------------------------------------------------------------

class PlasticHyperNetworkPolicy(HyperNetworkPolicy):
    # ---
    W_parent: nn.MLP
    # ---
    def __init__(self, bd_dims: int=2, latent_dims: int=16, dt: float=0.1, T: float=1.0,
                 sigma: float=1.0, sigma_is_parameter: bool=False,
                 latent_distribution: str="normal", final_activation: str="id",
                 activation: str="tanh", latent_is_parameter: bool=False, parent_depth: int=0, *, key: jax.Array):
        k1, k2 = jr.split(key)
        super().__init__(latent_dims, dt, T, sigma, sigma_is_parameter,
                         latent_distribution, final_activation, activation,
                         latent_is_parameter, key=k1)
        self.W_parent = nn.MLP(bd_dims, latent_dims, width_size=16, depth=parent_depth, key=k2)
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> PolicyState:
        parent_bd = outer_infos["parent_bd"]
        z = self.W_parent(parent_bd) + self.sample_latent(key)
        w = self.network(z)[0,...]
        tau = jnp.exp(self.logtau) + 1e-3
        gain = jnp.ones_like(tau)
        return CTRNN(v=jnp.zeros_like(tau), W=w, b=self.bias, mask=jnp.ones(tau.shape, dtype=bool), tau=tau, gain=gain)
    # ---


class RNNHyperNetworkPolicy(RNNPolicy):
    # ---
    network: nn.Sequential
    bias: jax.Array
    sigma: float | jax.Array
    latent_dims: int
    # ---
    def __init__(self, latent_dims: int = 16, T: int = 1, sigma: float = 1.0,
                 sigma_is_parameter: bool = False, activation: str = "tanh",
                 final_activation: str = "id", *, key: jax.Array):
        super().__init__(T=T)
        k1, k2, k3, k4, k5, k6, k7, k8 = jr.split(key, 8)
        self.latent_dims = latent_dims
        self.sigma = sigma if not sigma_is_parameter else jnp.ones(()) * sigma
        act_fn = (lambda x: x) if activation == "id" else getattr(jnn, activation)
        final_act_fn = (lambda x: x) if final_activation == "id" else getattr(jnn, final_activation)
        self.network = nn.Sequential([
            nn.Linear(latent_dims, 64, key=k1),
            lambda x, key: act_fn(x),
            lambda x, key: x[:, None, None],
            nn.ConvTranspose2d(64, 32, 2, 2, key=k2),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(32, 16, 2, 2, key=k3),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(16, 8, 2, 2, key=k4),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(8, 4, 2, 2, key=k5),
            lambda x, key: act_fn(x),
            nn.ConvTranspose2d(4, 1, 2, 2, key=k6),
            lambda x, key: final_act_fn(x),
        ])
        self.bias = jr.normal(k8, (32,))
    # ---
    def init(self, key: jax.Array, outer_infos: PyTree) -> NN:
        z = jr.normal(key, (self.latent_dims,)) * self.sigma
        W = self.network(z)[0, ...]  # (32, 32)
        return NN(v=jnp.zeros(32), W=W, b=self.bias,
                  mask=jnp.ones(32, dtype=bool))


if __name__ == '__main__':
    from jax.flatten_util import ravel_pytree
    policy = HyperNetworkPolicy(key=jr.key(1))
    prms = eqx.filter(policy, eqx.is_array)
    prms, _ = ravel_pytree(prms)
    print(len(prms))
